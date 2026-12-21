"""In-sim learned belief estimation (MLP and GRU) predicting unseen defenders from legal obs."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mirage_pomdp.ppo import layer_init


def extract_belief_inputs(
    actor_obs: torch.Tensor | np.ndarray,
    tactical_dim: int = 89,
    num_cells: int = 162,
):
    """Strip the HMM channel [tactical_dim + 2*N : tactical_dim + 3*N] cleanly.

    Keeps strictly [tactical_obs (89) | last_seen (162) | team_vis (162)] = 413 dims
    so learned belief models never read ExactGraphHMM outputs or oracle state.
    """
    cutoff = tactical_dim + 2 * num_cells
    return actor_obs[..., :cutoff]


def get_team_vis_mask(
    actor_obs: torch.Tensor | np.ndarray,
    tactical_dim: int = 89,
    num_cells: int = 162,
):
    """Return boolean/float team visibility mask [..., N] matching actor_obs team_vis slot."""
    return actor_obs[..., tactical_dim + num_cells : tactical_dim + 2 * num_cells] > 0.5


def build_unseen_defender_targets(
    def_cell: np.ndarray,
    def_hp: np.ndarray,
    team_vis: np.ndarray,
    num_cells: int = 162,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized unseen alive defender cell targets [B, N] and validity mask [B].

    Args:
        def_cell: int32 [B, 2] defender cell IDs.
        def_hp: float32 [B, 2] defender HP.
        team_vis: bool or float [B, N] team visibility mask.
        num_cells: total graph cells (162).

    Returns:
        target_dist: float32 [B, N] summing to 1.0 over unseen living defenders (0 if none).
        has_target: bool [B] True iff >= 1 living defender is outside team_vis.
    """
    B = def_cell.shape[0]
    vis_b = np.asarray(team_vis) > 0.5
    targets = np.zeros((B, num_cells), dtype=np.float32)
    b_idx = np.arange(B)
    for d in range(2):
        dc = def_cell[:, d]
        unseen_alive = (def_hp[:, d] > 0.0) & (~vis_b[b_idx, dc])
        if np.any(unseen_alive):
            ub = np.where(unseen_alive)[0]
            np.add.at(targets, (ub, dc[ub]), 1.0)
    sums = targets.sum(axis=1, keepdims=True)
    has_target = sums[:, 0] > 0.0
    targets[has_target] /= sums[has_target]
    return targets, has_target


def compute_masked_nll(
    logits: torch.Tensor,
    target_dist: torch.Tensor,
    team_vis: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact cross-entropy against soft normalized unseen-defender distribution."""
    scaled = (logits / max(float(temperature), 1e-4)).masked_fill(team_vis, -1e9)
    log_probs = F.log_softmax(scaled, dim=-1)
    # Clamp only valid log_probs * target_dist so -1e9 * 0 never yields NaN
    loss_per_sample = -(target_dist * torch.where(team_vis, torch.zeros_like(log_probs), log_probs)).sum(dim=-1)
    return loss_per_sample


def compute_probs_from_logits(
    logits: torch.Tensor,
    team_vis: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    scaled = (logits / max(float(temperature), 1e-4)).masked_fill(team_vis, -1e9)
    probs = F.softmax(scaled, dim=-1)
    probs = probs.masked_fill(team_vis, 0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def equal_mass_ece(probs: np.ndarray, targets: np.ndarray, allowed_mask: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-mass Expected Calibration Error across valid unseen cell predictions.

    Matches the empirical equal-mass calibration definition: over all (step, allowed_cell)
    entries where allowed_mask=True, sort by predicted probability p_hat, partition into
    n_bins equal-count quantile bins, and average |acc_bin - conf_bin|.
    """
    p_flat = probs[allowed_mask].astype(np.float64)
    y_flat = targets[allowed_mask].astype(np.float64)
    if len(p_flat) == 0:
        return 0.0
    order = np.argsort(p_flat, kind="mergesort")
    p_sorted = p_flat[order]
    y_sorted = y_flat[order]
    bins = np.array_split(np.arange(len(p_sorted)), n_bins)
    ece = 0.0
    total = float(len(p_sorted))
    for idx in bins:
        if len(idx) == 0:
            continue
        conf = float(p_sorted[idx].mean())
        acc = float(y_sorted[idx].mean())
        ece += (len(idx) / total) * abs(acc - conf)
    return float(ece)


def _make_two_branch_encoders(
    tactical_dim: int, spatial_in: int, hidden_dim: int
) -> tuple[nn.Sequential, nn.Sequential]:
    tac_out = max(16, hidden_dim // 3)
    spa_out = hidden_dim - tac_out
    tac_enc = nn.Sequential(
        layer_init(nn.Linear(tactical_dim, tac_out)),
        nn.LayerNorm(tac_out),
        nn.Tanh(),
    )
    spa_enc = nn.Sequential(
        layer_init(nn.Linear(spatial_in, spa_out)),
        nn.LayerNorm(spa_out),
        nn.Tanh(),
    )
    return tac_enc, spa_enc


class InSimBeliefMLP(nn.Module):
    """Memoryless spatial-tactical belief estimator over 162 Mirage cells."""

    def __init__(
        self,
        in_dim: int = 413,
        num_cells: int = 162,
        hidden_dim: int = 256,
        tactical_dim: int = 89,
    ) -> None:
        super().__init__()
        self.tactical_dim = tactical_dim
        self.num_cells = num_cells
        spatial_in = in_dim - tactical_dim
        self.tac_enc, self.spa_enc = _make_two_branch_encoders(tactical_dim, spatial_in, hidden_dim)
        self.head = nn.Sequential(
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim, num_cells), std=0.05),
        )

    def forward(self, obs_no_hmm: torch.Tensor) -> torch.Tensor:
        tac = self.tac_enc(obs_no_hmm[..., : self.tactical_dim])
        spa = self.spa_enc(obs_no_hmm[..., self.tactical_dim :])
        return self.head(torch.cat([tac, spa], dim=-1))


class InSimBeliefGRU(nn.Module):
    """Recurrent sequence belief estimator over 162 Mirage cells."""

    def __init__(
        self,
        in_dim: int = 413,
        num_cells: int = 162,
        hidden_dim: int = 256,
        tactical_dim: int = 89,
    ) -> None:
        super().__init__()
        self.tactical_dim = tactical_dim
        self.num_cells = num_cells
        self.hidden_dim = hidden_dim
        spatial_in = in_dim - tactical_dim
        self.tac_enc, self.spa_enc = _make_two_branch_encoders(tactical_dim, spatial_in, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.out = nn.Sequential(
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim, num_cells), std=0.05),
        )

    def initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,   # [T, B, 413]
        done_seq: torch.Tensor | None = None,  # [T, B] 1.0 where new episode begins at t
        h0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, B = obs_seq.shape[:2]
        tac = self.tac_enc(obs_seq[..., : self.tactical_dim])
        spa = self.spa_enc(obs_seq[..., self.tactical_dim :])
        enc = torch.cat([tac, spa], dim=-1)  # [T, B, H]
        if done_seq is None or not torch.any(done_seq > 0.5):
            out, hn = self.gru(enc, h0)
            return self.out(out), hn

        h = h0 if h0 is not None else self.initial_hidden(B, obs_seq.device)
        outs = []
        for t in range(T):
            reset_m = (1.0 - done_seq[t]).view(1, B, 1)
            h = h * reset_m
            o_t, h = self.gru(enc[t : t + 1], h)
            outs.append(o_t.squeeze(0))
        return self.out(torch.stack(outs, dim=0)), h

    def step(
        self,
        obs_step: torch.Tensor,  # [B, 413]
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs_step.shape[0]
        if h is None:
            h = self.initial_hidden(B, obs_step.device)
        tac = self.tac_enc(obs_step[..., : self.tactical_dim])
        spa = self.spa_enc(obs_step[..., self.tactical_dim :])
        enc = torch.cat([tac, spa], dim=-1).unsqueeze(0)  # [1, B, H]
        o, h_next = self.gru(enc, h)
        return self.out(o.squeeze(0)), h_next


class ResidualGraphBelief(nn.Module):
    """ExactGraphHMM log-prior + small zero-initialized learned correction from legal obs."""

    def __init__(
        self,
        in_dim: int = 413,
        num_cells: int = 162,
        hidden_dim: int = 128,
        tactical_dim: int = 89,
    ) -> None:
        super().__init__()
        self.tactical_dim = tactical_dim
        self.num_cells = num_cells
        spatial_in = in_dim - tactical_dim
        self.tac_enc, self.spa_enc = _make_two_branch_encoders(tactical_dim, spatial_in, hidden_dim)
        last = layer_init(nn.Linear(hidden_dim, num_cells), std=0.01)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.head = nn.Sequential(
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            last,
        )
        self.hmm_scale = nn.Parameter(torch.tensor(1.0))
        self.unif_mix_logit = nn.Parameter(torch.tensor(-5.0))

    def forward(self, obs_no_hmm: torch.Tensor, hmm_prob: torch.Tensor, vis_mask: torch.Tensor) -> torch.Tensor:
        allowed = (~vis_mask).to(obs_no_hmm.dtype)
        unif = allowed / allowed.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mix = torch.sigmoid(self.unif_mix_logit)
        base = (1.0 - mix) * (hmm_prob * allowed) + mix * unif
        log_prior = torch.log(base.clamp(min=1e-6))

        tac = self.tac_enc(obs_no_hmm[..., : self.tactical_dim])
        spa = self.spa_enc(obs_no_hmm[..., self.tactical_dim :])
        delta = self.head(torch.cat([tac, spa], dim=-1))
        return self.hmm_scale * log_prior + delta
