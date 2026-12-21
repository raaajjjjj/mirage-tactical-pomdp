"""Masked CTDE PPO actor-critic architectures (MLP, GRU, and Oracle upper bound)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class MaskedMLPActorCritic(nn.Module):
    """Parameter-shared partial-obs MLP actor with centralized oracle critic (CTDE)."""

    def __init__(
        self,
        actor_dim: int,
        oracle_dim: int,
        num_actions: int,
        hidden_dim: int = 192,
        oracle_actor: bool = False,
        own_slice_dim: int = 62,
        tactical_dim: int = 89,
        enemy_offsets: tuple[int, int] = (20, 28),
        norm_centroids: np.ndarray | None = None,
        facing_vecs: np.ndarray | None = None,
        vis_fov: np.ndarray | None = None,
        neighbors: np.ndarray | None = None,
        dist_mat: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.oracle_actor = oracle_actor
        self.own_slice_dim = own_slice_dim
        self.tactical_dim = tactical_dim
        self.enemy_offsets = (int(enemy_offsets[0]), int(enemy_offsets[1]))
        self.has_graph_oracle = bool(
            oracle_actor
            and norm_centroids is not None
            and facing_vecs is not None
            and vis_fov is not None
        )
        if self.has_graph_oracle:
            self.register_buffer(
                "norm_centroids_buf", torch.as_tensor(norm_centroids, dtype=torch.float32)
            )
            self.register_buffer(
                "facing_vecs_buf", torch.as_tensor(facing_vecs, dtype=torch.float32)
            )
            self.register_buffer("vis_fov_buf", torch.as_tensor(vis_fov, dtype=torch.float32))
            if dist_mat is not None:
                self.register_buffer(
                    "dist_norm_buf", torch.as_tensor(dist_mat / 3500.0, dtype=torch.float32)
                )
            else:
                self.dist_norm_buf = None
            if neighbors is not None:
                self.register_buffer("neighbors_buf", torch.as_tensor(neighbors, dtype=torch.long))
            else:
                self.neighbors_buf = None

        spatial_dim = max(0, actor_dim - tactical_dim)
        # Shared structured two-branch encoder for all MLP models
        tac_out = hidden_dim // 2
        spa_out = hidden_dim - tac_out
        self.tac_enc = nn.Sequential(
            layer_init(nn.Linear(tactical_dim, tac_out)),
            nn.LayerNorm(tac_out),
            nn.Tanh(),
        )
        self.spa_enc = nn.Sequential(
            layer_init(nn.Linear(spatial_dim, spa_out)),
            nn.LayerNorm(spa_out),
            nn.Tanh(),
        )

        actor_in = hidden_dim
        self.actor = nn.Sequential(
            layer_init(nn.Linear(actor_in, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, num_actions), std=0.01),
        )
        if oracle_actor:
            max_deg_b = int(facing_vecs.shape[1]) if facing_vecs is not None else 0
            orc_in = (24 + max_deg_b) if (self.has_graph_oracle and neighbors is not None) else 20
            self.orc_head = nn.Sequential(
                layer_init(nn.Linear(orc_in, 96)),
                nn.LayerNorm(96),
                nn.Tanh(),
                layer_init(nn.Linear(96, 64)),
                nn.Tanh(),
                layer_init(nn.Linear(64, num_actions), std=0.01),
            )

        self.critic = nn.Sequential(
            layer_init(nn.Linear(oracle_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def _ego_oracle_features(self, actor_obs: torch.Tensor, oracle_obs: torch.Tensor) -> torch.Tensor:
        """Convert omniscient oracle_obs into translation-invariant relative opponent features."""
        own_pos = actor_obs[..., :3]  # [..., 2, 3]
        orc_exp = oracle_obs.unsqueeze(-2).expand(*own_pos.shape[:-1], oracle_obs.shape[-1])
        feats = []
        for off in self.enemy_offsets:
            d_pos = orc_exp[..., off : off + 3]
            d_fvec = orc_exp[..., off + 3 : off + 5]
            d_hp = orc_exp[..., off + 5 : off + 6]
            d_alive = orc_exp[..., off + 6 : off + 7]
            d_mode = orc_exp[..., off + 7 : off + 8]
            rel = (d_pos - own_pos) * 0.5
            dist = torch.norm(d_pos - own_pos, dim=-1, keepdim=True)
            to_us = own_pos[..., :2] - d_pos[..., :2]
            to_us_unit = to_us / torch.norm(to_us, dim=-1, keepdim=True).clamp(min=1e-5)
            def_looks_at_us = (d_fvec * to_us_unit).sum(dim=-1, keepdim=True)
            d_block = torch.cat([rel, dist, d_fvec, def_looks_at_us, d_hp, d_alive, d_mode], dim=-1)
            feats.append(d_block * d_alive)
        return torch.cat(feats, dim=-1)

    def _oracle_aux_features(
        self, actor_obs: torch.Tensor, oracle_obs: torch.Tensor
    ) -> torch.Tensor:
        """Build oracle defender relative + neighbor FOV features without altering actor_obs."""
        ego = self._ego_oracle_features(actor_obs, oracle_obs)
        if not (self.has_graph_oracle and getattr(self, "neighbors_buf", None) is not None):
            return ego

        lead = actor_obs.shape[:-1]
        M = int(np.prod(lead))
        N = self.norm_centroids_buf.shape[0]
        own_pos = actor_obs[..., :3].reshape(M, 3)
        own_cell = torch.argmin(torch.cdist(own_pos, self.norm_centroids_buf), dim=-1)
        orc_flat = (
            oracle_obs.unsqueeze(-2)
            .expand(*lead, oracle_obs.shape[-1])
            .reshape(M, oracle_obs.shape[-1])
        )

        true_fov = torch.zeros((M, N), dtype=actor_obs.dtype, device=actor_obs.device)
        in_fov_flags = []
        for off in self.enemy_offsets:
            d_pos = orc_flat[:, off : off + 3]
            d_cell = torch.argmin(torch.cdist(d_pos, self.norm_centroids_buf), dim=-1)
            d_fvec = orc_flat[:, off + 3 : off + 5]
            fvecs = self.facing_vecs_buf[d_cell]
            d_facing = torch.argmax((fvecs * d_fvec.unsqueeze(1)).sum(dim=-1), dim=-1)
            d_vis = self.vis_fov_buf[d_cell, d_facing]
            d_alive = orc_flat[:, off + 6 : off + 7]
            d_mode = orc_flat[:, off + 7 : off + 8]
            true_fov = torch.maximum(true_fov, d_vis * d_alive * (0.5 + 0.5 * d_mode))
            in_fov_flags.append(d_vis.gather(1, own_cell.unsqueeze(1)) * d_alive)

        nbrs = self.neighbors_buf[own_cell]
        valid = (nbrs >= 0).to(actor_obs.dtype)
        safe_nbrs = nbrs.clamp(min=0)
        nbr_in_fov = true_fov.gather(1, safe_nbrs) * valid
        in_fov = torch.cat(in_fov_flags, dim=-1).reshape(*lead, 2)
        clock_info = orc_flat[:, :2].reshape(*lead, 2)
        return torch.cat([ego, in_fov, clock_info, nbr_in_fov.reshape(*lead, -1)], dim=-1)

    def _actor_logits(self, actor_obs: torch.Tensor, oracle_obs: torch.Tensor) -> torch.Tensor:
        tac = self.tac_enc(actor_obs[..., : self.tactical_dim])
        spa = self.spa_enc(actor_obs[..., self.tactical_dim :])
        base_logits = self.actor(torch.cat([tac, spa], dim=-1))
        if self.oracle_actor:
            aux = self._oracle_aux_features(actor_obs, oracle_obs)
            return base_logits + self.orc_head(aux)
        return base_logits

    def get_value(self, oracle_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(oracle_obs).squeeze(-1)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        oracle_obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        logits = self._actor_logits(actor_obs, oracle_obs).masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.get_value(oracle_obs)
        return action, log_prob, entropy, value, hidden


class MaskedGRUActorCritic(nn.Module):
    """Parameter-shared partial-obs GRU actor with centralized oracle critic (CTDE)."""

    def __init__(
        self,
        actor_dim: int,
        oracle_dim: int,
        num_actions: int,
        hidden_dim: int = 192,
        tactical_dim: int = 89,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.tactical_dim = tactical_dim
        spatial_dim = max(0, actor_dim - tactical_dim)
        tac_out = hidden_dim // 2
        spa_out = hidden_dim - tac_out
        self.tac_enc = nn.Sequential(
            layer_init(nn.Linear(tactical_dim, tac_out)),
            nn.LayerNorm(tac_out),
            nn.Tanh(),
        )
        self.spa_enc = nn.Sequential(
            layer_init(nn.Linear(spatial_dim, spa_out)),
            nn.LayerNorm(spa_out),
            nn.Tanh(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.policy_head = layer_init(nn.Linear(hidden_dim, num_actions), std=0.01)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(oracle_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def _encode(self, actor_obs: torch.Tensor) -> torch.Tensor:
        tac = self.tac_enc(actor_obs[..., : self.tactical_dim])
        spa = self.spa_enc(actor_obs[..., self.tactical_dim :])
        return torch.cat([tac, spa], dim=-1)

    def initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, 2, self.hidden_dim, device=device)

    def get_value(self, oracle_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(oracle_obs).squeeze(-1)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        oracle_obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        # Single-step mode: actor_obs [B, 2, D], hidden [B, 2, H]
        B = actor_obs.shape[0]
        if hidden is None:
            hidden = self.initial_hidden(B, actor_obs.device)
        enc = self._encode(actor_obs).reshape(B * 2, self.hidden_dim)
        h_next = self.gru(enc, hidden.reshape(B * 2, self.hidden_dim)).reshape(B, 2, self.hidden_dim)
        logits = self.policy_head(h_next).masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.get_value(oracle_obs)
        return action, log_prob, entropy, value, h_next

    def evaluate_sequences(
        self,
        actor_obs_seq: torch.Tensor,     # [T, B, 2, D]
        oracle_obs_seq: torch.Tensor,    # [T, B, oracle_dim]
        action_mask_seq: torch.Tensor,   # [T, B, 2, A]
        action_seq: torch.Tensor,        # [T, B, 2]
        done_seq: torch.Tensor,          # [T, B] float (1.0 if prev step ended before t)
        init_hidden: torch.Tensor,       # [B, 2, H]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, B = actor_obs_seq.shape[:2]
        h = init_hidden.reshape(B * 2, self.hidden_dim)
        logprobs = []
        entropies = []
        for t in range(T):
            reset_mask = (1.0 - done_seq[t]).unsqueeze(1).expand(B, 2).reshape(B * 2, 1)
            h = h * reset_mask
            enc = self._encode(actor_obs_seq[t]).reshape(B * 2, self.hidden_dim)
            h = self.gru(enc, h)
            logits = self.policy_head(h.reshape(B, 2, self.hidden_dim)).masked_fill(
                ~action_mask_seq[t], -1e9
            )
            dist = Categorical(logits=logits)
            logprobs.append(dist.log_prob(action_seq[t]))
            entropies.append(dist.entropy())
        values = self.get_value(oracle_obs_seq.reshape(T * B, -1)).reshape(T, B)
        return torch.stack(logprobs, dim=0), torch.stack(entropies, dim=0), values
