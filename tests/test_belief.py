"""Unit tests for zero-leakage in-sim belief nets and evaluation helpers."""

from __future__ import annotations

import numpy as np
import torch

from mirage_pomdp.belief_net import (
    InSimBeliefGRU,
    InSimBeliefMLP,
    ResidualGraphBelief,
    build_unseen_defender_targets,
    compute_masked_nll,
    compute_probs_from_logits,
    equal_mass_ece,
    extract_belief_inputs,
    get_team_vis_mask,
)


def test_extract_belief_inputs_strips_hmm_leakage() -> None:
    B, N, tac_dim = 4, 162, 89
    ao1 = torch.randn(B, tac_dim + 3 * N)
    ao2 = ao1.clone()
    # Corrupt the HMM slot completely — clean input & models must be 100% invariant
    ao2[..., tac_dim + 2 * N :] = 999.0

    x1 = extract_belief_inputs(ao1, tac_dim, N)
    x2 = extract_belief_inputs(ao2, tac_dim, N)
    assert x1.shape == (B, tac_dim + 2 * N)
    assert torch.allclose(x1, x2)

    mlp = InSimBeliefMLP(in_dim=tac_dim + 2 * N, num_cells=N, hidden_dim=64)
    gru = InSimBeliefGRU(in_dim=tac_dim + 2 * N, num_cells=N, hidden_dim=64)
    assert torch.allclose(mlp(x1), mlp(x2))
    l1, _ = gru.step(x1)
    l2, _ = gru.step(x2)
    assert torch.allclose(l1, l2)


def test_visibility_mask_zeroes_seen_cells_and_unseen_targets() -> None:
    B, N, tac_dim = 3, 162, 89
    ao = torch.zeros(B, tac_dim + 3 * N)
    ao[0, tac_dim + N : tac_dim + N + 10] = 1.0  # first 10 cells visible in env 0
    vis = get_team_vis_mask(ao, tac_dim, N)
    assert vis.shape == (B, N)
    assert vis[0, :10].all() and not vis[0, 10:].any()

    mlp = InSimBeliefMLP(in_dim=tac_dim + 2 * N, num_cells=N, hidden_dim=64)
    logits = mlp(extract_belief_inputs(ao, tac_dim, N))
    probs = compute_probs_from_logits(logits, vis, temperature=1.5)
    assert torch.all(probs[vis] == 0.0)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(B), atol=1e-5)

    # Targets: def0 seen in env 0, def1 unseen alive in env 0; both dead in env 2
    def_cell = np.array([[5, 42], [20, 20], [30, 31]], dtype=np.int32)
    def_hp = np.array([[100.0, 80.0], [100.0, 100.0], [0.0, 0.0]], dtype=np.float32)
    tgt, has_t = build_unseen_defender_targets(def_cell, def_hp, vis.numpy(), N)
    assert list(has_t) == [True, True, False]
    assert np.isclose(tgt[0, 5], 0.0) and np.isclose(tgt[0, 42], 1.0)
    assert np.isclose(tgt[1, 20], 1.0)

    nll = compute_masked_nll(logits[:2], torch.from_numpy(tgt[:2]), vis[:2])
    assert torch.isfinite(nll).all()

    ece = equal_mass_ece(probs[:2].detach().numpy(), tgt[:2], (~vis[:2]).numpy(), n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_belief_gru_sequence_reset_invariance() -> None:
    T, B, tac_dim, N = 8, 2, 89, 162
    obs = torch.randn(T, B, tac_dim + 2 * N)
    done = torch.zeros(T, B)
    done[4, 1] = 1.0

    # Corrupt env 1 steps before t=4 — output at t>=4 must be strictly identical!
    obs_corrupt = obs.clone()
    obs_corrupt[:4, 1] += 50.0

    gru = InSimBeliefGRU(in_dim=tac_dim + 2 * N, num_cells=N, hidden_dim=64)
    o1, _ = gru.forward_sequence(obs, done)
    o2, _ = gru.forward_sequence(obs_corrupt, done)
    assert torch.allclose(o1[4:, 1], o2[4:, 1], atol=1e-5)


def test_residual_graph_belief_respects_visibility_mask() -> None:
    B, tac_dim, N = 3, 89, 162
    x = torch.randn(B, tac_dim + 2 * N)
    vis = torch.zeros(B, N, dtype=torch.bool)
    vis[:, :20] = True
    hmm = torch.full((B, N), 1.0 / float(N - 20))
    hmm[:, :20] = 0.0

    res = ResidualGraphBelief(in_dim=tac_dim + 2 * N, num_cells=N, hidden_dim=64)
    logits = res(x, hmm, vis)
    probs = compute_probs_from_logits(logits, vis)
    assert torch.all(probs[vis] == 0.0)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(B), atol=1e-5)
