"""Unit tests for masked CTDE PPO architectures (MLP, GRU, Oracle)."""

from __future__ import annotations

import numpy as np
import torch

from mirage_pomdp.ppo import MaskedGRUActorCritic, MaskedMLPActorCritic


def test_masked_mlp_and_oracle_never_sample_invalid_actions() -> None:
    B, N, max_deg = 4, 162, 12
    own_slice = 14 + 4 * max_deg
    tactical_dim = own_slice + 9 + 18
    actor_dim = tactical_dim + 3 * N
    oracle_dim = 36
    num_actions = 3 * max_deg
    mask = torch.zeros((B, 2, num_actions), dtype=torch.bool)
    mask[:, :, 0] = True
    mask[:, :, 13] = True  # only action 0 and 13 valid

    ao = torch.randn(B, 2, actor_dim)
    oo = torch.randn(B, oracle_dim)
    norm_c = np.random.randn(N, 3).astype(np.float32)
    fvecs = np.random.randn(N, max_deg, 2).astype(np.float32)
    vfov = (np.random.rand(N, max_deg, N) > 0.5).astype(np.float32)
    nbrs = np.random.randint(-1, N, size=(N, max_deg), dtype=np.int64)

    configs = [
        dict(oracle_actor=False),
        dict(oracle_actor=True),
        dict(oracle_actor=True, norm_centroids=norm_c, facing_vecs=fvecs, vis_fov=vfov, neighbors=nbrs),
    ]
    for cfg in configs:
        model = MaskedMLPActorCritic(
            actor_dim=actor_dim,
            oracle_dim=oracle_dim,
            num_actions=num_actions,
            hidden_dim=64,
            own_slice_dim=own_slice,
            tactical_dim=tactical_dim,
            **cfg,
        )
        for _ in range(5):
            act, logp, ent, val, _ = model.get_action_and_value(ao, oo, mask)
            assert act.shape == (B, 2)
            assert logp.shape == (B, 2)
            assert ent.shape == (B, 2)
            assert val.shape == (B,)
            assert torch.all((act == 0) | (act == 13))


def test_masked_gru_sequence_and_reset() -> None:
    T, B, actor_dim, oracle_dim, num_actions = 6, 3, 566, 36, 36
    model = MaskedGRUActorCritic(actor_dim, oracle_dim, num_actions, hidden_dim=64)
    ao = torch.randn(T, B, 2, actor_dim)
    oo = torch.randn(T, B, oracle_dim)
    mask = torch.ones((T, B, 2, num_actions), dtype=torch.bool)
    act = torch.zeros((T, B, 2), dtype=torch.long)
    done = torch.zeros((T, B), dtype=torch.float32)
    done[3, 1] = 1.0  # env 1 resets before step 3

    h0 = model.initial_hidden(B, ao.device)
    lp, ent, val = model.evaluate_sequences(ao, oo, mask, act, done, h0)
    assert lp.shape == (T, B, 2)
    assert ent.shape == (T, B, 2)
    assert val.shape == (T, B)
    assert torch.isfinite(lp).all() and torch.isfinite(val).all()


def test_masked_mlp_v2_symmetric_dims_and_oracle_offsets() -> None:
    B, N, max_deg = 3, 162, 12
    tactical_dim = 18 + 4 * max_deg + 9 + 18  # 93
    actor_dim = tactical_dim + 3 * N  # 579
    oracle_dim = 40
    num_actions = 3 * max_deg
    mask = torch.zeros((B, 2, num_actions), dtype=torch.bool)
    mask[:, :, 5] = True

    ao = torch.randn(B, 2, actor_dim)
    oo = torch.randn(B, oracle_dim)
    norm_c = np.random.randn(N, 3).astype(np.float32)
    fvecs = np.random.randn(N, max_deg, 2).astype(np.float32)
    vfov = (np.random.rand(N, max_deg, N) > 0.5).astype(np.float32)
    nbrs = np.random.randint(-1, N, size=(N, max_deg), dtype=np.int64)

    for oracle_actor in (False, True):
        model = MaskedMLPActorCritic(
            actor_dim=actor_dim,
            oracle_dim=oracle_dim,
            num_actions=num_actions,
            hidden_dim=64,
            own_slice_dim=18 + 4 * max_deg,
            tactical_dim=tactical_dim,
            enemy_offsets=(24, 32),
            oracle_actor=oracle_actor,
            norm_centroids=norm_c if oracle_actor else None,
            facing_vecs=fvecs if oracle_actor else None,
            vis_fov=vfov if oracle_actor else None,
            neighbors=nbrs if oracle_actor else None,
        )
        act, logp, ent, val, _ = model.get_action_and_value(ao, oo, mask)
        assert act.shape == (B, 2) and torch.all(act == 5)
        assert logp.shape == (B, 2) and ent.shape == (B, 2) and val.shape == (B,)
        assert torch.isfinite(val).all()
