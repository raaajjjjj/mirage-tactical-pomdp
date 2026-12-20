"""Unit tests for masked CTDE PPO architectures (MLP, GRU, Oracle)."""

from __future__ import annotations

import torch

from mirage_pomdp.ppo import MaskedGRUActorCritic, MaskedMLPActorCritic


def test_masked_mlp_and_oracle_never_sample_invalid_actions() -> None:
    B, actor_dim, oracle_dim, num_actions, max_deg = 4, 566, 36, 36, 12
    own_slice = 14 + 4 * max_deg
    mask = torch.zeros((B, 2, num_actions), dtype=torch.bool)
    mask[:, :, 0] = True
    mask[:, :, 13] = True  # only action 0 and 13 valid

    ao = torch.randn(B, 2, actor_dim)
    oo = torch.randn(B, oracle_dim)

    for orc_flag in (False, True):
        model = MaskedMLPActorCritic(
            actor_dim=actor_dim,
            oracle_dim=oracle_dim,
            num_actions=num_actions,
            hidden_dim=64,
            oracle_actor=orc_flag,
            own_slice_dim=own_slice,
        )
        for _ in range(10):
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
