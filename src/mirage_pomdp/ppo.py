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
    ) -> None:
        super().__init__()
        self.oracle_actor = oracle_actor
        self.own_slice_dim = own_slice_dim
        in_dim = (own_slice_dim + oracle_dim) if oracle_actor else actor_dim

        self.actor = nn.Sequential(
            layer_init(nn.Linear(in_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, num_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(oracle_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def _actor_input(self, actor_obs: torch.Tensor, oracle_obs: torch.Tensor) -> torch.Tensor:
        if not self.oracle_actor:
            return actor_obs
        # actor_obs: [..., 2, actor_dim], oracle_obs: [..., oracle_dim]
        own = actor_obs[..., : self.own_slice_dim]
        orc = oracle_obs.unsqueeze(-2).expand(*own.shape[:-1], oracle_obs.shape[-1])
        return torch.cat([own, orc], dim=-1)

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
        x = self._actor_input(actor_obs, oracle_obs)
        logits = self.actor(x).masked_fill(~action_mask, -1e9)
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
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = nn.Sequential(
            layer_init(nn.Linear(actor_dim, hidden_dim)),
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
        enc = self.encoder(actor_obs).reshape(B * 2, self.hidden_dim)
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
            enc = self.encoder(actor_obs_seq[t]).reshape(B * 2, self.hidden_dim)
            h = self.gru(enc, h)
            logits = self.policy_head(h.reshape(B, 2, self.hidden_dim)).masked_fill(
                ~action_mask_seq[t], -1e9
            )
            dist = Categorical(logits=logits)
            logprobs.append(dist.log_prob(action_seq[t]))
            entropies.append(dist.entropy())
        values = self.get_value(oracle_obs_seq.reshape(T * B, -1)).reshape(T, B)
        return torch.stack(logprobs, dim=0), torch.stack(entropies, dim=0), values
