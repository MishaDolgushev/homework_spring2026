"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        self.net = self.build_net(state_dim, hidden_dims, chunk_size * action_dim)

    def build_net(self, state_dim, hidden_dims, action_dim):
        layers = [nn.Linear(state_dim, hidden_dims[0]), nn.ReLU()]
        for i in range(1, len(hidden_dims)):
            layers.append(nn.Linear(hidden_dims[i - 1], hidden_dims[i]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dims[-1], action_dim))
        net = nn.Sequential(*layers)
        return net

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        predicted_actions = self.sample_actions(state)
        loss = (predicted_actions - action_chunk).pow(2).sum(dim=-1).mean()
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        predicted_actions = self.net(state).reshape(
            -1, self.chunk_size, self.action_dim
        )
        return predicted_actions


class TimsetampModulation(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.multipier = nn.Linear(1, hidden_dim)
        self.bias = nn.Linear(1, hidden_dim)

    def forward(self, t):
        return self.multipier(t)


class ConditionEncoder(nn.Module):
    def __init__(self, observation_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.multipier = nn.Linear(hidden_dim, hidden_dim)
        self.bias = nn.Linear(hidden_dim, hidden_dim)
        self.lin_layer = nn.Linear(hidden_dim, hidden_dim)
        self.observation_encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.timestamp_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.act = nn.ReLU()

    def forward(self, o, t):
        encoded_observation = self.observation_encoder(o)
        encoded_timestamp = self.timestamp_encoder(t)
        condition = self.act(encoded_observation + encoded_timestamp)
        multipier = self.multipier(condition)
        bias = self.bias(condition)
        return multipier, bias


class PolicyNetwork(nn.Module):
    def __init__(self, action_dim, state_dim, hidden_dim, num_hidden_blocks=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_projector = nn.Linear(action_dim, hidden_dim)
        self.output_projector = nn.Linear(hidden_dim, action_dim)
        self.condition_encoder = ConditionEncoder(state_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for i in range(num_hidden_blocks)]
        )
        self.act = nn.ReLU()

    def forward(self, x, o, t):
        multiplier, bias = self.condition_encoder(o, t)
        x = self.input_projector(x)
        for layer in self.hidden_layers:
            x = layer(x)
            x = x + self.act(multiplier * x + bias)
        x = self.output_projector(x)
        return x


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        self.net = PolicyNetwork(
            action_dim * chunk_size, state_dim, hidden_dims[0], num_hidden_blocks=len(hidden_dims)
        )

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = action_chunk.shape[0]
        device = action_chunk.device
        dtype = action_chunk.dtype

        action_chunk = action_chunk.flatten(start_dim=1, end_dim=2)
        timestamp = torch.rand(batch_size, device=device, dtype=dtype)
        noise = torch.randn_like(action_chunk)
        noised_actions = (
            timestamp[:, None] * noise
            + (1 - timestamp[:, None]) * action_chunk
        )
        target_velocity = -(noise - action_chunk)
        predicted_velocity = self.net(noised_actions, state, timestamp[:, None])
        loss = (target_velocity - predicted_velocity).pow(2).sum(dim=-1).mean()
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        x_t = torch.randn(self.action_dim * self.chunk_size, device=state.device, dtype=state.dtype).reshape(1, -1)
        timestamps = torch.linspace(1, 0, num_steps+1, device=state.device)[:, None]
        delta_t = timestamps[0] - timestamps[1]
        for t in timestamps[:-1]:
            predicted_velocity = self.net(x_t, state, t)
            x_t = x_t + predicted_velocity * delta_t
        return x_t.reshape(-1, self.chunk_size, self.action_dim)

PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
