"""
Policy and value network MLPs shared by BC and PPO.
"""

import torch
import torch.nn as nn


class PolicyNet(nn.Module):
    """
    MLP policy: obs → action ∈ [-1, 1].
    Used for both BC (deterministic output) and as PPO actor init.
    """

    def __init__(self, obs_dim: int, hidden: int = 256, action_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim), nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ValueNet(nn.Module):
    """Separate value head for PPO critic."""

    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)
