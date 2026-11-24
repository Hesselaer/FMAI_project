"""A one-step, state-only model of closed-loop dynamics."""

from pathlib import Path

import torch
from torch import nn


class ResidualDynamicsModel(nn.Module):
    """Predict x(t + period) from x(t) without access to the controller."""

    def __init__(self, state_dim=2, hidden_size=64, input_scale=None):
        super().__init__()
        if input_scale is None:
            input_scale = torch.ones(state_dim)
        self.register_buffer("input_scale", torch.as_tensor(input_scale, dtype=torch.float32))
        self.register_buffer("delta_mean", torch.zeros(state_dim))
        self.register_buffer("delta_scale", torch.ones(state_dim))
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, state_dim),
        )

    def set_target_stats(self, delta):
        """Use training data only to scale the residual targets."""
        with torch.no_grad():
            self.delta_mean.copy_(delta.mean(dim=0))
            self.delta_scale.copy_(delta.std(dim=0).clamp_min(1e-6))

    def forward(self, x):
        normalized_delta = self.net(x / self.input_scale)
        return x + self.delta_mean + self.delta_scale * normalized_delta


def load_dynamics_model(path, map_location="cpu"):
    """Load a predictor checkpoint written by train_pendulum_monitor.py."""
    checkpoint = torch.load(Path(path), map_location=map_location)
    model = ResidualDynamicsModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model
