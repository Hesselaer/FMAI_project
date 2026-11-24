"""Online state-only monitors for a quantitative pendulum safety property."""

from collections import deque
from dataclasses import dataclass
from math import comb, factorial
from typing import Optional

import numpy as np
import torch


@dataclass
class MonitorResult:
    predicted_states: np.ndarray
    safety_margins: np.ndarray
    warning: bool
    first_violation_step: Optional[int]
    minimum_margin: float


class PredictiveMonitor:
    """Consume one observed state at a time; never inspect the true future."""

    def __init__(self, history_length, threshold=1.5):
        self.history_length = history_length
        self.threshold = threshold
        self.history = deque(maxlen=history_length)

    def reset(self):
        self.history.clear()

    def update(self, observed_state, horizon_steps):
        if horizon_steps < 1:
            raise ValueError("Prediction horizon must be positive")
        state = np.asarray(observed_state, dtype=np.float64)
        if state.shape != (2,) or not np.isfinite(state).all():
            raise ValueError("Expected a finite pendulum state [theta, theta_dot]")
        self.history.append(state.copy())
        if len(self.history) < self.history_length:
            return None
        predicted = self.predict_states(horizon_steps)
        margins = self.threshold - np.linalg.norm(predicted, axis=1)
        violation_steps = np.flatnonzero(margins <= 0)
        return MonitorResult(
            predicted_states=predicted,
            safety_margins=margins,
            warning=bool(len(violation_steps)),
            first_violation_step=int(violation_steps[0] + 1) if len(violation_steps) else None,
            minimum_margin=float(margins.min()),
        )

    def predict_states(self, horizon_steps):
        raise NotImplementedError


class NeuralDynamicsMonitor(PredictiveMonitor):
    """Roll a learned one-step closed-loop dynamics model forward."""

    def __init__(self, model, threshold=1.5):
        super().__init__(history_length=1, threshold=threshold)
        self.model = model.eval()

    def predict_states(self, horizon_steps):
        x = torch.as_tensor(self.history[-1], dtype=torch.float32)
        predictions = []
        with torch.no_grad():
            for _ in range(horizon_steps):
                x = self.model(x)
                predictions.append(x)
        return torch.stack(predictions).cpu().numpy()


class TaylorMonitor(PredictiveMonitor):
    """Taylor extrapolation with backward-difference derivatives, as in TPM."""

    def __init__(self, degree, threshold=1.5):
        if degree < 1:
            raise ValueError("Taylor degree must be at least one")
        super().__init__(history_length=degree + 1, threshold=threshold)
        self.degree = degree

    def predict_states(self, horizon_steps):
        latest_first = np.asarray(list(self.history)[::-1], dtype=np.float64)
        future = np.tile(latest_first[0], (horizon_steps, 1))
        steps = np.arange(1, horizon_steps + 1, dtype=np.float64)
        for order in range(1, self.degree + 1):
            difference = sum(
                (-1) ** j * comb(order, j) * latest_first[j]
                for j in range(order + 1)
            )
            future += (steps**order / factorial(order))[:, None] * difference
        return future
