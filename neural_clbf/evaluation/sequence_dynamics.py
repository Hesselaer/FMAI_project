"""Residual history model with gradients through its own multi-step predictions."""

import numpy as np

from neural_clbf.evaluation.numpy_dynamics import NumpyResidualMLP, PARAM_NAMES


class SequenceResidualMLP(NumpyResidualMLP):
    """Oldest-to-newest history in, next physical state out; no hidden GCAS inputs."""

    def __init__(self, dim=13, hidden=128, seed=0, history=4):
        if history < 1:
            raise ValueError("history must be positive")
        super().__init__(dim, hidden, seed)
        self.history = history
        rng = np.random.default_rng(seed)
        self.params["W1"] = rng.normal(
            0, 1 / np.sqrt(dim * history), (dim * history, hidden)
        )
        self.x_mean = np.zeros((history, dim))
        self.x_std = np.ones((history, dim))

    def copy(self):
        other = SequenceResidualMLP(self.dim, self.hidden, history=self.history)
        other.params = {name: value.copy() for name, value in self.params.items()}
        for name in ("x_mean", "x_std", "d_mean", "d_std"):
            setattr(other, name, getattr(self, name).copy())
        return other

    def set_stats(self, x, y):
        self.x_mean = x.mean(axis=0)
        self.x_std = np.maximum(x.std(axis=0), 1e-6)
        delta = y[:, 0] - x[:, -1]
        self.d_mean = delta.mean(axis=0)
        self.d_std = np.maximum(delta.std(axis=0), 1e-6)

    def predict(self, history):
        xn = ((history - self.x_mean) / self.x_std).reshape(len(history), -1)
        return history[:, -1] + self.d_mean + self.d_std * self._forward(xn)[2]

    def rollout(self, history, steps):
        history = np.asarray(history, dtype=np.float64)
        if history.shape[1:] != (self.history, self.dim):
            raise ValueError("Expected (batch, history, physical dimensions)")
        out = np.empty((len(history), steps, self.dim))
        for step in range(steps):
            pred = self.predict(history)
            out[:, step] = pred
            history = np.concatenate((history[:, 1:], pred[:, None]), axis=1)
        return out

    def loss_and_grads(self, history, targets):
        """Free-running rollout MSE, scaled by training one-step residual std.

        Backpropagation includes the influence of each prediction on every later
        prediction. Targets are never fed back into the model (no teacher forcing).
        """
        p, cache, errors = self.params, [], []
        for step in range(targets.shape[1]):
            xn = ((history - self.x_mean) / self.x_std).reshape(len(history), -1)
            h1, h2, out = self._forward(xn)
            pred = history[:, -1] + self.d_mean + self.d_std * out
            errors.append((pred - targets[:, step]) / self.d_std)
            cache.append((xn, h1, h2))
            history = np.concatenate((history[:, 1:], pred[:, None]), axis=1)
        errors = np.stack(errors, axis=1)
        grads = {name: np.zeros_like(p[name]) for name in PARAM_NAMES}
        adj_history = np.zeros_like(history)
        for step in reversed(range(targets.shape[1])):
            xn, h1, h2 = cache[step]
            adj_pred = adj_history[:, -1] + 2 * errors[:, step] / (
                errors.size * self.d_std
            )
            adj_out = adj_pred * self.d_std
            grads["W3"] += h2.T @ adj_out
            grads["b3"] += adj_out.sum(axis=0)
            dz2 = (adj_out @ p["W3"].T) * (1 - h2 ** 2)
            grads["W2"] += h1.T @ dz2
            grads["b2"] += dz2.sum(axis=0)
            dz1 = (dz2 @ p["W2"].T) * (1 - h1 ** 2)
            grads["W1"] += xn.T @ dz1
            grads["b1"] += dz1.sum(axis=0)
            previous = (dz1 @ p["W1"].T).reshape(history.shape) / self.x_std
            previous[:, -1] += adj_pred
            previous[:, 1:] += adj_history[:, :-1]
            adj_history = previous
        return float(np.mean(errors ** 2)), grads

    def save(self, path):
        np.savez(
            path,
            dim=self.dim,
            hidden=self.hidden,
            history=self.history,
            x_mean=self.x_mean,
            x_std=self.x_std,
            d_mean=self.d_mean,
            d_std=self.d_std,
            **self.params,
        )

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            model = cls(
                int(data["dim"]), int(data["hidden"]), history=int(data["history"])
            )
            model.params = {name: data[name].astype(float) for name in PARAM_NAMES}
            for name in ("x_mean", "x_std", "d_mean", "d_std"):
                setattr(model, name, data[name].astype(float))
        return model
