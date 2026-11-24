"""A small residual MLP dynamics model in plain numpy (no torch needed).

x_{t+1} = x_t + d_mean + d_std * f((x_t - x_mean) / x_std), with f a 2-hidden-layer
tanh MLP. Same idea as the pendulum model in neural_clbf/monitoring, but with
hand-written backpropagation and Adam so that it runs on any Python install.
"""

import numpy as np

PARAM_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")


class NumpyResidualMLP:
    def __init__(self, dim=13, hidden=128, seed=0):
        rng = np.random.default_rng(seed)
        self.dim, self.hidden = dim, hidden
        self.params = {
            "W1": rng.normal(0.0, 1.0 / np.sqrt(dim), (dim, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, hidden)),
            "b2": np.zeros(hidden),
            "W3": rng.normal(0.0, 0.1 / np.sqrt(hidden), (hidden, dim)),
            "b3": np.zeros(dim),
        }
        self.x_mean = np.zeros(dim)
        self.x_std = np.ones(dim)
        self.d_mean = np.zeros(dim)
        self.d_std = np.ones(dim)

    def copy(self):
        other = NumpyResidualMLP(self.dim, self.hidden)
        other.params = {k: v.copy() for k, v in self.params.items()}
        for name in ("x_mean", "x_std", "d_mean", "d_std"):
            setattr(other, name, getattr(self, name).copy())
        return other

    def set_stats(self, x, y):
        """Scaling statistics from TRAINING pairs only."""
        self.x_mean = x.mean(axis=0)
        self.x_std = np.maximum(x.std(axis=0), 1e-6)
        delta = y - x
        self.d_mean = delta.mean(axis=0)
        self.d_std = np.maximum(delta.std(axis=0), 1e-6)

    def _forward(self, xn):
        p = self.params
        h1 = np.tanh(xn @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        return h1, h2, h2 @ p["W3"] + p["b3"]

    def normalized_targets(self, x, y):
        return ((y - x) - self.d_mean) / self.d_std

    def loss_and_grads(self, x, y):
        """Mean squared error of the normalised residual, and its gradients."""
        p = self.params
        xn = (x - self.x_mean) / self.x_std
        target = self.normalized_targets(x, y)
        h1, h2, out = self._forward(xn)
        err = out - target
        loss = float(np.mean(err**2))
        d_out = 2.0 * err / err.size
        g = {"W3": h2.T @ d_out, "b3": d_out.sum(axis=0)}
        dz2 = (d_out @ p["W3"].T) * (1.0 - h2**2)
        g["W2"], g["b2"] = h1.T @ dz2, dz2.sum(axis=0)
        dz1 = (dz2 @ p["W2"].T) * (1.0 - h1**2)
        g["W1"], g["b1"] = xn.T @ dz1, dz1.sum(axis=0)
        return loss, g

    def predict(self, x):
        xn = (x - self.x_mean) / self.x_std
        return x + self.d_mean + self.d_std * self._forward(xn)[2]

    def rollout(self, x0, steps):
        """Predicted states x_1..x_steps for each row of x0: shape (rows, steps, dim)."""
        x = np.asarray(x0, dtype=np.float64)
        out = np.empty((len(x), steps, self.dim))
        for i in range(steps):
            x = self.predict(x)
            out[:, i] = x
        return out

    def save(self, path):
        np.savez(
            path,
            dim=self.dim, hidden=self.hidden,
            x_mean=self.x_mean, x_std=self.x_std, d_mean=self.d_mean, d_std=self.d_std,
            **self.params,
        )

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            model = cls(int(d["dim"]), int(d["hidden"]))
            model.params = {k: d[k].astype(np.float64) for k in PARAM_NAMES}
            for name in ("x_mean", "x_std", "d_mean", "d_std"):
                setattr(model, name, d[name].astype(np.float64))
        return model


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k] + (self.wd * params[k] if k.startswith("W") else 0.0)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            m_hat = self.m[k] / (1 - self.b1**self.t)
            v_hat = self.v[k] / (1 - self.b2**self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
