"""Tests for the numpy residual MLP: gradients, learning, save/load."""
import numpy as np

from neural_clbf.evaluation.numpy_dynamics import Adam, NumpyResidualMLP


def make_data(n=200, dim=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)) * [1.0, 5.0, 0.1, 30.0][:dim]
    y = x + 0.05 * np.sin(x) + 0.01 * rng.normal(size=x.shape)
    return x, y


def test_gradients_match_finite_differences():
    x, y = make_data(n=32)
    model = NumpyResidualMLP(dim=4, hidden=6, seed=1)
    model.set_stats(x, y)
    _, grads = model.loss_and_grads(x, y)
    eps = 1e-6
    rng = np.random.default_rng(2)
    for name in ("W1", "b1", "W2", "b2", "W3", "b3"):
        flat = model.params[name].reshape(-1)
        for index in rng.choice(flat.size, size=min(4, flat.size), replace=False):
            old = flat[index]
            flat[index] = old + eps
            up, _ = model.loss_and_grads(x, y)
            flat[index] = old - eps
            down, _ = model.loss_and_grads(x, y)
            flat[index] = old
            numeric = (up - down) / (2 * eps)
            analytic = grads[name].reshape(-1)[index]
            assert abs(numeric - analytic) < 1e-6 + 1e-4 * abs(numeric), (name, index, numeric, analytic)


def test_training_reduces_loss_and_beats_persistence():
    x, y = make_data()
    model = NumpyResidualMLP(dim=4, hidden=16, seed=3)
    model.set_stats(x, y)
    start, _ = model.loss_and_grads(x, y)
    opt = Adam(model.params, lr=3e-3)
    for _ in range(300):
        _, grads = model.loss_and_grads(x, y)
        opt.step(model.params, grads)
    end, _ = model.loss_and_grads(x, y)
    assert end < 0.5 * start
    assert np.mean((model.predict(x) - y) ** 2) < np.mean((x - y) ** 2)


def test_save_load_roundtrip_and_rollout_shape(tmp_path):
    x, y = make_data(n=20)
    model = NumpyResidualMLP(dim=4, hidden=8, seed=4)
    model.set_stats(x, y)
    path = tmp_path / "m.npz"
    model.save(path)
    loaded = NumpyResidualMLP.load(path)
    assert np.allclose(model.predict(x), loaded.predict(x))
    rolled = loaded.rollout(x[:5], steps=7)
    assert rolled.shape == (5, 7, 4)
    assert np.allclose(rolled[:, 0], loaded.predict(x[:5]))
    assert np.allclose(rolled[:, 1], loaded.predict(rolled[:, 0]))
