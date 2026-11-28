"""Check rollout gradients, episode boundaries, and training/evaluation integration."""

import hashlib
import json
import sys

import numpy as np
import pytest

from neural_clbf.evaluation import eval_f16_neural_monitors as evaluator
from neural_clbf.evaluation.numpy_dynamics import Adam
from neural_clbf.evaluation.sequence_dynamics import SequenceResidualMLP
from neural_clbf.evaluation.train_f16_monitor_variants import (
    main,
    sequence_batch,
    sequence_indices,
)


def test_multistep_gradients_include_prediction_feedback():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, 3, 2))
    y = rng.normal(size=(4, 4, 2))
    model = SequenceResidualMLP(dim=2, hidden=4, history=3, seed=2)
    model.set_stats(x, y)
    _, grads = model.loss_and_grads(x, y)
    for name, parameter in model.params.items():
        for idx in np.ndindex(parameter.shape):
            old = parameter[idx]
            parameter[idx] = old + 1e-6
            up, _ = model.loss_and_grads(x, y)
            parameter[idx] = old - 1e-6
            down, _ = model.loss_and_grads(x, y)
            parameter[idx] = old
            assert grads[name][idx] == pytest.approx(
                (up - down) / 2e-6, rel=1e-4, abs=1e-6
            )


def test_rollout_training_learns_and_checkpoint_preserves_history(tmp_path):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(32, 4, 2))
    y = np.stack([x[:, -1] + 0.05 * k * np.tanh(x[:, -1]) for k in (1, 2, 3)], axis=1)
    model = SequenceResidualMLP(dim=2, hidden=8, history=4)
    model.set_stats(x, y)
    start, _ = model.loss_and_grads(x, y)
    opt = Adam(model.params, lr=0.003)
    for _ in range(150):
        loss, grads = model.loss_and_grads(x, y)
        opt.step(model.params, grads)
    assert loss < start * 0.3
    model.save(tmp_path / "model.npz")
    loaded = SequenceResidualMLP.load(tmp_path / "model.npz")
    assert loaded.history == 4
    assert np.allclose(model.rollout(x, 5), loaded.rollout(x, 5))


def test_windows_respect_episode_lengths_and_history():
    states = np.full((2, 12, 13), np.nan)
    states[0, :9] = np.arange(9)[:, None]
    states[1, :7] = 100 + np.arange(7)[:, None]
    indices = sequence_indices(np.array([9, 7]), history=4, horizon=3)
    x, y = sequence_batch(states, indices, 4, 3)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert len(indices) == 4
    assert np.all(y[:, 0] - x[:, -1] == 1)
    assert np.all(y[:, -1] - x[:, -1] == 3)
    with pytest.raises(ValueError, match="No complete windows"):
        sequence_indices(np.array([3]), history=4, horizon=3)


def test_train_all_variants_and_evaluate_without_changing_data(tmp_path, monkeypatch):
    data, models, results = (tmp_path / name for name in ("data", "models", "results"))
    data.mkdir()
    rng = np.random.default_rng(10)
    states = np.empty((2, 30, 16))
    states[:, 0] = rng.normal(size=(2, 16))
    states[:, 0, 11] += 1050
    for step in range(1, 30):
        states[:, step] = states[:, step - 1] + 0.03 * np.sin(states[:, step - 1])
        states[:, step, 11] -= 3
    for split in ("train", "val"):
        np.savez(
            data / f"trajectory_{split}.npz", states=states, lengths=np.array([30, 26])
        )
    x, y = states[:, :-1, :13].reshape(-1, 13), states[:, 1:, :13].reshape(-1, 13)
    for source in ("trajectory", "uniform"):
        np.savez(data / f"{source}_train_pairs.npz", x=x, y=y)
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data.iterdir()
    }
    main(
        [
            "--data-dir",
            str(data),
            "--output-dir",
            str(models),
            "--epochs",
            "2",
            "--hidden-size",
            "6",
            "--batch-size",
            "32",
            "--rollout-steps",
            "3",
            "--validation-horizon",
            "5",
        ]
    )
    summary = json.loads((models / "training_summary.json").read_text())
    assert len(summary["results"]) == 4
    assert summary["test_data_used"] is False
    assert before == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data.iterdir()
    }
    assert not (data / "trajectory_test.npz").exists()
    np.savez(data / "trajectory_test.npz", states=states, lengths=np.array([30, 26]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--data-dir",
            str(data),
            "--variants-dir",
            str(models),
            "--output-dir",
            str(results),
            "--horizons",
            "5",
        ],
    )
    evaluator.main()
    scored = json.loads((results / "summary.json").read_text())
    metrics = scored["metrics"]["5"]
    assert len(metrics) == 7
    assert len({value["windows"] for value in metrics.values()}) == 1
    # Future observations cannot enter a history model's inputs.
    model = SequenceResidualMLP.load(models / "trajectory_history_best.npz")
    inputs = evaluator.observed_inputs(model, states, 0, np.array([5]))
    states[0, 6:] = -1e6
    assert np.array_equal(
        inputs, evaluator.observed_inputs(model, states, 0, np.array([5]))
    )


def test_missing_data_fails_before_creating_outputs(tmp_path):
    output = tmp_path / "models"
    with pytest.raises(SystemExit):
        main(["--data-dir", str(tmp_path / "missing"), "--output-dir", str(output)])
    assert not output.exists()
