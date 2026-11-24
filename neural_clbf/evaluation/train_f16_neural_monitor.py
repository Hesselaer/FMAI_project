"""Train the two F-16 dynamics models: one on trajectory pairs, one on uniform pairs.

Run from the repository root, after generate_f16_monitor_data.py:

    py -m neural_clbf.evaluation.train_f16_neural_monitor

Numpy only (no torch). Both models get the same architecture, the same initial
weights and the same hyper-parameters, so the only difference is the training data.
The held-out test file is never loaded here. Each model's best epoch is chosen on
the validation pairs of its OWN data source (trajectory model: trajectory val,
uniform model: uniform val), as a real user of that data would. Selecting the
uniform model on trajectory data instead picks an almost untrained epoch-1 model,
because the uniform model transfers poorly to the thin set of states the closed
loop actually visits; that gap is reported (trajectory_val of each model) rather
than hidden.

Note the monitor only sees the 13 physical dims. The three controller integrator
states and the GCAS discrete mode are hidden, so one-step prediction cannot be
perfect even for a perfect learner: that is part of the black-box setting.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from neural_clbf.evaluation.numpy_dynamics import Adam, NumpyResidualMLP

ALT = 11


def load_pairs(path):
    with np.load(path) as d:
        x, y = d["x"].astype(np.float64), d["y"].astype(np.float64)
    if x.shape != y.shape or x.ndim != 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"bad pairs in {path}")
    return x, y


def val_metrics(model, x, y, ref_scale):
    """ref_scale: one fixed per-dimension scale (std of the trajectory-val residuals),
    shared by both models so their numbers are directly comparable."""
    pred = model.predict(x)
    normalized = (pred - y) / ref_scale
    return {
        "normalized_mse": float(np.mean(normalized**2)),
        "altitude_rmse_ft": float(np.sqrt(np.mean((pred[:, ALT] - y[:, ALT]) ** 2))),
    }


def train_one(source, data_dir, out_dir, init_model, args, common_val, ref_scale):
    x_tr, y_tr = load_pairs(data_dir / f"{source}_train_pairs.npz")
    x_src_val, y_src_val = load_pairs(data_dir / f"{source}_val_pairs.npz")
    x_cv, y_cv = common_val
    model = init_model.copy()
    model.set_stats(x_tr, y_tr)
    opt = Adam(model.params, lr=args.learning_rate, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed + 1)
    best, best_epoch, best_params, history = np.inf, 0, None, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(x_tr))
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            loss, grads = model.loss_and_grads(x_tr[idx], y_tr[idx])
            opt.step(model.params, grads)
            total += loss * len(idx)
        common = val_metrics(model, x_cv, y_cv, ref_scale)
        source_val = val_metrics(model, x_src_val, y_src_val, ref_scale)
        history.append({
            "epoch": epoch, "train_normalized_mse": total / len(x_tr),
            "trajectory_val_normalized_mse": common["normalized_mse"],
            "trajectory_val_altitude_rmse_ft": common["altitude_rmse_ft"],
            "source_val_normalized_mse": source_val["normalized_mse"],
        })
        if source_val["normalized_mse"] < best:  # each model is selected on its OWN kind of data
            best, best_epoch = source_val["normalized_mse"], epoch
            best_params = {k: v.copy() for k, v in model.params.items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"{source:10s} epoch {epoch:3d}/{args.epochs}: train {total / len(x_tr):.5f}, "
                  f"trajectory-val {common['normalized_mse']:.5f} "
                  f"(alt RMSE {common['altitude_rmse_ft']:.2f} ft), {time.time() - t0:.0f}s", flush=True)
    model.params = best_params
    model.save(out_dir / f"{source}_best.npz")
    with (out_dir / f"{source}_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    return {
        "training_pairs": int(len(x_tr)), "best_epoch": best_epoch,
        "trajectory_val": val_metrics(model, x_cv, y_cv, ref_scale),
        "source_val": val_metrics(model, x_src_val, y_src_val, ref_scale),
        "checkpoint": f"{source}_best.npz",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("monitor_data/f16_v1"))
    p.add_argument("--output-dir", type=Path, default=Path("monitor_models/f16_v1"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=20261124)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    common_val = load_pairs(args.data_dir / "trajectory_val_pairs.npz")
    init = NumpyResidualMLP(dim=common_val[0].shape[1], hidden=args.hidden_size, seed=args.seed)
    x_cv, y_cv = common_val
    ref_scale = np.maximum((y_cv - x_cv).std(axis=0), 1e-6)
    results = {s: train_one(s, args.data_dir, args.output_dir, init, args, common_val, ref_scale) for s in ("trajectory", "uniform")}
    summary = {
        "purpose": "one-step closed-loop dynamics prediction on the 13 physical F-16 dims",
        "model": f"13 -> {args.hidden_size} -> {args.hidden_size} -> 13 residual MLP, tanh, numpy",
        "selection_rule": "lowest one-step MSE on each model's OWN validation pairs, scaled per dimension by the std of the trajectory-val residuals (same scale for both models)",
        "test_data_used": False,
        "settings": vars(args) | {"data_dir": str(args.data_dir), "output_dir": str(args.output_dir)},
        "persistence_trajectory_val_altitude_rmse_ft": float(np.sqrt(np.mean((x_cv[:, ALT] - y_cv[:, ALT]) ** 2))),
        "results": results,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved models and training_summary.json in {args.output_dir}")


if __name__ == "__main__":
    main()
