"""Train four F-16 variants from existing files without generating or changing data.

python -m neural_clbf.evaluation.train_f16_monitor_variants

The paired comparison remains trajectory_one_step versus uniform_one_step.
History and rollout variants use only existing trajectory sequences. Independent
uniform pairs cannot provide their history or multi-step targets.
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from neural_clbf.evaluation.numpy_dynamics import Adam, NumpyResidualMLP
from neural_clbf.evaluation.sequence_dynamics import SequenceResidualMLP
from neural_clbf.evaluation.train_f16_neural_monitor import load_pairs

VARIANTS = (
    "trajectory_one_step",
    "uniform_one_step",
    "trajectory_history",
    "trajectory_rollout",
)
ALT, DIM = 11, 13


def load_sequences(path):
    with np.load(path) as data:
        states = data["states"][:, :, :DIM].astype(float)
        lengths = data["lengths"].astype(int)
    if states.ndim != 3 or states.shape[2] != DIM or lengths.shape != (len(states),):
        raise ValueError(f"Invalid trajectory arrays in {path}")
    if np.any(lengths < 1) or np.any(lengths > states.shape[1]):
        raise ValueError(f"Invalid trajectory lengths in {path}")
    if any(not np.isfinite(ep[:n]).all() for ep, n in zip(states, lengths)):
        raise ValueError(f"Nonfinite valid trajectory states in {path}")
    return states, lengths


def sequence_indices(lengths, history, horizon, stride=1):
    """No window crosses an episode boundary or includes NaN padding."""
    groups = []
    for ep, n in enumerate(lengths):
        ts = np.arange(history - 1, n - horizon, stride)
        if len(ts):
            groups.append(np.column_stack((np.full(len(ts), ep), ts)))
    if not groups:
        raise ValueError(
            f"No complete windows for history={history}, horizon={horizon}"
        )
    return np.concatenate(groups)


def sequence_batch(states, indices, history, horizon):
    ep, ts = indices.T
    x = states[ep[:, None], ts[:, None] + np.arange(1 - history, 1)]
    y = states[ep[:, None], ts[:, None] + np.arange(1, horizon + 1)]
    return x, y


def validate_rollout(model, states, indices, horizon, batch_size):
    """One common trajectory-validation population for every variant."""
    horizon_sse = rollout_sse = 0.0
    history = getattr(model, "history", 1)
    for start in range(0, len(indices), batch_size):
        x, y = sequence_batch(
            states, indices[start : start + batch_size], history, horizon
        )
        pred = model.rollout(x if hasattr(model, "history") else x[:, -1], horizon)
        error = pred[:, :, ALT] - y[:, :, ALT]
        horizon_sse += float(np.sum(error[:, -1] ** 2))
        rollout_sse += float(np.sum(error ** 2))
    return {
        "altitude_rmse_at_horizon_ft": float(np.sqrt(horizon_sse / len(indices))),
        "altitude_rmse_over_rollout_ft": float(
            np.sqrt(rollout_sse / (len(indices) * horizon))
        ),
        "windows": int(len(indices)),
    }


def train_variant(name, args, train_states, train_indices, val_states, val_indices):
    is_sequence = name in ("trajectory_history", "trajectory_rollout")
    horizon = args.rollout_steps if name == "trajectory_rollout" else 1
    history = args.history if is_sequence else 1
    if is_sequence:
        model = SequenceResidualMLP(DIM, args.hidden_size, args.seed, history)
        # Statistics use only observed training histories and their first targets.
        x, y = sequence_batch(train_states, train_indices, history, 1)
    else:
        source = name.split("_")[0]
        x, y = load_pairs(args.data_dir / f"{source}_train_pairs.npz")
        if x.shape[1] != DIM or not len(x):
            raise ValueError(f"Expected nonempty {DIM}-dimensional training pairs")
        model = NumpyResidualMLP(DIM, args.hidden_size, args.seed)
    model.set_stats(x, y)
    count = len(x)
    if is_sequence:
        del x, y
    optimizer = Adam(
        model.params, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    rng = np.random.default_rng(args.seed + 1)
    best, best_epoch, records = np.inf, 0, []
    checkpoint = args.output_dir / f"{name}_best.npz"
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        order, total = rng.permutation(count), 0.0
        for start in range(0, count, args.batch_size):
            idx = order[start : start + args.batch_size]
            if is_sequence:
                xb, yb = sequence_batch(
                    train_states, train_indices[idx], history, horizon
                )
            else:
                xb, yb = x[idx], y[idx]
            loss, grads = model.loss_and_grads(xb, yb)
            if not np.isfinite(loss) or any(
                not np.isfinite(g).all() for g in grads.values()
            ):
                raise ValueError(f"Nonfinite loss/gradient for {name}, epoch {epoch}")
            norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
            factor = min(1.0, args.gradient_clip / max(norm, 1e-12))
            optimizer.step(model.params, {key: g * factor for key, g in grads.items()})
            total += loss * len(idx)
        validation = validate_rollout(
            model, val_states, val_indices, args.validation_horizon, args.batch_size
        )
        metric = validation["altitude_rmse_at_horizon_ft"]
        if not np.isfinite(metric):
            raise ValueError(
                f"Nonfinite validation prediction for {name}, epoch {epoch}"
            )
        if metric < best:
            best, best_epoch = metric, epoch
            model.save(checkpoint)
        records.append({"epoch": epoch, "train_loss": total / count, **validation})
        print(
            f"{name:22s} epoch {epoch:3d}/{args.epochs}: loss {total / count:.5f}, "
            f"val altitude RMSE@{args.validation_horizon} {metric:.3f} ft, "
            f"best epoch {best_epoch}, {time.time() - start_time:.1f}s",
            flush=True,
        )
    with (args.output_dir / f"{name}_history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    return {
        "source": name.split("_")[0],
        "history_steps": history,
        "training_horizon_steps": horizon,
        "training_examples": count,
        "model_type": "sequence" if is_sequence else "one_step",
        "best_epoch": best_epoch,
        "validation_altitude_rmse_at_horizon_ft": best,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "elapsed_wall_s": time.time() - start_time,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("monitor_data/f16_v1"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("monitor_models/f16_variants")
    )
    parser.add_argument(
        "--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS)
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--history", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=25)
    parser.add_argument("--validation-horizon", type=int, default=50)
    parser.add_argument(
        "--sequence-stride",
        type=int,
        default=1,
        help="spacing between training sequence windows",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args(argv)
    for key in (
        "epochs",
        "batch_size",
        "hidden_size",
        "history",
        "rollout_steps",
        "validation_horizon",
        "sequence_stride",
        "learning_rate",
        "gradient_clip",
    ):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay must be nonnegative")
    required = {"trajectory_val.npz"}
    if any(
        name in args.variants for name in ("trajectory_history", "trajectory_rollout")
    ):
        required.add("trajectory_train.npz")
    required.update(
        f"{name.split('_')[0]}_train_pairs.npz"
        for name in args.variants
        if name.endswith("one_step")
    )
    missing = [
        str(args.data_dir / name)
        for name in sorted(required)
        if not (args.data_dir / name).is_file()
    ]
    if missing:
        parser.error(
            "Missing existing dataset files: "
            + ", ".join(missing)
            + ". First run python -m neural_clbf.evaluation.generate_f16_monitor_data "
            "--aerobench-path /path/to/AeroBenchVVPython (or pass --data-dir)."
        )
    val_states, val_lengths = load_sequences(args.data_dir / "trajectory_val.npz")
    # Common history requirement keeps the validation windows identical even for
    # the current-state models. No filtering or selection uses the test set.
    val_indices = sequence_indices(val_lengths, args.history, args.validation_horizon)
    train_states = train_indices = None
    if "trajectory_train.npz" in required:
        train_states, train_lengths = load_sequences(
            args.data_dir / "trajectory_train.npz"
        )
        required_future = (
            args.rollout_steps if "trajectory_rollout" in args.variants else 1
        )
        train_indices = sequence_indices(
            train_lengths, args.history, required_future, args.sequence_stride
        )
    # Check required sequence availability before creating outputs.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error(
            "Output directory must be empty; choose a new directory "
            "to preserve previous runs."
        )
    summary = {
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "selection_rule": (
            "lowest altitude RMSE at validation_horizon "
            "on common trajectory-validation windows"
        ),
        "test_data_used": False,
        "data_generation_changed": False,
        "comparison": (
            "trajectory_one_step versus uniform_one_step; "
            "history/rollout are trajectory-only ablations"
        ),
        "training_loss": (
            "MSE scaled by each model's training one-step residual standard deviations"
        ),
        "files_sha256": {
            name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
            for name in sorted(required)
        },
        "results": {},
    }
    for name in args.variants:
        summary["results"][name] = train_variant(
            name, args, train_states, train_indices, val_states, val_indices
        )
        (args.output_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
    print(f"Saved all variants to {args.output_dir}")


if __name__ == "__main__":
    main()
