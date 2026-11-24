"""Train the two pendulum dynamics models required for predictive monitoring.

Run from the repository root:
    .venv39/bin/python -m neural_clbf.training.train_pendulum_monitor

This trains predictors only. The online warning rule and Taylor comparison
monitor are separate next steps. The held-out test files are never loaded here.
"""

import argparse
import copy
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from neural_clbf.monitoring import ResidualDynamicsModel


def load_pairs(path):
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["x"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"Expected equal (N, 2) x/y arrays in {path}")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Non-finite training values in {path}")
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def physical_rmse(model, x, y):
    prediction = model(x)
    return torch.mean(torch.sum((prediction - y) ** 2, dim=-1)).sqrt().item()


def train_one(source, data_dir, output_dir, args, initial_weights, input_scale, common_val):
    x_train, y_train = load_pairs(data_dir / f"{source}_train_pairs.npz")
    x_source_val, y_source_val = load_pairs(data_dir / f"{source}_val_pairs.npz")
    x_common_val, y_common_val = common_val
    model_config = {"state_dim": 2, "hidden_size": args.hidden_size, "input_scale": input_scale}
    model = ResidualDynamicsModel(**model_config)
    model.net.load_state_dict(initial_weights)
    model.set_target_stats(y_train - x_train)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    shuffle_rng = torch.Generator().manual_seed(args.seed + 1)
    history = []
    best_rmse = float("inf")
    best_epoch = None
    checkpoint_path = output_dir / f"{source}_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(x_train), generator=shuffle_rng)
        total_loss = 0.0
        for indices in permutation.split(args.batch_size):
            predicted = model(x_train[indices])
            normalized_error = (predicted - y_train[indices]) / model.delta_scale
            loss = normalized_error.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)

        model.eval()
        common_rmse = physical_rmse(model, x_common_val, y_common_val)
        source_rmse = physical_rmse(model, x_source_val, y_source_val)
        row = {
            "epoch": epoch,
            "train_normalized_mse": total_loss / len(x_train),
            "trajectory_val_rmse": common_rmse,
            "source_val_rmse": source_rmse,
        }
        history.append(row)
        if common_rmse < best_rmse:
            best_rmse = common_rmse
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": copy.deepcopy(model.state_dict()),
                    "model_config": model_config,
                    "training_source": source,
                    "best_epoch": best_epoch,
                    "trajectory_val_rmse": best_rmse,
                    "observation_period_s": 0.05,
                },
                checkpoint_path,
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"{source:10s} epoch {epoch:3d}/{args.epochs}: train loss {row['train_normalized_mse']:.5f}, trajectory val RMSE {common_rmse:.5f}", flush=True)

    with (output_dir / f"{source}_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)

    best_model = ResidualDynamicsModel(**model_config)
    best_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["state_dict"])
    best_model.eval()
    return {
        "training_pairs": len(x_train),
        "source_validation_pairs": len(x_source_val),
        "selection_validation_pairs": len(x_common_val),
        "best_epoch": best_epoch,
        "trajectory_val_rmse": physical_rmse(best_model, x_common_val, y_common_val),
        "source_val_rmse": physical_rmse(best_model, x_source_val, y_source_val),
        "checkpoint": checkpoint_path.name,
        "history": f"{source}_history.csv",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("monitor_data/pendulum_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("monitor_models/pendulum_v1"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=20261014)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden_size) <= 0 or args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("epochs, batch size, hidden size, and learning rate must be positive; weight decay cannot be negative")

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    manifest_path = args.data_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["observation_period_s"] != 0.05:
        raise ValueError("This training script expects 0.05 s observations")
    input_scale = [max(abs(lo), abs(hi)) for lo, hi in zip(manifest["uniform_state_bounds"]["lower"], manifest["uniform_state_bounds"]["upper"])]
    common_val = load_pairs(args.data_dir / "trajectory_val_pairs.npz")
    initial_weights = copy.deepcopy(ResidualDynamicsModel(hidden_size=args.hidden_size, input_scale=input_scale).net.state_dict())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for source in ("trajectory", "uniform"):
        results[source] = train_one(source, args.data_dir, args.output_dir, args, initial_weights, input_scale, common_val)

    x_val, y_val = common_val
    persistence_rmse = torch.mean(torch.sum((x_val - y_val) ** 2, dim=-1)).sqrt().item()
    summary = {
        "purpose": "one-step closed-loop dynamics prediction; monitor warnings not yet implemented",
        "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "model": "2 -> hidden -> hidden -> 2 residual MLP with tanh activations",
        "selection_rule": "lowest one-step RMSE on the same held-out trajectory validation pairs",
        "test_data_used": False,
        "settings": {"epochs": args.epochs, "batch_size": args.batch_size, "hidden_size": args.hidden_size, "learning_rate": args.learning_rate, "weight_decay": args.weight_decay, "seed": args.seed},
        "persistence_trajectory_val_rmse": persistence_rmse,
        "results": results,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved checkpoints and training summary in {args.output_dir}")


if __name__ == "__main__":
    main()
