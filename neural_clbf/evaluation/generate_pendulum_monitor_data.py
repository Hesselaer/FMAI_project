"""Generate reproducible closed-loop pendulum data for predictive monitors.

Run from the repository root:
    .venv39/bin/python -m neural_clbf.evaluation.generate_pendulum_monitor_data

The learned models should use x -> y from the *_pairs.npz files. Controls are
recorded for diagnostics, but are not inputs to the state-only prediction task.
"""

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from neural_clbf.controllers import NeuralCLBFController


CHECKPOINT = Path("saved_models/review/inverted_pendulum_clf.ckpt")
DEFAULT_OUTPUT = Path("monitor_data/pendulum_v1")
UNSAFE_NORM = 1.5


def sample_starts(rng, count):
    """Sample three declared radial bands, with random direction in state space."""
    bands = [(0.05, 0.45), (0.5, 1.0), (1.0, 1.45)]
    band_ids = np.arange(count) % len(bands)
    rng.shuffle(band_ids)
    angles = rng.uniform(-np.pi, np.pi, count)
    radii = np.array([rng.uniform(*bands[i]) for i in band_ids])
    return np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1).astype(np.float32)


def step_for_one_period(system, x, u, substeps):
    for _ in range(substeps):
        x = x + system.dt * system.closed_loop_dynamics(x, u)
    return x


def simulate_rollouts(controller, initial_states, steps, substeps, batch_size):
    system = controller.dynamics_model
    all_states, all_controls = [], []
    with torch.no_grad():
        for first in range(0, len(initial_states), batch_size):
            x = torch.from_numpy(initial_states[first : first + batch_size].copy())
            states = [x.clone()]
            controls = []
            for _ in range(steps):
                u = controller.u(x)
                controls.append(u.clone())
                x = step_for_one_period(system, x, u, substeps)
                states.append(x.clone())
            all_states.append(torch.stack(states, dim=1).cpu().numpy())
            all_controls.append(torch.stack(controls, dim=1).cpu().numpy())
    states = np.concatenate(all_states, axis=0)
    controls = np.concatenate(all_controls, axis=0)
    if not np.isfinite(states).all() or not np.isfinite(controls).all():
        raise ValueError("Non-finite rollout state or control")
    return states, controls


def uniform_pairs(controller, rng, count, lower, upper, substeps, batch_size):
    """Query the same closed-loop one-step map at uniform state-space points."""
    x_numpy = rng.uniform(lower, upper, size=(count, len(lower))).astype(np.float32)
    next_states = []
    controls = []
    with torch.no_grad():
        for first in range(0, count, batch_size):
            x = torch.from_numpy(x_numpy[first : first + batch_size].copy())
            u = controller.u(x)
            y = step_for_one_period(controller.dynamics_model, x, u, substeps)
            next_states.append(y.cpu().numpy())
            controls.append(u.cpu().numpy())
    y_numpy = np.concatenate(next_states)
    u_numpy = np.concatenate(controls)
    if not np.isfinite(y_numpy).all() or not np.isfinite(u_numpy).all():
        raise ValueError("Non-finite uniform-sample state or control")
    return x_numpy, y_numpy, u_numpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--train-episodes", type=int, default=240)
    parser.add_argument("--val-episodes", type=int, default=60)
    parser.add_argument("--test-episodes", type=int, default=60)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if min(args.train_episodes, args.val_episodes, args.test_episodes, args.batch_size) <= 0:
        parser.error("episode counts and batch size must be positive")
    if args.duration <= 0:
        parser.error("duration must be positive")

    torch.manual_seed(args.seed)
    seeds = np.random.SeedSequence(args.seed).spawn(5)
    rngs = [np.random.default_rng(seed) for seed in seeds]
    controller = NeuralCLBFController.load_from_checkpoint(str(CHECKPOINT))
    controller.eval()
    controller.disable_gurobi = True
    system = controller.dynamics_model
    substeps = round(controller.controller_period / system.dt)
    steps = round(args.duration / controller.controller_period)
    if substeps < 1 or not np.isclose(substeps * system.dt, controller.controller_period):
        raise ValueError("Controller period must be an integer number of simulation steps")
    if not np.isclose(steps * controller.controller_period, args.duration):
        raise ValueError("Duration must be an integer number of controller periods")
    upper, lower = system.state_limits
    lower, upper = lower.numpy(), upper.numpy()
    args.output.mkdir(parents=True, exist_ok=True)

    counts = {"train": args.train_episodes, "val": args.val_episodes, "test": args.test_episodes}
    split_info = {}
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as solver_warnings:
        warnings.simplefilter("always", UserWarning)
        for split, rng in zip(counts, rngs):
            initial = sample_starts(rng, counts[split])
            states, controls = simulate_rollouts(controller, initial, steps, substeps, args.batch_size)
            episode_ids = np.arange(counts[split], dtype=np.int32)
            np.savez_compressed(args.output / f"trajectory_{split}.npz", states=states, controls=controls, episode_ids=episode_ids)
            x = states[:, :-1, :].reshape(-1, system.n_dims)
            y = states[:, 1:, :].reshape(-1, system.n_dims)
            np.savez_compressed(args.output / f"trajectory_{split}_pairs.npz", x=x, y=y, episode_id=np.repeat(episode_ids, steps), step=np.tile(np.arange(steps, dtype=np.int32), counts[split]))
            violated = (np.linalg.norm(states, axis=-1) >= UNSAFE_NORM).any(axis=1)
            split_info[split] = {"episodes": counts[split], "transitions": int(x.shape[0]), "violating_episodes": int(violated.sum()), "violating_fraction": float(violated.mean())}
            print(f"{split}: {counts[split]} episodes, {len(x)} transitions, {int(violated.sum())} violating episodes", flush=True)

        for split, rng in [("train", rngs[3]), ("val", rngs[4])]:
            n = split_info[split]["transitions"]
            x, y, u = uniform_pairs(controller, rng, n, lower, upper, substeps, args.batch_size)
            np.savez_compressed(args.output / f"uniform_{split}_pairs.npz", x=x, y=y, controls=u)
            print(f"uniform {split}: {n} transitions", flush=True)

    checkpoint_hash = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    metadata = {
        "seed": args.seed,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_hash,
        "solver": "CVXPY/CVXPYLayers",
        "nominal_parameters": system.nominal_params,
        "simulation_dt_s": system.dt,
        "observation_period_s": controller.controller_period,
        "duration_s": args.duration,
        "state_order": ["theta_rad", "theta_dot_rad_s"],
        "target": "closed-loop state after one observation period; controller action held within the period",
        "uniform_state_bounds": {"lower": lower.tolist(), "upper": upper.tolist()},
        "trajectory_initial_state_sampling": "equal counts from radial bands [0.05,0.45], [0.5,1.0], [1.0,1.45], with uniform direction",
        "safety": "unsafe if norm([theta, theta_dot]) >= 1.5",
        "split": "independent initial states and trajectories; no trajectory shared across train, val, test",
        "split_info": split_info,
        "uniform_samples_per_split": {"train": split_info["train"]["transitions"], "val": split_info["val"]["transitions"]},
        "solver_inaccurate_warnings": sum("Solved/Inaccurate" in str(w.message) for w in solver_warnings),
        "elapsed_wall_s": time.perf_counter() - t0,
    }
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved dataset and manifest in {args.output}")


if __name__ == "__main__":
    main()
