"""Compare learned and Taylor safety monitors on held-out pendulum rollouts.

Run from the repository root:
    .venv39/bin/python -m neural_clbf.evaluation.eval_pendulum_monitors

No training or model selection occurs here. This script reads test trajectories
only after all monitor models and the 1-second horizon have been fixed.
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from neural_clbf.monitoring import load_dynamics_model
from neural_clbf.monitoring.predictive_monitor import NeuralDynamicsMonitor, TaylorMonitor


def first_violation_step(states, threshold):
    indices = np.flatnonzero(np.linalg.norm(states, axis=-1) >= threshold)
    return int(indices[0] + 1) if len(indices) else None


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_one(name, monitor, states, horizon, period, threshold, first_scored_step, protocol):
    n_episodes, n_observations, _ = states.shape
    confusion = dict(tp=0, fp=0, tn=0, fn=0)
    squared_errors = {step: [] for step in sorted({step for step in (1, 5, 10, horizon) if step <= horizon})}
    update_times_us = []
    time_errors_s = []
    records = []
    episode_records = []
    event_lead_times = []
    detected_events = 0
    assessable_events = 0
    early_events = 0
    safe_episodes_with_warning = 0

    for episode_id in range(n_episodes):
        monitor.reset()
        trajectory = states[episode_id]
        norms = np.linalg.norm(trajectory, axis=1)
        unsafe_indices = np.flatnonzero(norms >= threshold)
        event_step = int(unsafe_indices[0]) if len(unsafe_indices) else None
        episode_records_for_event = []
        warned_on_safe_episode = False
        for t in range(n_observations - horizon):
            start_ns = time.perf_counter_ns()
            result = monitor.update(trajectory[t], horizon)
            elapsed_us = (time.perf_counter_ns() - start_ns) / 1000.0
            if t < first_scored_step or norms[t] >= threshold:
                continue
            if result is None:
                raise RuntimeError(f"{name} was not ready at the common evaluation time")
            update_times_us.append(elapsed_us)
            true_future = trajectory[t + 1 : t + horizon + 1]
            actual_step = first_violation_step(true_future, threshold)
            actual_warning = actual_step is not None
            predicted_warning = result.warning
            if actual_warning and predicted_warning:
                confusion["tp"] += 1
                time_errors_s.append(abs(result.first_violation_step - actual_step) * period)
            elif actual_warning:
                confusion["fn"] += 1
            elif predicted_warning:
                confusion["fp"] += 1
            else:
                confusion["tn"] += 1
            if event_step is None and predicted_warning:
                warned_on_safe_episode = True
            for step in squared_errors:
                squared_errors[step].append(float(np.sum((result.predicted_states[step - 1] - true_future[step - 1]) ** 2)))
            row = {
                "protocol": protocol,
                "monitor": name,
                "episode_id": episode_id,
                "observation_step": t,
                "observation_time_s": round(t * period, 6),
                "actual_violation_step": actual_step,
                "predicted_violation_step": result.first_violation_step,
                "actual_violation_within_horizon": actual_warning,
                "warning": predicted_warning,
                "minimum_predicted_margin": result.minimum_margin,
            }
            records.append(row)
            episode_records_for_event.append(row)

        first_warning_lead = None
        if event_step is not None:
            if event_step <= first_scored_step:
                early_events += 1
            else:
                assessable_events += 1
                eligible_warnings = [
                    row for row in episode_records_for_event
                    if row["warning"] and row["observation_step"] < event_step <= row["observation_step"] + horizon
                ]
                if eligible_warnings:
                    detected_events += 1
                    first_warning = min(row["observation_step"] for row in eligible_warnings)
                    first_warning_lead = (event_step - first_warning) * period
                    event_lead_times.append(first_warning_lead)
        elif warned_on_safe_episode:
            safe_episodes_with_warning += 1
        episode_records.append({
            "protocol": protocol,
            "monitor": name,
            "episode_id": episode_id,
            "first_unsafe_time_s": None if event_step is None else round(event_step * period, 6),
            "detected_before_first_violation": first_warning_lead is not None,
            "first_warning_lead_s": first_warning_lead,
            "any_warning_on_safe_episode": warned_on_safe_episode,
        })

    tp, fp, tn, fn = (confusion[k] for k in ("tp", "fp", "tn", "fn"))
    metrics = {
        "eligible_observation_windows": len(records),
        "confusion": confusion,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "assessable_violating_episodes": assessable_events,
        "violations_before_monitor_ready": early_events,
        "episodes_detected_before_first_violation": detected_events,
        "episode_detection_rate": detected_events / assessable_events if assessable_events else None,
        "episode_detection_rate_all_events": detected_events / (assessable_events + early_events) if assessable_events + early_events else None,
        "safe_episodes_with_any_false_warning": safe_episodes_with_warning,
        "mean_first_warning_lead_s": float(np.mean(event_lead_times)) if event_lead_times else None,
        "mean_time_to_violation_absolute_error_s": float(np.mean(time_errors_s)) if time_errors_s else None,
        "state_prediction_rmse_by_step": {str(step): float(np.sqrt(np.mean(errors))) for step, errors in squared_errors.items()},
        "median_update_time_us": float(np.median(update_times_us)),
        "p95_update_time_us": float(np.percentile(update_times_us, 95)),
    }
    return metrics, records, episode_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("monitor_data/pendulum_v1"))
    parser.add_argument("--models-dir", type=Path, default=Path("monitor_models/pendulum_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("monitor_results/pendulum_v1"))
    parser.add_argument("--horizon-steps", type=int, default=20)
    args = parser.parse_args()
    if args.horizon_steps < 1:
        parser.error("horizon steps must be positive")
    torch.set_num_threads(1)
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    period = float(manifest["observation_period_s"])
    threshold = 1.5
    test_path = args.data_dir / "trajectory_test.npz"
    with np.load(test_path, allow_pickle=False) as data:
        states = np.asarray(data["states"], dtype=np.float32)
    if states.ndim != 3 or states.shape[2] != 2 or states.shape[1] <= args.horizon_steps + 2:
        raise ValueError("Test trajectories have the wrong shape or are too short for this horizon")
    if not np.isfinite(states).all():
        raise ValueError("Non-finite test states")

    monitors = {
        "trajectory_neural": NeuralDynamicsMonitor(load_dynamics_model(args.models_dir / "trajectory_best.pt"), threshold),
        "uniform_neural": NeuralDynamicsMonitor(load_dynamics_model(args.models_dir / "uniform_best.pt"), threshold),
        "taylor_degree_2": TaylorMonitor(degree=2, threshold=threshold),
        "first_order_trend": TaylorMonitor(degree=1, threshold=threshold),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_records = []
    all_episode_records = []
    metrics = {"common": {}, "native": {}}
    for protocol in ("common", "native"):
        for name, monitor in monitors.items():
            first_scored_step = 2 if protocol == "common" else monitor.history_length - 1
            result, records, episode_records = evaluate_one(name, monitor, states, args.horizon_steps, period, threshold, first_scored_step, protocol)
            metrics[protocol][name] = result
            all_records.extend(records)
            all_episode_records.extend(episode_records)
            total_events = result["assessable_violating_episodes"] + result["violations_before_monitor_ready"]
            print(f"{protocol:6s} {name}: {result['confusion']}, event detection {result['episodes_detected_before_first_violation']}/{total_events}, RMSE@{args.horizon_steps} {result['state_prediction_rmse_by_step'][str(args.horizon_steps)]:.4f}", flush=True)
    write_csv(args.output_dir / "window_predictions.csv", all_records)
    write_csv(args.output_dir / "episode_outcomes.csv", all_episode_records)
    summary = {
        "test_data": str(test_path),
        "test_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "observation_period_s": period,
        "horizon_steps": args.horizon_steps,
        "horizon_s": period * args.horizon_steps,
        "unsafe_when": "norm([theta, theta_dot]) >= 1.5",
        "eligible_windows": "full future horizon recorded and current state safe",
        "protocols": {
            "common": "all monitors scored from observation step 2, once second-order Taylor has 3 observed states",
            "native": "each monitor scored from its earliest available observation: step 0 for neural, 1 for first-order trend, 2 for second-order Taylor",
        },
        "event_detection": "warning before first unsafe state and no more than one horizon before it",
        "paper_reference": "https://arxiv.org/abs/2412.16564",
        "metrics": metrics,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved detailed predictions and summary in {args.output_dir}")


if __name__ == "__main__":
    main()
