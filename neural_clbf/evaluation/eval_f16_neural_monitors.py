"""Score the trajectory-trained and uniform-trained neural monitors against Taylor.

Run from the repository root, after generate_f16_monitor_data.py and
train_f16_neural_monitor.py:

    py -m neural_clbf.evaluation.eval_f16_neural_monitors --horizons 25 50 100

All monitors are scored on exactly the same windows (see eval_f16_paper_metrics for
the definitions of window, warning, TP/FP/FN/TN and Q). Reads trajectory_test.npz
only; nothing is trained or tuned here.

A neural monitor needs only the CURRENT observed state: it rolls its learned
one-step model forward `horizon` times. Taylor needs the last degree+1 states, so
all monitors are scored from step `max(degrees)` on to keep the windows identical.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from neural_clbf.evaluation.eval_f16_paper_metrics import (
    ALT,
    STEP,
    build_windows,
    score,
    taylor_predict,
)
from neural_clbf.evaluation.numpy_dynamics import NumpyResidualMLP
from neural_clbf.evaluation.sequence_dynamics import SequenceResidualMLP

N_PHYSICAL = 13


def observed_inputs(model, states, ep, ts):
    """Build each input using only observations at or before its warning time."""
    if isinstance(model, SequenceResidualMLP):
        offsets = np.arange(1 - model.history, 1)
        return states[ep, ts[:, None] + offsets, :N_PHYSICAL]
    return states[ep, ts, :N_PHYSICAL]


def neural_predictions(model, states, windows, horizon, chunk=20000):
    """Predicted altitude arrays, one per episode group in `windows`, same order."""
    x0 = np.concatenate([observed_inputs(model, states, ep, ts) for ep, ts, _ in windows])
    altitude = np.empty((len(x0), horizon))
    for start in range(0, len(x0), chunk):
        rolled = model.rollout(x0[start : start + chunk], horizon)
        altitude[start : start + chunk] = rolled[:, :, ALT]
    out, offset = [], 0
    for _, ts, _ in windows:
        out.append(altitude[offset : offset + len(ts)])
        offset += len(ts)
    return out


def time_neural_update(model, states, windows, horizon, n=200):
    """Median microseconds for one single-window update (current state -> h predictions)."""
    ep, ts, _ = windows[0]
    xs = observed_inputs(model, states, ep, ts[:n])
    times = []
    for x in xs:
        t0 = time.perf_counter_ns()
        model.rollout(x[None, :], horizon)
        times.append((time.perf_counter_ns() - t0) / 1000.0)
    return float(np.median(times))


def time_taylor_update(states, windows, degree, horizon, n=200):
    ep, ts, _ = windows[0]
    a = states[ep, :, ALT]
    times = []
    for t in ts[:n]:
        t0 = time.perf_counter_ns()
        taylor_predict(a, np.array([t]), degree, horizon)
        times.append((time.perf_counter_ns() - t0) / 1000.0)
    return float(np.median(times))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("monitor_data/f16_v1"))
    p.add_argument("--models-dir", type=Path, default=Path("monitor_models/f16_v1"))
    p.add_argument("--variants-dir", type=Path, help="evaluate a train_f16_monitor_variants run instead of the original two models")
    p.add_argument("--output-dir", type=Path, default=Path("monitor_results/f16_v1"))
    p.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--horizons", type=int, nargs="+", default=[25, 50, 100])
    p.add_argument("--alt-floor", type=float, default=1000.0)
    p.add_argument("--alt-ceiling", type=float, default=45000.0)
    args = p.parse_args()

    with np.load(args.data_dir / "trajectory_test.npz") as d:
        states, lengths = d["states"].astype(np.float64), d["lengths"]
    if args.variants_dir is not None:
        training = json.loads((args.variants_dir / "training_summary.json").read_text())
        models = {}
        for name, info in training["results"].items():
            cls = SequenceResidualMLP if info["model_type"] == "sequence" else NumpyResidualMLP
            models[name] = cls.load(args.variants_dir / info["checkpoint"])
        if not models:
            p.error("No completed variants found")
    else:
        models = {
            "neural_trajectory": NumpyResidualMLP.load(args.models_dir / "trajectory_best.npz"),
            "neural_uniform": NumpyResidualMLP.load(args.models_dir / "uniform_best.npz"),
        }
    min_history = max(*args.degrees, *(getattr(model, "history", 1) - 1 for model in models.values()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for horizon in args.horizons:
        windows = build_windows(states, lengths, horizon, min_history, args.alt_floor, args.alt_ceiling)
        if not windows:
            raise SystemExit("No eligible windows: check the horizon and the data.")
        results[str(horizon)] = {}
        monitors = {}
        for name, model in models.items():
            monitors[name] = (
                neural_predictions(model, states, windows, horizon),
                time_neural_update(model, states, windows, horizon),
            )
        for degree in args.degrees:
            preds = [taylor_predict(states[ep, : lengths[ep], ALT], ts, degree, horizon) for ep, ts, _ in windows]
            monitors[f"taylor_degree_{degree}"] = (preds, time_taylor_update(states, windows, degree, horizon))
        for name, (preds, update_us) in monitors.items():
            r = score(windows, preds, states, lengths, horizon, args.alt_floor, args.alt_ceiling)
            r["median_update_time_us"] = update_us
            results[str(horizon)][name] = r
            c = r["confusion"]
            print(
                f"h={horizon:3d} {name:18s}: TP {c['tp']} FP {c['fp']} FN {c['fn']} TN {c['tn']} | "
                f"TPR {r['tpr']:.3f} FPR {r['fpr']:.4f} | Q {r['q_ft_all_windows']:.1f} ft | "
                f"alt RMSE@h {r['altitude_rmse_ft_by_step'][str(horizon)]:.1f} ft | "
                f"events {r['detected_before_first_violation']}/{r['assessable_violating_episodes']} | "
                f"{update_us:.0f} us/update",
                flush=True,
            )
    summary = {
        "data_dir": str(args.data_dir),
        "models_dir": str(args.variants_dir or args.models_dir),
        "unsafe_when": f"alt < {args.alt_floor} ft or alt > {args.alt_ceiling} ft",
        "step_s": STEP,
        "windows": "same windows for every monitor, after all history requirements are met",
        "min_history_steps": min_history,
        "metrics": results,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
