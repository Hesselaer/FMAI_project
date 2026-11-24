import argparse
import json
import time
from math import comb, factorial
from pathlib import Path

import numpy as np

STEP = 1.0 / 30.0
ALT = 11


def unsafe_mask(alt, floor, ceiling):
    return (alt < floor) | (alt > ceiling)


def build_windows(states, lengths, horizon, min_history, floor, ceiling):
    rows = []
    for ep in range(len(states)):
        a = states[ep, : lengths[ep], ALT].astype(np.float64)
        n = len(a)
        ts = np.arange(min_history, n - horizon)
        if len(ts) == 0:
            continue
        safe_now = ~unsafe_mask(a[ts], floor, ceiling)
        ts = ts[safe_now]
        if len(ts) == 0:
            continue
        future = a[ts[:, None] + np.arange(1, horizon + 1)[None, :]]
        rows.append((ep, ts, future))
    return rows


def taylor_predict(alt_series, ts, degree, horizon):
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    pred = np.repeat(alt_series[ts][:, None], horizon, axis=1)
    for order in range(1, degree + 1):
        diff = sum((-1) ** j * comb(order, j) * alt_series[ts - j] for j in range(order + 1))
        pred += (steps**order / factorial(order))[None, :] * diff[:, None]
    return pred


def safety_distance(alt, floor, ceiling):
    return np.minimum(alt - floor, ceiling - alt).min(axis=1)


def score(windows, predictions, states, lengths, horizon, floor, ceiling, extra_steps=(1, 10, 25)):
    tp = fp = fn = tn = 0
    q_all, q_pos = [], []
    sq_err = {s: [] for s in sorted({*extra_steps, horizon}) if s <= horizon}
    events = {"violating": 0, "assessable": 0, "detected": 0, "leads_s": []}
    warned_safe_episodes = 0
    episodes_seen = set()

    per_episode = {}
    for (ep, ts, future), pred in zip(windows, predictions):
        warn = unsafe_mask(pred, floor, ceiling).any(axis=1)
        pos = unsafe_mask(future, floor, ceiling).any(axis=1)
        tp += int((warn & pos).sum())
        fp += int((warn & ~pos).sum())
        fn += int((~warn & pos).sum())
        tn += int((~warn & ~pos).sum())
        d_err = np.abs(safety_distance(pred, floor, ceiling) - safety_distance(future, floor, ceiling))
        q_all.append(d_err)
        if pos.any():
            q_pos.append(d_err[pos])
        for s in sq_err:
            sq_err[s].append((pred[:, s - 1] - future[:, s - 1]) ** 2)
        per_episode[ep] = (ts, warn)

    for ep in range(len(states)):
        a = states[ep, : lengths[ep], ALT]
        bad = np.flatnonzero(unsafe_mask(a, floor, ceiling))
        if len(bad) == 0:
            if ep in per_episode and per_episode[ep][1].any():
                warned_safe_episodes += 1
            continue
        events["violating"] += 1
        e = int(bad[0])
        if ep not in per_episode:
            continue
        ts, warn = per_episode[ep]
        covering = (ts < e) & (e <= ts + horizon)
        if not covering.any():
            continue
        events["assessable"] += 1
        hits = ts[covering & warn]
        if len(hits):
            events["detected"] += 1
            events["leads_s"].append(float((e - hits.min()) * STEP))

    total = tp + fp + fn + tn
    safe_eps = sum(1 for ep in range(len(states)) if not unsafe_mask(states[ep, : lengths[ep], ALT], floor, ceiling).any())
    cat = lambda xs: np.concatenate(xs) if xs else np.array([np.nan])
    return {
        "windows": total,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "percent_of_windows": {k: 100.0 * v / total for k, v in zip(["tp", "fp", "fn", "tn"], [tp, fp, fn, tn])},
        "tpr": tp / (tp + fn) if tp + fn else None,
        "tnr": tn / (tn + fp) if tn + fp else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "q_ft_all_windows": float(cat(q_all).mean()),
        "q_ft_positive_windows": float(cat(q_pos).mean()) if q_pos else None,
        "altitude_rmse_ft_by_step": {str(s): float(np.sqrt(cat(v).mean())) for s, v in sq_err.items()},
        "violating_episodes": events["violating"],
        "assessable_violating_episodes": events["assessable"],
        "detected_before_first_violation": events["detected"],
        "mean_first_warning_lead_s": float(np.mean(events["leads_s"])) if events["leads_s"] else None,
        "safe_episodes": safe_eps,
        "safe_episodes_with_any_warning": warned_safe_episodes,
    }


def time_taylor(states, lengths, degree, horizon, n=2000):
    """Median microseconds for one scalar-style Taylor update (history -> h predictions)."""
    a = states[0, : lengths[0], ALT].astype(np.float64)
    ts = np.arange(max(degree, 3), min(len(a) - horizon, max(degree, 3) + n))
    times = []
    for t in ts:
        t0 = time.perf_counter_ns()
        taylor_predict(a, np.array([t]), degree, horizon)
        times.append((time.perf_counter_ns() - t0) / 1000.0)
    return float(np.median(times)) if times else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("monitor_data/f16_v1"))
    p.add_argument("--output-dir", type=Path, default=Path("monitor_results/f16_v1"))
    p.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--horizons", type=int, nargs="+", default=[50], help="steps; paper uses 50 (about 1.67 s)")
    p.add_argument("--alt-floor", type=float, default=1000.0)
    p.add_argument("--alt-ceiling", type=float, default=45000.0)
    args = p.parse_args()

    with np.load(args.data_dir / "trajectory_test.npz") as d:
        states, lengths = d["states"].astype(np.float64), d["lengths"]
    min_history = max(args.degrees)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for horizon in args.horizons:
        windows = build_windows(states, lengths, horizon, min_history, args.alt_floor, args.alt_ceiling)
        if not windows:
            raise SystemExit("No eligible windows: check the horizon and the data.")
        results[str(horizon)] = {}
        for degree in args.degrees:
            preds = [taylor_predict(states[ep, : lengths[ep], ALT], ts, degree, horizon) for ep, ts, _ in windows]
            r = score(windows, preds, states, lengths, horizon, args.alt_floor, args.alt_ceiling)
            r["median_update_time_us"] = time_taylor(states, lengths, degree, horizon)
            results[str(horizon)][f"taylor_degree_{degree}"] = r
            c = r["confusion"]
            print(
                f"h={horizon:3d} l={degree}: TP {c['tp']} FP {c['fp']} FN {c['fn']} TN {c['tn']} | "
                f"TPR {r['tpr']:.3f} TNR {r['tnr']:.4f} FPR {r['fpr']:.4f} | "
                f"Q(all) {r['q_ft_all_windows']:.1f} ft | events {r['detected_before_first_violation']}/"
                f"{r['assessable_violating_episodes']}",
                flush=True,
            )
    summary = {
        "data_dir": str(args.data_dir),
        "unsafe_when": f"alt < {args.alt_floor} ft or alt > {args.alt_ceiling} ft",
        "step_s": STEP,
        "min_history_steps": min_history,
        "paper_reference": "https://arxiv.org/abs/2412.16564",
        "paper_f16_h50_taylor3": "FP 0.06%, FN 0, TPR 1.00, TNR 0.989, Q 72.01 ft (their data, not ours)",
        "metrics": results,
    }
    (args.output_dir / "taylor_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {args.output_dir / 'taylor_summary.json'}")


if __name__ == "__main__":
    main()
