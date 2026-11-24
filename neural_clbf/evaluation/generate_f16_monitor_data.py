import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

STEP = 1.0 / 30.0 
N_PHYSICAL = 13  
ALT = 11
UNIFORM_MODES = ("roll", "pull", "standby", "waiting", "mixed")


def load_aerobench(path):
    path = Path(path).expanduser().resolve()
    code = path / "code"
    if not (code / "aerobench").is_dir():
        sys.exit(
            f"Could not find AeroBench at {path} (expected {code / 'aerobench'}). "
            "Clone https://github.com/stanleybak/AeroBenchVVPython next to the repo "
            "and pass --aerobench-path or set AEROBENCH_PATH."
        )
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(code / "aerobench" / "examples" / "gcas"))
    from aerobench.run_f16_sim import F16SimState, SimModelError  # noqa: E402
    from gcas_autopilot import GcasAutopilot  # noqa: E402

    return (F16SimState, SimModelError), GcasAutopilot, path


def git_revision(path):
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:  # not a git checkout, or git missing
        return None


def sample_initial_states(rng, count, alt_range, vt_range):
    x = np.zeros((count, N_PHYSICAL))
    x[:, 0] = rng.uniform(*vt_range, count)
    x[:, 1] = rng.uniform(0.02, 0.055, count)  # angle of attack (trim is ~0.037)
    x[:, 3] = rng.uniform(-math.pi / 2, math.pi / 2, count)  # roll
    x[:, 4] = rng.uniform(-0.4 * math.pi, 0.1 * math.pi, count)  # pitch
    x[:, 5] = rng.uniform(-math.pi, math.pi, count)  # yaw
    x[:, ALT] = rng.uniform(*alt_range, count)
    x[:, 12] = 9.0  # engine power
    return x


def simulate_episode(sim, GcasAutopilot, x0, duration, mode="waiting"):
    F16SimState, SimModelError = sim
    ap = GcasAutopilot(init_mode=mode, gain_str="old")
    fss = F16SimState(list(x0), ap, step=STEP, print_errors=False)
    n_steps = int(round(duration / STEP))
    saved_err = np.geterr()  
    terminated_early = False
    try:
        for k in range(1, n_steps + 1):
            fss.simulate_to(k * STEP)
            if fss.integrator.status != "running":  
                terminated_early = len(fss.states) < n_steps + 1
                break
    except (SimModelError, FloatingPointError):
        terminated_early = True
    finally:
        np.seterr(**saved_err)
    states = np.asarray(fss.states, dtype=np.float64)
    if len(states) < n_steps + 1:
        terminated_early = True
    return states, terminated_early


def simulate_dataset(sim, GcasAutopilot, x0s, duration):
    steps = int(round(duration / STEP)) + 1
    states = np.full((len(x0s), steps, N_PHYSICAL + 3), np.nan)
    lengths = np.zeros(len(x0s), dtype=np.int64)
    for i, x0 in enumerate(x0s):
        s, _ = simulate_episode(sim, GcasAutopilot, x0, duration)
        s = s[:steps]
        if not np.isfinite(s).all():
            finite = np.isfinite(s).all(axis=1)
            s = s[: int(np.argmin(finite))] if not finite.all() else s
        states[i, : len(s)] = s
        lengths[i] = len(s)
    return states, lengths


def trajectory_pairs(states, lengths):
    xs, ys = [], []
    for ep, n in zip(states, lengths):
        if n >= 2:
            xs.append(ep[: n - 1, :N_PHYSICAL])
            ys.append(ep[1:n, :N_PHYSICAL])
    return np.concatenate(xs), np.concatenate(ys)


def uniform_pairs(sim, GcasAutopilot, rng, lower, upper, count, mode):
    xs, ys = [], []
    rejected = 0
    while len(xs) < count:
        x = rng.uniform(lower, upper)
        m = str(rng.choice(["roll", "pull", "standby"])) if mode == "mixed" else mode
        s, _ = simulate_episode(sim, GcasAutopilot, x, STEP, mode=m)
        if len(s) < 2 or not np.isfinite(s[1]).all():
            rejected += 1
            continue
        xs.append(x)
        ys.append(s[1][:N_PHYSICAL])
    return np.asarray(xs), np.asarray(ys), rejected


def split_stats(states, lengths, alt_floor, alt_ceiling):
    alt = states[:, :, ALT]
    valid = ~np.isnan(alt)
    unsafe = valid & ((alt < alt_floor) | (alt > alt_ceiling))
    violating = unsafe.any(axis=1)
    first = np.where(violating, unsafe.argmax(axis=1), -1)
    full = states.shape[1]
    return {
        "episodes": int(len(states)),
        "transitions": int(np.maximum(lengths - 1, 0).sum()),
        "terminated_early_episodes": int((lengths < full).sum()),
        "violating_episodes": int(violating.sum()),
        "violating_fraction": float(violating.mean()),
        "unsafe_state_fraction": float(unsafe.sum() / valid.sum()),
        "first_unsafe_step_percentiles_10_50_90": (
            [float(v) for v in np.percentile(first[violating], [10, 50, 90])]
            if violating.any() else None
        ),
    }


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aerobench-path", default=os.environ.get("AEROBENCH_PATH", "../AeroBenchVVPython"))
    p.add_argument("--out-dir", type=Path, default=Path("monitor_data/f16_v1"))
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--train-episodes", type=int, default=300)
    p.add_argument("--val-episodes", type=int, default=60)
    p.add_argument("--test-episodes", type=int, default=200)
    p.add_argument("--duration-s", type=float, default=15.0)
    p.add_argument("--alt-range", type=float, nargs=2, default=[1200.0, 3500.0], help="initial altitude range, ft")
    p.add_argument("--vt-range", type=float, nargs=2, default=[450.0, 650.0], help="initial airspeed range, ft/s")
    p.add_argument("--alt-floor", type=float, default=1000.0, help="unsafe below this altitude, ft")
    p.add_argument("--alt-ceiling", type=float, default=45000.0, help="unsafe above this altitude, ft")
    p.add_argument("--uniform-mode", choices=UNIFORM_MODES, default="mixed")
    p.add_argument("--uniform-train", type=int, default=None, help="default: same number of pairs as trajectory train")
    p.add_argument("--uniform-val", type=int, default=None, help="default: same number of pairs as trajectory val")
    args = p.parse_args()

    sim, GcasAutopilot, aero_path = load_aerobench(args.aerobench_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    master = np.random.SeedSequence(args.seed)
    seeds = dict(zip(["train", "val", "test", "uni_train", "uni_val"], master.spawn(5)))

    counts = {"train": args.train_episodes, "val": args.val_episodes, "test": args.test_episodes}
    states, lengths, stats = {}, {}, {}
    for split, count in counts.items():
        rng = np.random.default_rng(seeds[split])
        x0s = sample_initial_states(rng, count, args.alt_range, args.vt_range)
        states[split], lengths[split] = simulate_dataset(sim, GcasAutopilot, x0s, args.duration_s)
        stats[split] = split_stats(states[split], lengths[split], args.alt_floor, args.alt_ceiling)
        np.savez_compressed(
            args.out_dir / f"trajectory_{split}.npz",
            states=states[split].astype(np.float32),
            lengths=lengths[split],
            times=np.arange(states[split].shape[1]) * STEP,
        )
        x, y = trajectory_pairs(states[split], lengths[split])
        np.savez_compressed(args.out_dir / f"trajectory_{split}_pairs.npz", x=x.astype(np.float32), y=y.astype(np.float32))
        print(f"{split}: {stats[split]}", flush=True)

    flat = np.concatenate([ep[:n, :N_PHYSICAL] for ep, n in zip(states["train"], lengths["train"])])
    lower, upper = flat.min(axis=0), flat.max(axis=0)
    n_uniform = {
        "train": args.uniform_train or int(np.maximum(lengths["train"] - 1, 0).sum()),
        "val": args.uniform_val or int(np.maximum(lengths["val"] - 1, 0).sum()),
    }
    rejected = {}
    for split in ("train", "val"):
        rng = np.random.default_rng(seeds[f"uni_{split}"])
        x, y, rejected[split] = uniform_pairs(sim, GcasAutopilot, rng, lower, upper, n_uniform[split], args.uniform_mode)
        np.savez_compressed(args.out_dir / f"uniform_{split}_pairs.npz", x=x.astype(np.float32), y=y.astype(np.float32))
        print(f"uniform {split}: {len(x)} pairs ({rejected[split]} failed draws)", flush=True)

    manifest = {
        "seed": args.seed,
        "aerobench_path": str(aero_path),
        "aerobench_git_revision": git_revision(aero_path),
        "controller": "GcasAutopilot(init_mode='waiting', gain_str='old')",
        "step_s": STEP,
        "duration_s": args.duration_s,
        "state_order_physical": [
            "vt", "alpha", "beta", "phi", "theta", "psi", "P", "Q", "R", "pn", "pe", "alt", "pow",
        ],
        "trajectory_states_dims": "16 = 13 physical + 3 controller integrator states (hidden); episodes padded with NaN after `lengths` valid states",
        "early_termination": "an episode ends at its last valid state when AeroBench raises SimModelError (aircraft left the model range)",
        "pairs_dims": "13 physical dims only",
        "initial_state_sampling": {
            "alt_range_ft": args.alt_range, "vt_range_ft_s": args.vt_range,
            "alpha_range_rad": [0.02, 0.055], "phi_range_rad": [-math.pi / 2, math.pi / 2],
            "theta_range_rad": [-0.4 * math.pi, 0.1 * math.pi], "psi_range_rad": [-math.pi, math.pi],
            "beta": 0.0, "pqr": 0.0, "pn_pe": 0.0, "pow": 9.0,
        },
        "safety": f"unsafe when alt < {args.alt_floor} ft or alt > {args.alt_ceiling} ft",
        "uniform_sampling": {
            "box": "per-dimension min/max of the training trajectories",
            "lower": lower.tolist(), "upper": upper.tolist(),
            "gcas_mode": args.uniform_mode, "integrator_states": "0",
            "pairs": n_uniform, "failed_draws_redrawn": rejected,
        },
        "split_info": stats,
        "elapsed_wall_s": round(time.time() - start, 1),
        "files_sha256": {
            f.name: sha256(f) for f in sorted(args.out_dir.glob("*.npz"))
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved data and manifest.json in {args.out_dir} ({manifest['elapsed_wall_s']} s)")


if __name__ == "__main__":
    main()
