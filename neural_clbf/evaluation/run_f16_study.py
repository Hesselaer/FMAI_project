"""Run fresh F-16 generation, four-model training and common-window evaluation.

Run with the project's Python and --aerobench-path pointing at AeroBenchVVPython.
Each study uses new directories and records commands, runtime settings and status.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aerobench-path", type=Path, required=True)
    parser.add_argument("--run-id", default="f16_20261128")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("--run-id must be a directory name")
    root = Path(__file__).resolve().parents[2]
    simulator = args.aerobench_path.resolve()
    if not (simulator / "code/aerobench/run_f16_sim.py").is_file():
        parser.error("AeroBench installation is missing code/aerobench/run_f16_sim.py")
    paths = {
        "data": root / "monitor_data" / args.run_id,
        "models": root / "monitor_models" / args.run_id,
        "results": root / "monitor_results" / args.run_id,
        "run": root / "monitor_runs" / args.run_id,
    }
    for path in paths.values():
        if path.exists() and any(path.iterdir()):
            parser.error(f"Choose a fresh run ID; directory is not empty: {path}")
    paths["run"].mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # These small matrix products are faster without BLAS thread oversubscription.
    for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    modules = root / "neural_clbf/evaluation"
    status = {
        "run_id": args.run_id,
        "started_unix": time.time(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "thread_settings": {key: env[key] for key in (
            "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"
        )},
        "paths": {key: str(value) for key, value in paths.items()},
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(modules.glob("*.py"))
        },
        "stages": {},
        "state": "running",
    }
    status_path = paths["run"] / "status.json"

    def save():
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(status_path)

    commands = [
        ("generate", "generate_f16_monitor_data", [
            "--aerobench-path", str(simulator), "--out-dir", str(paths["data"]),
            "--train-episodes", "300", "--val-episodes", "60",
            "--test-episodes", "200", "--duration-s", "15",
            "--seed", "20261124",
        ]),
        ("train", "train_f16_monitor_variants", [
            "--data-dir", str(paths["data"]), "--output-dir", str(paths["models"]),
            "--epochs", "60", "--batch-size", "256", "--hidden-size", "128",
            "--history", "4", "--rollout-steps", "25",
            "--validation-horizon", "50", "--seed", "20261124",
        ]),
        ("evaluate", "eval_f16_neural_monitors", [
            "--data-dir", str(paths["data"]), "--variants-dir", str(paths["models"]),
            "--output-dir", str(paths["results"]),
            "--horizons", "25", "50", "100", "--degrees", "1", "2", "3",
        ]),
    ]
    save()
    try:
        for name, module, options in commands:
            command = [sys.executable, "-m", f"neural_clbf.evaluation.{module}", *options]
            entry = {"command": command, "started_unix": time.time(), "state": "running"}
            status["stages"][name] = entry
            save()
            print(f"Starting {name}", flush=True)
            with (paths["run"] / f"{name}.log").open("w") as log:
                result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            entry.update(exit_code=result.returncode, elapsed_s=time.time() - entry["started_unix"])
            entry["state"] = "complete" if result.returncode == 0 else "failed"
            save()
            if result.returncode:
                raise RuntimeError(f"{name} failed; see {paths['run'] / (name + '.log')}")
            print(f"Completed {name}: {entry['elapsed_s']:.1f}s", flush=True)
        status["state"] = "complete"
    except BaseException as error:
        status.update(state="failed", error=str(error))
        raise
    finally:
        status["elapsed_s"] = time.time() - status["started_unix"]
        save()


if __name__ == "__main__":
    main()
