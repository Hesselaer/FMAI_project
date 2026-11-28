# Project progress

## F-16 monitor variants

The F-16 pipeline uses the existing AeroBench generator and the existing two
training sources. No new data source or generation procedure is introduced.
F-16 data files are generated locally and ignored by Git; the committed
checkpoints and result summaries do not include the original training dataset.

The [variant trainer](neural_clbf/evaluation/train_f16_monitor_variants.py) runs
four models sequentially:

| Model | Training input | Loss |
| --- | --- | --- |
| `trajectory_one_step` | Existing trajectory pairs, current physical state | One-step residual MSE |
| `uniform_one_step` | Existing uniform pairs, current physical state | One-step residual MSE |
| `trajectory_history` | Four observed physical states from existing trajectory sequences | One-step residual MSE |
| `trajectory_rollout` | Four observed physical states from existing trajectory sequences | MSE over 25 free-running prediction steps |

The first two models remain the main comparison of training data sources. The
last two are additional experiments on trajectory data only. Independent uniform
pairs contain neither observed histories nor multi-step targets, so no histories
are invented for those pairs and no extra simulator queries are used in training.
The two history variants use the same eligible training windows, which never
cross episode boundaries or include padding. Their training sample counts differ
from the pair models because they require history and complete future targets.

All models use two 128-unit tanh hidden layers and predict changes in the 13
physical state variables. Input and residual scaling use training data only.
The history model input has 52 entries. Rollout training differentiates through
the model's own predictions; it never feeds future ground-truth states back as
inputs. Defaults are Adam, 60 epochs, batch size 256, learning rate 0.001,
weight decay 0.000001 and gradient norm clipping at 10.

For this suite, checkpoint selection uses altitude RMSE at a prespecified
50-step horizon on the same trajectory-validation windows for every model.
This differs from the original trainer's source-specific one-step validation
criterion. The test set is never opened by the trainer. Training settings,
input-file hashes, sample counts, validation histories and best checkpoints are
saved in a separate run directory. An existing nonempty run directory is rejected
to preserve previous checkpoints.

Run from the repository root. If the full F-16 dataset is not available locally,
first generate it with the unchanged generator (AeroBench must be downloaded
separately):

```bash
.venv39/bin/python -m neural_clbf.evaluation.generate_f16_monitor_data \
  --aerobench-path /path/to/AeroBenchVVPython
```

Then train all four models with one command:

```bash
OPENBLAS_NUM_THREADS=1 .venv39/bin/python -m neural_clbf.evaluation.train_f16_monitor_variants \
  --output-dir monitor_models/f16_variants/run1
```

Evaluate the completed models and Taylor degrees 1, 2 and 3 on identical held-out
windows:

```bash
OPENBLAS_NUM_THREADS=1 .venv39/bin/python -m neural_clbf.evaluation.eval_f16_neural_monitors \
  --variants-dir monitor_models/f16_variants/run1 \
  --output-dir monitor_results/f16_variants/run1 \
  --horizons 25 50 100
```

On Windows, replace `OPENBLAS_NUM_THREADS=1 .venv39/bin/python` with `py` (the
thread setting is optional). Use `--data-dir` on both commands if the existing
dataset lives elsewhere. `--variants` can select individual models; `--epochs`,
`--batch-size`, `--history`, `--rollout-steps` and `--sequence-stride` control the
training cost. Multi-step training costs more per batch than one-step training.
Use a new output directory for each run. The existing original-model evaluator
command remains supported without `--variants-dir`.

Verification: 13 evaluation tests pass, including numerical multi-step gradient
checks, learning and checkpoint round trips, episode boundaries, observation
causality, and a training/evaluation integration test that verifies the input
files are unchanged and requires no test file during training. A two-epoch smoke
run of all four variants and their comparison with Taylor also completed on a
small AeroBench-generated dataset in temporary storage. These small-run results
verify execution; they do not establish which training setup performs best.

## Pendulum baseline

- **Environment:** [inverted pendulum](neural_clbf/systems/inverted_pendulum.py), using the supplied [trained controller](saved_models/review/inverted_pendulum_clf.ckpt). A violation is `norm([angle, angular_velocity]) >= 1.5`.
- **Data:** [generated datasets](monitor_data/pendulum_v1/manifest.json) contain 14,400 trajectory-based and 14,400 uniform-state training pairs, with separate validation sets and 60 held-out test trajectories. Eight test trajectories violate safety. The [generation script](neural_clbf/evaluation/generate_pendulum_monitor_data.py) reproduces the data.
- **Dynamics predictors:** the [training script](neural_clbf/training/train_pendulum_monitor.py) trained identical residual networks on the two data sources. The [trajectory model](monitor_models/pendulum_v1/trajectory_best.pt), [uniform model](monitor_models/pendulum_v1/uniform_best.pt), and [metrics](monitor_models/pendulum_v1/training_summary.json) give one-step trajectory-validation RMSEs of 0.00256 and 0.00281; the test set was not used.
- **Monitors:** [online monitor interface](neural_clbf/monitoring/predictive_monitor.py) now wraps both neural predictors and implements the paper's degree-2 Taylor method plus a degree-1 trend baseline. Each consumes observed states and returns predicted states, safety margins, and the first predicted violation within a chosen horizon.
- **Initial test:** the [evaluation script](neural_clbf/evaluation/eval_pendulum_monitors.py) uses a 1-second horizon on the 60 held-out trajectories. The [summary](monitor_results/pendulum_v1/summary.json) and [window-level predictions](monitor_results/pendulum_v1/window_predictions.csv) record the results. From each monitor's earliest available observation, both neural monitors detected all 8 violating episodes with no false warnings in the eligible windows. Degree-2 Taylor detected 5 of 8; the other 3 violations happened before it had three observations. It produced 407 false-warning windows among 2,293 eligible windows. These are preliminary results from only 8 violating runs, all violating within 0.2 seconds.

Reproduce the test from the repository root with `.venv39/bin/python -m neural_clbf.evaluation.eval_pendulum_monitors`.

## Next steps

1. Expand the held-out test set with more violating runs and cases where violations occur later. The current event detection rates have a small denominator and are dominated by startup behavior.
2. Test multiple prespecified horizons and perturbed dynamics or observation noise to assess robustness, without tuning on the held-out set.
3. Add an intervention study if the project needs to show that warnings can actually prevent violations.

The dataset [manifest](monitor_data/pendulum_v1/manifest.json) records the generation settings and CVXPY solver accuracy warnings. Keep that limitation in mind when interpreting results.
