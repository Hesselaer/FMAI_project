# Project progress

## Current state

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
