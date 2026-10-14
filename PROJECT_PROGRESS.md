# Project progress

## Current state

- **Environment:** [inverted pendulum](neural_clbf/systems/inverted_pendulum.py), using the supplied [trained controller](saved_models/review/inverted_pendulum_clf.ckpt). A violation is `norm([angle, angular_velocity]) >= 1.5`.
- **Data:** [generated datasets](monitor_data/pendulum_v1/manifest.json) contain 14,400 trajectory-based and 14,400 uniform-state training pairs, with separate validation sets and 60 held-out test trajectories. Eight test trajectories violate safety. The [generation script](neural_clbf/evaluation/generate_pendulum_monitor_data.py) reproduces the data.
- **Dynamics predictors:** the [training script](neural_clbf/training/train_pendulum_monitor.py) trained identical residual networks on the two data sources. The [trajectory model](monitor_models/pendulum_v1/trajectory_best.pt), [uniform model](monitor_models/pendulum_v1/uniform_best.pt), and [metrics](monitor_models/pendulum_v1/training_summary.json) give one-step trajectory-validation RMSEs of 0.00256 and 0.00281; the test set was not used.
- **Still missing:** online warning monitors, the Taylor-based comparison monitor, and safety-warning evaluation results. The trained networks predict next states; they do not issue warnings yet.

## Next steps

1. Wrap each predictor in a monitor that rolls forward from each observation and reports the first predicted safety violation within a fixed horizon.
2. Implement the paper's Taylor-based monitor with the same observation period, safety rule, and horizon.
3. Compare all monitors on the held-out [test trajectories](monitor_data/pendulum_v1/trajectory_test.npz): missed and false warnings, warning lead time, prediction error, and runtime. Expand the test set before reporting final rates; it currently has only eight violating runs.

The dataset [manifest](monitor_data/pendulum_v1/manifest.json) records the generation settings and CVXPY solver accuracy warnings. Keep that limitation in mind when interpreting results.
