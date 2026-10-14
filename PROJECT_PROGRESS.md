# Project progress

## Current state

- **Environment:** [inverted pendulum](neural_clbf/systems/inverted_pendulum.py), using the supplied [trained controller](saved_models/review/inverted_pendulum_clf.ckpt). A violation is `norm([angle, angular_velocity]) >= 1.5`.
- **Data:** [generated datasets](monitor_data/pendulum_v1/manifest.json) contain 14,400 trajectory-based and 14,400 uniform-state training pairs, with separate validation sets and 60 held-out test trajectories. Eight test trajectories violate safety. The [generation script](neural_clbf/evaluation/generate_pendulum_monitor_data.py) reproduces the data.
- **Still missing:** the two trained dynamics models, online warning monitors, Taylor-based comparison monitor, and evaluation results. Existing [controller training code](neural_clbf/training/train_inverted_pendulum.py) trains a controller, not a predictive monitor.

## Next steps

1. Train identical small state-to-next-state networks on the two training sets; choose settings using their validation sets.
2. Wrap each predictor in a monitor that rolls forward from each observation and reports the first predicted safety violation within a fixed horizon.
3. Implement the paper's Taylor-based monitor with the same observation period, safety rule, and horizon.
4. Compare all monitors on the held-out [test trajectories](monitor_data/pendulum_v1/trajectory_test.npz): missed and false warnings, warning lead time, prediction error, and runtime. Expand the test set before reporting final rates; it currently has only eight violating runs.

The dataset [manifest](monitor_data/pendulum_v1/manifest.json) records the generation settings and CVXPY solver accuracy warnings. Keep that limitation in mind when interpreting results.
