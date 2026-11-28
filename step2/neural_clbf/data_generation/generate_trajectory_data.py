import os
import numpy as np
import torch

from neural_clbf.systems.f16 import F16

DT = 0.01
N_TRAJECTORIES = 100
STEPS_PER_TRAJECTORY = 500

os.makedirs("datasets", exist_ok=True)

system = F16(
  nominal_params={"lag_error": 0.0},
  dt=DT
)

LOWER = torch.tensor([
    500.0, #airspeed
    -0.1, #alpha
    -0.1, #beta
    -np.pi / 4, #phi
    -np.pi / 4, #theta
    -np.pi / 4, #psi
    -5.0, #P
    -5.0, #Q
    -5.0, #R
    -100.0, #north position
    -100.0, #east position
    500.0, #altitude
    1.0, #engine power
    0.0, 0.0, 0.0
], dtype=torch.float32)



UPPER = torch.tensor([
    600.0, #airspeed
    0.1, #alpha
    0.1, #beta
    np.pi / 4, #phi
    0.0, #theta
    np.pi / 4, #psi
    5.0, #P
    5.0, #Q
    5.0, #R
    100.0, #north position
    100.0, #east position
    1000.0, #altitude
    9.0, #engine power
    0.0, 0.0, 0.0
], dtype=torch.float32)

X_data = []
Y_data = []

for trajectory in range(N_TRAJECTORIES):
  x = LOWER+torch.rand(16)*(UPPER-LOWER)
  x = x.unsqueeze(0)

  for step in range(STEPS_PER_TRAJECTORY):
    with torch.no_grad():
      u = system.u_nominal(x)
      xdot = system.closed_loop_dynamics(x,u)

    if not torch.isfinite(xdot).all():
      break

    X_data.append(
      torch.cat((x,u), dim=1).squeeze(0).numpy()
    )
    Y_data.append(xdot.squeeze(0).numpy())

    x_next = x+DT*xdot

    if (
      not torch.isfinite(x_next).all()
      or x_next[0, 11] <= 100.0
    ):
      break

    x = x_next

  print(
    f"Trajectory {trajectory+1}/{N_TRAJECTORIES} "
    f"completed. Samples: {len(X_data)}"
  )

X_data = np.asarray(X_data, dtype=np.float32)
Y_data = np.asarray(Y_data, dtype=np.float32)

np.savez_compressed(
  "datasets/trajectory_data.npz",
  X=X_data,
  Y=Y_data
)

print("\nTrajectory dataset generated!")
print("X shape:", X_data.shape)
print("Y shape:", Y_data.shape)