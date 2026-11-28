import os
import numpy as np
import torch

from neural_clbf.systems.f16 import F16

N_SAMPLES = 20000
BATCH_SIZE = 512
DT = 0.01

os.makedirs("datasets", exists_ok=True)

system = F16(
    nominal_params={"lag_error": 0.0},
    dt=DT
)

state_lower = torch.tensor([
  500.0, #airspeed
  -0.1, #alpha
  -0,1, #beta
  -np.pi/4, #phi
  -np.pi/4, #theta
  -np.pi/4, #psi
  -5.0, #P
  -5.0, #Q
  -5.0, #R
  -100.0, #north
  -100.0, #east
  500.0, #altitude
  1.0, #engine power
  0.0,
  0.0,
  0.0
], dtype=torch.float32)

state_upper = torch.tensor([
  600.0,
  0.1,
  0.1,
  np.pi/4,
  0.0,
  np.pi/4,
  5.0,
  5.0,
  5.0,
  100.0,
  100.0,
  1000.0,
  9.0,
  0.0,
  0.0,
  0.0
], dtype=torch.float32)

control_upper, control_lower = system.control_limits

print("Control lower limits:", control_lower)
print("Control upper limits:", control_upper)

X_data = []
Y_data = []
accepted = 0
attempted = 0

while accepted < N_SAMPLES:
  batch_size = min(BATCH_SIZE, N_SAMPLES - accepted)
  x = state_lower+torch.rand(
      batch_size, 16
  ) * (state_upper - state_lower)
  u = control_lower+torch.rand(
      batch_size, 4
  ) * (control_upper-control_lower)

  attempted += batch_size

  with torch.no_grad():
      xdot = system.closed_loop_dynamics(x,u)
      valid = torch.isfinite(xdot).all(dim=1)
      x_valid = x[valid]
      u_valid = u[valid]
      xdot_valid = xdot[valid]

      if len(x_valid) > 0:
          remaining = N_SAMPLES - accepted
          x_valid = x_valid[:remaining]
          u_valid = u_valid[:remaining]
          xdot_valid = xdot_valid[:remaining]
          X_batch = torch.cat(
              (x_valid, u_valid), dim=1
          )
          X_data.append(X_batch.cpu().numpy())
          Y_data.append(xdot_valid.cpu().numpy())
          accepted += len(x_valid)

      print(
          f"Accepted: {accepted}/{N_SAMPLES} "
          f"| Attempted: {attempted}"
      )

X_data = np.concatenate(X_data, axis=0).astype(np.float32)
Y_data = np.concatenate(Y_data, axis=0).astype(np.float32)
np.savez_compressed(
   "datasets/uniform_data.npz",
   X=X_data,
   Y=Y_data
)
print("\nUniform dataset generated successfully!")
print("X shape:", X_data.shape)
print("Y shape:", Y_data.shape)