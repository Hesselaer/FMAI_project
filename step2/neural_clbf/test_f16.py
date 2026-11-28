import torch
from neural_clbf.systems.f16 import F16

system = F16(
  nominal_params={"lag_error": 0.0},
  dt=0.01
)

print("F16 initialized successfully")
print("State dimensions:", system.n_dims)
print("Control dimensions:", system.n_controls)
print("State limits:", system.state_limits)
print("Control limits:", system.control_limits)