"""Left-right (sagittal-plane) mirror of the Go2 PIE observations and actions.

The mirror M reflects the world across the robot's x-z plane. Under M a hip
abduction angle changes sign (rotation about x), thigh and calf angles keep
their sign (rotation about y), and the left and right legs swap. Body-frame
vectors flip their lateral component; pseudo-vectors (angular velocity) flip
their roll and yaw components instead. Images and lateral scan grids flip
their y axis. Applying M twice is the identity.
"""
from __future__ import annotations

import torch
from tensordict import TensorDict

# Joint and action order: FL, FR, RL, RR x (hip, thigh, calf).
JOINT_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
JOINT_SIGN = (-1.0, 1.0, 1.0) * 4
# Foot-clearance order: FR, FL, RR, RL.
FOOT_PERM = (1, 0, 3, 2)
ANG_VEL_SIGN = (-1.0, 1.0, -1.0)
VEC_SIGN = (1.0, -1.0, 1.0)  # Gravity and linear velocity.
COMMAND_SIGN = (1.0, -1.0, -1.0)  # vx, vy, yaw rate.
# 45-dimensional proprioception, term-major: (width, kind).
PROPRIO_TERMS = (
  (3, "ang_vel"), (3, "vec"), (3, "command"),
  (12, "joint"), (12, "joint"), (12, "joint"),
)
PROPRIO_DIM = 45
HISTORY_LENGTH = 10
SCAN_SHAPE = (11, 18)  # GridPatternCfg(size=(1.7, 1.0), res=0.1), "xy" meshgrid.
DEPTH_SHAPE = (2, 60, 86)

# Rollout-only entry stored next to the observations by PIEPPO.
MIRROR_MEMORY = "mirror_memory"


def _signed(x: torch.Tensor, sign: tuple[float, ...]) -> torch.Tensor:
  return x * x.new_tensor(sign)


def mirror_joint(x: torch.Tensor) -> torch.Tensor:
  """Mirror a trailing 12-wide joint-space tensor (positions, velocities, actions)."""
  return _signed(x[..., JOINT_PERM], JOINT_SIGN)


def _mirror_block(x: torch.Tensor, kind: str) -> torch.Tensor:
  if kind == "ang_vel":
    return _signed(x, ANG_VEL_SIGN)
  if kind == "vec":
    return _signed(x, VEC_SIGN)
  if kind == "command":
    return _signed(x, COMMAND_SIGN)
  return mirror_joint(x)


def mirror_proprio(x: torch.Tensor, history: int = 1) -> torch.Tensor:
  """Mirror term-major proprioception with ``history`` samples per term."""
  if x.shape[-1] != PROPRIO_DIM * history:
    raise ValueError(f"Expected {PROPRIO_DIM * history} proprio values, got {x.shape[-1]}.")
  out, start = [], 0
  for width, kind in PROPRIO_TERMS:
    block = x[..., start:start + width * history]
    block = block.unflatten(-1, (history, width))
    out.append(_mirror_block(block, kind).flatten(-2))
    start += width * history
  return torch.cat(out, dim=-1)


def mirror_scan(x: torch.Tensor) -> torch.Tensor:
  return x.unflatten(-1, SCAN_SHAPE).flip(-2).flatten(-2)


def mirror_depth(x: torch.Tensor) -> torch.Tensor:
  return x.unflatten(-1, DEPTH_SHAPE).flip(-1).flatten(-3)


def mirror_critic(x: torch.Tensor) -> torch.Tensor:
  proprio, lin_vel, scan = x.split((PROPRIO_DIM, 3, x.shape[-1] - PROPRIO_DIM - 3), dim=-1)
  return torch.cat([mirror_proprio(proprio), _signed(lin_vel, VEC_SIGN), mirror_scan(scan)], dim=-1)


_GROUP_MIRRORS = {
  "actor": mirror_proprio,
  "proprio_history": lambda x: mirror_proprio(x, HISTORY_LENGTH),
  "camera": mirror_depth,
  "critic": mirror_critic,
  "velocity_target": lambda x: _signed(x, VEC_SIGN),
  "height_target": mirror_scan,
  "foot_clearance_target": lambda x: x[..., FOOT_PERM],
  "successor_target": mirror_proprio,
  "successor_valid": lambda x: x,
}


# Rollout extras the actor never reads; the AMP state feeds only the discriminator.
_DROPPED_GROUPS = (MIRROR_MEMORY, "amp")


def mirror_observations(obs: TensorDict) -> TensorDict:
  """Mirror every policy, critic and estimator-target group; drop rollout extras."""
  unknown = [k for k in obs.keys() if k not in _GROUP_MIRRORS and k not in _DROPPED_GROUPS]
  if unknown:
    raise KeyError(f"No mirror defined for observation groups {unknown}.")
  return TensorDict(
    {k: _GROUP_MIRRORS[k](v) for k, v in obs.items() if k in _GROUP_MIRRORS},
    batch_size=obs.batch_size,
    device=obs.device,
  )
