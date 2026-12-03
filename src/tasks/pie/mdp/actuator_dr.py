"""Actuator randomization that understands ``DelayedActuator`` wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.actuator import BuiltinPositionActuator
from mjlab.actuator.delayed_actuator import DelayedActuator
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields(*dr.effort_limits.model_fields)
def scale_effort_limits(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  effort_limit_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """``dr.effort_limits(operation="scale")`` for delayed builtin actuators.

  mjlab 1.2.0 ``dr.effort_limits`` checks the top-level actuator type and
  raises ``TypeError`` for ``DelayedActuator``; ``dr.pd_gains`` already
  unwraps. Only builtin position actuators (the Go2 groups) are supported.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  actuators = env.scene[asset_cfg.name].actuators[asset_cfg.actuator_ids]
  if not isinstance(actuators, list):
    actuators = [actuators]
  default_forcerange = env.sim.get_default_field("actuator_forcerange")
  lo, hi = effort_limit_range
  for actuator in actuators:
    base = actuator.base_actuator if isinstance(actuator, DelayedActuator) else actuator
    if not isinstance(base, BuiltinPositionActuator):
      raise TypeError(f"Unsupported actuator type {type(base).__name__}.")
    ctrl_ids = base.global_ctrl_ids
    scale = torch.rand((len(env_ids), len(ctrl_ids)), device=env.device) * (hi - lo) + lo
    env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 0] = (
      default_forcerange[ctrl_ids, 0] * scale
    )
    env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 1] = (
      default_forcerange[ctrl_ids, 1] * scale
    )
