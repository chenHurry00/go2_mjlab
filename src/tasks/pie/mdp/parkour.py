"""Rewards, episode boundaries and curriculum for externally guided PIE."""

import math

import torch

from .rewards import track_body_planar_velocity, track_body_yaw_velocity


def route_term(env):
  return env.command_manager.get_term("twist")


def route_complete(env):
  route = route_term(env)
  route.refresh_route()
  return route.completed


def route_failed(env, lane_width: float | None = None):
  route = route_term(env)
  route.refresh_route()
  pos = route.robot.data.root_link_pos_w
  origin = env.scene.env_origins
  generator = env.scene.terrain.cfg.terrain_generator
  # All routes start one metre from the tile's near edge.
  local_x = pos[:, 0] - origin[:, 0] + 1.0
  local_y = pos[:, 1] - origin[:, 1]
  outside = (local_x < 0.2) | (local_x > generator.size[0] - 0.2)
  width = generator.size[1] if lane_width is None else lane_width
  outside |= local_y.abs() > width / 2 - 0.15
  # Goal-relative support height handles ascending and descending routes.
  fallen = pos[:, 2] < route.current_goal[:, 2] - 0.8
  return outside | fallen


def gap_fall_height(env, max_drop: float = 0.20):
  """Terminate gap falls below the current waypoint's support elevation."""
  return terrain_fall_height(env, terrain_name="gap", max_drop=max_drop)


def terrain_fall_height(env, terrain_name: str, max_drop: float = 0.20):
  """Terminate falls into a pit relative to the current support waypoint."""
  if not math.isfinite(max_drop) or max_drop <= 0:
    raise ValueError("max_drop must be finite and positive.")
  if terrain_name not in ("gap", "stepping_stones"):
    raise ValueError(f"No pit-height termination for terrain {terrain_name!r}.")
  route = route_term(env)
  root_z = route.robot.data.root_link_pos_w[:, 2]
  return getattr(route, f"is_{terrain_name}") & (
    root_z < route.current_goal[:, 2] - max_drop
  )


class stepping_stones_foot_fall_height:
  """Terminate when any foot stays below the stepping-stone support plane.

  Counts consecutive control steps with a foot more than max_drop below the
  current waypoint's support elevation; the episode ends only once the streak
  reaches consecutive_steps, so a brief slip that recovers does not terminate.
  """

  def __init__(self, cfg, env):
    if not math.isfinite(cfg.params["max_drop"]) or cfg.params["max_drop"] <= 0:
      raise ValueError("max_drop must be finite and positive.")
    if cfg.params["consecutive_steps"] < 1:
      raise ValueError("consecutive_steps must be a positive integer.")
    self._steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    self._last_step = torch.full_like(self._steps, -1)

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self._steps[env_ids] = 0
    self._last_step[env_ids] = -1

  def __call__(self, env, foot_cfg, max_drop: float, consecutive_steps: int):
    route = route_term(env)
    foot_z = env.scene[foot_cfg.name].data.site_pos_w[:, foot_cfg.site_ids, 2]
    fallen = route.is_stepping_stones & (
      foot_z < route.current_goal[:, 2:3] - max_drop
    ).any(dim=1)
    # The manager may evaluate terms more than once per control step; count
    # each control step only once, like grounded_bad_orientation.
    fresh = self._last_step != env.common_step_counter
    updated = torch.where(fallen, self._steps + 1, 0)
    self._steps.copy_(torch.where(fresh, updated, self._steps))
    self._last_step.fill_(env.common_step_counter)
    return self._steps >= consecutive_steps


def _route_speed_ratio(env):
  """Speed toward the current route goal divided by the reference speed."""
  route = route_term(env)
  direction = route.current_goal[:, :2] - route.robot.data.root_link_pos_w[:, :2]
  direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-6)
  speed = (direction * route.robot.data.root_link_lin_vel_w[:, :2]).sum(-1)
  return speed / route.reference_speed.clamp_min(0.1)


def route_progress(env):
  """Route progress in [.., 1]: speed ratio capped at the reference speed."""
  if route_term(env).velocity_override is not None:
    return track_body_planar_velocity(env, sigma=0.25, command_name="twist")
  return _route_speed_ratio(env).clamp(max=1.0)


def route_velocity_reward(env, margin: float = 1.0):
  """Route speed tracking that peaks at the reference speed.

  Rises linearly from standing still (no reward for stalling) and falls linearly
  above the reference speed, so rushing past the commanded speed is not free.
  Around gaps and platform edges the overspeed penalty fades out: clearing a
  wide gap or jumping onto a high platform needs a run-up faster than a slow
  commanded speed allows.
  """
  route = route_term(env)
  if route.velocity_override is not None:
    return track_body_planar_velocity(env, sigma=0.25, command_name="twist")
  excess = _route_speed_ratio(env) - 1.0
  jump = route.is_gap | route.is_platform
  overspeed_weight = 1.0 - jump * maneuver_gate(env, margin)
  return 1.0 + excess.clamp(max=0.0) - overspeed_weight * excess.clamp(min=0.0)


def route_yaw_reward(env, sigma: float = 0.25):
  """Yaw-rate tracking credited in proportion to progress along the route.

  Route commands always ask for forward motion, so standing still in front of
  an obstacle must not keep collecting the heading-tracking reward.
  """
  progress = route_progress(env).clamp(min=0.0)
  return track_body_yaw_velocity(env, sigma=sigma, command_name="twist") * progress


def maneuver_gate(env, margin: float):
  """Smooth 0-1 indicator of approach, crossing and landing zones."""
  if not math.isfinite(margin) or margin <= 0:
    raise ValueError("Maneuver margin must be finite and positive.")
  route = route_term(env)
  x = route.robot.data.root_link_pos_w[:, 0:1]
  left, right = route.maneuver_bounds[..., 0].unbind(-1)
  approach = ((x - left + margin) / margin).clamp(0.0, 1.0)
  landing = ((right + margin - x) / margin).clamp(0.0, 1.0)
  gate = torch.minimum(approach, landing)
  return (gate.square() * (3.0 - 2.0 * gate) * (right >= left)).amax(-1)


def off_maneuver(env, term, margin: float = 1.0, **params):
  """Apply a nominal-locomotion term only away from geometric maneuvers.

  Climbing, jumping and landing stay unconstrained; ordinary ground keeps the
  nominal posture. Geometry affects rewards only.
  """
  return term(env, **params) * (1.0 - maneuver_gate(env, margin))


def route_goal_reward(env):
  return route_term(env).new_goal


def parkour_orientation(env, level_scale: float = 10.0, margin: float = 1.0):
  """Body tilt penalty, strongest where the ground under the robot is level.

  On level ground a static lean costs almost nothing against the speed reward
  at the base scale, so the trunk pitch drifts freely between runs. Maneuver
  zones and slope terrains keep the weak scale: climbing must tilt the body.
  """
  route = route_term(env)
  gravity = route.robot.data.projected_gravity_b
  penalty = gravity[:, :2].square().sum(-1)
  level = (1.0 - maneuver_gate(env, margin)) * ~route.is_slope
  return penalty * torch.maximum(torch.where(route.is_flat, 1.0, 0.2), level_scale * level)


def parkour_vertical_velocity(env, platform_margin: float = 1.0):
  """Vertical trunk velocity penalty, faded out around platform edges.

  Summed over a climb the penalty scales as rise^2 / duration, so near a
  platform it would favour a slow haul on the front legs over jumping up.
  """
  route = route_term(env)
  penalty = route.robot.data.root_link_lin_vel_b[:, 2].square()
  scale = torch.where(route.is_flat, 1.0, 0.25) * (1.0 - route.is_platform * maneuver_gate(env, platform_margin))
  return penalty * scale


def route_curriculum(env, env_ids):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  route = route_term(env)
  active = env.episode_length_buf[env_ids] > 0
  success = route.completed[env_ids] & ~env.termination_manager.terminated[env_ids]
  move_up = active & success
  move_down = active & ~success & (
    env.termination_manager.terminated[env_ids]
    | (route.goal_index[env_ids] < route.num_goals // 2)
  )
  env.scene.terrain.update_env_origins(env_ids, move_up, move_down)
  return env.scene.terrain.terrain_levels.float().mean()
