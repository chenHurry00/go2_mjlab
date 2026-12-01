"""Validate the Go2 PIE left-right mirror against the simulator.

Checks that the mirror is an involution, that the scan grid, depth camera,
foot order and action mapping are mirror-consistent, and that the
proprioceptive and critic observations of a mirrored physical state equal the
mirrored observations of the original state.
"""
# ruff: noqa: E402
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

import src.tasks  # noqa: F401
from src.tasks.pie.config.go2 import env_cfgs
from src.tasks.pie.rl import symmetry as sym

TASK = "Unitree-Go2-PIE-Parkour"
ATOL = 1e-4


def matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.tolist()
  return torch.tensor([
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ])


def close(name: str, a: torch.Tensor, b: torch.Tensor, atol: float = ATOL) -> None:
  err = (a - b).abs().max().item()
  print(f"{name:34s} max|err| = {err:.2e}")
  assert err <= atol, name


def main() -> None:
  torch.manual_seed(0)
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 8
  base = cfg.class_type(cfg=cfg, device="cuda:0", render_mode=None)
  env = RslRlVecEnvWrapper(base)
  robot = base.scene["robot"]

  # Static layout assumptions behind the mirror tables.
  assert env_cfgs._FOOT_NAMES == ("FR", "FL", "RR", "RL")
  legs = [n.split("_")[0] for n in robot.joint_names]
  assert legs == [leg for leg in ("FL", "FR", "RL", "RR") for _ in range(3)], robot.joint_names
  close("default pose symmetric", sym.mirror_joint(robot.data.default_joint_pos), robot.data.default_joint_pos)
  term = base.action_manager.get_term("joint_pos")
  a = torch.randn(8, 12, device=base.device)
  target = lambda x: term.offset + term.scale * x  # noqa: E731
  close("action -> joint target", sym.mirror_joint(target(a)), target(sym.mirror_joint(a)))

  scan = base.scene["terrain_scan"].cfg.pattern
  offsets, _ = scan.generate_rays(None, "cpu")
  assert offsets.shape[0] == sym.SCAN_SHAPE[0] * sym.SCAN_SHAPE[1]
  close("scan grid y-reflection", sym.mirror_scan(offsets.T).T, offsets * torch.tensor([1.0, -1.0, 1.0]))

  camera = next(s for s in cfg.scene.sensors if s.name == "front_depth")
  assert camera.pos[1] == 0.0, camera.pos
  rot = matrix_from_quat(torch.tensor(camera.quat))
  world_mirror = torch.diag(torch.tensor([1.0, -1.0, 1.0]))
  image_flip = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
  close("camera mirror == image flip", world_mirror @ rot @ image_flip, rot, 1e-5)
  depth = cfg.observations["camera"].terms["front_depth"].params
  assert depth.get("crop_left", 0) == depth.get("crop_right", 0), depth

  # Involution on live observations.
  obs = env.get_observations()
  for _ in range(30):
    obs, *_ = env.step(0.3 * torch.randn(8, 12, device=base.device))
  twice = sym.mirror_observations(sym.mirror_observations(obs))
  for key in twice.keys():
    close(f"involution {key}", twice[key], obs[key], 0.0)

  # Physical mirror: write the reflected state and recompute observations.
  pose = robot.data.root_link_pose_w.clone()
  vel = robot.data.root_link_vel_w.clone()
  q, qd = robot.data.joint_pos.clone(), robot.data.joint_vel.clone()
  oy = base.scene.env_origins[:, 1]

  def observe(pose, vel, q, qd):
    robot.write_root_link_pose_to_sim(pose)
    robot.write_root_link_velocity_to_sim(vel)
    robot.write_joint_state_to_sim(q, qd)
    base.sim.forward()
    base.sim.sense()
    base.scene.update(base.physics_dt)
    # The critic group keeps a one-step history buffer; push the fresh sample.
    return base.observation_manager.compute_group("critic", update_history=True)

  real = observe(pose, vel, q, qd)
  m_pose = pose.clone()
  m_pose[:, 1] = 2 * oy - pose[:, 1]
  m_pose[:, 3:] = pose[:, 3:] * torch.tensor([1.0, -1.0, 1.0, -1.0], device=base.device)
  m_vel = vel * torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=base.device)
  mirrored = observe(m_pose, m_vel, sym.mirror_joint(q), sym.mirror_joint(qd))
  expect = sym.mirror_critic(real)
  for name, sl in (("base_ang_vel", slice(0, 3)), ("projected_gravity", slice(3, 6)),
                   ("joint_pos", slice(9, 21)), ("joint_vel", slice(21, 33)),
                   ("base_lin_vel", slice(45, 48))):
    close(f"physical {name}", mirrored[:, sl], expect[:, sl], 1e-3)
  print("PIE mirror validation passed")


if __name__ == "__main__":
  main()
