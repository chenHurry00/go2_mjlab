"""Go2 state machine, shared by the read-only preview and the motor node."""

import time

import numpy as np

from .observation import ProprioHistory, projected_gravity, proprioception
from .remote import START, Remote, decode


MOTORS = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
# Soft joint ranges for offline comparisons only, in FL, FR, RL, RR order.
LIMITS = np.array([(-.942480, .942480), (-1.382259, 2.011460), (-2.628453, -.932008)] * 2
                  + [(-.942480, .942480), (-.387419, 2.063819), (-2.628453, -.932008)] * 2)
KP = np.tile([20., 20., 40.], 4)
KD = np.tile([1., 1., 2.], 4)
# go2_rl_gym/deploy/deploy_real/configs/go2.yaml, not the policy observation offset.
STAND_Q = np.array([.1, .8, -1.5, -.1, .8, -1.5, .1, 1., -1.5, -.1, 1., -1.5])


def joint_state(msg):
  joints = [msg.motor_state[i] for i in MOTORS]
  return np.array([m.q for m in joints]), np.array([m.dq for m in joints])


def can_interpolate(q, dq):
  # Keep the 2 s ramp within the previous maximum travel rate (1.5 rad / 2 s).
  return np.max(abs(dq)) <= .5 and np.max(abs(q - STAND_Q)) <= 1.5


def confirm_start(msg, target, delay, age):
  """Recheck the latest sample after the motion service RPC."""
  try:
    keys, ly, rx = decode(msg.wireless_remote)
  except ValueError:
    return None
  if delay > .15 or not 0 <= age < .05 or keys not in (0, START) or abs(ly) >= .1 or abs(rx) >= .1:
    return None
  q, dq = joint_state(msg)
  if not can_interpolate(q, dq) or not np.all(np.abs(q - target) < .03):
    return None
  return q


class ExcessiveTilt(RuntimeError):
  """End the active session without terminating the standby node."""


class Controller:
  def __init__(self, policy, contract, *, stand_only=False, zero_speed=False):
    self.policy = policy
    self.contract = contract
    self.remote = Remote(stand_only=stand_only, zero_speed=zero_speed)
    self.stand_q = STAND_Q
    self.policy_weight = 0.
    self.pie_steps = 0
    self.settled_since = None
    self.history = ProprioHistory()
    self.action = np.zeros(12, dtype=np.float32)

  def step(self, msg, now, state_age, depth_age, depth):
    if not 0 <= state_age < .05:
      raise RuntimeError("Stale LowState")
    previous = self.remote.mode
    q, dq = joint_state(msg)
    near = np.max(abs(q - self.stand_q)) <= .35 and np.max(abs(dq)) <= .5
    if previous != "standing_up" or not near or now - self.remote.started < 2:
      self.settled_since = None
    elif self.settled_since is None:
      self.settled_since = now
    self.remote.pose_ready = self.settled_since is not None and now - self.settled_since >= .2
    cmd = self.remote.update(msg.wireless_remote, now, depth_age)
    if self.remote.mode in ("wait", "damping"):
      return None
    imu = msg.imu_state
    quat = np.asarray(imu.quaternion)
    if not .98 < np.linalg.norm(quat) < 1.02:
      raise RuntimeError("Invalid IMU")
    quat = quat / np.linalg.norm(quat)
    vertical = -projected_gravity(quat)[2]
    if vertical < np.sqrt(.5):
      angle = np.degrees(np.arccos(np.clip(vertical, -1., 1.)))
      raise ExcessiveTilt(f"Excessive tilt: {angle:.1f} deg, quaternion={quat.round(4).tolist()}")
    if not np.isfinite(np.r_[q, dq, imu.gyroscope]).all():
      raise RuntimeError("Invalid robot state")
    if self.remote.mode == "standing_up":
      if previous == "wait":
        if not can_interpolate(q, dq):
          self.remote.mode = "wait"
          self.remote.started = None
          print("START rejected: joint speed or travel", np.max(abs(dq)),
                np.max(abs(q - STAND_Q)), flush=True)
          return None
        self.initial = q.copy()
      elapsed = now - self.remote.started
      if elapsed >= 3.5:
        raise RuntimeError(f"Stand timeout: max error={np.max(abs(q-self.stand_q)):.3f} rad")
      return self.initial + min(1., elapsed / 2) * (self.stand_q - self.initial)
    if self.remote.mode == "stand":
      if np.max(abs(q - self.stand_q)) > .5:
        raise RuntimeError("Lost stand pose")
      return self.stand_q
    if previous == "stand":
      if not near:
        raise RuntimeError("Stand pose not reached")
      self.policy.reset()
      self.history.reset()
      self.action.fill(0)
    obs = proprioception(imu.gyroscope, quat, cmd, q, dq, self.action, self.contract)
    if not np.isfinite(depth).all():
      raise RuntimeError("Invalid depth")
    history = self.history.push(obs)
    hidden = self.policy.hidden
    start = time.monotonic()
    self.action = self.policy(obs, history, depth).reshape(12)
    self.inputs = start, time.monotonic(), obs, history, hidden
    if not np.isfinite(self.action).all() or not np.isfinite(self.policy.hidden).all():
      raise RuntimeError("Invalid policy output")
    # Match the training PD reference, which may exceed the joint range.
    target = self.contract.q0 + .25 * self.action
    # Start A at the last standing setpoint. Advance only on successful policy steps.
    self.policy_weight = min(1., self.pie_steps / 50)
    self.pie_steps += 1
    return self.stand_q + self.policy_weight * (target - self.stand_q)
