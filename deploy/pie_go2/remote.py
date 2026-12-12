"""Unitree wireless_remote decoding and PIE mode transitions."""

import math
import struct

START, SELECT, A = 1 << 2, 1 << 3, 1 << 8


def decode(packet):
  data = bytes(packet)
  if len(data) != 40 or not any(data):
    raise ValueError("Missing wireless remote packet")
  keys, lx, rx, ry, ly = struct.unpack_from("<Hfff4xf", data, 2)
  if not all(math.isfinite(v) and abs(v) <= 1.05 for v in (lx, rx, ry, ly)):
    raise ValueError("Invalid stick value")
  return keys, ly, rx


class Remote:
  def __init__(self, *, stand_only=False, zero_speed=False):
    self.stand_only = stand_only
    self.zero_speed = zero_speed
    self.pose_ready = True  # The RC-only monitor has no joint feedback.
    self.depth_ready = True
    self.mode = "wait"
    self.previous = None
    self.vx = self.wz = 0.0
    self.started = None
    self.recenter = False

  def standby_ready(self, packet, state_age):
    """After a disconnect or SELECT, require neutral before a fresh START."""
    try:
      keys, ly, rx = decode(packet)
    except ValueError:
      self.previous = None
      return False
    if not 0 <= state_age < .05 or keys & SELECT:
      self.previous = None
      return False
    return self.previous is not None or (not keys and abs(ly) < .1 and abs(rx) < .1)

  def update(self, packet, now, depth_age):
    keys, ly, rx = decode(packet)
    rising = 0 if self.previous is None else keys & ~self.previous
    self.previous = keys
    neutral = abs(ly) < 0.1 and abs(rx) < 0.1
    fresh = self.depth_ready and 0 <= depth_age < .2
    if keys & SELECT or (self.mode == "pie" and not 0 <= depth_age < 0.5):
      self.mode = "damping"
    elif self.mode == "wait" and rising == START and keys == START and neutral:
      self.mode = "standing_up"
      self.started = now
    elif self.mode == "standing_up" and now - self.started >= 2 and self.pose_ready:
      self.mode = "stand"
    elif (not self.stand_only and self.mode == "stand" and rising == A
          and keys == A and neutral and fresh):
      self.mode = "pie"

    if not fresh:
      self.recenter = True
    elif neutral:
      self.recenter = False
    if self.mode != "pie" or self.zero_speed or self.recenter or ly < .1:
      self.vx = self.wz = 0.0
    else:
      target = 0.3 + 0.3 * ((min(ly, 1) - 0.1) / 0.9)
      yaw = -math.copysign(0.5 * max(0, min(abs(rx), 1) - 0.1) / 0.9, rx)
      if not self.vx:
        self.vx = 0.3
      else:
        self.vx += max(-0.02, min(0.02, target - self.vx))
      self.wz += max(-0.04, min(0.04, yaw - self.wz))
    return self.vx, 0.0, self.wz


def monitor():
  import time
  from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
  from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

  ChannelFactoryInitialize(0, "enP8p1s0")
  sub = ChannelSubscriber("rt/lowstate", LowState_)
  latest = None

  def receive(msg):
    nonlocal latest
    if latest is None or latest[1].tick != msg.tick:
      latest = time.monotonic(), msg

  sub.Init(receive, 1)
  remote = Remote()
  previous = None
  try:
    while True:
      time.sleep(.02)
      now = time.monotonic()
      try:
        if latest is None or now - latest[0] > .05:
          raise ValueError("No fresh LowState")
        data = latest[1].wireless_remote
        keys, ly, rx = decode(data)
        vx, _, wz = remote.update(data, now, 0.)
        line = (f"PREVIEW {remote.mode} keys={keys:#06x} ly={ly:+.2f} rx={rx:+.2f} "
                f"vx={vx:.2f} wz={wz:+.2f}")
      except ValueError as exc:
        remote = Remote()
        line = str(exc)
      if line != previous:
        print(line, flush=True)
        previous = line
      if remote.mode == "damping":
        return
  finally:
    sub.Close()


if __name__ == "__main__":
  monitor()
