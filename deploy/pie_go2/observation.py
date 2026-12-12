"""Unscaled proprioception and the training policy's temporal layouts."""

import numpy as np


TERM_DIMS = (3, 3, 3, 12, 12, 12)


def projected_gravity(quaternion_wxyz):
  w, x, y, z = np.asarray(quaternion_wxyz, dtype=np.float32)
  return np.array((-2 * (x * z - w * y), -2 * (y * z + w * x),
                   -(1 - 2 * (x * x + y * y))), dtype=np.float32)


def proprioception(gyro, quaternion_wxyz, command, q, dq, last_action, contract):
  return np.concatenate((
    np.asarray(gyro, dtype=np.float32), projected_gravity(quaternion_wxyz),
    np.asarray(command, dtype=np.float32), np.asarray(q, dtype=np.float32) - contract.q0,
    np.asarray(dq, dtype=np.float32), np.asarray(last_action, dtype=np.float32),
  )).astype(np.float32, copy=False)


class ProprioHistory:
  def __init__(self):
    self.frames = None

  def reset(self):
    self.frames = None

  def push(self, proprio):
    proprio = np.asarray(proprio, dtype=np.float32)
    if self.frames is None:
      self.frames = np.repeat(proprio[None], 10, axis=0)
    else:
      self.frames[:-1] = self.frames[1:]
      self.frames[-1] = proprio
    terms = np.split(self.frames, np.cumsum(TERM_DIMS)[:-1], axis=1)
    return np.concatenate([term.reshape(-1) for term in terms])


def backend_age(now, backend_ms, arrival_ms):
  """Jetson D435i backend and arrival stamps are both host epoch milliseconds."""
  if not 0 < backend_ms <= arrival_ms <= now * 1000:
    return float("inf")
  # Allow for exposure before USB transfer and millisecond timestamp quantization.
  return now - backend_ms / 1000 + .010


class DepthClock:
  """Only accepted camera samples can refresh the monotonic watchdog."""
  def __init__(self):
    self.captured = -float("inf")
    self.number = -1
    self.consecutive = 0
    self.dropped = 0

  def accept(self, number, now, age):
    captured = now - age
    if not (0 <= age < .2 and number > self.number and captured > self.captured):
      self.consecutive = 0
      self.dropped += 1
      return False
    self.consecutive = 1 if captured - self.captured >= .2 else self.consecutive + 1
    self.captured, self.number = captured, number
    return True


class DepthHistory:
  def __init__(self):
    self.frames = None
    self.last_frame_id = -1

  def push_new(self, frame, frame_id):
    """Keep two distinct camera samples, oldest first."""
    if frame_id > self.last_frame_id:
      frame = np.asarray(frame, dtype=np.float32).reshape(60, 86)
      previous = frame if self.frames is None else self.frames[1]
      self.frames = np.stack((previous, frame))
      self.last_frame_id = frame_id
    return self.frames
