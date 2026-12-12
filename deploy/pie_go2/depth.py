"""D435i depth projection and policy input preprocessing."""

import cv2
import numpy as np


class NoValidDepth(RuntimeError):
  """No usable pixel survived the camera crop and minimum range check."""


def depth_processor(intr, scale):
  if any(intr.coeffs) or (intr.width, intr.height) != (640, 360):
    raise ValueError("Expected rectified 640x360 depth")
  # Sample only the retained columns of the 106x60 virtual camera.
  focal = 30 / np.tan(np.deg2rad(56.484915760385 / 2))
  x, y = np.meshgrid((np.arange(86) - 42.5) / focal, (np.arange(60) - 29.5) / focal)
  u = np.rint(intr.fx * x + intr.ppx).astype(int)
  v = np.rint(intr.fy * y + intr.ppy).astype(int)
  covered = (u >= 0) & (u < 640) & (v >= 0) & (v < 360)
  factor = np.sqrt(1 + x*x + y*y).astype(np.float32)

  def process(frame):
    z = frame[v.clip(0, 359), u.clip(0, 639)].astype(np.float32) * scale
    valid = covered & np.isfinite(z) & (z >= 0.15)
    if not valid.any():
      raise NoValidDepth("No valid depth")
    ranges = np.where(valid, z * factor, 3.0)
    blurred = cv2.GaussianBlur(ranges, (3, 3), 1.0, borderType=cv2.BORDER_REFLECT_101)
    return blurred.clip(0.05, 3.0) / 3.0
  return process
