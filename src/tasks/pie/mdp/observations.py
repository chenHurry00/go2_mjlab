from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mjlab.managers import ManagerTermBase
from mjlab.sensor import CameraSensor, RayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def successor_valid(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Placeholder replaced by PIEPPO with the transition's nonterminal mask."""
  return torch.ones(env.num_envs, 1, device=env.device)


def _perlin_noise_2d(
  batch: int,
  height: int,
  width: int,
  cell: int,
  device: torch.device,
  dtype: torch.dtype,
) -> torch.Tensor:
  """Batched 2D gradient (Perlin) noise in ~[-1, 1], shape ``(B, 1, H, W)``."""
  rows = math.ceil(height / cell) + 2
  cols = math.ceil(width / cell) + 2
  theta = torch.rand(batch, rows, cols, device=device, dtype=dtype) * (2 * math.pi)
  gradients = torch.stack((theta.cos(), theta.sin()), dim=-1)
  ys = torch.arange(height, device=device, dtype=dtype) / cell
  xs = torch.arange(width, device=device, dtype=dtype) / cell
  y0 = ys.floor().long()
  x0 = xs.floor().long()
  fy = (ys - y0.to(dtype))[:, None].expand(height, width)
  fx = (xs - x0.to(dtype))[None, :].expand(height, width)

  def dot(dy: int, dx: int, ox: torch.Tensor, oy: torch.Tensor) -> torch.Tensor:
    grad = gradients[:, y0 + dy][:, :, x0 + dx]
    return (grad * torch.stack((ox, oy), dim=-1)).sum(dim=-1)

  n00 = dot(0, 0, fx, fy)
  n10 = dot(0, 1, fx - 1, fy)
  n01 = dot(1, 0, fx, fy - 1)
  n11 = dot(1, 1, fx - 1, fy - 1)

  def fade(t: torch.Tensor) -> torch.Tensor:
    return t * t * t * (t * (t * 6 - 15) + 10)

  u, v = fade(fx), fade(fy)
  nx0 = n00 + u * (n10 - n00)
  nx1 = n01 + u * (n11 - n01)
  noise = nx0 + v * (nx1 - nx0)
  # Gradient noise spans roughly [-1/sqrt(2), 1/sqrt(2)]; scale to ~[-1, 1].
  return (noise * math.sqrt(2.0)).unsqueeze(1)


def camera_depth(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  cutoff_distance: float = 3.0,
  min_depth: float = 0.05,
  min_valid_z: float | None = None,
  crop_left: int = 0,
  crop_right: int = 0,
  gaussian_blur: tuple[int, float] | None = None,
  resize: tuple[int, int] | None = None,
  noise_gaussian: float | None = None,
  perlin_noise: tuple[float, int] | None = None,
  random_convolution: int | None = None,
  pixel_failure_zero: float | None = None,
) -> torch.Tensor:
  """Return cropped/resized, normalized depth in ``(B, 1, H, W)`` layout.

  The optional arguments form a sim-to-real augmentation suite applied on
  metric depth, after the deterministic blur and before the final
  clamp/normalize, with independent draws per batch element and captured
  frame.  Order: gaussian noise, Perlin noise, random convolution, zero
  pixel failures.  Zero failures are lifted to ``min_depth`` by the clamp,
  so they look maximally near.  Keep everything ``None`` for clean
  playback/eval.
  """
  sensor: CameraSensor = env.scene[sensor_name]
  depth = sensor.data.depth
  assert depth is not None, f"Camera '{sensor_name}' has no depth output."
  depth = depth.permute(0, 3, 1, 2)
  if min_valid_z is not None:
    # A stereo depth camera returns no depth closer than its Min-Z, measured
    # along the optical axis.  MuJoCo-Warp depth is the distance along each
    # unit pixel ray, so scale by the ray's axial component (same pinhole
    # model as mujoco_warp compute_ray) before thresholding.  The zeroed
    # pixels then take the invalid -> cutoff fill below, as on the robot.
    height, width = depth.shape[-2:]
    half = math.tan(math.radians(sensor.cfg.fovy) / 2.0)
    rows = torch.arange(height, device=depth.device, dtype=depth.dtype)
    cols = torch.arange(width, device=depth.device, dtype=depth.dtype)
    ty = (1.0 - 2.0 * (rows + 0.5) / height) * half
    tx = (2.0 * (cols + 0.5) / width - 1.0) * half * width / height
    axial = torch.rsqrt(1.0 + ty[:, None].square() + tx[None, :].square())
    depth = torch.where(depth * axial < min_valid_z, torch.zeros_like(depth), depth)
  if crop_left < 0 or crop_right < 0:
    raise ValueError("Depth crop widths must be nonnegative.")
  if crop_left + crop_right >= depth.shape[-1]:
    raise ValueError(
      f"Depth crop ({crop_left}, {crop_right}) removes all "
      f"{depth.shape[-1]} image columns."
    )
  if crop_left or crop_right:
    crop_stop = depth.shape[-1] - crop_right if crop_right else None
    depth = depth[..., crop_left:crop_stop]
  # MuJoCo-Warp leaves a zero in the depth buffer when a ray misses.  Real
  # depth transports may represent the same condition as NaN or infinity.
  # Treat every non-positive/non-finite sample as "no obstacle in range".
  invalid = (depth <= 0.0) | ~torch.isfinite(depth)
  depth = torch.where(
    invalid,
    torch.full_like(depth, cutoff_distance),
    depth,
  )
  if resize is not None:
    if len(resize) != 2 or any(size <= 0 for size in resize):
      raise ValueError("Depth resize must contain positive height and width.")
    depth = F.interpolate(depth, size=resize, mode="bilinear", align_corners=False)
  if gaussian_blur is not None:
    kernel_size, sigma = gaussian_blur
    if kernel_size <= 0 or kernel_size % 2 == 0 or sigma <= 0.0:
      raise ValueError(
        "Gaussian blur requires an odd kernel size and positive sigma."
      )
    coords = (
      torch.arange(kernel_size, device=depth.device, dtype=depth.dtype)
      - (kernel_size - 1) / 2
    )
    kernel_1d = torch.exp(-0.5 * (coords / sigma).square())
    kernel_1d /= kernel_1d.sum()
    kernel_2d = (kernel_1d[:, None] * kernel_1d[None, :]).view(
      1, 1, kernel_size, kernel_size
    )
    padding = kernel_size // 2
    depth = F.conv2d(
      F.pad(depth, (padding,) * 4, mode="reflect"),
      kernel_2d,
    )
  # Sim-to-real augmentation suite on metric depth.  Every draw is
  # independent per batch element and per captured frame.
  if noise_gaussian is not None:
    if noise_gaussian <= 0.0:
      raise ValueError("Depth gaussian noise std must be positive.")
    depth = depth + torch.randn_like(depth) * noise_gaussian
  if perlin_noise is not None:
    perlin_amplitude, perlin_cell = perlin_noise
    if perlin_amplitude <= 0.0 or perlin_cell < 2:
      raise ValueError("Perlin noise requires a positive amplitude and cell >= 2 px.")
    depth = depth + perlin_amplitude * _perlin_noise_2d(
      depth.shape[0], depth.shape[-2], depth.shape[-1], int(perlin_cell),
      depth.device, depth.dtype,
    )
  if random_convolution is not None:
    kernel_size = int(random_convolution)
    if kernel_size <= 0 or kernel_size % 2 == 0:
      raise ValueError("Random convolution requires a positive odd kernel size.")
    batch, _, height, width = depth.shape
    # A random normalized kernel randomizes the sensor's point spread
    # function while preserving the overall metric scale.
    kernels = torch.rand(
      batch, 1, kernel_size, kernel_size, device=depth.device, dtype=depth.dtype
    )
    kernels /= kernels.sum(dim=(2, 3), keepdim=True)
    padding = kernel_size // 2
    depth = F.conv2d(
      F.pad(depth.view(1, batch, height, width), (padding,) * 4, mode="reflect"),
      kernels,
      groups=batch,
    ).view(batch, 1, height, width)
  if pixel_failure_zero is not None:
    if not 0.0 <= pixel_failure_zero < 1.0:
      raise ValueError("Zero pixel failure probability must be in [0, 1).")
    failed = torch.rand_like(depth) < pixel_failure_zero
    depth = torch.where(failed, torch.zeros_like(depth), depth)
  return depth.clamp(min=min_depth, max=cutoff_distance) / cutoff_distance


class DepthHistory(ManagerTermBase):
  """10 Hz depth frame history with an explicit per-episode delivery delay.

  A frame is captured only on a fresh camera render (``env.sense_tick`` a
  multiple of ``update_period_steps``), waits ``d`` control steps, then enters
  the history; between deliveries the newest frame is held. ``d`` is drawn
  once per env and episode from ``delivery_delay_steps``. Keeping ``d`` below
  the update period means at most one frame is in flight, so frames are
  delivered in capture order. Until the first frame of an episode arrives the
  history reads as empty space (cutoff distance); the first delivered frame
  then fills every history slot, as the undelayed history did on reset.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg
    super().__init__(env)
    self._history: torch.Tensor | None = None
    self._pending: torch.Tensor | None = None
    self._pending_due = torch.full(
      (self.num_envs,), -1, dtype=torch.long, device=self.device
    )
    self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._last_capture_tick = -1
    self._needs_reset = torch.ones(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._awaiting_first = torch.ones_like(self._needs_reset)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._needs_reset[env_ids] = True
    self._pending_due[env_ids] = -1

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    cutoff_distance: float = 3.0,
    min_depth: float = 0.05,
    min_valid_z: float | None = None,
    crop_left: int = 0,
    crop_right: int = 0,
    gaussian_blur: tuple[int, float] | None = None,
    resize: tuple[int, int] | None = None,
    noise_gaussian: float | None = None,
    perlin_noise: tuple[float, int] | None = None,
    random_convolution: int | None = None,
    pixel_failure_zero: float | None = None,
    frame_history_length: int = 2,
    update_period_steps: int = 5,
    delivery_delay_steps: tuple[int, int] = (0, 0),
  ) -> torch.Tensor:
    if frame_history_length <= 0:
      raise ValueError("Depth frame history length must be positive.")
    if update_period_steps <= 0:
      raise ValueError("Depth update period must be positive.")
    render_period = int(getattr(env.cfg, "depth_render_period_steps", 1))
    if update_period_steps % render_period != 0:
      raise ValueError(
        "Depth update period must be a multiple of the render period, "
        "otherwise captures would read stale renders."
      )
    min_delay, max_delay = (int(v) for v in delivery_delay_steps)
    if not 0 <= min_delay <= max_delay < update_period_steps:
      raise ValueError(
        "Depth delivery delay must satisfy 0 <= min <= max < update period."
      )

    # -1 only for calls made before the first sim.sense() (manager init).
    tick = int(getattr(env, "sense_tick", -1))
    capture = tick < 0 or (
      tick % update_period_steps == 0 and tick != self._last_capture_tick
    )
    frame = None
    if capture or self._history is None:
      frame = camera_depth(
        env,
        sensor_name=sensor_name,
        cutoff_distance=cutoff_distance,
        min_depth=min_depth,
        min_valid_z=min_valid_z,
        crop_left=crop_left,
        crop_right=crop_right,
        gaussian_blur=gaussian_blur,
        resize=resize,
        noise_gaussian=noise_gaussian,
        perlin_noise=perlin_noise,
        random_convolution=random_convolution,
        pixel_failure_zero=pixel_failure_zero,
      )
    if self._history is None:
      assert frame is not None
      self._history = torch.ones(
        (self.num_envs, frame_history_length, *frame.shape[1:]),
        device=self.device, dtype=frame.dtype,
      )
      self._pending = torch.ones_like(frame)
      self._needs_reset[:] = True
    assert self._pending is not None

    reset_ids = self._needs_reset.nonzero(as_tuple=False).squeeze(-1)
    if reset_ids.numel() > 0:
      # Normalized depth 1.0 == cutoff distance == no obstacle in range.
      self._history[reset_ids] = 1.0
      self._pending_due[reset_ids] = -1
      self._awaiting_first[reset_ids] = True
      self._delay[reset_ids] = torch.randint(
        min_delay, max_delay + 1, (reset_ids.numel(),), device=self.device
      )
      self._needs_reset[reset_ids] = False

    if capture and tick >= 0:
      assert frame is not None
      self._pending.copy_(frame)
      self._pending_due[:] = tick + self._delay
      self._last_capture_tick = tick

    due = (self._pending_due >= 0) & (self._pending_due <= tick)
    if bool(torch.any(due)):
      shift = due & ~self._awaiting_first
      first = due & self._awaiting_first
      self._history[shift, :-1] = self._history[shift, 1:].clone()
      self._history[shift, -1] = self._pending[shift]
      self._history[first] = self._pending[first].unsqueeze(1)
      self._pending_due[due] = -1
      self._awaiting_first[due] = False

    return self._history.reshape(self.num_envs, -1)


def foot_clearance(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...],
  max_clearance: float = 0.6,
) -> torch.Tensor:
  clearances = []
  for sensor_name in sensor_names:
    sensor: RayCastSensor = env.scene[sensor_name]
    clearance = sensor.data.pos_w[:, 2:3] - sensor.data.hit_pos_w[..., 2]
    miss = sensor.data.distances < 0
    clearance = torch.where(
      miss, torch.full_like(clearance, max_clearance), clearance
    )
    clearances.append(clearance.amin(dim=1, keepdim=True))
  return torch.cat(clearances, dim=1).clamp_(0.0, max_clearance)
