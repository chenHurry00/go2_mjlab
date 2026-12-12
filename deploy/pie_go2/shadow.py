"""PIECAM30_11000: bounded, subscriber-only Go2 inference. No actuator API."""

import argparse
import json
import time

import numpy as np
import pyrealsense2 as rs
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

from .controller import MOTORS
from .depth import depth_processor
from .observation import DepthHistory, ProprioHistory, proprioception
from .policy import load_policy


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--endurance", action="store_true")
  args = parser.parse_args()
  policy, contract = load_policy()
  history, depths = ProprioHistory(), DepthHistory()
  action = np.zeros(12, np.float32)
  latest = None
  intervals = []
  gaps = []
  last_frame = None

  def capture(frame):
    nonlocal last_frame
    now = time.monotonic()
    if last_frame is not None:
      gaps.append(now - last_frame)
    last_frame = now
    queue.enqueue(frame)

  def receive(msg):
    nonlocal latest
    if latest is None or msg.tick != latest[1].tick:
      now = time.monotonic()
      if latest is not None:
        intervals.append(now - latest[0])
      latest = now, msg

  ChannelFactoryInitialize(0, "enP8p1s0")
  sub = ChannelSubscriber("rt/lowstate", LowState_)
  sub.Init(receive, 1)
  pipe, cfg = rs.pipeline(), rs.config()
  cfg.enable_stream(rs.stream.depth, 640, 360, rs.format.z16, 30)
  queue = rs.frame_queue(1)
  profile = pipe.start(cfg, capture)
  try:
    device = profile.get_device()
    if "D435I" not in device.get_info(rs.camera_info.name).upper():
      raise RuntimeError("Unexpected camera")
    sensor = device.first_depth_sensor()
    intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    process = depth_processor(intr, sensor.get_depth_scale())
    for _ in range(90):
      frames = queue.wait_for_frame(1500).as_frameset()
    gaps.clear()
    intervals.clear()
    rows = []
    start = time.monotonic()
    number = -1
    for step in range(90000 if args.endurance else 500):
      due = start + step * 0.02
      time.sleep(max(0, due - time.monotonic()))
      if step % 5 == 0:
        if step:
          frames = queue.poll_for_frame()
          if not frames:
            raise RuntimeError("No fresh depth at scheduled update")
          frames = frames.as_frameset()
        frame = frames.get_depth_frame()
        if frame.get_frame_timestamp_domain() != rs.timestamp_domain.global_time:
          raise RuntimeError("Depth clock not synchronized")
        if frame.get_frame_number() <= number:
          raise RuntimeError("Repeated depth frame")
        number = frame.get_frame_number()
        captured = time.monotonic() - (time.time() - frame.get_timestamp() / 1000)
        depth = depths.push_new(process(np.asanyarray(frame.get_data())), number)
      if latest is None:
        raise RuntimeError("No LowState")
      received, msg = latest
      now = time.monotonic()
      if now - received > 0.05 or not 0 <= now - captured < 0.2:
        raise RuntimeError(f"Invalid age: state={now-received}, depth={now-captured}")
      imu = msg.imu_state
      if not 0.98 < np.linalg.norm(imu.quaternion) < 1.02:
        raise RuntimeError("Invalid IMU")
      motors = [msg.motor_state[i] for i in MOTORS]
      obs = proprioception(imu.gyroscope, imu.quaternion, [0, 0, 0],
                           [m.q for m in motors], [m.dq for m in motors], action, contract)
      if not np.isfinite(obs).all():
        raise RuntimeError("Invalid observation")
      before = time.monotonic()
      action = policy(obs, history.push(obs), depth).reshape(12)
      end = time.monotonic()
      if not np.isfinite(action).all() or not np.isfinite(policy.hidden).all():
        raise RuntimeError("Invalid inference")
      rows.append((end-before, end-due, end-received, end-captured))
    metrics = np.array(rows) * 1000
    print(json.dumps(dict(steps=len(rows), updates=len(rows[::5]),
                          percentiles=[50, 95, 99, 100],
                          depth_gap_ms=np.percentile(np.array(gaps)*1000, [50,95,99,100]).tolist(),
                          state_gap_ms=np.percentile(np.array(intervals)*1000, [50,95,99,100]).tolist(),
                          timing_ms=np.percentile(metrics, [50,95,99,100], axis=0).T.tolist(),
                          usb=device.get_info(rs.camera_info.usb_type_descriptor),
                          p99_max_ms=dict(zip(["inference", "cycle", "state_age", "depth_age"],
                                              np.percentile(metrics, [99, 100], axis=0).T.tolist())),
                          over_20ms_steps=np.flatnonzero(metrics[:, 1] > 20).tolist())))
    if args.endurance and (max(gaps) >= 0.1 or np.percentile(metrics[:, 0], 99) >= 8
                           or np.percentile(metrics[:, 1], 99) >= 25 or np.median(metrics[:, 1]) > 20.5):
      raise SystemExit(1)
  finally:
    pipe.stop()
    sub.Close()


if __name__ == "__main__":
  main()
