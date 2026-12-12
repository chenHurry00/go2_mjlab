"""Local, lossy operator tap and SSH stdout relay for the depth viewer."""

import fcntl
import os
import select
import socket
import struct
import sys
import time

import numpy as np

from .observation import DepthClock, DepthHistory

ADDRESS = b"\0piecam30.depth." + str(os.getuid()).encode()
HEADER = struct.Struct("<Q12sfff")
PIXELS = 2 * 60 * 86
SIZE = HEADER.size + PIXELS
RAW_SIZE = HEADER.size + PIXELS * 4


def send_depth(sock, number, mode, vx, wz, age, depth):
  try:
    header = HEADER.pack(number, mode.encode(), vx, wz, age)
    sock.sendmsg([header, depth], [], socket.MSG_DONTWAIT, ADDRESS)
  except OSError:
    pass  # No viewer or a full receive queue must never stall the operator.


def preview():
  import pyrealsense2 as rs
  from .depth import NoValidDepth, depth_processor

  with open("deploy.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.depth, 640, 360, rs.format.z16, 30)
    profile = pipe.start(cfg)
    try:
      sensor = profile.get_device().first_depth_sensor()
      intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
      process = depth_processor(intr, sensor.get_depth_scale())
      clock, history = DepthClock(), DepthHistory()
      for _ in range(90):
        pipe.wait_for_frames(1500)
      due = time.monotonic()
      while True:
        time.sleep(max(0., due - time.monotonic()))
        due = max(due + .1, time.monotonic() + .05)
        frames = pipe.poll_for_frames()
        frame = frames.get_depth_frame() if frames else None
        if not frame or frame.get_frame_timestamp_domain() != rs.timestamp_domain.global_time:
          continue
        number = frame.get_frame_number()
        age = time.time() - frame.get_timestamp() / 1000
        try:
          image = process(np.asanyarray(frame.get_data()))
        except NoValidDepth:
          continue
        if clock.accept(number, time.monotonic(), age):
          depth = history.push_new(image, number)
          yield HEADER.pack(number, b"preview", 0., 0., age) + depth.tobytes()
    finally:
      pipe.stop()


def listen():
  with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
    sock.bind(ADDRESS)
    while sys.stdin not in select.select([sock, sys.stdin], [], [])[0]:
      data = sock.recv(RAW_SIZE)
      while select.select([sock], [], [], 0)[0]:
        data = sock.recv(RAW_SIZE)
      if len(data) == RAW_SIZE:
        yield data


def display_packet(packet):
  depth = np.frombuffer(packet, "<f4", offset=HEADER.size)
  return packet[:HEADER.size] + np.rint(depth.clip(0, 1)*255).astype(np.uint8).tobytes()


if __name__ == "__main__":
  for packet in preview() if "--preview" in sys.argv else listen():
    sys.stdout.buffer.write(display_packet(packet))
    sys.stdout.buffer.flush()
    # Never queue a second image across a stalled WiFi link.
    if not select.select([sys.stdin], [], [], 6)[0] or os.read(0, 1) != b"+":
      sys.exit(75)
