"""Write the onboard PIE tap to a ROS 2 Humble bag without DDS discovery."""

from array import array
from collections import Counter
import json
from pathlib import Path
import shutil
import signal
import socket
import sys
import time

import numpy as np
import rosbag2_py as bag
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, String

from .telemetry import ADDRESS, CHUNK, FIELDS, HEADER, MODES


def vector(data):
  return Float64MultiArray(data=array("d", data))


def image(stamp, data, width, height, encoding):
  msg = Image(width=width, height=height, encoding=encoding, step=len(data)//height,
              data=array("B", data))
  msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
  msg.header.frame_id = "depth_optical_frame"
  return msg


class Recorder:
  def __init__(self, path):
    self.path = path
    self.offset = time.time_ns() - time.monotonic_ns()
    self.counts = Counter()
    self.parts = []
    self.frame = None
    self.last_frame = None
    self.gaps = self.drops = 0
    self.writer = bag.SequentialWriter()
    self.writer.open(bag.StorageOptions(uri=str(path), storage_id="sqlite3",
                                        max_cache_size=16*1024**2, max_bagfile_size=2*1024**3),
                     bag.ConverterOptions("", ""))
    for name, typ in [(key, "std_msgs/msg/Float64MultiArray") for key in FIELDS] + [
        ("raw", "sensor_msgs/msg/Image"), ("depth", "sensor_msgs/msg/Image"),
        ("meta", "std_msgs/msg/String")]:
      self.writer.create_topic(bag.TopicMetadata(name="/pie/"+name, type=typ, serialization_format="cdr"))

  def write(self, key, stamp, msg):
    self.writer.write("/pie/"+key, serialize_message(msg), stamp)
    self.counts[key] += 1

  def accept(self, packet):
    kind, stamp, number = HEADER.unpack_from(packet)
    stamp += self.offset
    data = packet[HEADER.size:]
    if kind == b"M":
      self.drops = number
      meta = dict(json.loads(data), fields=FIELDS, modes=MODES, epoch_offset_ns=self.offset,
                  session=self.path.name, send_drops=number)
      self.write("meta", stamp, String(data=json.dumps(meta)))
    elif kind in (b"0", b"1", b"2"):
      if kind == b"0":
        self.parts = []
        self.frame = number
      if len(self.parts) != int(kind) or self.frame != number or len(data) != CHUNK + 32:
        return
      self.parts.append(data[32:])
      if kind == b"2":
        if self.last_frame is not None:
          self.gaps += max(0, number - self.last_frame - 1)
        self.last_frame = number
        self.write("camera", stamp, vector(data[:32]))
        self.write("raw", stamp, image(stamp, b"".join(self.parts), 640, 360, "16UC1"))
        self.parts = []
    elif kind == b"D":
      self.write("depth", stamp, image(stamp, data, 86, 120, "32FC1"))
    elif kind == b"P":
      values = array("d", data[:24])
      values.frombytes(np.frombuffer(data, "<f4", offset=24).astype("<f8").tobytes())
      self.write("policy", stamp, Float64MultiArray(data=values))
    else:
      key = {b"T": "cycle", b"S": "state", b"C": "command"}[kind]
      self.write(key, stamp, vector(data))

  def report(self, elapsed):
    size = sum(p.stat().st_size for p in self.path.glob("*.db3"))
    print(f"{elapsed:.1f}s {size/1e6:.1f}MB drops={self.drops} frame_gaps={self.gaps}", dict(self.counts))


def main(path, seconds):
  running = True

  def stop(*_):
    nonlocal running
    running = False

  signal.signal(signal.SIGINT, stop)
  signal.signal(signal.SIGTERM, stop)
  for msg in (String(), Float64MultiArray(), Image()):
    serialize_message(msg)
  with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
    recorder = Recorder(path)
    start = time.monotonic()
    deadline = None
    try:
      sock.bind(ADDRESS)
      sock.settimeout(3)
      while running:
        if deadline is not None:
          remaining = deadline - time.monotonic()
          if remaining <= 0:
            break
          if remaining < 3:
            sock.settimeout(remaining)
        try:
          packet = sock.recv(HEADER.size + CHUNK + 32)
        except socket.timeout:
          if not running or (deadline is not None and time.monotonic() >= deadline):
            break
          raise SystemExit("No data from PIE for 3 seconds")
        if deadline is None:
          if packet[:1] != b"M":
            continue
          start = time.monotonic()
          deadline = start + seconds
          report_at = start + 2
        recorder.accept(packet)
        if packet[:1] == b"M" and recorder.counts["meta"] == 1:
          print("RECORDING", path, f"duration={seconds}s")
        now = time.monotonic()
        if now >= report_at:
          recorder.report(now - start)
          report_at = now + 2
          if shutil.disk_usage(path).free < 1024**3:
            raise SystemExit("Less than 1 GiB free")
    finally:
      sock.close()
      recorder.writer.close()
      recorder.report(time.monotonic() - start)
    print("SAVED", path)


if __name__ == "__main__":
  main(Path(sys.argv[1]), int(sys.argv[2]))
