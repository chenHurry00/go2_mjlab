"""Nonblocking local tap. No ROS imports, disk writes or recorder commands."""

import os
import socket
import struct
import time

import numpy as np


ADDRESS = b"\0piecam30.bag." + str(os.getuid()).encode()
HEADER = struct.Struct("<cQQ")  # stream, monotonic ns, frame/step
CHUNK = 640 * 360 * 2 // 3
MODES = ("wait", "standing_up", "stand", "pie", "damping")
FIELDS = {
  "state": "tick q[12] dq[12] tau_est[12] quat_wxyz[4] gyro[3] accel[3] rpy[3] foot_force[4] remote[40] soc",
  "cycle": "step tick mode vx vy wz depth_id captured_s received_s start_s end_s weight pie_step depth_drops",
  "command": "step damping q_des[12] kp[12] kd[12]",
  "policy": "step infer_start_s infer_end_s obs[45] history[450] gru_in[128] action[12] gru_out[128]",
  "camera": "frame backend_ms arrival_ms sdk_ms",
}


class Tap:
  def __init__(self, address=ADDRESS):
    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    self.images = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    self.images.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 512 * 1024)
    self.address = address
    self.on = False
    self.drops = 0
    self.last_depth = -1

  def close(self):
    self.sock.close()
    self.images.close()

  def send(self, kind, stamp, number, *parts, images=False):
    try:
      sock = self.images if images else self.sock
      sock.sendmsg([HEADER.pack(kind, stamp, number), *parts], [], socket.MSG_DONTWAIT, self.address)
      return True
    except (FileNotFoundError, ConnectionRefusedError):
      self.on = False
    except OSError:
      self.drops += 1
    return False

  def probe(self, metadata):
    if self.send(b"M", time.monotonic_ns(), self.drops if self.on else 0, metadata):
      if not self.on:
        self.last_depth = -1
        self.drops = 0
      self.on = True

  def state(self, msg, received, motors):
    if len(msg.wireless_remote) != 40:
      self.drops += 1
      return
    imu = msg.imu_state
    joints = [msg.motor_state[i] for i in motors]
    values = (msg.tick, *(m.q for m in joints), *(m.dq for m in joints),
              *(m.tau_est for m in joints), *imu.quaternion, *imu.gyroscope,
              *imu.accelerometer, *imu.rpy, *msg.foot_force, *msg.wireless_remote, msg.bms_state.soc)
    self.send(b"S", int(received * 1e9), msg.tick, struct.pack(f"<{len(values)}d", *values))

  def raw(self, frame, backend, arrival):
    stamp, n = time.monotonic_ns(), frame.get_frame_number()
    data = memoryview(np.asanyarray(frame.get_data())).cast("B")
    info = struct.pack("<4d", n, backend, arrival, frame.get_timestamp())
    for i, kind in enumerate((b"0", b"1", b"2")):
      if not self.send(kind, stamp, n, info, data[i*CHUNK:(i+1)*CHUNK], images=True):
        break

  def command(self, cmd, motors, step):
    joints = [cmd.motor_cmd[i] for i in motors]
    self.send(b"C", time.monotonic_ns(), 0, struct.pack("<38d", step, step < 0,
              *(m.q for m in joints), *(m.kp for m in joints), *(m.kd for m in joints)))

  def cycle(self, step, msg, control, clock, depth, received, now):
    stamp = time.monotonic_ns()
    r = control.remote
    self.send(b"T", stamp, step, struct.pack("<14d", step, msg.tick if msg else -1,
              MODES.index(r.mode), r.vx, 0., r.wz, clock.number, clock.captured, received,
              now, stamp / 1e9, control.policy_weight, control.pie_steps, clock.dropped))
    if depth is not None and self.last_depth != clock.number:
      if self.send(b"D", stamp, clock.number, depth):
        self.last_depth = clock.number
    if r.mode == "pie":
      start, end, obs, hist, hidden = control.inputs
      self.send(b"P", stamp, step, struct.pack("<3d", step, start, end),
                obs, hist, hidden, control.action, control.policy.hidden)
