"""Onboard operator preview; only --motors creates a LowCmd publisher."""

import argparse
import fcntl
import json
from pathlib import Path
import signal
import socket
import time

import numpy as np
import pyrealsense2 as rs
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

from .controller import Controller, ExcessiveTilt, KD, KP, MOTORS, can_interpolate, confirm_start, joint_state
from .depth import NoValidDepth, depth_processor
from .depth_stream import send_depth
from .observation import DepthClock, DepthHistory, backend_age
from .remote import SELECT, START, decode
from .policy import MODEL_SHA, load_policy
from .telemetry import Tap


def require_idle(client):
  code, mode = client.CheckMode()
  if code or not isinstance(mode, dict) or mode.get("name") != "":
    raise RuntimeError(f"Motion service not confirmed idle: {code}, {mode}")


class Output:
  def __init__(self, recorder):
    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    self.recorder = recorder
    self.cmd = unitree_go_msg_dds__LowCmd_()
    self.cmd.head[0], self.cmd.head[1] = 0xFE, 0xEF
    self.cmd.level_flag = 0xFF
    self.crc = CRC()
    self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    self.pub.Init()

  def write(self, target, *, policy_weight=0., step=-1):
    for j, i in enumerate(MOTORS):
      motor = self.cmd.motor_cmd[i]
      motor.mode = 0x0A
      motor.dq = motor.tau = 0.
      motor.q = 0. if target is None else float(target[j])
      motor.kp = 0. if target is None else float(40. + policy_weight * (KP[j] - 40.))
      motor.kd = 8. if target is None else float(.6 + policy_weight * (KD[j] - .6))
    self.cmd.crc = self.crc.Crc(self.cmd)
    if not self.pub.Write(self.cmd):
      raise RuntimeError("LowCmd write failed")
    if self.recorder.on:
      self.recorder.command(self.cmd, MOTORS, step)

  def damp(self):
    sent = 0
    for _ in range(20):
      try:
        self.write(None)
        sent += 1
      except Exception as exc:
        print("Damping write failed:", exc, flush=True)
      time.sleep(.02)
    if sent != 20:
      raise RuntimeError(f"Incomplete damping sequence: damping_writes={sent}")
    return sent


def run(motors, *, stand_only=True, zero_speed=False):
  policy, contract = load_policy()

  def new_session():
    controller = Controller(policy, contract, stand_only=stand_only, zero_speed=zero_speed)
    controller.remote.depth_ready = False
    return controller

  control = new_session()
  depths = DepthHistory()
  clock = DepthClock()
  tap = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
  recorder = Tap()
  last_sent = -1
  depth = None
  output = latest = None
  active = False
  stopped = None

  def receive(msg):
    nonlocal latest, stopped
    packet = bytes(msg.wireless_remote)
    if len(packet) == 40 and packet[2] & SELECT:
      stopped = "SELECT"
    elif not stopped and (len(packet) != 40 or not any(packet)):
      stopped = "remote lost"
    if latest is None or latest[1].tick != msg.tick:
      latest = time.monotonic(), msg
      if recorder.on:
        recorder.state(msg, latest[0], MOTORS)

  ChannelFactoryInitialize(0, "enP8p1s0")
  if motors:
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    client = MotionSwitcherClient()
    client.SetTimeout(2.)
    client.Init()
    require_idle(client)
    # SDK writer discovery sleeps 200 ms, longer than the 150 ms START deadline.
    output = Output(recorder)
  sub = ChannelSubscriber("rt/lowstate", LowState_)
  sub.Init(receive, 1)
  pipe, cfg = rs.pipeline(), rs.config()
  cfg.enable_stream(rs.stream.depth, 640, 360, rs.format.z16, 30)
  profile = pipe.start(cfg)
  try:
    device = profile.get_device()
    if "D435I" not in device.get_info(rs.camera_info.name).upper():
      raise RuntimeError("Unexpected camera")
    intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    scale = device.first_depth_sensor().get_depth_scale()
    process = depth_processor(intr, scale)
    metadata = json.dumps(dict(model_sha256=MODEL_SHA, motors=motors, motor_indices=MOTORS,
                               q0=contract.q0.tolist(), depth_scale=scale,
                               fx=intr.fx, fy=intr.fy, ppx=intr.ppx, ppy=intr.ppy)).encode()
    for _ in range(90):
      frames = pipe.wait_for_frames(1500)
    action = "disabled" if stand_only else ("PIE ZERO SPEED" if zero_speed else "PIE 0.3-0.6 m/s, yaw +/-0.5 rad/s")
    print("WAIT FOR LOCAL START" if motors else "PREVIEW ONLY", "START: stand,",
          "SELECT: damping to standby," if motors else "SELECT: exit,",
          "A:", action)
    due = time.monotonic()
    step, overruns = 0, 0
    standby_status = None
    while True:
      time.sleep(max(0., due - time.monotonic()))
      if stopped:
        if not motors:
          break
        reason, stopped = stopped, None
        if active or control.remote.mode != "wait":
          sent = output.damp() if active else 0
          print(f"stop={reason} SELECT_observed={reason == 'SELECT'} mode={control.remote.mode} "
                f"active={active} damping_writes={sent}", flush=True)
          active = False
          control = new_session()
          standby_status = None
          due, overruns = time.monotonic(), 0
        control.remote.previous = None
      if step % 25 == 0:
        recorder.probe(metadata)
      # Keep the latest frame for the unchanged 10 Hz policy sampling schedule.
      if step and (recorder.on or step % 5 == 0):
        fresh = pipe.poll_for_frames()
        if fresh:
          frames = fresh
      if frames:
        frame = frames.get_depth_frame()
        number, backend, arrival = -1, 0, 0
        meta = rs.frame_metadata_value
        if (frame and frame.supports_frame_metadata(meta.backend_timestamp)
            and frame.supports_frame_metadata(meta.time_of_arrival)):
          number = frame.get_frame_number()
          backend = frame.get_frame_metadata(meta.backend_timestamp)
          arrival = frame.get_frame_metadata(meta.time_of_arrival)
        if frame and recorder.on:
          recorder.raw(frame, backend, arrival)
        frames = None
      if step % 5 == 0:
        age = backend_age(time.time(), backend, arrival)
        sample = time.monotonic()
        if control.remote.mode == "pie" and sample - clock.captured >= .5:
          stopped = stopped or "depth timeout"
          continue
        # Never refresh the watchdog or history with an all-invalid image.
        if number > clock.number and 0 <= age < .2:
          try:
            image = process(np.asanyarray(frame.get_data()))
          except NoValidDepth:
            if clock.consecutive or not clock.dropped:
              print("No valid depth: dropping frame", number)
            age = float("inf")
        if clock.accept(number, sample, age):
          depth = depths.push_new(image, number)
        elif clock.dropped == 1 or control.remote.depth_ready:
          print(f"Depth dropped: frame={number} age={age:.3f}s total={clock.dropped}")
        ready = clock.consecutive >= 2
        if ready != control.remote.depth_ready:
          print("Depth ready" if ready else "Depth not ready", "dropped", clock.dropped)
        control.remote.depth_ready = ready
      captured = clock.captured
      received, msg = latest or (0., None)
      now = time.monotonic()
      previous = control.remote.mode
      previous_cmd = control.remote.vx, control.remote.wz
      ready = True
      if motors and previous == "wait":
        packet = msg.wireless_remote if msg is not None else b""
        ready = control.remote.standby_ready(packet, now - received)
        status = "wait" if ready else "wait_rc"
        if ready and not can_interpolate(*joint_state(msg)):
          status = "wait_pose"
        if status != standby_status:
          print("STANDBY", status, "active=False", flush=True)
          standby_status = status
        if (ready and bytes(packet)[2] & START and not (control.remote.previous or 0) & START):
          print(f"START received: {status} depth_age={now-captured:.3f}s controls={decode(packet)}")
      if stopped and previous != "wait":
        continue
      try:
        target = control.step(msg, now, now - received, now - captured, depth) if ready else None
      except ExcessiveTilt as exc:
        if not motors:
          raise
        # Reuse the SELECT path: no more targets, damp, then require a fresh START.
        stopped = stopped or str(exc)
        continue
      mode = control.remote.mode
      if stopped and mode != "wait":
        continue
      if mode == "damping":
        stopped = "depth timeout"
        continue
      starting = motors and previous == "wait" and mode == "standing_up"
      if starting:
        # Recheck ownership and state on the local START edge before enabling writes.
        require_idle(client)
        if stopped:
          continue
        received, msg = latest
        due = time.monotonic()
        q = confirm_start(msg, target, due - now, due - received)
        if q is None:
          stopped = f"START cancelled: rpc={due-now:.3f}s state={due-received:.3f}s"
          continue
        control.initial = target = q
        control.remote.started = now = due
      if previous != mode or (not motors and step % 10 == 0):
        print(mode, "vx", round(control.remote.vx, 3), "wz", round(control.remote.wz, 3))
      if mode == "standing_up" and (previous == "wait" or step % 10 == 0):
        print("rise", round(now - control.remote.started, 3), "target", target.round(3).tolist(),
              "q", [round(msg.motor_state[i].q, 3) for i in MOTORS],
              "tau_est", [round(msg.motor_state[i].tau_est, 2) for i in MOTORS],
              "foot_force", list(msg.foot_force))
      end = time.monotonic()
      overruns = overruns + 1 if end - due > .03 else 0
      if mode == "pie" and end - captured >= .5:
        stopped = stopped or "depth timeout"
        continue
      if mode != "wait" and (end - received >= .05 or overruns >= 5):
        raise RuntimeError("Control deadline or sensor timeout")
      if (starting or active) and target is not None and not stopped:
        active = True
        output.write(target, policy_weight=control.policy_weight, step=step)
      if recorder.on:
        recorder.cycle(step, msg, control, clock, depth, received, now)
      if clock.number != last_sent:
        display = standby_status if motors and mode == "wait" else mode
        send_depth(tap, clock.number, display, control.remote.vx, control.remote.wz, now - captured, depth)
        last_sent = clock.number
      if mode == "pie" and (control.pie_steps == 1
                            or previous_cmd != (control.remote.vx, control.remote.wz)):
        print("PIE step", control.pie_steps, "weight", control.policy_weight,
              "cmd", control.remote.vx, control.remote.wz, "rpy", list(msg.imu_state.rpy),
              "depth_age", round(end - captured, 3))
      step += 1
      due = max(due + .02, end)
  finally:
    sent = 0
    try:
      if output and active:
        sent = output.damp()
    finally:
      print(f"SELECT_observed={stopped == 'SELECT'} mode={control.remote.mode} "
            f"active={active} damping_writes={sent}", flush=True)
      tap.close()
      recorder.close()
      pipe.stop()
      sub.Close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(allow_abbrev=False)
  parser.add_argument("--motors", action="store_true")
  modes = parser.add_mutually_exclusive_group()
  modes.add_argument("--allow-pie", action="store_true", help="Enable PIE and joystick commands")
  modes.add_argument("--zero-speed", action="store_true", help="Enable PIE with velocity locked at zero")
  args = parser.parse_args()
  signal.signal(signal.SIGTERM, signal.default_int_handler)
  signal.signal(signal.SIGHUP, signal.default_int_handler)
  with (Path(__file__).resolve().parents[1] / "deploy.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run(args.motors, stand_only=not (args.allow_pie or args.zero_speed), zero_speed=args.zero_speed)
