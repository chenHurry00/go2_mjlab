import socket
import struct
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from pie_go2.controller import Controller, ExcessiveTilt, LIMITS, MOTORS, STAND_Q, can_interpolate, confirm_start
from pie_go2.observation import DepthClock, DepthHistory, backend_age
from pie_go2.remote import A, SELECT, START, Remote
from pie_go2.telemetry import HEADER, Tap

PRONE = np.tile([0., 1.23, -2.8], 4)


def packet(keys=0, ly=0., rx=0.):
  return struct.pack("<2sH5f16x", b"\xfe\xef", keys, 1., rx, -1., 0., ly)


class TelemetryTests(unittest.TestCase):
  def test_bad_remote_length_does_not_shift_state_fields(self):
    tap = Tap()
    self.addCleanup(tap.close)
    tap.state(SimpleNamespace(wireless_remote=b""), 1., MOTORS)
    self.assertEqual(tap.drops, 1)

  def test_record_policy_step_and_disconnect(self):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
      receiver.bind(b"")
      receiver.settimeout(1)
      tap = Tap(receiver.getsockname())
      self.addCleanup(tap.close)
      tap.probe(b"{}")
      self.assertTrue(tap.on)
      self.assertEqual(receiver.recv(100)[:1], b"M")
      clock = DepthClock()
      clock.accept(32, 10., .02)
      obs, history, hidden, action, out = np.split(np.arange(763, dtype=np.float32),
                                                   [45, 495, 623, 635])
      control = SimpleNamespace(remote=SimpleNamespace(mode="pie", vx=.3, wz=.1),
                                inputs=(10., 10.005, obs, history, hidden),
                                policy=SimpleNamespace(hidden=out), action=action,
                                pie_steps=1, policy_weight=0.)
      depth = np.ones((2, 60, 86), np.float32)
      tap.cycle(5, SimpleNamespace(tick=123), control, clock, depth, 9.99, 10.)
      cycle, image, policy = [receiver.recv(65536) for _ in range(3)]
      stamp = HEADER.unpack_from(cycle)[1]
      self.assertEqual(HEADER.unpack_from(image), (b"D", stamp, 32))
      self.assertEqual(image[HEADER.size:], depth.tobytes())
      self.assertEqual(HEADER.unpack_from(policy), (b"P", stamp, 5))
      self.assertEqual(struct.unpack_from("<3d", policy, HEADER.size), (5, 10., 10.005))
      np.testing.assert_array_equal(np.frombuffer(policy, "<f4", offset=HEADER.size+24), np.arange(763))
    tap.probe(b"{}")
    self.assertFalse(tap.on)


class OperatorTests(unittest.TestCase):
  @unittest.skipUnless(find_spec("cv2"), "requires OpenCV")
  def test_depth_recovers_after_invalid_image(self):
    from pie_go2.depth import NoValidDepth, depth_processor

    intr = SimpleNamespace(width=640, height=360, coeffs=[0]*5, fx=320, fy=320, ppx=320, ppy=180)
    process = depth_processor(intr, .001)
    raw = np.zeros((360, 640), np.uint16)
    with self.assertRaises(NoValidDepth):
      process(raw)
    raw.fill(1500)
    depth = process(raw)
    self.assertEqual(depth.shape, (60, 86))
    self.assertEqual(depth.dtype, np.float32)
    self.assertAlmostEqual(depth[30, 43], .5, places=3)
    raw.fill(4000)
    np.testing.assert_array_equal(process(raw), 1.)

  def test_start_recheck_requires_fresh_neutral_state(self):
    m = SimpleNamespace(motor_state=[SimpleNamespace(q=v, dq=0.) for v in PRONE])
    for data, delay, age in [(packet(), .16, .01), (packet(), .02, .06),
                             (packet(SELECT), .02, .01), (b"", .02, .01),
                             (packet(START, 1.), .02, .01)]:
      m.wireless_remote = data
      self.assertIsNone(confirm_start(m, PRONE, delay, age))
    m.wireless_remote = packet(START)
    self.assertIsNone(confirm_start(m, PRONE + .04, .02, .01))
    np.testing.assert_array_equal(confirm_start(m, PRONE, .02, .01), PRONE)

  def test_depth_history_only_advances_on_new_frame(self):
    history = DepthHistory()
    first = np.ones((60, 86), np.float32)
    initial = history.push_new(first, 3)
    history.push_new(first * 2, 4)
    for number in (3, 4):
      np.testing.assert_array_equal(history.push_new(first * 3, number), [first, first * 2])
    np.testing.assert_array_equal(initial, [first, first])

  def test_restart_after_damping(self):
    q = np.array([-.167, 1.287, -2.802, -.167, 1.234, -2.798,
                  .126, 1.278, -2.818, -.381, 1.283, -2.814])
    dq = np.zeros(12)
    c = Controller(None, None)
    m = SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0], gyroscope=[0]*3),
                        motor_state=[SimpleNamespace(q=0., dq=0.) for _ in MOTORS])
    for j, i in enumerate(MOTORS):
      m.motor_state[i].q = q[j]
    for key in (SELECT, START):
      self.assertFalse(c.remote.standby_ready(packet(key), .002))
    m.wireless_remote = packet()
    self.assertIsNone(c.step(m, 0., .002, .04, None))
    m.wireless_remote = packet(START)
    np.testing.assert_allclose(c.step(m, .1, .002, .04, None), q)
    np.testing.assert_allclose(c.step(m, 1.1, .002, .04, None), (q + STAND_Q)/2)
    self.assertFalse(can_interpolate(q, dq + .6))
    self.assertFalse(can_interpolate(STAND_Q + 1.51, dq))

  def test_interpolation_from_measured_reboot_angles(self):
    raw = [-.206, 1.173, -2.703, .116, 1.221, -2.739,
           -.707, 1.346, -2.572, .700, 1.336, -2.536]
    m = SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0], gyroscope=[0]*3),
                        motor_state=[SimpleNamespace(q=v, dq=0.) for v in raw],
                        wireless_remote=packet())
    c = Controller(None, None)
    c.step(m, 0., .002, .04, None)
    start = np.array(raw)[list(MOTORS)]
    for i in range(101):
      m.wireless_remote = packet(START if i == 0 else 0)
      target = c.step(m, .1 + i*.02, .002, .04, None)
      np.testing.assert_allclose(target, start + (STAND_Q - start) * (i/100))
      for j, idx in enumerate(MOTORS):
        m.motor_state[idx].q = target[j]

  def test_backend_age(self):
    self.assertAlmostEqual(backend_age(10., 9974, 9999), .036)
    clock = DepthClock()
    self.assertTrue(clock.accept(1, 1., backend_age(10., 9974, 9999)))
    for backend, arrival in [(0, 9999), (10001, 10002), (9999, 9998), (9700, 9999)]:
      self.assertFalse(clock.accept(2, 1.5, backend_age(10., backend, arrival)))
    self.assertAlmostEqual(clock.captured, .964)

  def test_standby_reconnect(self):
    for data, age in [(bytes(40), .01), (packet(SELECT), .01), (packet(), .06)]:
      r = Remote()
      r.update(packet(), 0, .04)
      self.assertFalse(r.standby_ready(data, age))
      self.assertFalse(r.standby_ready(packet(START), .01))
      self.assertFalse(r.standby_ready(packet(0, 1), .01))
      self.assertTrue(r.standby_ready(packet(), .01))
      r.update(packet(), 1, .04)
      self.assertTrue(r.standby_ready(packet(START), .01))
      r.update(packet(START), 1.1, .04)
      self.assertEqual(r.mode, "standing_up")

  def test_continuous_turning(self):
    zero = (0., 0., 0.)
    for stop, age in [(packet(), .04), (packet(0, -1), .04),
                      (packet(0, 0, 1), .04), (packet(0, 1), .2), (packet(SELECT, 1), .04)]:
      r = Remote()
      r.mode = "stand"
      r.update(packet(), 0, .04)
      self.assertEqual(r.update(packet(A), .1, .04), zero)
      self.assertEqual(r.mode, "pie")
      r.update(packet(), 1.5, .04)
      self.assertEqual(r.update(packet(0, 1), 2, .04), (.3, 0., 0.))
      for i in range(1, 251):
        cmd = r.update(packet(0, 1, -1 if i <= 125 else 1), 2 + i * .02, .04)
        self.assertAlmostEqual(cmd[0], min(.3 + .02 * i, .6))
        self.assertEqual(cmd[1], 0.)
        self.assertAlmostEqual(cmd[2], min(.5, .04*i) if i <= 125 else max(-.5, .5-.04*(i-125)))
      self.assertEqual(r.update(stop, 7.02, age), zero)
      if age < .2 and r.mode == "pie":
        self.assertEqual(r.update(packet(0, 1), 7.04, .04), (.3, 0., 0.))
      else:
        self.assertEqual(r.update(packet(0, 1), 7.04, .04), zero)
      if r.mode != "damping":
        r.update(packet(), 7.06, .04)
        for i in range(1, 16):
          cmd = r.update(packet(0, .55), 7.06 + i * .02, .04)
        self.assertAlmostEqual(cmd[0], .45)

  def test_depth_clock(self):
    clock = DepthClock()
    self.assertFalse(clock.accept(1, 1., -.021))
    self.assertEqual(clock.captured, -float("inf"))
    self.assertTrue(clock.accept(2, 1.1, .04))
    self.assertTrue(clock.accept(3, 1.2, .04))
    self.assertEqual(clock.consecutive, 2)
    for number, age in [(4, -.021), (3, .04), (4, .16), (4, .2), (4, float("nan"))]:
      self.assertFalse(clock.accept(number, 1.3, age))
      self.assertAlmostEqual(clock.captured, 1.16)
      self.assertEqual(clock.consecutive, 0)
    self.assertTrue(clock.accept(5, 1.4, .04))
    self.assertEqual(clock.consecutive, 1)

  def test_depth_recovery(self):
    r = Remote()
    r.depth_ready = False
    r.update(packet(), 0, float("inf"))
    r.update(packet(START), .1, float("inf"))
    self.assertEqual(r.mode, "standing_up")
    r.update(packet(), 2.5, float("inf"))
    r.update(packet(A), 2.6, float("inf"))
    self.assertEqual(r.mode, "stand")
    r.depth_ready = True
    r.update(packet(A), 2.7, .04)
    self.assertEqual(r.mode, "stand")
    r.update(packet(), 2.8, .04)
    r.update(packet(A), 2.9, .04)
    self.assertEqual(r.mode, "pie")
    r.update(packet(), 3., .5)
    self.assertEqual(r.mode, "damping")
    r = Remote()
    r.update(packet(SELECT), 0, float("inf"))
    self.assertEqual(r.mode, "damping")

  def test_stand_only(self):
    r = Remote(stand_only=True)
    for t, keys in [(0, 0), (.1, START), (2.2, 0), (2.3, A)]:
      r.update(packet(keys), t, .04)
    self.assertEqual(r.mode, "stand")
    self.assertEqual(r.update(packet(0, 1, -1), 2.4, .04), (0, 0, 0))
    self.assertEqual(r.mode, "stand")
    r.update(packet(SELECT), 2.5, .04)
    self.assertEqual(r.mode, "damping")

  def test_interlocks(self):
    r = Remote()
    for keys in (START, START, 0, A, START | A):
      r.update(packet(keys), 0, 0)
    self.assertEqual(r.mode, "wait")
    r.update(packet(), 0, 0)
    r.update(packet(START, 1), 0, 0)
    self.assertEqual(r.mode, "wait")
    r.update(packet(), 0, 0)
    r.update(packet(START), 0, 0)
    for t in (1, 2, 3):
      r.update(packet(A), t, 0)
    self.assertEqual(r.mode, "stand")
    r.update(packet(), 4, 0)
    r.update(packet(A), 5, 0)
    self.assertEqual(r.mode, "pie")
    for mode in ("wait", "standing_up", "stand", "pie"):
      r.mode = mode
      r.update(packet(SELECT | START), 6, 0)
      self.assertEqual(r.mode, "damping")

  def test_sticks(self):
    r = Remote()
    r.mode = "pie"
    for ly in (-1, 0, .09):
      self.assertEqual(r.update(packet(0, ly, 1), 0, .01), (0, 0, 0))
    for rx in (-1, 1):
      for _ in range(60):
        cmd = r.update(packet(0, 1, rx), 0, .01)
      np.testing.assert_allclose(cmd, [.6, 0, -.5 * rx])
      for _ in range(15):
        cmd = r.update(packet(0, 1, 0), 0, .01)
      np.testing.assert_allclose(cmd, [.6, 0, 0])
    self.assertEqual(r.update(packet(0, 1), 0, .2), (0, 0, 0))
    self.assertEqual(r.update(packet(0, 1), 0, .01), (0, 0, 0))
    r.update(packet(), 0, .01)
    self.assertEqual(r.update(packet(0, 1), 0, .01), (.3, 0, 0))
    r.update(packet(), 0, .5)
    self.assertEqual(r.mode, "damping")
    for bad in (bytes(40), packet(0, float("nan")), b""):
      with self.assertRaises(ValueError):
        r.update(bad, 0, .01)

  def test_controller(self):
    action = np.tile([.4, .8, 5.2, -.4, -.8, -4.4], 2)

    class Actor:
      hidden = np.zeros(128)
      def reset(self):
        self.hidden.fill(0)
      def __call__(self, obs, *args):
        np.testing.assert_array_equal(obs[6:9], 0)
        return action

    q0 = np.tile([.1, .9, -1.8], 4)
    reference = q0 + .25 * action
    self.assertGreater(reference[2], LIMITS[2, 1])
    self.assertLess(reference[5], LIMITS[5, 0])
    c = Controller(Actor(), SimpleNamespace(q0=q0), zero_speed=True)
    m = SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0], gyroscope=[0]*3),
                        motor_state=[SimpleNamespace(q=v, dq=0.) for v in PRONE])
    def step(t, keys=0, age=.002, stick=0.):
      m.wireless_remote = packet(keys, stick, -stick)
      return c.step(m, t, age, .04, np.ones((2,60,86)))

    self.assertIsNone(step(0))
    m.motor_state[MOTORS[6]].dq = .6
    self.assertIsNone(step(.1, START))
    m.motor_state[MOTORS[6]].dq = 0.
    self.assertIsNone(step(.2, START))
    self.assertIsNone(step(.3))
    np.testing.assert_allclose(step(1, START), PRONE)
    np.testing.assert_allclose(step(2), .5 * (STAND_Q + PRONE))
    np.testing.assert_allclose(step(3), STAND_Q)
    self.assertEqual(c.remote.mode, "standing_up")
    for j, i in enumerate(MOTORS):
      m.motor_state[i].q = STAND_Q[j]
    step(3.1)
    step(3.4)
    self.assertEqual(c.remote.mode, "stand")
    np.testing.assert_allclose(step(4, A), STAND_Q)
    for i in range(1, 51):
      target = step(4 + i * .02, stick=1.)
      if i == 25:
        np.testing.assert_allclose(target, (STAND_Q + reference) / 2)
        np.testing.assert_array_equal(c.inputs[2][-12:], action.astype(np.float32))
    np.testing.assert_allclose(target, reference)
    with self.assertRaises(RuntimeError):
      step(5, age=.051)
    for angle in (44, 46, 180):
      half = np.deg2rad(angle / 2)
      m.imu_state.quaternion = [np.cos(half), np.sin(half), 0, 0]
      if angle < 45:
        self.assertIsNotNone(step(6))
      else:
        with self.assertRaisesRegex(ExcessiveTilt, f"{angle}.0 deg"):
          step(6)

  def test_prone_timeout_and_stand_feedback(self):
    m = SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1,0,0,0], gyroscope=[0]*3),
                        motor_state=[SimpleNamespace(q=v, dq=0.) for v in PRONE])
    def step(t, keys=0):
      m.wireless_remote = packet(keys)
      return c.step(m, t, .002, .04, None)
    for follow in (False, True):
      c = Controller(None, None, stand_only=True)
      step(0)
      step(.1, START)
      np.testing.assert_allclose(step(2.1), STAND_Q)
      self.assertEqual(c.remote.mode, "standing_up")
      if not follow:
        with self.assertRaisesRegex(RuntimeError, "Stand timeout"):
          step(3.7)
        continue
      for j, i in enumerate(MOTORS):
        m.motor_state[i].q = STAND_Q[j]
      step(2.2)
      step(2.5)
      self.assertEqual(c.remote.mode, "stand")
      np.testing.assert_allclose(step(2.6, A), STAND_Q)


if __name__ == "__main__":
  unittest.main()
