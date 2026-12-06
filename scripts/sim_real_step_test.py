"""Small, safety-first sim-to-real joint-response test for reBot B601-DM.

This is deliberately *not* the table-tennis policy.  It applies a small, fixed
step to one joint, records the encoder response, and runs precisely the same
reference trajectory through the MuJoCo model.  Comparing both traces answers
the first sim-to-real question: does a command that moves in simulation move the
same joint, in the same direction, and on roughly the same time scale on hardware?

Examples (run these in this order):

  # No hardware: make a nominal MuJoCo trace.
  uv run --extra real python scripts/sim_real_step_test.py simulate

  # Hardware: after check_joints.py has passed, make a very small trace.
  uv run --extra real python scripts/sim_real_step_test.py real \
      --joint 6 --amplitude 0.05 --i-understand-this-moves-the-arm

  # Compare a real log with the nominal model (and select the closest damping).
  uv run --extra real python scripts/sim_real_step_test.py compare \
      logs/step_test/real_*.npz

The ``real`` command is intentionally impossible to invoke by accident.  It
enables torque, so keep the emergency stop accessible and keep people and
objects outside the arm's workspace.  It uses one joint only; all others remain
at HOME.  This is a system-identification experiment, not a trained policy.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from rebot_pingpong_real.config import JOINT_NAMES, ROBOT_XML, load_config
from rebot_pingpong_real.robot.gravity import GravityModel
from rebot_pingpong_real.robot.motor_bus import MotorbridgeBus


# Kept here so this diagnostic stays light to import (it does not import mjlab).
HOME = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0], dtype=float)
LOWER = np.array([-2.8, -3.14, -3.14, -1.87, -1.57, -3.14], dtype=float)
UPPER = np.array([2.8, 0.0, 0.0, 1.57, 1.57, 3.14], dtype=float)
EFFORT_LIMIT = np.array([28.0, 28.0, 28.0, 10.0, 10.0, 10.0])
DEFAULT_KP = np.array([45.0, 45.0, 45.0, 41.3, 20.2, 6.8])
DEFAULT_KD = np.array([5.0, 5.0, 5.0, 3.29, 1.61, 0.54])


def _gains(cfg) -> tuple[np.ndarray, np.ndarray]:
  kp = np.asarray(cfg.motors.mit_kp or DEFAULT_KP, dtype=float)
  kd = np.asarray(cfg.motors.mit_kd or DEFAULT_KD, dtype=float)
  if kp.shape != (6,) or kd.shape != (6,):
    raise ValueError("motors.mit_kp and motors.mit_kd must each contain six values")
  if np.any(kp > cfg.motors.mit_kp_max) or np.any(kd > cfg.motors.mit_kd_max):
    raise ValueError("Configured MIT gains exceed the motor's safe encodable limits")
  return kp, kd


def _target_schedule(t: np.ndarray, joint: int, amplitude: float, settle_s: float, hold_s: float) -> np.ndarray:
  """HOME -> +step -> HOME.  One excursion is enough to identify the response."""
  target = np.repeat(HOME[None, :], len(t), axis=0)
  active = (t >= settle_s) & (t < settle_s + hold_s)
  target[active, joint] += amplitude
  return target


def _path(kind: str, out: Path | None) -> Path:
  if out is not None:
    return out
  stamp = time.strftime("%Y%m%d_%H%M%S")
  return Path("logs/step_test") / f"{kind}_{stamp}.npz"


def _save(path: Path, **arrays) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, **arrays)
  print(f"saved: {path}")


def simulate(args: argparse.Namespace) -> Path:
  import mujoco

  cfg = load_config(args.config)
  kp, kd = _gains(cfg)
  kd = kd * float(getattr(args, "damping_scale", 1.0))
  model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
  data = mujoco.MjData(model)
  gravity = GravityModel() if args.gravity_compensation else None
  joint = args.joint - 1
  ids = np.array([model.joint(n).id for n in JOINT_NAMES])
  qadr = np.array([model.jnt_qposadr[i] for i in ids])
  dadr = np.array([model.jnt_dofadr[i] for i in ids])
  data.qpos[qadr] = HOME
  mujoco.mj_forward(model, data)

  dt = 1.0 / args.hz
  model.opt.timestep = dt
  n = int(round(args.duration / dt)) + 1
  t = np.arange(n) * dt
  target = _target_schedule(t, joint, args.amplitude, args.settle, args.hold)
  q, dq, tau = np.empty((n, 6)), np.empty((n, 6)), np.empty((n, 6))
  for k in range(n):
    q[k] = data.qpos[qadr]
    dq[k] = data.qvel[dadr]
    command = kp * (target[k] - q[k]) - kd * dq[k]
    if gravity is not None:
      command += gravity(q[k])
    command = np.clip(command, -EFFORT_LIMIT, EFFORT_LIMIT)
    data.qfrc_applied[:] = 0.0
    data.qfrc_applied[dadr] = command
    tau[k] = command
    mujoco.mj_step(model, data)
  path = _path("sim", args.out)
  _save(path, t=t, q=q, dq=dq, tau=tau, target=target, joint=joint, amplitude=args.amplitude,
        settle_s=args.settle, hold_s=args.hold, kp=kp, kd=kd)
  return path


def _send(bus: MotorbridgeBus, target: np.ndarray, gravity: GravityModel | None, q: np.ndarray) -> None:
  """Send the same PD + g(q) command used by the gravity-compensated runner."""
  bus.send(target, None if gravity is None else gravity(q))


def _ramp(
  bus: MotorbridgeBus, q0: np.ndarray, q1: np.ndarray, speed: float, hz: float,
  record: list, gravity: GravityModel | None,
) -> None:
  duration = max(0.25, float(np.max(np.abs(q1 - q0))) / speed)
  start = time.monotonic()
  q_for_gravity = q0.copy()
  while True:
    u = min((time.monotonic() - start) / duration, 1.0)
    # Minimum-jerk interpolation avoids the kick of a linear ramp.
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    target = q0 + s * (q1 - q0)
    _send(bus, target, gravity, q_for_gravity)
    fb = bus.read()
    if fb is None:
      raise RuntimeError("lost motor feedback while moving to HOME")
    q_for_gravity = fb.q.copy()
    record.append((time.monotonic(), fb.q.copy(), fb.dq.copy(), fb.tau.copy(), target.copy()))
    if u >= 1.0:
      return
    time.sleep(1.0 / hz)


def _soft_disable(
  bus: MotorbridgeBus, cfg, q_hold: np.ndarray, hz: float, gravity: GravityModel | None,
) -> None:
  """Hold the rest pose while easing MIT gains down before torque is cut."""
  if cfg.mode != "mit" or cfg.soft_disable_duration_s <= 0.0:
    bus.disable()
    return
  n = max(2, int(cfg.soft_disable_duration_s * hz))
  try:
    for scale in np.linspace(1.0, cfg.soft_disable_min_gain_scale, n):
      bus.set_mit_gain_scale(float(scale))
      _send(bus, q_hold, gravity, q_hold)
      time.sleep(1.0 / hz)
  finally:
    bus.set_mit_gain_scale(1.0)
    bus.disable()


def _vibration_target(
  t: float, joint: int, amplitude: float, frequency_hz: float,
  duration_s: float, ramp_s: float, center: np.ndarray,
) -> np.ndarray:
  """A sine around HOME with cosine ramps at both ends (zero position/velocity)."""
  edge = min(t / ramp_s, (duration_s - t) / ramp_s, 1.0) if ramp_s > 0 else 1.0
  envelope = 0.5 - 0.5 * np.cos(np.pi * max(0.0, edge))
  target = center.copy()
  target[joint] += amplitude * envelope * np.sin(2.0 * np.pi * frequency_hz * t)
  return target


def vibrate(args: argparse.Namespace) -> Path:
  """Small, band-limited hardware tracking test; returns to the initial pose."""
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("Refusing to enable motors: add --i-understand-this-moves-the-arm")
  if not (0.0 < abs(args.amplitude) <= 0.05):
    raise SystemExit("--amplitude must be in (0, 0.05] rad for this small-vibration test")
  if not (0.0 < args.frequency_hz <= 3.0):
    raise SystemExit("--frequency-hz must be in (0, 3.0] Hz")
  if args.duration <= 2.0 * args.ramp:
    raise SystemExit("--duration must exceed 2 * --ramp")
  cfg = load_config(args.config)
  if cfg.motors.backend != "motorbridge":
    raise SystemExit("This is a hardware command; set motors.backend: motorbridge in the config")
  kp, kd = _gains(cfg)
  joint = args.joint - 1
  if args.gravity_compensation and cfg.motors.mode != "mit":
    raise SystemExit("Gravity compensation needs motors.mode: mit")
  gravity = GravityModel() if args.gravity_compensation else None
  center = np.asarray(args.center_pose, dtype=float) if args.center_pose is not None else HOME.copy()
  if args.center_pose is None:
    center[joint] += args.center_offset
  if center.shape != (6,) or np.any(center < LOWER + 0.10) or np.any(center > UPPER - 0.10):
    raise SystemExit("Test center violates the 0.10 rad joint-limit safety margin")
  if not (LOWER[joint] + 0.10 <= center[joint] - abs(args.amplitude)
          and center[joint] + abs(args.amplitude) <= UPPER[joint] - 0.10):
    raise SystemExit("Vibration target violates the 0.10 rad joint-limit safety margin")

  bus = MotorbridgeBus(cfg.motors, kp, kd)
  records: list[tuple] = []
  q_initial: np.ndarray | None = None
  enabled = False
  try:
    bus.open()
    fb = bus.wait_feedback(1.0)
    q_initial = fb.q.copy()
    if np.any(q_initial < LOWER - 0.20) or np.any(q_initial > UPPER + 0.20):
      raise RuntimeError(f"encoder pose is outside model limits: {np.round(q_initial, 3)}; run check_joints.py")
    print("Motors will move slowly to the test center, vibrate joint %d, then return to the initial pose." % args.joint)
    bus.enable()
    enabled = True
    _ramp(bus, q_initial, center, cfg.motors.homing_speed_rad_s, args.hz, [], gravity)
    q_for_gravity = center.copy()
    start = time.monotonic()
    while True:
      elapsed = time.monotonic() - start
      target = _vibration_target(
        min(elapsed, args.duration), joint, args.amplitude, args.frequency_hz,
        args.duration, args.ramp, center,
      )
      _send(bus, target, gravity, q_for_gravity)
      state = bus.read()
      if state is None:
        raise RuntimeError("lost motor feedback during the vibration test")
      q_for_gravity = state.q.copy()
      records.append((elapsed, state.q.copy(), state.dq.copy(), state.tau.copy(), target.copy()))
      if elapsed >= args.duration:
        break
      time.sleep(1.0 / args.hz)
    path = _path("real_vibration", args.out)
    a = list(zip(*records))
    _save(
      path, t=np.asarray(a[0]), q=np.asarray(a[1]), dq=np.asarray(a[2]), tau=np.asarray(a[3]),
      target=np.asarray(a[4]), joint=joint, amplitude=args.amplitude,
      frequency_hz=args.frequency_hz, duration_s=args.duration, ramp_s=args.ramp,
      center_offset_rad=float(center[joint] - HOME[joint]), center_pose=center, q_initial=q_initial,
    )
    return path
  finally:
    try:
      if enabled and q_initial is not None:
        current = bus.read()
        if current is not None:
          _ramp(bus, current.q, q_initial, cfg.motors.homing_speed_rad_s, args.hz, [], gravity)
    finally:
      if enabled and q_initial is not None:
        _soft_disable(bus, cfg.motors, q_initial, args.hz, gravity)
      bus.close()


def real(args: argparse.Namespace) -> Path:
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("Refusing to enable motors: add --i-understand-this-moves-the-arm")
  if not (0.0 < abs(args.amplitude) <= 0.10):
    raise SystemExit("For the first hardware test, --amplitude must be in (0, 0.10] rad")
  cfg = load_config(args.config)
  if cfg.motors.backend != "motorbridge":
    raise SystemExit("This is a hardware command; set motors.backend: motorbridge in the config")
  kp, kd = _gains(cfg)
  joint = args.joint - 1
  if args.gravity_compensation and cfg.motors.mode != "mit":
    raise SystemExit("Gravity compensation needs motors.mode: mit")
  gravity = GravityModel() if args.gravity_compensation else None
  if not (LOWER[joint] + 0.10 <= HOME[joint] + args.amplitude <= UPPER[joint] - 0.10):
    raise SystemExit("Requested target violates the 0.10 rad joint-limit safety margin")

  bus = MotorbridgeBus(cfg.motors, kp, kd)
  ramp_records: list[tuple] = []
  test_records: list[tuple] = []
  enabled = False
  try:
    bus.open()
    fb = bus.wait_feedback(1.0)
    if np.any(fb.q < LOWER - 0.20) or np.any(fb.q > UPPER + 0.20):
      raise RuntimeError(f"encoder pose is outside model limits: {np.round(fb.q, 3)}; run check_joints.py")
    print("Motors will now enable and move slowly to HOME. Ctrl+C returns to HOME and disables them.")
    bus.enable()
    enabled = True
    _ramp(bus, fb.q, HOME, cfg.motors.homing_speed_rad_s, args.hz, ramp_records, gravity)
    q_for_gravity = HOME.copy()
    # Synchronize the timestamp origin with the real command trajectory.
    start = time.monotonic()
    end = args.settle + args.hold + args.settle
    while True:
      elapsed = time.monotonic() - start
      target = _target_schedule(np.array([elapsed]), joint, args.amplitude, args.settle, args.hold)[0]
      _send(bus, target, gravity, q_for_gravity)
      state = bus.read()
      if state is None:
        raise RuntimeError("lost motor feedback during the test")
      q_for_gravity = state.q.copy()
      test_records.append((elapsed, state.q.copy(), state.dq.copy(), state.tau.copy(), target.copy()))
      if elapsed >= end:
        break
      time.sleep(1.0 / args.hz)
    path = _path("real", args.out)
    b = list(zip(*test_records))
    _save(path, t=np.asarray(b[0]), q=np.asarray(b[1]), dq=np.asarray(b[2]), tau=np.asarray(b[3]),
          target=np.asarray(b[4]), joint=joint, amplitude=args.amplitude, settle_s=args.settle,
          hold_s=args.hold, kp=kp, kd=kd)
    return path
  except KeyboardInterrupt:
    print("Interrupted; returning to HOME.")
    raise
  finally:
    try:
      if enabled:
        current = bus.read()
        if current is not None:
          _ramp(bus, current.q, HOME, cfg.motors.homing_speed_rad_s, args.hz, [], gravity)
    finally:
      if enabled:
        _soft_disable(bus, cfg.motors, HOME, args.hz, gravity)
      bus.close()


def compare(args: argparse.Namespace) -> None:
  real_log = np.load(args.real_log)
  joint = int(real_log["joint"])
  # The real target encodes the experiment settings, so a comparison cannot silently
  # use a different command than the physical arm received.
  amplitude = float(real_log["amplitude"])
  settle, hold = float(real_log["settle_s"]), float(real_log["hold_s"])
  duration = float(real_log["t"][-1])
  candidates = np.linspace(0.5, 2.0, 16) if args.fit_damping else np.array([1.0])
  best: tuple[float, float, Path] | None = None
  for scale in candidates:
    ns = argparse.Namespace(**vars(args))
    ns.joint, ns.amplitude, ns.settle, ns.hold, ns.duration = joint + 1, amplitude, settle, hold, duration
    ns.out = Path("logs/step_test") / f"sim_fit_damping_{scale:.2f}.npz"
    ns.damping_scale = scale
    # Generate in a temporary sibling path so we can inspect the selected trace.
    ns.config = args.config
    path = simulate(ns)
    sim = np.load(path)
    q_sim = np.interp(real_log["t"], sim["t"], sim["q"][:, joint])
    rmse = float(np.sqrt(np.mean((real_log["q"][:, joint] - q_sim) ** 2)))
    if best is None or rmse < best[0]:
      best = (rmse, scale, path)
  assert best is not None
  print(f"joint {joint + 1}: position RMSE = {best[0] * 1e3:.1f} mrad")
  print(f"selected simulated trace: {best[2]}")
  if args.fit_damping:
    print(f"best MuJoCo damping multiplier: {best[1]:.2f} (small grid-search reward = -position RMSE)")


def parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(required=True, dest="command")
  for name in ("simulate", "real"):
    q = sub.add_parser(name)
    q.add_argument("--config", type=Path, default=None)
    q.add_argument("--joint", type=int, choices=range(1, 7), default=6)
    q.add_argument("--amplitude", type=float, default=0.05)
    q.add_argument("--settle", type=float, default=0.5)
    q.add_argument("--hold", type=float, default=0.4)
    q.add_argument("--duration", type=float, default=1.4, help="simulation only")
    q.add_argument("--hz", type=float, default=250.0)
    q.add_argument("--out", type=Path, default=None)
    q.add_argument("--no-gravity-compensation", dest="gravity_compensation", action="store_false",
                   help="Disable the default PD + gravity feed-forward test command.")
    q.set_defaults(gravity_compensation=True)
  sub.choices["real"].add_argument("--i-understand-this-moves-the-arm", action="store_true")
  q = sub.add_parser("vibrate", help="small band-limited hardware tracking test")
  q.add_argument("--config", type=Path, default=None)
  q.add_argument("--joint", type=int, choices=range(1, 7), default=6)
  q.add_argument("--amplitude", type=float, default=0.03)
  q.add_argument("--frequency-hz", type=float, default=2.0)
  q.add_argument("--duration", type=float, default=4.0)
  q.add_argument("--ramp", type=float, default=0.5)
  q.add_argument("--center-offset", type=float, default=0.0,
                 help="Offset from HOME for this joint's vibration center [rad].")
  q.add_argument("--center-pose", type=float, nargs=6, default=None,
                 help="Full six-joint vibration center [rad]; overrides --center-offset.")
  q.add_argument("--hz", type=float, default=250.0)
  q.add_argument("--out", type=Path, default=None)
  q.add_argument("--no-gravity-compensation", dest="gravity_compensation", action="store_false",
                 help="Disable the default PD + gravity feed-forward test command.")
  q.set_defaults(gravity_compensation=True)
  q.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  q = sub.add_parser("compare")
  q.add_argument("real_log", type=Path)
  q.add_argument("--config", type=Path, default=None)
  q.add_argument("--hz", type=float, default=250.0)
  q.add_argument("--fit-damping", action="store_true")
  return p


if __name__ == "__main__":
  args = parser().parse_args()
  if args.command == "simulate":
    simulate(args)
  elif args.command == "real":
    real(args)
  elif args.command == "vibrate":
    vibrate(args)
  else:
    compare(args)
