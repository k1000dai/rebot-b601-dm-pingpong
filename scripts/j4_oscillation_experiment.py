"""Open-loop joint4 experiments on the real arm and the training-env arm model (no policy, no camera).

Question: does joint4 oscillate at 20-40 Hz by itself (plant: PD gains, motor latency, kd), or only
inside the policy loop? The same target sequences are sent to the real motors (training PD gains of the
checkpoint, gravity feed-forward as in sim_real_step_test.py) and to the MuJoCo arm of the training env.

Sequences (joint4 only, around HOME, amplitude <= 0.15 rad):
  hold    : hold HOME
  step    : +A step, hold, back (-A step, hold, back)
  alt90   : target toggles +-A every 1/90 s (what the policy does when its action flips every frame)
  alt45   : target toggles +-A every 2/90 s
  ramp    : smooth sinusoid at 3 Hz, +-A

  uv run python scripts/j4_oscillation_experiment.py sim
  uv run python scripts/j4_oscillation_experiment.py real --i-understand-this-moves-the-arm
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

HOME = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0])
LOWER = np.array([-2.8, -3.14, -3.14, -1.87, -1.57, -3.14]); UPPER = np.array([2.8, 0.0, 0.0, 1.57, 1.57, 3.14])
KP = np.array([45.0, 45.0, 45.0, 105.27, 247.73, 200.0]); KD = np.array([5.0, 5.0, 5.0, 4.9, 4.9, 1.42])
J = 3
FRAME = 1 / 90


def sequence(amp: float):
  """list of (name, duration, function t -> offset of joint4)"""
  def alt(period): return lambda t: amp * (1 if int(t / period) % 2 == 0 else -1)
  seq = [
    ("hold", 0.5, lambda t: 0.0),
    ("step+", 0.6, lambda t: amp if t > 0.1 else 0.0),
    ("step-", 0.6, lambda t: -amp if t > 0.1 else 0.0),
    ("alt90", 0.6, alt(FRAME)),
    ("hold2", 0.3, lambda t: 0.0),
    ("alt45", 0.6, alt(2 * FRAME)),
    ("hold3", 0.3, lambda t: 0.0),
    ("ramp3Hz", 0.8, lambda t: amp * np.sin(2 * np.pi * 3 * t)),
    ("hold4", 0.3, lambda t: 0.0),
  ]
  return seq


def build_target_fn(amp: float):
  seq = sequence(amp); starts = np.cumsum([0] + [d for _, d, _ in seq]); total = starts[-1]
  def fn(t):
    if t >= total: return 0.0, "end"
    k = int(np.searchsorted(starts, t, side="right") - 1)
    return seq[k][2](t - starts[k]), seq[k][0]
  return fn, total


def run_sim(amp: float, hz: float = 500.0):
  import mujoco
  from rebot_pingpong_real.robot.sim_bus import SimArmParams, build_sim_arm_model
  p = SimArmParams(kp=list(KP), kd=list(KD), effort_limit=[28, 28, 28, 10, 10, 10], armature=[0.032] * 3 + [0.0018] * 3)
  model = build_sim_arm_model(p); d = mujoco.MjData(model); d.qpos[:] = HOME; d.ctrl[:] = HOME; mujoco.mj_forward(model, d)
  fn, total = build_target_fn(amp); dt = model.opt.timestep; rec = []
  t = 0.0; next_cmd = 0.0
  while t < total:
    if t >= next_cmd:
      off, name = fn(t); tgt = HOME.copy(); tgt[J] += off; d.ctrl[:] = tgt; next_cmd += 1 / hz
      rec.append((t, d.qpos.copy(), d.qvel.copy(), d.qfrc_actuator.copy(), tgt.copy()))
    mujoco.mj_step(model, d); t += dt
  return rec


def run_real(amp: float, hz: float, gain_scale_kd: float):
  from rebot_pingpong_real.config import load_config
  from rebot_pingpong_real.robot.gravity import GravityModel
  from rebot_pingpong_real.robot.motor_bus import MotorbridgeBus
  sys.path.insert(0, str(Path(__file__).parent)); import sim_real_step_test as st
  cfg = load_config(None); assert cfg.motors.backend == "motorbridge"
  kd = KD.copy(); kd[J] *= gain_scale_kd
  gravity = GravityModel(); bus = MotorbridgeBus(cfg.motors, KP, kd)
  fn, total = build_target_fn(amp); rec = []; enabled = False
  import signal
  def _stop(signum, frame): raise KeyboardInterrupt
  signal.signal(signal.SIGTERM, _stop)
  try:
    bus.open(); fb = bus.wait_feedback(1.0)
    if np.any(fb.q < LOWER - 0.2) or np.any(fb.q > UPPER + 0.2): raise RuntimeError(f"pose outside limits {fb.q}")
    bus.enable(); enabled = True
    st._ramp(bus, fb.q, HOME, cfg.motors.homing_speed_rad_s, 200.0, [], gravity)
    q_g = HOME.copy(); time.sleep(0.5)
    t0 = time.monotonic()
    while True:
      t = time.monotonic() - t0
      off, name = fn(t); tgt = HOME.copy(); tgt[J] += off
      bus.send(tgt, gravity(q_g)); s = bus.read()
      if s is None: raise RuntimeError("feedback lost")
      q_g = s.q.copy(); rec.append((t, s.q.copy(), s.dq.copy(), s.tau.copy(), tgt.copy()))
      if t >= total: break
      time.sleep(max(0.0, 1 / hz - (time.monotonic() - t0 - t)))
  finally:
    try:
      if enabled:
        cur = bus.read()
        if cur is not None: st._ramp(bus, cur.q, HOME, cfg.motors.homing_speed_rad_s, 200.0, [], gravity)
    finally:
      # No torque-off: the arm stays at HOME holding the last command.
      bus.close()
  return rec


def save(rec, path):
  a = list(zip(*rec)); path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, t=np.array(a[0]), q=np.array(a[1]), dq=np.array(a[2]), tau=np.array(a[3]), target=np.array(a[4]))
  print("saved", path)


if __name__ == "__main__":
  ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=["sim", "real"]); ap.add_argument("--amp", type=float, default=0.1)
  ap.add_argument("--hz", type=float, default=500.0); ap.add_argument("--kd-scale", type=float, default=1.0)
  ap.add_argument("--out", type=Path, default=None); ap.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  a = ap.parse_args()
  if not (0 < a.amp <= 0.15): sys.exit("amp must be in (0, 0.15]")
  out = a.out or Path("logs/j4_experiment") / f"{a.kind}_amp{a.amp}_kd{a.kd_scale}_{time.strftime('%H%M%S')}.npz"
  if a.kind == "sim": save(run_sim(a.amp, a.hz), out)
  else:
    if not a.i_understand_this_moves_the_arm: sys.exit("add --i-understand-this-moves-the-arm")
    save(run_real(a.amp, a.hz, a.kd_scale), out)
