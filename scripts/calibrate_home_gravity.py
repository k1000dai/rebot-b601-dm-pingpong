"""HOME-pose gravity calibration of the real arm (see README_real_calib.md).

The real arm holds HOME with tau = kp*(q* - q) - kd*dq + g(q) + bias, where g(q) comes
from the MJCF. If the real weight differs from the model, the joints settle below
the target and the paddle is tilted. This script holds HOME, measures the settled
error e = q - HOME and updates the constant per-joint torque

    bias <- bias + gain * kp * (HOME - q)

until every joint is within --tol-deg. The result goes to motors.gravity_bias_nm in
configs/real_robot.yaml (with --write).

  # Read only: error and paddle tilt while HOME was held in an existing log
  uv run python scripts/calibrate_home_gravity.py analyze logs/real/<date>/motor_log.npz

  # Moves the arm (slowly): HOME -> hold / measure / update -> rest pose -> release
  uv run python scripts/calibrate_home_gravity.py run --i-understand-this-moves-the-arm [--write]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from rebot_pingpong_real.config import DEFAULT_CONFIG_PATH, load_config
from rebot_pingpong_real.robot.kinematics import ArmKinematics

HOME_DEFAULT = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0])


def tilt_report(kin: ArmKinematics, q: np.ndarray) -> dict:
  p = kin.paddle(q)
  n = p.normal
  return {
    "normal": np.round(n, 5).tolist(),
    "tilt_deg": float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0)))),
    # Tilt of the face about the world y axis (along the arm, x) and about x (across, y)
    "tilt_along_x_deg": float(np.degrees(np.arctan2(n[0], n[2]))),
    "tilt_across_y_deg": float(np.degrees(np.arctan2(n[1], n[2]))),
    "center_m": np.round(p.pos, 4).tolist(),
  }


def fmt(v, f="+6.2f") -> str:
  return "[" + " ".join(format(float(x), f) for x in v) + "]"


# ---------------------------------------------------------------------- analyze

def cmd_analyze(args) -> None:
  kin = ArmKinematics()
  home = np.asarray(args.home, float)
  z = np.load(args.log)
  q, tgt, dq = z["q"], z["target"], z["dq"]
  m = (np.abs(tgt - home).max(1) < 1e-3) & (np.abs(dq).max(1) < 0.02)
  print(f"{args.log}: {m.sum()} still samples with target = HOME")
  if not m.any():
    raise SystemExit("No HOME-held samples in this log.")
  e = q[m] - home
  print(f"  joint error q-HOME [deg] {fmt(np.degrees(e.mean(0)))}  (std {fmt(np.degrees(e.std(0)), '.3f')})")
  print(f"  measured tau [Nm]        {fmt(z['tau'][m].mean(0))}")
  r = tilt_report(kin, q[m].mean(0))
  print(f"  paddle (FK of encoders): tilt {r['tilt_deg']:.2f} deg "
        f"(along x {r['tilt_along_x_deg']:+.2f}, across y {r['tilt_across_y_deg']:+.2f}), center {r['center_m']}")


# ---------------------------------------------------------------------- run

class MinJerk:
  def __init__(self, q0, q1, speed, t0):
    self.q0, self.q1, self.t0 = np.array(q0, float), np.array(q1, float), t0
    self.T = max(1.0, float(np.max(np.abs(self.q1 - self.q0))) / max(speed, 1e-3))

  def __call__(self, t):
    s = min(max((t - self.t0) / self.T, 0.0), 1.0)
    a = 10 * s**3 - 15 * s**4 + 6 * s**5
    return self.q0 + a * (self.q1 - self.q0), s >= 1.0


class Arm:
  """Minimal MIT-mode loop with the same feed-forward as the motor process."""

  def __init__(self, cfg, kp, kd, gravity_on, bias, log_n):
    from rebot_pingpong_real.robot.motor_bus import DAMIAO_FAULT_MIN_STATUS, MotorbridgeBus

    self.cfg = cfg
    self.fault_min = DAMIAO_FAULT_MIN_STATUS
    self.bus = MotorbridgeBus(cfg, kp, kd)
    self.gravity = None
    if gravity_on:
      from rebot_pingpong_real.robot.gravity import GravityModel

      self.gravity = GravityModel()
    self.bias = np.array(bias, float)
    self.period = 1.0 / cfg.loop_hz
    self.q = np.zeros(6)
    self.dq = np.zeros(6)
    self.target = np.zeros(6)
    self.enabled = False
    self.log = {k: [] for k in ("t", "q", "dq", "tau", "target", "bias")}
    self.log_n = log_n

  def tau_ff(self):
    if self.gravity is None:
      return None
    return self.gravity(self.q) + self.bias

  def step(self):
    t = time.monotonic()
    self.bus.send(self.target, self.tau_ff())
    fb = self.bus.read()
    if fb is None:
      raise RuntimeError("no feedback from some motor")
    if float(np.max(fb.age_s)) > self.cfg.feedback_timeout_s:
      raise RuntimeError(f"stale feedback ({float(np.max(fb.age_s)) * 1e3:.0f} ms)")
    if np.any(fb.status >= self.fault_min):
      raise RuntimeError(f"motor fault status {fb.status.tolist()}")
    self.q, self.dq = fb.q.copy(), fb.dq.copy()
    if len(self.log["t"]) < self.log_n:
      for k, v in (("t", t), ("q", fb.q), ("dq", fb.dq), ("tau", fb.tau),
                   ("target", self.target), ("bias", self.bias)):
        self.log[k].append(np.copy(v))
    time.sleep(max(0.0, t + self.period - time.monotonic()))

  def move(self, goal, speed):
    traj = MinJerk(self.target, goal, speed, time.monotonic())
    while True:
      self.target, done = traj(time.monotonic())
      self.step()
      if done:
        return

  def settle_at_home(self, home):
    """Same friction breakaway as the motor process (motors.home_settle_*)."""
    c = self.cfg
    if c.home_settle_max_nm is None:
      return
    from rebot_pingpong_real.robot.home_settle import HomeSettler

    st = HomeSettler(c.home_settle_max_nm, c.home_settle_ki, np.radians(c.home_settle_tol_deg),
                     c.home_settle_timeout_s, c.home_settle_ramp_off_s)
    if not st.enabled:
      return
    print(f"[calib] settling at HOME; error {fmt(np.degrees(home - self.q))} deg")
    base = self.bias.copy()
    try:
      while not st.finished:
        self.bias = base + st.update(self.q, home, self.period)
        self.step()
    finally:
      self.bias = base
    print(f"[calib] settled; error {fmt(np.degrees(home - self.q))} deg")

  def hold(self, seconds):
    t_end = time.monotonic() + seconds
    qs = []
    while time.monotonic() < t_end:
      self.step()
      qs.append(self.q.copy())
    return np.array(qs)

  def soft_release(self):
    c = self.cfg
    n = max(2, int(c.soft_disable_duration_s * c.loop_hz))
    try:
      for s in np.linspace(1.0, c.soft_disable_min_gain_scale, n):
        self.bus.set_mit_gain_scale(float(s))
        try:
          self.step()
        except RuntimeError:
          pass
    finally:
      self.bus.set_mit_gain_scale(1.0)
      self.bus.disable()


def load_gains(checkpoint: Path | None):
  from rebot_pingpong_real.policy.loader import TrainingSpec

  if checkpoint is not None:
    spec = TrainingSpec.from_run_dir(Path(checkpoint).parent)
  else:
    print("[calib] no --checkpoint: reading the gains from the current code (imports mjlab, slow)")
    spec = TrainingSpec.from_current_code()
  return spec


def write_bias_to_yaml(path: Path, bias: np.ndarray) -> None:
  text = path.read_text(encoding="utf-8")
  line = "  gravity_bias_nm: [" + ", ".join(f"{b:.3f}" for b in bias) + "]"
  pat = re.compile(r"^  gravity_bias_nm:.*$", re.M)
  if pat.search(text):
    text = pat.sub(line, text, count=1)
  else:
    anchor = re.compile(r"^  mit_kd_max:.*$", re.M)
    mm = anchor.search(text)
    if mm is None:
      raise SystemExit(f"Could not find where to put gravity_bias_nm in {path}")
    text = text[: mm.end()] + "\n" + line + text[mm.end():]
  path.write_text(text, encoding="utf-8")
  print(f"[calib] wrote to {path}:\n{line}")


def cmd_run(args) -> None:
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("This moves the arm. Add --i-understand-this-moves-the-arm.")
  cfg = load_config(args.config)
  m = cfg.motors
  if m.backend != "motorbridge" or m.mode != "mit":
    raise SystemExit("Needs motors.backend: motorbridge and motors.mode: mit")
  spec = load_gains(args.checkpoint)
  home = np.asarray(spec.default_joint_pos, float)
  kp = np.asarray(m.mit_kp, float) if m.mit_kp is not None else spec.stiffness.copy()
  kd = np.asarray(m.mit_kd, float) if m.mit_kd is not None else spec.damping.copy()
  if not spec.gravity_compensation:
    raise SystemExit("The training config has no gravity compensation: gravity_bias_nm is not used.")
  bias0 = np.zeros(6) if (args.from_zero or m.gravity_bias_nm is None) else np.asarray(m.gravity_bias_nm, float)
  max_bias = np.asarray(args.max_bias_nm, float)
  kin = ArmKinematics()
  print(f"[calib] HOME {home.tolist()}  kp {np.round(kp, 2).tolist()}  kd {np.round(kd, 3).tolist()}")
  print(f"[calib] start bias [Nm] {fmt(bias0, '+.3f')}")

  out = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
  out.mkdir(parents=True, exist_ok=True)
  arm = Arm(m, kp, kd, True, bias0, log_n=int(m.loop_hz * 600))
  history = []
  result = {"home": home.tolist(), "kp": kp.tolist(), "kd": kd.tolist(), "start_bias_nm": bias0.tolist()}
  try:
    arm.bus.open()
    fb = arm.bus.wait_feedback(1.0)
    q0 = fb.q
    tol = m.startup_limit_tolerance_rad
    bad = (q0 < kin.lower - tol) | (q0 > kin.upper + tol)
    if np.any(bad):
      raise RuntimeError(f"Start angles outside the limits (joints {np.flatnonzero(bad) + 1}): "
                         f"{np.round(q0, 3).tolist()}. Motors NOT enabled. Check scripts/check_joints.py.")
    arm.q = q0.copy()
    arm.target = np.clip(q0, kin.lower + m.joint_limit_margin_rad, kin.upper - m.joint_limit_margin_rad)
    arm.bus.enable()
    arm.enabled = True
    print(f"[calib] enabled. moving to HOME at {m.homing_speed_rad_s} rad/s ...")
    arm.move(home, m.homing_speed_rad_s)
    if args.check:
      # Like run_real.py: come to HOME once from the start pose, settle, hold, report.
      arm.settle_at_home(home)
      arm.hold(args.settle_s)
      qm = arm.hold(args.measure_s).mean(0)
      r = tilt_report(kin, qm)
      result["check"] = {"err_deg": np.degrees(qm - home).tolist(), "paddle": r}
      print(f"[calib] check: err {fmt(np.degrees(qm - home))} deg | paddle tilt {r['tilt_deg']:.2f} deg "
            f"(x {r['tilt_along_x_deg']:+.2f}, y {r['tilt_across_y_deg']:+.2f})")
      args.iterations = -1
    k_eff, prev = kp.copy(), None
    for it in range(args.iterations + 1):
      # Stop at HOME once from above and once from below. Static friction makes the
      # joint stop early on the side it comes from: e_from_above = (dg + f)/kp,
      # e_from_below = (dg - f)/kp. The mean is the weight error dg/kp alone; half
      # the difference is the friction band f/kp (cannot be removed by a bias).
      es, qms = [], []
      for sgn in (+1.0, -1.0):
        arm.move(home + sgn * args.approach_rad, args.approach_speed)
        arm.hold(0.3)
        arm.move(home, args.approach_speed)
        arm.hold(args.settle_s)
        qs = arm.hold(args.measure_s)
        qms.append(qs.mean(0))
        es.append(qs.mean(0) - home)
      e_mid = 0.5 * (es[0] + es[1])
      band = 0.5 * (es[0] - es[1])
      r_hi, r_lo = tilt_report(kin, qms[0]), tilt_report(kin, qms[1])
      r_mid = tilt_report(kin, home + e_mid)
      history.append({"iter": it, "bias_nm": arm.bias.tolist(),
                      "err_from_above_deg": np.degrees(es[0]).tolist(),
                      "err_from_below_deg": np.degrees(es[1]).tolist(),
                      "err_mid_deg": np.degrees(e_mid).tolist(),
                      "friction_band_deg": np.degrees(band).tolist(),
                      "friction_nm": (kp * band).tolist(),
                      "paddle_from_above": r_hi, "paddle_from_below": r_lo, "paddle_mid": r_mid})
      print(f"[calib] iter {it}: bias {fmt(arm.bias, '+.3f')} Nm")
      print(f"         err from above {fmt(np.degrees(es[0]))} deg | tilt {r_hi['tilt_deg']:.2f} (x {r_hi['tilt_along_x_deg']:+.2f}, y {r_hi['tilt_across_y_deg']:+.2f})")
      print(f"         err from below {fmt(np.degrees(es[1]))} deg | tilt {r_lo['tilt_deg']:.2f} (x {r_lo['tilt_along_x_deg']:+.2f}, y {r_lo['tilt_across_y_deg']:+.2f})")
      print(f"         mean (weight)  {fmt(np.degrees(e_mid))} deg | friction +-{fmt(np.degrees(band))} deg = {fmt(kp * band, '+.2f')} Nm")
      if np.all(np.abs(np.degrees(e_mid)) <= args.tol_deg) or it == args.iterations:
        break
      # Effective stiffness per joint: kp, or measured from the last bias change
      # (secant). Cable springs make some joints stiffer than kp (the wrist roll).
      if prev is not None:
        db, de = arm.bias - prev[0], e_mid - prev[1]
        ok = (np.abs(np.degrees(de)) > 0.15) & (np.abs(db) > 0.02) & (-db / np.where(de == 0, 1, de) > 0)
        k_meas = np.where(ok, -db / np.where(de == 0, 1, de), k_eff)
        k_eff = np.clip(k_meas, kp, 4.0 * kp)
      prev = (arm.bias.copy(), e_mid.copy())
      history[-1]["k_eff"] = k_eff.tolist()
      print(f"         stiffness used [Nm/rad] {fmt(k_eff, '7.2f')}")
      corr = -args.gain * k_eff * e_mid
      corr[np.abs(np.degrees(e_mid)) <= args.tol_deg * 0.5] = 0.0
      corr = np.clip(corr, -args.max_step_nm, args.max_step_nm)
      new = np.clip(arm.bias + corr, -max_bias, max_bias)
      # Ramp the bias in over 0.5 s (no torque step).
      b0 = arm.bias.copy()
      n = max(1, int(0.5 * m.loop_hz))
      for k in range(1, n + 1):
        arm.bias = b0 + (new - b0) * k / n
        arm.step()
  except KeyboardInterrupt:
    print("\n[calib] interrupted")
  except Exception as ex:
    print(f"[calib] ERROR: {ex}")
    result["error"] = str(ex)
  finally:
    if arm.enabled:
      rest = np.asarray(m.rest_pose, float) if m.rest_pose else home
      try:
        print("[calib] moving to the rest pose ...")
        arm.move(rest, m.homing_speed_rad_s)
      except Exception as ex:
        print(f"[calib] could not reach the rest pose: {ex}")
      print("[calib] soft release ...")
      arm.soft_release()
      print("[calib] motors disabled")
    try:
      arm.bus.close()
    except Exception:
      pass
    np.savez_compressed(out / "motor_log.npz", **{k: np.array(v) for k, v in arm.log.items()})

  result["history"] = history
  if args.check:
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[calib] saved {out}")
  elif history:
    best = history[-1]
    result["final_bias_nm"] = best["bias_nm"]
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[calib] saved {out}")
    print("[calib] configs/real_robot.yaml ->")
    print("  gravity_bias_nm: [" + ", ".join(f"{b:.3f}" for b in best["bias_nm"]) + "]")
    if args.write and "error" not in result:
      write_bias_to_yaml(Path(args.config) if args.config else DEFAULT_CONFIG_PATH, np.asarray(best["bias_nm"]))


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  a = sub.add_parser("analyze", help="Error and paddle tilt while HOME was held (log only)")
  a.add_argument("log", type=Path)
  a.add_argument("--home", type=float, nargs=6, default=HOME_DEFAULT.tolist())
  r = sub.add_parser("run", help="Hold HOME on the real arm and fit gravity_bias_nm (moves the arm)")
  r.add_argument("--config", type=Path, default=None)
  r.add_argument("--checkpoint", type=Path, default=None, help="Read gains/HOME from this run's params/env.yaml")
  r.add_argument("--iterations", type=int, default=3)
  r.add_argument("--approach-rad", type=float, default=0.05, help="Approach HOME from HOME +- this [rad]")
  r.add_argument("--approach-speed", type=float, default=0.1, help="[rad/s] (moves take >= 1 s)")
  r.add_argument("--settle-s", type=float, default=2.0)
  r.add_argument("--measure-s", type=float, default=2.0)
  r.add_argument("--gain", type=float, default=0.9)
  r.add_argument("--tol-deg", type=float, default=0.1)
  r.add_argument("--max-bias-nm", type=float, nargs=6, default=[2.0, 2.0, 2.0, 1.5, 1.0, 1.0])
  r.add_argument("--max-step-nm", type=float, default=1.0, help="Max change of the bias per iteration")
  r.add_argument("--from-zero", action="store_true", help="Start from bias 0 instead of the config value")
  r.add_argument("--check", action="store_true",
                 help="Only move to HOME from the start pose (as run_real.py does), hold and report")
  r.add_argument("--write", action="store_true", help="Write the result to motors.gravity_bias_nm")
  r.add_argument("--out", type=Path, default=Path("logs/home_calib"))
  r.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  args = ap.parse_args()
  {"analyze": cmd_analyze, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
  main()
