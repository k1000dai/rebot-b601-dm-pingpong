"""Closed-loop policy test with a VIRTUAL ball: real arm (or the sim arm backend) + the real runner's timing.

The policy runs at 90 Hz on the observations rebuilt from the arm's feedback (q, dq, FK paddle) and a synthetic
ball that falls and bounces off the FK paddle plane (point ball, restitution e). The motor command loop runs at
~500 Hz like the runner's motor process. Same script, two backends: --backend real | sim (training-env arm model),
to see whether joint4 oscillates in the closed loop in both.

  uv run python scripts/closed_loop_hil.py --checkpoint logs/<run>/model_X.pt --backend sim --out logs/hil/sim.npz
  uv run python scripts/closed_loop_hil.py --checkpoint ... --backend real --i-understand-this-moves-the-arm
Options for variants: --dq-avg K (moving average of the dq/paddle-velocity observation), --act-delay N (frames).
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
from rebot_pingpong_real.config import PROJECT_ROOT, load_config
from rebot_pingpong_real.perception.types import BallState
from rebot_pingpong_real.policy.loader import TrainedPolicy
from rebot_pingpong_real.policy.observation import ObservationBuilder
from rebot_pingpong_real.robot.kinematics import ArmKinematics
from rebot_pingpong_real.robot.gravity import GravityModel

HOME = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0]); G = 9.8; DT = 1 / 90


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True); ap.add_argument("--backend", choices=["sim", "real"], required=True)
  ap.add_argument("--duration", type=float, default=12.0); ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--restitution", type=float, default=0.6); ap.add_argument("--ball-latency", type=float, default=0.011)
  ap.add_argument("--dq-avg", type=int, default=1); ap.add_argument("--dq-fd", action="store_true", help="observe dq = (q_t - q_prev)/dt instead of the motor-reported dq"); ap.add_argument("--act-delay", type=int, default=0)
  ap.add_argument("--out", type=Path, required=True); ap.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  a = ap.parse_args()
  if a.backend == "real" and not a.i_understand_this_moves_the_arm: sys.exit("add --i-understand-this-moves-the-arm")
  cfg = load_config(None); pol = TrainedPolicy(a.checkpoint); spec = pol.spec; b = ObservationBuilder(spec); K = ArmKinematics()
  gravity = GravityModel(); bias = np.asarray(cfg.motors.gravity_bias_nm, float)
  lim = 0.85
  if a.backend == "sim":
    from rebot_pingpong_real.robot.sim_bus import SimArmParams, SimBus
    p = SimArmParams(kp=list(spec.stiffness), kd=list(spec.damping), effort_limit=list(spec.effort_limit), armature=list(spec.armature),
                     frictionloss=list(spec.frictionloss), viscous_damping=list(spec.viscous_damping), gravity_compensation=spec.gravity_compensation,
                     timestep=spec.sim_timestep, integrator=spec.sim_integrator)
    bus = SimBus(p, HOME + 0.0)
  else:
    from rebot_pingpong_real.robot.motor_bus import MotorbridgeBus
    bus = MotorbridgeBus(cfg.motors, spec.stiffness, spec.damping)
  rng = np.random.default_rng(a.seed)
  def new_ball(t):
    pos = np.array([0.5 + rng.uniform(-0.04, 0.04), rng.uniform(-0.09, 0.0), 0.9]); vel = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), -0.4])
    return pos, vel, t
  rec = []; enabled = False
  import signal
  def _stop(signum, frame): raise KeyboardInterrupt  # SIGTERM / Ctrl+C -> finally: slow return to HOME
  signal.signal(signal.SIGTERM, _stop)
  try:
    bus.open(); fb = bus.wait_feedback(1.0)
    if a.backend == "real":
      sys.path.insert(0, str(Path(__file__).parent)); import sim_real_step_test as st
      bus.enable(); enabled = True; st._ramp(bus, fb.q, HOME, cfg.motors.homing_speed_rad_s, 200.0, [], gravity); time.sleep(0.5)
    else:
      bus.enable(); time.sleep(0.3)
    ball_pos, ball_vel, tb = new_ball(0.0); hist = []; last_action = np.zeros(6); target = HOME.copy(); pending = []
    bt = []; t0 = time.monotonic(); next_pol = 0.0; t_prev = 0.0; fbk = bus.read(); hits = 0; n_ball = 0
    while True:
      t = time.monotonic() - t0
      if t > a.duration: break
      fbk = bus.read()
      if fbk is None: raise RuntimeError("feedback lost")
      q, dq = fbk.q.copy(), fbk.dq.copy()
      # virtual ball physics up to t
      while t_prev < t:
        h = min(0.002, t - t_prev); ball_pos = ball_pos + ball_vel * h - 0.5 * np.array([0, 0, G]) * h * h; ball_vel = ball_vel - np.array([0, 0, G]) * h; t_prev += h
        s = K.paddle(q, dq); n = s.normal; rel = ball_pos - s.pos; vrel = float((ball_vel - s.lin_vel) @ n); dist = float(rel @ n)
        if dist < 0.02 and vrel < 0 and np.linalg.norm(rel - dist * n) < 0.1 and dist > -0.03:
          ball_vel = ball_vel - (1 + a.restitution) * vrel * n; hits += 1; ball_pos = ball_pos + (0.02 - dist) * n
        if ball_pos[2] < 0.25 or ball_pos[2] > 1.4 or abs(ball_pos[0]) > 1.0 or abs(ball_pos[1]) > 0.8: ball_pos, ball_vel, tb = new_ball(t_prev); n_ball += 1
      if t >= next_pol:
        next_pol += DT
        bt.append((t, ball_pos.copy(), ball_vel.copy()))
        tl = t - a.ball_latency; k = max(i for i in range(len(bt)) if bt[i][0] <= tl) if bt[0][0] <= tl else 0
        bpos, bvel = bt[k][1], bt[k][2]
        s = K.paddle(q, dq); hist.append((dq.copy(), s.lin_vel.copy()))
        if a.dq_avg > 1:
          dq_o = np.mean([h[0] for h in hist[-a.dq_avg:]], 0); s.lin_vel = np.mean([h[1] for h in hist[-a.dq_avg:]], 0)
        elif a.dq_fd and len(rec) > 0:
          dq_o = (q - rec[-1][1]) / (t - rec[-1][0]); s = K.paddle(q, dq_o)
        else: dq_o = dq
        ball = BallState(stamp_capture=0, stamp_output=0, valid=True, segment_id=0, hit_event=False, n_obs=5, pos=bpos, vel=bvel)
        obs = b.build(q, dq_o, s, ball, last_action, 0); act = pol(obs); last_action = act
        pending.append(pol.action_to_target(act))
        if len(pending) > a.act_delay: target = np.clip(pending.pop(0), HOME - lim, HOME + lim)
        rec.append((t, q.copy(), dq.copy(), target.copy(), act.copy(), ball_pos.copy(), ball_vel.copy(), s.lin_vel.copy(), s.normal.copy(), s.pos.copy()))
      bus.send(target, gravity(q) + bias)
      time.sleep(0.0015)
  finally:
    try:
      if enabled and a.backend == "real":
        cur = bus.read()
        if cur is not None: st._ramp(bus, cur.q, HOME, cfg.motors.homing_speed_rad_s, 200.0, [], gravity)
    finally:
      # Never cut the torque at the end: the arm is back at HOME (slow ramp above) and keeps holding it.
      # (Closing the bus leaves the motors enabled holding the last command = HOME.)
      bus.close()
  z = list(zip(*rec)); a.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(a.out, t=np.array(z[0]), q=np.array(z[1]), dq=np.array(z[2]), target=np.array(z[3]), action=np.array(z[4]), ball=np.array(z[5]), bvel=np.array(z[6]), pvel=np.array(z[7]), normal=np.array(z[8]), ppos=np.array(z[9]), hits=hits, balls=n_ball)
  act = np.array(z[4]); tg = np.array(z[3]); dqs = np.array(z[2])
  alt = np.abs(act[2:] - 2 * act[1:-1] + act[:-2]).mean(0)
  print("%s: frames %d, virtual hits %d, balls %d | action alternation (mean|2nd diff|) j3..j6 %s | dq std j3..j6 %s | j4 target mean|d| %.3f"
        % (a.backend, len(act), hits, n_ball, np.round(alt[2:], 3), np.round(dqs.std(0)[2:], 2), np.abs(np.diff(tg[:, 3])).mean()))
main()
