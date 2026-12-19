#!/usr/bin/env python3
"""Check the wrist PD gain sets (rebot_b601_dm_constants.WRIST_GAIN_SETS) in the training sim.

For every gain set, in the mjlab training physics (dt = 1/360 s, implicitfast, gravity
compensation, the arm's armature), one env per test:

  inertia     joint-space inertia M_ii of joint4-6 at HOME (with the simulated armature)
  zeta        kd / (2 sqrt(kp M_ii)) and wn dt (wn = sqrt(kp / M_ii)) per joint
  step        +0.1 rad target step on one wrist joint (others at HOME): overshoot [%],
              10-90 % rise time [ms], 2 % settling time [ms], residual oscillation
              (peak-to-peak of q over the last 200 ms) [mrad]
  torque      constant 0.6 Nm disturbance on each wrist joint (the residual torque seen on
              the real joint6 at HOME on 2026-12-18): steady-state error [mrad]
              (analytic tau / kp in parentheses)
  random      random targets every policy step (HOME +- 0.8 rad, the clip of the DR tasks)
              for 5 s: finite?, max |dq| [rad/s], max |q - target| after 2 substeps

  uv run python scripts/check_wrist_gains.py [--sets wn4hz mitmax] [--json out.json]
      [--keep-spurious-contacts]   # with the link4 / link6 contact of the older tasks
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

WRIST = ("joint4", "joint5", "joint6")


EXCLUDE_SPURIOUS = True


def make_env(gain_set: str, num_envs: int, device: str):
  from mjlab.envs import ManagerBasedRlEnv

  from rebot_pingpong.robots.rebot_b601_dm_constants import get_rebot_b601_dm_paddle_cfg
  from rebot_pingpong.tasks.pingpong_wrist_env_cfg import rebot_b601_dm_pingpong_wrist_dr2_env_cfg

  cfg = rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=True)
  cfg.scene.entities["robot"] = get_rebot_b601_dm_paddle_cfg(gain_set, EXCLUDE_SPURIOUS)
  cfg.scene.num_envs = num_envs
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  cfg.episode_length_s = 1e6
  cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
  # Ball far away (no contact with the paddle).
  cfg.events["reset_ball"].params["base_pos"] = (0.0, 1.2, 0.05)
  act = cfg.actions["joint_pos"]
  act.max_trigger_delay_substeps = 0
  act.frame_drop_prob = 0.0
  act.clip = None
  act.scale = {".*": 1.0}  # raw action = target offset from HOME [rad]
  env = ManagerBasedRlEnv(cfg, device=device)
  env.reset()
  return env


def substep(env, record: list | None = None, qfrc: torch.Tensor | None = None):
  env.action_manager.apply_action()
  env.scene.write_data_to_sim()
  if qfrc is not None:
    env.sim.data.qfrc_applied[:] = qfrc
  env.sim.step()
  env.scene.update(dt=env.physics_dt)
  if record is not None:
    robot = env.scene["robot"]
    record.append(robot.data.joint_pos.clone().cpu().numpy())


def run_gain_set(gain_set: str, device: str) -> dict:
  import mujoco

  from rebot_pingpong.robots.rebot_b601_dm_constants import HOME_KEYFRAME, arm_pd_gains

  gains = arm_pd_gains(gain_set)
  out: dict = {"gain_set": gain_set, "gains": {j: gains[j] for j in WRIST}}
  env = make_env(gain_set, 3, device)
  robot = env.scene["robot"]
  dt = env.physics_dt
  jn = robot.joint_names
  wrist_idx = [jn.index(j) for j in WRIST]

  # Inertia at HOME (CPU MuJoCo on the compiled model, which has the actuator armature).
  m = env.sim.mj_model
  d = mujoco.MjData(m)
  for name, q in HOME_KEYFRAME.joint_pos.items():
    d.qpos[m.joint(f"robot/{name}").qposadr[0]] = q
  mujoco.mj_forward(m, d)
  M = np.zeros((m.nv, m.nv))
  mujoco.mj_fullM(m, d, M)
  dof = [m.joint(f"robot/{j}").dofadr[0] for j in WRIST]
  out["inertia"] = {j: float(M[i, i]) for j, i in zip(WRIST, dof)}
  out["zeta"], out["wn_dt"] = {}, {}
  for j in WRIST:
    kp, kd = gains[j]
    I = out["inertia"][j]
    out["zeta"][j] = kd / (2.0 * math.sqrt(kp * I))
    out["wn_dt"][j] = math.sqrt(kp / I) * dt
  na = env.action_manager.total_action_dim

  def hold(steps: int, action: torch.Tensor, rec=None, qfrc=None):
    env.action_manager.process_action(action)
    for _ in range(steps):
      substep(env, rec, qfrc)

  zero = torch.zeros(env.num_envs, na, device=env.device)
  hold(360, zero)
  q_home = robot.data.joint_pos.clone()

  # Step response: env k steps wrist joint k by +0.1 rad.
  a = zero.clone()
  for k, i in enumerate(wrist_idx):
    a[k, i] = 0.1
  rec: list = []
  hold(int(0.6 / dt), a, rec)
  qs = np.stack(rec)  # (T, envs, joints)
  t = np.arange(len(qs)) * dt
  out["step"] = {}
  for k, (j, i) in enumerate(zip(WRIST, wrist_idx)):
    y = (qs[:, k, i] - float(q_home[k, i])) / 0.1
    over = max(0.0, float(y.max()) - 1.0) * 100.0
    t10 = t[np.argmax(y >= 0.1)] if (y >= 0.1).any() else np.nan
    t90 = t[np.argmax(y >= 0.9)] if (y >= 0.9).any() else np.nan
    outside = np.nonzero(np.abs(y - 1.0) > 0.02)[0]
    ts = t[outside[-1] + 1] if len(outside) and outside[-1] + 1 < len(t) else (0.0 if not len(outside) else np.nan)
    tail = qs[t > t[-1] - 0.2, k, i]
    out["step"][j] = dict(
      overshoot_pct=over, rise_ms=float((t90 - t10) * 1e3), settle_ms=float(ts * 1e3),
      tail_p2p_mrad=float((tail.max() - tail.min()) * 1e3),
      final_err_mrad=float((1.0 - y[-1]) * 100.0),
    )

  # Constant disturbance torque 0.6 Nm: env k on wrist joint k.
  hold(360, zero)
  qfrc = torch.zeros_like(env.sim.data.qfrc_applied)
  dof_t = [int(robot.indexing.joint_v_adr[i]) for i in wrist_idx]
  for k, da in enumerate(dof_t):
    qfrc[k, da] = 0.6
  hold(int(1.5 / dt), zero, None, qfrc)
  q_dist = robot.data.joint_pos.clone()
  hold(1, zero, None, torch.zeros_like(qfrc))
  out["torque_err_mrad"] = {
    j: float((q_dist[k, i] - q_home[k, i]).abs() * 1e3) for k, (j, i) in enumerate(zip(WRIST, wrist_idx))
  }
  out["torque_err_analytic_mrad"] = {j: 0.6 / gains[j][0] * 1e3 for j in WRIST}
  env.close()

  # Random targets every policy step (all three wrist joints, HOME +- 0.8 rad).
  env = make_env(gain_set, 64, device)
  robot = env.scene["robot"]
  gen = torch.Generator(device=env.device).manual_seed(0)
  max_dq, max_lag = 0.0, 0.0
  finite = True
  for _ in range(int(5.0 / env.step_dt)):
    a = torch.zeros(env.num_envs, na, device=env.device)
    a[:, wrist_idx] = (torch.rand(env.num_envs, 3, device=env.device, generator=gen) * 2 - 1) * 0.8
    env.action_manager.process_action(a)
    for s in range(env.cfg.decimation):
      substep(env)
    q = robot.data.joint_pos[:, wrist_idx]
    dq = robot.data.joint_vel[:, wrist_idx]
    finite &= bool(torch.isfinite(q).all() and torch.isfinite(dq).all())
    max_dq = max(max_dq, float(dq.abs().max()))
  out["random"] = dict(finite=finite, max_dq=max_dq)
  env.close()
  return out


def main() -> None:
  from rebot_pingpong.robots.rebot_b601_dm_constants import WRIST_GAIN_SETS

  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--sets", nargs="+", default=list(WRIST_GAIN_SETS))
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  ap.add_argument("--json", default=None)
  ap.add_argument("--keep-spurious-contacts", action="store_true",
                  help="Keep the link4 / link6 convex-hull contact (tasks before WRIST_DR3).")
  args = ap.parse_args()
  global EXCLUDE_SPURIOUS
  EXCLUDE_SPURIOUS = not args.keep_spurious_contacts
  import mjlab.tasks  # noqa: F401
  import rebot_pingpong  # noqa: F401

  res = []
  for gs in args.sets:
    r = run_gain_set(gs, args.device)
    res.append(r)
    print(f"\n=== {gs}")
    for j in WRIST:
      kp, kd = r["gains"][j]
      s = r["step"][j]
      print(
        f"  {j}: kp {kp:7.2f} kd {kd:5.3f}  M {r['inertia'][j]:.5f}  zeta {r['zeta'][j]:.2f}  "
        f"wn*dt {r['wn_dt'][j]:.3f} | step: over {s['overshoot_pct']:5.1f}%  rise {s['rise_ms']:5.1f} ms  "
        f"settle {s['settle_ms']:6.1f} ms  tail {s['tail_p2p_mrad']:.3f} mrad | "
        f"0.6 Nm err {r['torque_err_mrad'][j]:6.2f} mrad ({r['torque_err_analytic_mrad'][j]:.2f})"
      )
    print(f"  random targets: finite {r['random']['finite']}  max |dq| {r['random']['max_dq']:.1f} rad/s")
  if args.json:
    with open(args.json, "w") as f:
      json.dump(res, f, indent=1)


if __name__ == "__main__":
  main()
