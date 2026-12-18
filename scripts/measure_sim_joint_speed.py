#!/usr/bin/env python3
"""Measure how fast the trained policy moves each joint in simulation.

The real robot clips the change of the joint target per command
(motors.max_target_speed_rad_s in configs/real_robot.yaml). The limit should sit a
little above what the policy does in normal simulated play, so that it never acts
during a normal bounce (no extra sim-to-real gap) but stops a runaway command.

This script runs the checkpoint in the training environment (domain randomization
and observation noise ON, like training) and reports per joint:

  target speed   |target[k] - target[k-1]| / policy_dt   [rad/s]  <- what is clipped
  target accel   |change of the target speed| / policy_dt [rad/s^2]
  joint speed    |dq| measured at every physics substep  [rad/s]
  tracking err   |target - q| at every physics substep   [rad]

each as max and 99.9th percentile, split into the episode start (first --start-s
seconds after a reset, when the policy takes over from HOME) and the rest.

  uv run python scripts/measure_sim_joint_speed.py \
      --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt

Paste the printed "max_target_speed_rad_s" line into configs/real_robot.yaml.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

TASK_ID = "Mjlab-PingPong-Bounce-Rebot-B601-DM"
JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


def main() -> None:
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("--checkpoint", required=True, type=Path)
  ap.add_argument("--task", default=TASK_ID,
                  help="Task id of the run (e.g. Mjlab-PingPong-Bounce-Wrist-DR2-Rebot-B601-DM, "
                       "Mjlab-PingPong-Bounce-AllJoints-DR2-Rebot-B601-DM)")
  ap.add_argument("--num-envs", type=int, default=256)
  ap.add_argument("--seconds", type=float, default=30.0, help="Simulated time per env.")
  ap.add_argument("--start-s", type=float, default=0.1,
                  help="Episode start window reported separately [s].")
  ap.add_argument("--margin", type=float, default=1.2,
                  help="Suggested limit = margin x max target speed.")
  ap.add_argument("--windows", type=int, nargs="+", default=[1, 5, 10, 20, 45],
                  help="Window lengths [commands] for the net displacement table.")
  ap.add_argument("--play-cfg", action="store_true",
                  help="Use the play config (no observation noise) instead of training.")
  ap.add_argument("--device", default=None)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", type=Path, default=None, help="Optional JSON with the results.")
  args = ap.parse_args()

  import mjlab.tasks  # noqa: F401  (fills the task registry)
  import rebot_pingpong  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(args.seed)
  env_cfg = load_env_cfg(args.task, play=args.play_cfg)
  agent_cfg = load_rl_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=device), clip_actions=agent_cfg.clip_actions
  )
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  base = env.unwrapped
  term = base.action_manager.get_term("joint_pos")
  robot = base.scene["robot"]
  jids = term._target_ids
  policy_dt = float(base.step_dt)
  start_steps = int(round(args.start_s / policy_dt))
  n = base.num_envs

  # Per policy step: target speed / accel and the episode step it belongs to.
  step_rec: dict[str, list[torch.Tensor]] = {
    "speed": [], "accel": [], "ep_step": [], "target": [], "q": []
  }
  # Per physics substep: joint speed and tracking error.
  sub_rec: dict[str, list[torch.Tensor]] = {"dq": [], "err": [], "ep_step": []}
  prev_speed = torch.zeros(n, len(JOINTS), device=base.device)

  orig_process, orig_apply = term.process_actions, term.apply_actions

  def process_actions(actions: torch.Tensor) -> None:
    nonlocal prev_speed
    before = term._processed_actions.clone()  # = HOME right after a reset
    ep = base.episode_length_buf.clone()
    prev_speed[ep == 0] = 0.0  # the arm starts at rest
    orig_process(actions)
    speed = (term._processed_actions - before) / policy_dt
    step_rec["speed"].append(speed.abs().cpu())
    step_rec["accel"].append(((speed - prev_speed) / policy_dt).abs().cpu())
    step_rec["ep_step"].append(ep.cpu())
    step_rec["target"].append(term._processed_actions.clone().cpu())
    step_rec["q"].append(robot.data.joint_pos[:, jids].clone().cpu())
    prev_speed = speed

  def apply_actions() -> None:
    orig_apply()
    # Target applied in this substep vs the joint state at its start (both in the
    # true joint frame: the action term already removed the encoder bias).
    target = robot.data.joint_pos_target[:, jids]
    q = robot.data.joint_pos[:, jids]
    sub_rec["dq"].append(robot.data.joint_vel[:, jids].abs().cpu())
    sub_rec["err"].append((target - q).abs().cpu())
    sub_rec["ep_step"].append(base.episode_length_buf.clone().cpu())

  term.process_actions, term.apply_actions = process_actions, apply_actions

  n_steps = int(round(args.seconds / policy_dt))
  n_done = n_timeout = 0
  ep_len_sum = 0.0
  obs = env.get_observations()
  t0 = time.time()
  with torch.inference_mode():
    for k in range(n_steps):
      ep_before = base.episode_length_buf.clone()
      obs, _, dones, _ = env.step(policy(obs))
      done = dones.bool()
      n_done += int(done.sum())
      n_timeout += int((done & base.reset_time_outs).sum())
      ep_len_sum += float((ep_before[done] + 1).sum()) * policy_dt
      if (k + 1) % 200 == 0:
        print(f"  step {k + 1}/{n_steps} ({time.time() - t0:.0f} s)", flush=True)

  print(f"\n{n} envs x {args.seconds:.0f} s simulated, policy_dt = {policy_dt * 1e3:.2f} ms, "
        f"config = {'play' if args.play_cfg else 'training'}")
  if n_done:
    print(f"episodes finished: {n_done} (time out {n_timeout}, terminated "
          f"{n_done - n_timeout}), mean length of finished ones {ep_len_sum / n_done:.1f} s")
  else:
    print("no episode finished (every env kept the ball up the whole time)")

  def stats(rec: dict[str, list[torch.Tensor]], key: str) -> dict[str, np.ndarray]:
    x = torch.cat(rec[key]).numpy()  # (steps * envs, 6)
    ep = torch.cat(rec["ep_step"]).numpy()
    out = {}
    for name, mask in (("start", ep < start_steps), ("after", ep >= start_steps)):
      v = x[mask]
      out[f"{name}_max"] = v.max(0)
      out[f"{name}_p999"] = np.percentile(v, 99.9, axis=0)
    out["all_max"] = x.max(0)
    return out

  results = {
    "target_speed_rad_s": stats(step_rec, "speed"),
    "target_accel_rad_s2": stats(step_rec, "accel"),
    "joint_speed_rad_s": stats(sub_rec, "dq"),
    "tracking_err_rad": stats(sub_rec, "err"),
  }

  hdr = f"{'':22s}" + "".join(f"{j:>9s}" for j in JOINTS)
  for title, r in results.items():
    print(f"\n{title}  (start = first {args.start_s:.2f} s of an episode)")
    print(hdr)
    for row in ("start_max", "start_p999", "after_max", "after_p999"):
      print(f"  {row:20s}" + "".join(f"{v:9.3f}" for v in r[row]))

  # Net displacement over a window of W commands: |x[k] - x[k-W]|. Before the
  # episode start the arm held HOME, so the window start is HOME there.
  home = term._target_from_raw(torch.zeros_like(term._raw_actions))[0].cpu().numpy()
  ep_all = torch.stack(step_rec["ep_step"]).numpy()  # (steps, envs)
  print(f"\nnet displacement over W commands [rad]  (W x {policy_dt * 1e3:.1f} ms)")
  print(hdr)
  for key in ("target", "q"):
    x = torch.stack(step_rec[key]).numpy()  # (steps, envs, 6)
    for w in args.windows:
      prev = np.empty_like(x)
      prev[:w] = home
      prev[w:] = x[:-w]
      prev[ep_all < w] = home
      d = np.abs(x - prev).reshape(-1, len(JOINTS))
      results[f"{key}_disp_w{w}_rad"] = {"all_max": d.max(0),
                                          "all_p999": np.percentile(d, 99.9, axis=0)}
      for row, v in (("max", d.max(0)), ("p999", np.percentile(d, 99.9, axis=0))):
        print(f"  {key:6s} W={w:<3d} {row:9s}" + "".join(f"{u:9.3f}" for u in v))

  # Range of the target / measured angle around HOME (to compare with the real-robot clips
  # motors.max_target_from_home_rad and the joint limits).
  print("\nangle relative to HOME [rad]: signed min / max, and 99.9th percentile of |.|")
  for key in ("target", "q"):
    x = torch.stack(step_rec[key]).numpy().reshape(-1, len(JOINTS)) - home
    results[f"{key}_from_home_rad"] = {
      "min": x.min(0), "max": x.max(0), "abs_p999": np.percentile(np.abs(x), 99.9, axis=0),
      "abs_max": np.abs(x).max(0)}
    for row, v in (("min", x.min(0)), ("max", x.max(0)), ("|.| p99.9", np.percentile(np.abs(x), 99.9, axis=0))):
      print(f"  {key:6s} {row:10s}" + "".join(f"{u:9.3f}" for u in v))

  vmax = results["target_speed_rad_s"]["all_max"]
  limit = np.ceil(vmax * args.margin * 10.0) / 10.0  # round up to 0.1 rad/s
  print(f"\nmax target speed over everything      : {np.round(vmax, 2).tolist()}")
  print(f"suggested limit (x{args.margin}, rounded up)  :")
  print(f"  max_target_speed_rad_s: {limit.tolist()}")
  print(f"  (= max change per command at {1 / policy_dt:.0f} Hz: "
        f"{np.round(limit * policy_dt, 3).tolist()} rad)")

  if args.out is not None:
    data = {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in results.items()}
    data.update(
      checkpoint=str(args.checkpoint), num_envs=n, seconds=args.seconds,
      policy_dt=policy_dt, start_s=args.start_s, margin=args.margin,
      suggested_max_target_speed_rad_s=limit.tolist(), joints=list(JOINTS),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2))
    print(f"saved {args.out}")

  env.close()


if __name__ == "__main__":
  main()
