#!/usr/bin/env python3
"""Evaluate wrist DR checkpoints (MLP or recurrent) under the same fixed conditions.

The training curves (Episode_Metrics/hits_per_episode, rewards) of runs trained under
different conditions (frame drop rate, paddle mount tilt, curriculum) are not directly
comparable. This script runs every checkpoint in the training environment of the
wrist DR task (observation noise, latency, ball error ON, like training) with the
condition overrides below, for exactly one full episode per env (15 s cap), and
reports per checkpoint and condition:

  hits      mean hits per episode (ball vz - -> + within 8 cm of the true paddle)
  len_s     mean episode length [s] (15 s = time out = never dropped the ball)
  timeout   fraction of episodes that reached the 15 s cap
  arate     mean ||a_t - a_{t-1}||^2 of the raw policy output (what action_rate_l2
            penalizes), over steps 2.. of each episode
  tgt_p99   99th percentile of the wrist / joint3 target speed |dtarget| / dt [rad/s]

Conditions (name: drop rate / burst stay, mount tilt, bounce direction std):
  train   0.1 / 0.3, N(0, 5 deg) per axis, 10 deg  (= baseline training at the end)
  hard    0.2 / 0.3, N(0, 10 deg) per axis, 10 deg
  tilt8   0.1 / 0.3, fixed 8 deg forward tilt,   10 deg  (one large constant offset)
  easy    0.0,       no tilt,                     0 deg   (sensor noise still on)
  play    the play environment of the task (what `uv run play` shows): no frame drops,
          no post-hit blind steps, no bounce scatter, no paddle mount tilt, no ball
          measurement error / corruption; episodes capped at 15 s like the others

A recurrent actor is detected from the run's params/agent.yaml (class_name RNNModel);
its hidden state is zeroed for every env that resets, as in training.

  uv run python scripts/eval_policy_robustness.py \\
      --checkpoint logs/rsl_rl/<exp>/<run>/model_4999.pt [more .pt] \\
      --conditions train hard tilt8 --out logs/grid/eval.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

MLP_TASK = "Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM"
RNN_TASK = "Mjlab-PingPong-Bounce-Wrist-DR-Recurrent-Rebot-B601-DM"

CONDITIONS = {
  # drop rate, burst stay, tilt std [deg], fixed forward tilt [deg], bounce std [deg]
  "train": dict(drop=0.1, stay=0.3, tilt_std=5.0, fwd_tilt=0.0, bounce=10.0),
  "hard": dict(drop=0.2, stay=0.3, tilt_std=10.0, fwd_tilt=0.0, bounce=10.0),
  "tilt8": dict(drop=0.1, stay=0.3, tilt_std=0.0, fwd_tilt=8.0, bounce=10.0),
  "easy": dict(drop=0.0, stay=0.0, tilt_std=0.0, fwd_tilt=0.0, bounce=0.0),
  "play": dict(drop=0.0, stay=0.0, tilt_std=0.0, fwd_tilt=0.0, bounce=0.0, play=True),
}


def is_recurrent_run(checkpoint: Path) -> bool:
  from rebot_pingpong_real.policy.loader import load_plain_yaml

  agent = checkpoint.parent / "params" / "agent.yaml"
  if agent.exists():
    return load_plain_yaml(agent)["actor"].get("class_name") == "RNNModel"
  sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
  return any(k.startswith("rnn.") for k in sd)


def evaluate(
  checkpoint: Path, cond: dict, num_envs: int, seed: int, device: str, hold_obs: bool = False
) -> dict:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  task = RNN_TASK if is_recurrent_run(checkpoint) else MLP_TASK
  play = bool(cond.get("play", False))
  env_cfg = load_env_cfg(task, play=play)
  if play:
    env_cfg.episode_length_s = 15.0  # play mode: endless; same cap as the others
  agent_cfg = load_rl_cfg(task)
  env_cfg.scene.num_envs = num_envs
  env_cfg.seed = seed
  act = env_cfg.actions["joint_pos"]
  act.frame_drop_rate_range = (cond["drop"], cond["drop"])
  act.frame_drop_burst_stay = cond["stay"]
  act.bounce_dir_std_deg = cond["bounce"]
  # Dropped frames repeat the last ball state (what the real robot sees), for every
  # checkpoint alike when --hold-obs is given.
  act.hold_obs_on_frame_drop = hold_obs
  if "bounce_dir_std" in env_cfg.curriculum:
    env_cfg.curriculum["bounce_dir_std"].params["enabled"] = False
  if "paddle_mount" in env_cfg.events:  # absent in play mode (no tilt)
    mount = env_cfg.events["paddle_mount"].params
    mount["tilt_std_deg"] = cond["tilt_std"]
    mount["forward_tilt_range_deg"] = (cond["fwd_tilt"], cond["fwd_tilt"])

  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=device), clip_actions=agent_cfg.clip_actions
  )
  runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  base = env.unwrapped
  term = base.action_manager.get_term("joint_pos")
  robot = base.scene["robot"]
  ball = base.scene["ball"]
  site = robot.site_names.index("paddle_center")
  vz_adr = ball.data.indexing.free_joint_v_adr[2]
  # Joints the policy moves (scale != 0: joint3-6); joint1-2 stay at HOME.
  moving = (term._scale[0] != 0.0) if isinstance(term._scale, torch.Tensor) else None
  dt = float(base.step_dt)
  max_steps = int(round(base.max_episode_length)) + 2

  n = base.num_envs
  dev = base.device
  first_done = torch.zeros(n, dtype=torch.bool, device=dev)  # first episode finished
  hits = torch.zeros(n, device=dev)
  ep_len = torch.zeros(n, device=dev)
  timeout = torch.zeros(n, dtype=torch.bool, device=dev)
  arate_sum = torch.zeros(n, device=dev)
  arate_cnt = torch.zeros(n, device=dev)
  tgt_speeds: list[torch.Tensor] = []
  last_vz = torch.zeros(n, device=dev)
  prev_a = None

  # A fresh start for every env (the wrapper's first observation follows a reset).
  env.reset()
  policy.reset()
  obs = env.get_observations()
  t0 = time.time()
  with torch.inference_mode():
    for _ in range(max_steps):
      if bool(first_done.all()):
        break
      active = ~first_done
      step_before = base.episode_length_buf.clone()
      tgt_before = term._processed_actions.clone()
      a = policy(obs)
      if prev_a is not None:
        d = ((a - prev_a) ** 2).sum(-1)
        ok = active & (step_before > 0)
        arate_sum += torch.where(ok, d, 0.0)
        arate_cnt += ok.float()
      prev_a = a.clone()
      obs, _, dones, _ = env.step(a)
      done = dones.bool()
      sp = ((term._processed_actions - tgt_before).abs() / dt)
      if moving is not None:
        sp = sp[:, moving]
      keep = active & ~done & (step_before > 0)
      tgt_speeds.append(sp[keep].flatten().cpu())
      # Hit: ball vz - -> + near the true paddle (as metrics.ball_hit_count). Envs that
      # just reset show the new episode's ball; skip them.
      vz = ball.data.data.qvel[:, vz_adr]
      paddle = robot.data.site_pos_w[:, site]
      near = torch.norm(ball.data.root_link_pos_w - paddle, dim=-1) < 0.08
      hit = near & (last_vz < 0) & (vz > 0) & active & ~done
      hits += hit.float()
      last_vz = torch.where(done, torch.zeros_like(vz), vz)
      ep_len = torch.where(active, step_before.float() + 1.0, ep_len)
      new_done = active & done
      timeout |= new_done & base.reset_time_outs
      first_done |= new_done
      policy.reset(dones)  # recurrent: zero the state of reset envs (MLP: no-op)
      prev_a = torch.where(done.unsqueeze(-1), torch.zeros_like(a), prev_a)

  speeds = torch.cat(tgt_speeds).numpy() if tgt_speeds else np.zeros(1)
  res = dict(
    checkpoint=str(checkpoint),
    task=task,
    recurrent=task == RNN_TASK,
    envs=n,
    finished=int(first_done.sum()),
    hits=float(hits.mean()),
    hits_std=float(hits.std()),
    len_s=float(ep_len.mean()) * dt,
    timeout=float(timeout.float().mean()),
    arate=float((arate_sum.sum() / arate_cnt.sum().clamp(min=1)).item()),
    tgt_p99=float(np.percentile(speeds, 99)),
    wall_s=time.time() - t0,
  )
  env.close()
  return res


def main() -> None:
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("--checkpoint", nargs="+", required=True, type=Path)
  ap.add_argument("--conditions", nargs="+", default=["train", "hard", "tilt8"],
                  choices=list(CONDITIONS))
  ap.add_argument("--num-envs", type=int, default=1024)
  ap.add_argument("--seed", type=int, default=12345)
  ap.add_argument("--device", default=None)
  ap.add_argument("--out", type=Path, default=None, help="JSON (appended per result).")
  ap.add_argument("--hold-obs", action="store_true",
                  help="Evaluate with hold_obs_on_frame_drop (dropped frames repeat the "
                  "last ball state, as on the robot) for every checkpoint.")
  args = ap.parse_args()

  import mjlab.tasks  # noqa: F401  (fills the task registry)
  import rebot_pingpong  # noqa: F401

  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  results = []
  if args.out is not None and args.out.exists():
    results = json.loads(args.out.read_text())
  for ck in args.checkpoint:
    for c in args.conditions:
      torch.manual_seed(args.seed)
      r = evaluate(ck, CONDITIONS[c], args.num_envs, args.seed, device, args.hold_obs)
      r["condition"] = c + ("+hold" if args.hold_obs else "")
      results.append(r)
      print(f"{c:6s} hits {r['hits']:6.2f}  len {r['len_s']:5.2f} s  timeout "
            f"{r['timeout']:.2f}  arate {r['arate']:.4f}  tgt_p99 {r['tgt_p99']:6.2f}  "
            f"{'GRU' if r['recurrent'] else 'MLP'}  {ck}", flush=True)
      if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
  main()
