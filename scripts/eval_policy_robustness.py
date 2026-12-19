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

Wrist DR2 / DR3 conditions (2026-12-19; tilt 0, ball fit estimator of the run, the
run's own lost-ball rule; hold_obs_on_frame_drop always on):
  dr2       drop 0.1 / 0.3, bounce 10 deg                (= DR2 training at the end)
  dr2_b20   drop 0.1 / 0.3, bounce 20 deg                (= DR2 fine-tune at the end)
  occ90     dr2 + ball lost with p 0.9 while within 5 cm above the paddle
  occ90_b20 dr2_b20 + the same occlusion                 (= DR3 fine-tune at the end)

Reward hacking metrics (all conditions; per hit = totals over all episodes / hits):
  jpath_hit   joint-space path of the moving joints per hit [rad] (sum |dq| dt, L1)
  ppath_hit   paddle center path per hit [cm]
  home_cm     mean paddle center distance from its HOME position [cm]
  ret_cm      mean "return toward HOME" between consecutive hits [cm]: for each
              interval, mean(d(hit k), d(hit k+1)) - min d in between (d = paddle
              distance from HOME); ~0 when the paddle stays where it hits
  qret        the same with d = |q - q_HOME| of the moving joints [rad]
  tilt_deg    mean tilt of the paddle face from horizontal [deg]
  jerk_rms    RMS joint jerk of the moving joints [rad/s^3]: 2nd difference of the joint
              velocity at the policy rate / dt^2 (from the 4th step of each episode)
  tgt_acc_rms RMS 2nd difference of the joint target / dt^2 [rad/s^2] (command smoothness)
  apex_cm     mean apex of the ball center above the paddle center between hits [cm]
              (target of the bounce height reward: 22 cm)
  dq_p99      99th percentile of |dq| of the moving joints [rad/s]
  occl, extrap, held  fraction of policy steps with the ball occluded / extrapolated /
              target held (DR3 runs only report extrap; held counts every held step)

The task is chosen from the checkpoint's experiment dir (wrist_dr2 -> Wrist-DR2,
all_joints_dr3 -> AllJoints-DR3, ...; wrist DR / recurrent as before), and the action
cfg and ball_state_camera parameters of the run's params/env.yaml are applied (CLI
overrides used in training, e.g. the lost-ball rule), then the condition.
--lost-ball-frames K overrides the lost-ball rule of every checkpoint (K >= 0: the
policy runs on the extrapolated ball for K lost frames; works for DR2 checkpoints too).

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
  "dr2": dict(drop=0.1, stay=0.3, tilt_std=0.0, fwd_tilt=0.0, bounce=10.0, hold=True),
  "dr2_b20": dict(drop=0.1, stay=0.3, tilt_std=0.0, fwd_tilt=0.0, bounce=20.0, hold=True),
  "occ90": dict(drop=0.1, stay=0.3, tilt_std=0.0, fwd_tilt=0.0, bounce=10.0, hold=True, occ=0.9),
  "occ90_b20": dict(drop=0.1, stay=0.3, tilt_std=0.0, fwd_tilt=0.0, bounce=20.0, hold=True, occ=0.9),
}

EXPERIMENT_TASKS = {
  "rebot_b601_dm_pingpong_wrist_dr2": "Mjlab-PingPong-Bounce-Wrist-DR2-Rebot-B601-DM",
  "rebot_b601_dm_pingpong_all_joints_dr2": "Mjlab-PingPong-Bounce-AllJoints-DR2-Rebot-B601-DM",
  "rebot_b601_dm_pingpong_wrist_dr3": "Mjlab-PingPong-Bounce-Wrist-DR3-Rebot-B601-DM",
  "rebot_b601_dm_pingpong_all_joints_dr3": "Mjlab-PingPong-Bounce-AllJoints-DR3-Rebot-B601-DM",
}

# Fields of the run's action cfg that are copied into the evaluation env (the rest
# is set by the condition).
_ACTION_FIELDS = (
  "lost_ball_extrapolate_frames", "lost_ball_min_height_m", "lost_ball_hold_target",
  "near_paddle_occlusion_height_m", "near_paddle_occlusion_radius_m", "post_hit_drop_steps",
  "max_trigger_delay_substeps", "max_target_speed_rad_s", "clip", "scale",
)
_BALL_FIELDS = (
  "latency_range", "pos_bias_std", "pos_noise_std", "vel_noise_std", "pos_vel_noise_corr",
  "fit_n_max", "fit_n_min",
)


def task_of(checkpoint: Path) -> str:
  exp = checkpoint.parent.parent.name
  if exp in EXPERIMENT_TASKS:
    return EXPERIMENT_TASKS[exp]
  return RNN_TASK if is_recurrent_run(checkpoint) else MLP_TASK


def apply_run_env_yaml(env_cfg, checkpoint: Path) -> None:
  """Copy the run's action / ball estimator settings (CLI overrides in training)."""
  from rebot_pingpong_real.policy.loader import load_plain_yaml

  path = checkpoint.parent / "params" / "env.yaml"
  if not path.exists():
    return
  env = load_plain_yaml(path)
  act_y = env["actions"]["joint_pos"]
  act = env_cfg.actions["joint_pos"]
  for f in _ACTION_FIELDS:
    if f in act_y and hasattr(act, f):
      v = act_y[f]
      if isinstance(v, list):
        v = tuple(v)
      if f == "clip" and isinstance(v, dict):
        v = {k: tuple(x) for k, x in v.items()}
      setattr(act, f, v)
  ball_y = env["observations"]["actor"]["terms"].get("ball_state_camera", {}).get("params", {})
  if "ball_state_camera" in env_cfg.observations["actor"].terms:
    ball = env_cfg.observations["actor"].terms["ball_state_camera"].params
    for f in _BALL_FIELDS:
      if f in ball_y:
        v = ball_y[f]
        ball[f] = tuple(v) if isinstance(v, list) else v


def is_recurrent_run(checkpoint: Path) -> bool:
  from rebot_pingpong_real.policy.loader import load_plain_yaml

  agent = checkpoint.parent / "params" / "agent.yaml"
  if agent.exists():
    return load_plain_yaml(agent)["actor"].get("class_name") == "RNNModel"
  sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
  return any(k.startswith("rnn.") for k in sd)


def evaluate(
  checkpoint: Path, cond: dict, num_envs: int, seed: int, device: str, hold_obs: bool = False,
  lost_ball_frames: int | None = None, trace_path: Path | None = None, trace_envs: int = 8,
) -> dict:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  task = task_of(checkpoint)
  play = bool(cond.get("play", False))
  env_cfg = load_env_cfg(task, play=play)
  if not play:
    apply_run_env_yaml(env_cfg, checkpoint)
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
  # checkpoint alike when --hold-obs is given (always in the DR2 / DR3 conditions, and
  # whenever the task needs it).
  act.hold_obs_on_frame_drop = (
    hold_obs or bool(cond.get("hold", False)) or bool(getattr(act, "hold_obs_on_frame_drop", False))
  ) and not (play and getattr(act, "lost_ball_extrapolate_frames", -1) < 0)
  if hasattr(act, "near_paddle_occlusion_prob"):
    act.near_paddle_occlusion_prob = float(cond.get("occ", 0.0))
  elif cond.get("occ", 0.0) > 0.0:
    raise ValueError("this code version has no near_paddle_occlusion_prob")
  if lost_ball_frames is not None and not play:
    act.lost_ball_extrapolate_frames = int(lost_ball_frames)
  for name in ("bounce_dir_std", "near_paddle_occlusion"):
    if name in env_cfg.curriculum:
      env_cfg.curriculum[name].params["enabled"] = False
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
  dq_samples: list[torch.Tensor] = []
  last_vz = torch.zeros(n, device=dev)
  prev_a = None
  # Reward hacking metrics.
  jnt_ids = torch.nonzero(moving).flatten() if moving is not None else torch.arange(6, device=dev)
  jpath = torch.zeros(n, device=dev)
  ppath = torch.zeros(n, device=dev)
  home_sum = torch.zeros(n, device=dev)
  steps_cnt = torch.zeros(n, device=dev)
  home_p = None
  prev_p = None
  d_last_hit = torch.full((n,), float("nan"), device=dev)
  d_min = torch.full((n,), float("inf"), device=dev)
  ret_sum = torch.zeros(n, device=dev)
  ret_cnt = torch.zeros(n, device=dev)
  qret_sum = torch.zeros(n, device=dev)
  q_last_hit = torch.full((n,), float("nan"), device=dev)
  q_min = torch.full((n,), float("inf"), device=dev)
  tilt_sum = torch.zeros(n, device=dev)
  # Smoothness: joint jerk = 2nd difference of the joint velocity (policy rate) / dt^2,
  # target accel = 2nd difference of the joint target / dt^2 (moving joints).
  dq_hist = [None, None]
  tg_hist = [None, None]
  jerk_sq = torch.zeros(n, device=dev)
  tacc_sq = torch.zeros(n, device=dev)
  smooth_cnt = torch.zeros(n, device=dev)
  apex_cur = torch.zeros(n, device=dev)
  apex_sum = torch.zeros(n, device=dev)
  apex_cnt = torch.zeros(n, device=dev)
  occl_cnt = torch.zeros(n, device=dev)
  extrap_cnt = torch.zeros(n, device=dev)
  held_cnt = torch.zeros(n, device=dev)
  trace: dict[str, list] = {k: [] for k in ("q", "target", "paddle", "ball", "hit", "held", "occl", "extrap", "active")}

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
      # Held target: the applied raw action is not the policy's (clipped) action.
      clip = agent_cfg.clip_actions
      a_sent = a.clamp(-clip, clip) if clip else a
      held = ~torch.isclose(term._raw_actions, a_sent).all(-1)
      held_cnt += (held & active & ~done & (step_before > 0)).float()
      occl_cnt += (getattr(term, "ball_occluded_now", torch.zeros_like(done)) & active & ~done).float()
      extrap_cnt += (getattr(term, "ball_extrapolated_now", torch.zeros_like(done)) & active & ~done).float()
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
      # Hacking metrics (steps of the first episode only, not the reset step).
      ok = active & ~done
      dq = robot.data.joint_vel[:, jnt_ids]
      dq_samples.append(dq[ok].abs().flatten().cpu())
      jpath += torch.where(ok, dq.abs().sum(-1) * dt, 0.0)
      p_rel = paddle - robot.data.root_link_pos_w
      if home_p is None:
        home_p = p_rel.clone()  # first step after reset: HOME (+- reset noise)
        from rebot_pingpong.robots.rebot_b601_dm_constants import HOME_PADDLE_CENTER_POS
        home_p[:] = torch.tensor(HOME_PADDLE_CENTER_POS, device=dev)
        prev_p = p_rel.clone()
      ppath += torch.where(ok, torch.norm(p_rel - prev_p, dim=-1), 0.0)
      prev_p = p_rel.clone()
      dh = torch.norm(p_rel - home_p, dim=-1)
      home_sum += torch.where(ok, dh, 0.0)
      steps_cnt += ok.float()
      d_min = torch.where(ok, torch.minimum(d_min, dh), d_min)
      closed = hit & ~torch.isnan(d_last_hit)
      ret_sum += torch.where(closed, 0.5 * (d_last_hit + dh) - d_min, 0.0)
      ret_cnt += closed.float()
      d_last_hit = torch.where(hit, dh, d_last_hit)
      d_min = torch.where(hit, dh, d_min)
      # The same in joint space (moving joints, L2 distance from HOME [rad]).
      dqh = torch.norm(robot.data.joint_pos[:, jnt_ids] - term._offset[:, jnt_ids], dim=-1)
      q_min = torch.where(ok, torch.minimum(q_min, dqh), q_min)
      closed_q = hit & ~torch.isnan(q_last_hit)
      qret_sum += torch.where(closed_q, 0.5 * (q_last_hit + dqh) - q_min, 0.0)
      q_last_hit = torch.where(hit, dqh, q_last_hit)
      q_min = torch.where(hit, dqh, q_min)
      tg = term._processed_actions[:, jnt_ids].clone()
      if dq_hist[0] is not None:
        okj = ok & (step_before >= 3)
        jk = (dq - 2.0 * dq_hist[1] + dq_hist[0]) / (dt * dt)
        ta = (tg - 2.0 * tg_hist[1] + tg_hist[0]) / (dt * dt)
        jerk_sq += torch.where(okj, (jk ** 2).mean(-1), 0.0)
        tacc_sq += torch.where(okj, (ta ** 2).mean(-1), 0.0)
        smooth_cnt += okj.float()
      dq_hist = [dq_hist[1] if dq_hist[1] is not None else dq.clone(), dq.clone()]
      tg_hist = [tg_hist[1] if tg_hist[1] is not None else tg.clone(), tg.clone()]
      # Apex of the ball above the paddle between hits (closed at the next hit).
      rel_z = ball.data.root_link_pos_w[:, 2] - paddle[:, 2]
      apex_sum += torch.where(hit & (apex_cur > 0), apex_cur, 0.0)
      apex_cnt += (hit & (apex_cur > 0)).float()
      apex_cur = torch.where(hit, torch.zeros_like(apex_cur), torch.maximum(apex_cur, rel_z))
      quat = robot.data.site_quat_w[:, site]
      nz = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)  # z of the face normal
      tilt_sum += torch.where(ok, torch.rad2deg(torch.arccos(nz.clamp(-1.0, 1.0))), 0.0)
      if trace_path is not None:
        k = slice(0, trace_envs)
        trace["q"].append(robot.data.joint_pos[k].cpu().numpy())
        trace["target"].append(term._processed_actions[k].cpu().numpy())
        trace["paddle"].append(p_rel[k].cpu().numpy())
        trace["ball"].append((ball.data.root_link_pos_w - robot.data.root_link_pos_w)[k].cpu().numpy())
        trace["hit"].append(hit[k].cpu().numpy())
        trace["held"].append(held[k].cpu().numpy())
        trace["occl"].append(getattr(term, "ball_occluded_now", torch.zeros_like(done))[k].cpu().numpy())
        trace["extrap"].append(getattr(term, "ball_extrapolated_now", torch.zeros_like(done))[k].cpu().numpy())
        trace["active"].append(ok[k].cpu().numpy())
      last_vz = torch.where(done, torch.zeros_like(vz), vz)
      ep_len = torch.where(active, step_before.float() + 1.0, ep_len)
      new_done = active & done
      timeout |= new_done & base.reset_time_outs
      first_done |= new_done
      policy.reset(dones)  # recurrent: zero the state of reset envs (MLP: no-op)
      prev_a = torch.where(done.unsqueeze(-1), torch.zeros_like(a), prev_a)

  speeds = torch.cat(tgt_speeds).numpy() if tgt_speeds else np.zeros(1)
  dqs = torch.cat(dq_samples).numpy() if dq_samples else np.zeros(1)
  if trace_path is not None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(trace_path, dt=dt, home_q=term._offset[0].cpu().numpy(),
                        **{k: np.stack(v) for k, v in trace.items()})
  tot_hits = float(hits.sum().clamp(min=1.0))
  tot_steps = float(steps_cnt.sum().clamp(min=1.0))
  res = dict(
    jpath_hit=float(jpath.sum()) / tot_hits,
    ppath_hit=float(ppath.sum()) * 100.0 / tot_hits,
    home_cm=float(home_sum.sum()) * 100.0 / tot_steps,
    ret_cm=float(ret_sum.sum() / ret_cnt.sum().clamp(min=1.0)) * 100.0,
    qret=float(qret_sum.sum() / ret_cnt.sum().clamp(min=1.0)),
    tilt_deg=float(tilt_sum.sum()) / tot_steps,
    apex_cm=float(apex_sum.sum() / apex_cnt.sum().clamp(min=1.0)) * 100.0,
    jerk_rms=float(torch.sqrt(jerk_sq.sum() / smooth_cnt.sum().clamp(min=1.0))),
    tgt_acc_rms=float(torch.sqrt(tacc_sq.sum() / smooth_cnt.sum().clamp(min=1.0))),
    dq_p99=float(np.percentile(dqs, 99)),
    occl=float(occl_cnt.sum()) / tot_steps,
    extrap=float(extrap_cnt.sum()) / tot_steps,
    held=float(held_cnt.sum()) / tot_steps,
    lost_ball_frames=int(getattr(act, "lost_ball_extrapolate_frames", -1)),
    checkpoint=str(checkpoint),
    task=task,
    recurrent=is_recurrent_run(checkpoint),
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
  ap.add_argument("--lost-ball-frames", type=int, default=None,
                  help="Override the lost-ball rule of every checkpoint (-1 = hold, "
                  ">= 0 = extrapolate that many lost frames, then hold).")
  ap.add_argument("--tag", default="", help="Suffix of the condition name in the JSON.")
  ap.add_argument("--trace-dir", type=Path, default=None,
                  help="Save time series of the first 8 envs to <dir>/<run>_<ckpt>_<cond>.npz.")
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
      tp = None
      if args.trace_dir is not None:
        tp = args.trace_dir / f"{ck.parent.name}_{ck.stem}_{c}{args.tag}.npz"
      r = evaluate(ck, CONDITIONS[c], args.num_envs, args.seed, device, args.hold_obs,
                   args.lost_ball_frames, tp)
      r["condition"] = c + ("+hold" if args.hold_obs else "") + (
        f"+x{args.lost_ball_frames}" if args.lost_ball_frames is not None else "") + args.tag
      results.append(r)
      print(f"{r['condition']:10s} hits {r['hits']:6.2f}  len {r['len_s']:5.2f} s  timeout "
            f"{r['timeout']:.2f}  arate {r['arate']:.4f}  jpath/hit {r['jpath_hit']:.3f}  "
            f"ppath/hit {r['ppath_hit']:5.1f} cm  home {r['home_cm']:4.1f} cm  ret {r['ret_cm']:4.2f} cm  qret {r['qret']:.3f}  tilt {r['tilt_deg']:4.1f}  apex {r['apex_cm']:4.1f} cm  jerk {r['jerk_rms']:7.0f}  tacc {r['tgt_acc_rms']:6.0f}  "
            f"dq99 {r['dq_p99']:5.1f}  occl {r['occl']:.3f} extrap {r['extrap']:.3f} held {r['held']:.3f}  "
            f"{'GRU' if r['recurrent'] else 'MLP'}  {ck}", flush=True)
      if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
  main()
