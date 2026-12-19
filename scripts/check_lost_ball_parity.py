#!/usr/bin/env python3
"""Check that the real runner's lost-ball rule matches the simulation's.

1. Unit checks of rebot_pingpong_real.policy.lost_ball.LostBallRule (fresh /
   extrapolated / hold / frozen / legacy).
2. Parity with the simulation: runs the Wrist-DR3 training env (near-paddle occlusion
   0.9, drops, post-hit blind; zero policy or a checkpoint) and, for every env and
   policy step, feeds what the real runner would get (valid ball state = the sim's
   fresh fit frames, its position / velocity, the estimator prediction = the last
   fresh fit extrapolated with gravity, None when the sim's estimator has no usable
   fit, the paddle z) into LostBallRule. Compared per step with the simulation:
     - mode: sim extrapolated <-> EXTRAPOLATED, sim held target <-> HOLD
     - the observed ball state on extrapolated frames
     - the ball_obs_age observation (sim term vs. the real ObservationBuilder's)

  uv run python scripts/check_lost_ball_parity.py [--checkpoint model.pt] [--frames K]
      [--no-hold] [--steps 400] [--num-envs 64]
Exit code 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from rebot_pingpong_real.policy.lost_ball import EXTRAPOLATED, FRESH, FROZEN, HOLD, LostBallRule


def unit_checks() -> None:
  g = 9.8

  def predict_from(p0, v0, t0):
    def f(t):
      tau = t - t0
      p = p0 + v0 * tau - 0.5 * g * tau * tau * np.array([0, 0, 1.0])
      v = v0 - g * tau * np.array([0, 0, 1.0])
      return p, v, np.eye(3)
    return f

  p0, v0 = np.array([0.47, 0.0, 0.80]), np.array([0.0, 0.0, -1.0])
  pred = predict_from(p0, v0, 0.0)
  r = LostBallRule(2, 0.02, True)
  assert r.step(True, p0, v0, 0.0, 0.57, pred).mode == FRESH
  s1 = r.step(False, p0, v0, 1 / 90, 0.57, pred)
  assert s1.mode == EXTRAPOLATED and s1.lost_frames == 1
  assert np.allclose(s1.pos, pred(1 / 90)[0])
  assert r.step(False, p0, v0, 2 / 90, 0.57, pred).mode == EXTRAPOLATED
  assert r.step(False, p0, v0, 3 / 90, 0.57, pred).mode == HOLD  # lost 3 > 2
  assert r.step(True, p0, v0, 4 / 90, 0.57, pred).lost_frames == 0
  # Guard: prediction below the paddle + 2 cm.
  r = LostBallRule(2, 0.02, True)
  r.step(True, p0, v0, 0.0, 0.79, pred)
  assert r.step(False, p0, v0, 1 / 90, 0.79, pred).mode == HOLD
  # No fit.
  r = LostBallRule(2, 0.02, True)
  r.step(True, p0, v0, 0.0, 0.57, pred)
  assert r.step(False, p0, v0, 1 / 90, 0.57, lambda t: None).mode == HOLD
  # Frozen (no hold): the last shown state (the extrapolated one) is repeated.
  r = LostBallRule(1, 0.02, False)
  r.step(True, p0, v0, 0.0, 0.57, pred)
  e = r.step(False, p0, v0, 1 / 90, 0.57, pred)
  f = r.step(False, p0, v0, 2 / 90, 0.57, pred)
  assert e.mode == EXTRAPOLATED and f.mode == FROZEN and np.allclose(f.pos, e.pos) and f.lost_frames == 2
  # K = 0: never extrapolate.
  r = LostBallRule(0, 0.02, True)
  r.step(True, p0, v0, 0.0, 0.57, pred)
  assert r.step(False, p0, v0, 1 / 90, 0.57, pred).mode == HOLD
  # Legacy rule (checkpoints before 2026-12-19): time limit, 2 cm guard.
  r = LostBallRule(-1, 0.02, True, legacy_predict_max_s=0.0)
  r.step(True, p0, v0, 0.0, 0.57, pred)
  assert r.step(False, p0, v0, 1 / 90, 0.57, pred).mode == HOLD
  r = LostBallRule(-1, 0.02, True, legacy_predict_max_s=0.15)
  r.step(True, p0, v0, 0.0, 0.57, pred)
  assert all(r.step(False, p0, v0, k / 90, 0.57, pred).mode == EXTRAPOLATED for k in range(1, 6))
  print("[unit] LostBallRule: all checks passed")


def parity(args) -> int:
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import rebot_pingpong  # noqa: F401
  from rebot_pingpong_real.policy.observation import TERMS, ObsInputs

  task = "Mjlab-PingPong-Bounce-Wrist-DR3-Rebot-B601-DM"
  cfg = load_env_cfg(task, play=False)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = 7
  act = cfg.actions["joint_pos"]
  act.near_paddle_occlusion_prob = 0.9
  act.bounce_dir_std_deg = 10.0
  if args.frames is not None:
    act.lost_ball_extrapolate_frames = args.frames
  act.lost_ball_hold_target = not args.no_hold
  for name in ("bounce_dir_std", "near_paddle_occlusion"):
    cfg.curriculum[name].params["enabled"] = False
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg, device=device)
  policy = None
  if args.checkpoint:
    from dataclasses import asdict

    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    agent_cfg = load_rl_cfg(task)
    wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(task)(wenv, asdict(agent_cfg), device=device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
  term = env.action_manager.get_term("joint_pos")
  om = env.observation_manager
  names = om._group_obs_term_names["actor"]
  est = om._group_obs_term_cfgs["actor"][names.index("ball_state_camera")].func
  age_i = sum(om._group_obs_term_dim["actor"][i][0] for i in range(names.index("ball_obs_age")))
  robot = env.scene["robot"]
  site = robot.site_names.index("nominal_paddle_center")
  k, hold_target = term.cfg.lost_ball_extrapolate_frames, term.cfg.lost_ball_hold_target
  min_h, g = term.cfg.lost_ball_min_height_m, est._g
  rules = [LostBallRule(k, min_h, hold_target) for _ in range(env.num_envs)]
  last_fit = [None] * env.num_envs  # (p0, v0, t0) of the last fresh frame
  from tensordict import TensorDict

  env.reset()
  n_cmp = n_bad = 0
  counts = {FRESH: 0, EXTRAPOLATED: 0, HOLD: 0, FROZEN: 0}
  with torch.inference_mode():
    obs_now = env.observation_manager.compute()
    for _ in range(args.steps):
      # State that decided this step's observation (computed after the last step).
      step = env.episode_length_buf.clone()
      lost = term.ball_lost_frames.clone()
      extrap = term.ball_extrapolated_now.clone()
      shown = est._fit_out.clone()
      xfit_ok = est._xfit_ok.clone()
      paddle_z = robot.data.site_pos_w[:, site, 2].clone()
      age_obs = obs_now["actor"][:, age_i].clone()
      # The fit time of a fresh frame = its capture time.
      t_cap = est._xfit_t0.clone()
      hold_req = term._extra_hold.clone() if term._extra_hold is not None else torch.zeros_like(extrap)
      if policy is not None:
        a = policy(TensorDict(dict(obs_now), batch_size=[env.num_envs]))
      else:
        a = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
      obs_now = env.step(a)[0]
      for e in range(env.num_envs):
        if int(step[e]) == 0:
          rules[e].reset()
          last_fit[e] = None
        fresh = int(lost[e]) == 0
        p, v = shown[e, 0].cpu().numpy(), shown[e, 1].cpu().numpy()
        if fresh:
          last_fit[e] = (p.copy(), v.copy(), float(t_cap[e]))

        def predict(t, e=e):
          if last_fit[e] is None or not bool(xfit_ok[e]):
            return None
          p0, v0, t0 = last_fit[e]
          tau = t - t0
          return (p0 + v0 * tau - np.array([0, 0, 0.5 * g * tau * tau]),
                  v0 - np.array([0, 0, g * tau]), None)

        # Capture time of this frame: sim t - latency (the predict only needs it).
        t_frame = float(step[e]) * est._step_dt - float(est._latency[e])
        t_frame = max(t_frame, 0.0)
        lb = rules[e].step(fresh, p, v, t_frame, float(paddle_z[e]), predict)
        counts[lb.mode] += 1
        sim_mode = FRESH if fresh else (EXTRAPOLATED if bool(extrap[e]) else (HOLD if bool(hold_req[e]) else FROZEN))
        ok = lb.mode == sim_mode and lb.lost_frames == int(lost[e])
        if ok and lb.mode == EXTRAPOLATED:
          ok = np.allclose(lb.pos, p, atol=2e-3) and np.allclose(lb.vel, v, atol=2e-2)
        x = ObsInputs(np.zeros(6), np.zeros(6), None, None, np.zeros(6), np.zeros(6), lb.lost_frames,
                      term_age_cap)
        ok &= abs(float(TERMS["ball_obs_age"][1](x)[0]) - float(age_obs[e])) < 1e-6
        n_cmp += 1
        if not ok:
          n_bad += 1
          if n_bad <= 10:
            print(f"  mismatch env {e} step {int(step[e])}: real {lb.mode} lost {lb.lost_frames} | "
                  f"sim {sim_mode} lost {int(lost[e])} age {float(age_obs[e]):.2f}")
  env.close()
  print(f"[parity] K={k} hold_target={hold_target}: {n_cmp} env-steps, {n_bad} mismatches; "
        f"modes {counts}")
  return 1 if n_bad else 0


term_age_cap = 10


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", default=None)
  ap.add_argument("--frames", type=int, default=None)
  ap.add_argument("--no-hold", action="store_true")
  ap.add_argument("--steps", type=int, default=400)
  ap.add_argument("--num-envs", type=int, default=32)
  args = ap.parse_args()
  unit_checks()
  sys.exit(parity(args))


if __name__ == "__main__":
  main()
