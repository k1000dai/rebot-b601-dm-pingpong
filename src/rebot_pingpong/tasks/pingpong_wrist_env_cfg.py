"""Wrist-only bouncing: only joint4-6 move, joint1-3 stay at HOME.

The real shoulder / elbow (joint1-3) have low MIT gains (kp 45, kd <= 5) and large
static friction, so small corrections there are not executed (docs: step tests of
2026-12-05). The wrist joints follow small targets much better. This task keeps the
same observation and 6-D action layout as the base task (so the real-robot runner
needs no change) but sets the action scale of joint1-3 to 0: their target is always
HOME, held by the PD controller (with gravity compensation as in the base task).
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from rebot_pingpong.robots.rebot_b601_dm_constants import REBOT_B601_DM_ACTION_SCALE
from rebot_pingpong.tasks.pingpong_env_cfg import rebot_b601_dm_pingpong_env_cfg

WRIST_JOINTS: tuple[str, ...] = ("joint4", "joint5", "joint6")

# joint1-3 fixed at HOME (scale 0), wrist as in the base task.
WRIST_ONLY_ACTION_SCALE: dict[str, float] = {
  name: (scale if name in WRIST_JOINTS else 0.0) for name, scale in REBOT_B601_DM_ACTION_SCALE.items()
}


# Wrist targets are clipped to HOME +- this [rad] already in training. The base
# task leaves targets unclipped, and its policy uses targets several rad away from
# HOME as a torque command; clipping only on the real robot would change behavior.
# The real runner reads this clip from params/env.yaml and applies the same limit.
WRIST_TARGET_HALF_RANGE_RAD: float = 0.8


def rebot_b601_dm_pingpong_wrist_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = rebot_b601_dm_pingpong_env_cfg(play=play)
  act = cfg.actions["joint_pos"]
  act.scale = dict(WRIST_ONLY_ACTION_SCALE)
  home = cfg.scene.entities["robot"].init_state.joint_pos
  act.clip = {
    name: (home[name] - WRIST_TARGET_HALF_RANGE_RAD, home[name] + WRIST_TARGET_HALF_RANGE_RAD)
    for name in WRIST_JOINTS
  }
  # The ignored joint1-3 outputs must not wander (they still enter the observation
  # through ``actions``): action_rate_l2 already penalizes their changes.
  return cfg


def rebot_b601_dm_pingpong_wrist_dr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Wrist-only bouncing, robust to what broke the first real run (2026-12-06).

  On the real arm the wrist policy saw a valid ball in only ~1/3 of the frames, so it
  ran at an irregular ~30 Hz holding its last (large) target; it also first saw the
  ball only 7 cm above the paddle, already falling at 1.5 m/s. Training changes:

  - Frame drops: each episode draws a drop rate in [0, 0.5], drops come in bursts
    (P(drop | drop) = 0.5, mean burst 2 frames). The policy keeps the last target
    and sees the held action, as on the robot.
  - Right after each hit the policy is blind for 2..10 steps (ball lost while it
    merges with the paddle), on top of the random drops.
  - Ball start: a bit lower and faster than the base task (15..35 cm above the
    paddle, vz -1.0..+0.5 m/s, +-8 cm horizontally). Starts as late as on the real
    run (7 cm above at -1.5 m/s) cut the original wrist policy's episodes from 275
    to 110 steps; the real runner should instead start the policy only when the
    ball is high enough (control.start_height_range_m).
  - Ball measurement error and latency larger (bias / fit noise 3 cm, 0.3 m/s,
    latency 10..40 ms).
  Training from scratch with 0..0.7 drops and 5 cm / -2 m/s starts did not learn
  (episode length ~90 steps); fine-tune from the wrist-only policy instead.
  Play mode keeps the base play settings (no noise) except the ball start.
  """
  cfg = rebot_b601_dm_pingpong_wrist_env_cfg(play=play)
  act = cfg.actions["joint_pos"]
  if not play:
    act.frame_drop_rate_range = (0.0, 0.5)
    act.frame_drop_burst_stay = 0.5
    # The camera loses the ball right after each hit (it merges with the paddle).
    act.post_hit_drop_steps = (2, 10)  # 22..111 ms at 90 Hz
    ball = cfg.observations["actor"].terms["ball_state_camera"].params
    ball.update(
      latency_range=(0.010, 0.040), pos_bias_std=0.03, pos_noise_std=0.03, vel_noise_std=0.3
    )
  rb = cfg.events["reset_ball"].params
  x, y, z = rb["base_pos"]
  rb["base_pos"] = (x, y, z - 0.23 + 0.20)
  rb["xy_range"] = (-0.08, 0.08)
  rb["z_range"] = (-0.05, 0.15)
  rb["vel_z_range"] = (-1.0, 0.5)
  return cfg
