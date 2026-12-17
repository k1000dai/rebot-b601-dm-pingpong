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
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from rebot_pingpong.robots.rebot_b601_dm_constants import REBOT_B601_DM_ACTION_SCALE
from rebot_pingpong.tasks import mdp as pingpong_mdp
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


# Joints the DR task moves: joint3 (elbow) on top of the wrist; joint1-2 stay at HOME.
DR_MOVING_JOINTS: tuple[str, ...] = ("joint3", *WRIST_JOINTS)


def rebot_b601_dm_pingpong_wrist_dr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Wrist (+ joint3) bouncing, robust to what broke the first real run (2026-12-06).

  On the real arm the wrist policy saw a valid ball in only ~1/3 of the frames, so it
  ran at an irregular ~30 Hz holding its last (large) target; it also first saw the
  ball only 7 cm above the paddle, already falling at 1.5 m/s. Training changes:

  - joint3 moves too (action scale 0.5 as in the base task, target clipped to
    HOME +-0.8 rad like the wrist); only joint1-2 stay fixed at HOME.

  - Frame drops: each episode draws a drop rate in [0.1, 0.3], drops come in bursts
    (P(drop | drop) = 0.5, mean burst 2 frames). The policy keeps the last target
    and sees the held action, as on the robot.
  - Right after each hit the policy is blind for 3..5 steps (ball lost while it
    merges with the paddle), on top of the random drops.
  - Bounce direction: right after each hit the ball velocity is turned by a random
    angle |N(0, 5 deg)| toward a random azimuth (speed kept).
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
  act.scale = {
    name: (scale if name in DR_MOVING_JOINTS else 0.0)
    for name, scale in REBOT_B601_DM_ACTION_SCALE.items()
  }
  home = cfg.scene.entities["robot"].init_state.joint_pos
  act.clip = {
    name: (home[name] - WRIST_TARGET_HALF_RANGE_RAD, home[name] + WRIST_TARGET_HALF_RANGE_RAD)
    for name in DR_MOVING_JOINTS
  }
  if not play:
    act.frame_drop_rate_range = (0.1, 0.3)
    act.frame_drop_burst_stay = 0.5
    # The camera loses the ball right after each hit (it merges with the paddle).
    act.post_hit_drop_steps = (3, 5)  # 33..56 ms at 90 Hz
    # Bounce direction scatter: velocity turned by |N(0, 5 deg)| after each hit.
    act.bounce_dir_std_deg = 5.0
    # Optional curriculum for that std (off by default; turn on from the command line
    # with --env.curriculum.bounce-dir-std.params.enabled True, see
    # scripts/train_wrist_dr_curriculum.sh). When on, it overrides bounce_dir_std_deg.
    cfg.curriculum["bounce_dir_std"] = CurriculumTermCfg(
      func=pingpong_mdp.bounce_dir_std_curriculum,
      params={
        "enabled": False,
        "action_name": "joint_pos",
        "start_deg": 0.0,
        "end_deg": 10.0,
        "start_iter": 500,
        "end_iter": 2500,
        "steps_per_iter": 32,  # = num_steps_per_env of the PPO runner (rl_cfg.py)
      },
    )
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


# Slow wrist: limits that hold in training and on the real robot alike.
WRIST_SLOW_ACTION_SCALE: float = 0.25
"""Raw action -> target offset [rad] for joint4-6 (wrist DR task: 0.5)."""
WRIST_SLOW_TARGET_HALF_RANGE_RAD: float = 0.5
"""Wrist targets within HOME +- this [rad] (wrist DR task: 0.8)."""
WRIST_SLOW_MAX_TARGET_SPEED_RAD_S: float = 8.0
"""Cap on the wrist target speed [rad/s] (0.089 rad per 90 Hz step)."""


def rebot_b601_dm_pingpong_wrist_slow_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Wrist DR task with limits that keep the real wrist slow.

  The wrist DR policy (DR3, model_8997) uses its target as a torque command: in
  training-config rollouts the target jumps by the full clip range (1.6 rad) in one
  step (target speed p99.9 93..144 rad/s) while the joints move at only 2..5 rad/s
  (p99.9; max 9.6). On the real arm, with a third of the ball states valid, the wrist
  reached ~13 rad/s (2026-12-06 13:43). Changes, all applied identically on the robot
  (the real runner reads them from params/env.yaml):

  - action scale 0.5 -> 0.25 and target range HOME +-0.8 -> +-0.5 rad;
  - target speed <= 8 rad/s (CameraTriggeredJointPositionActionCfg.max_target_speed_rad_s,
    applied with the time since the last applied command, like the motor process).
  These limits are for joint4-6 only; joint3 moves as in the DR task (scale 0.5,
  HOME +-0.8 rad, no speed cap).
  Fine-tune from the wrist DR policy.
  """
  cfg = rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=play)
  act = cfg.actions["joint_pos"]
  # Slow limits apply to the wrist only; joint3 keeps the DR task's scale and clip.
  act.scale = {
    name: (WRIST_SLOW_ACTION_SCALE if name in WRIST_JOINTS else scale)
    for name, scale in act.scale.items()
  }
  home = cfg.scene.entities["robot"].init_state.joint_pos
  act.clip = {
    **act.clip,
    **{
      name: (home[name] - WRIST_SLOW_TARGET_HALF_RANGE_RAD, home[name] + WRIST_SLOW_TARGET_HALF_RANGE_RAD)
      for name in WRIST_JOINTS
    },
  }
  act.max_target_speed_rad_s = {name: WRIST_SLOW_MAX_TARGET_SPEED_RAD_S for name in WRIST_JOINTS}
  return cfg
