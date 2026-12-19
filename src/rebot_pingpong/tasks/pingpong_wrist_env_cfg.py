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



# Wrist DR2: the conditions decided on 2026-12-18 (docs/env_conditions_20261218.md).
DR2_POS_BIAS_STD_M: float = 0.01
"""Episode-constant ball position offset per axis (calibration error) [m]."""
DR2_POS_NOISE_STD_M: float = 0.005
"""Detection error of a single frame per axis (white) [m]; position and velocity
are then estimated from these detections by the real estimator's parabola fit."""
DR2_FIT_N_MAX: int = 15
"""Detections per fit (configs/real_robot.yaml estimator.n_max)."""
DR2_FIT_N_MIN: int = 3
"""Detections a segment needs before its fit is valid (estimator.n_min)."""
DR2_BOUNCE_HEIGHT_M: float = 0.22
"""Target bounce height above the paddle of ball_bounce_height (the base task's)."""


def rebot_b601_dm_pingpong_wrist_dr2_env_cfg(
  play: bool = False, bounce_height: float = DR2_BOUNCE_HEIGHT_M, all_joints: bool = False
) -> ManagerBasedRlEnvCfg:
  """Wrist DR with small ball errors and no paddle mount tilt.

  Changes from rebot_b601_dm_pingpong_wrist_dr_env_cfg (training only; play mode is
  the same noise-free play environment):

  - Ball state from the real estimator's logic (ball_state_camera fit_n_max): each
    non-dropped frame is a detection with bias 1 cm (per episode; was 3 cm) and
    white noise 0.5 cm per frame, and position / velocity are the least-squares
    parabola fit (known gravity) over the last 15 detections of the segment; a hit
    starts a new segment, valid after 3 detections (target held until then). No
    separate velocity noise. (The old lumped 3 cm AR(1) fit noise alone cut the
    hits of the best wrist DR policy from 38 to 4.6 per 15 s episode,
    docs/recurrent_policy_report_20261218.md section 0.1.)
  - hold_obs_on_frame_drop on (the fit needs the drop decision before the
    observations; an MLP is unaffected).
  - Paddle mount tilt: 0 for now. An MLP has no memory and can only tolerate an
    episode-constant error, not correct it (docs/env_conditions_20261218.md).
  - Frame drops 10 % every episode (burst stay 0.3) as in the curriculum runs;
    post-hit blind 3..5 steps, latency 10..40 ms and the bounce direction scatter
    (curriculum, see scripts/train_wrist_dr2.sh) as in wrist DR.
  - action_rate_l2 weight -0.5 (the best of -0.05 / -0.1 / -0.5 on 2026-12-18).
  - bounce_height: target of the ball_bounce_height reward (default 0.22 m).
  - all_joints: move joint1-6 (action scale 0.5 each as in the base task) instead
    of joint3-6, every target clipped to HOME +- WRIST_TARGET_HALF_RANGE_RAD (the
    real runner applies the clip from params/env.yaml). Everything else the same.
  """
  cfg = rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=play)
  if all_joints:
    act = cfg.actions["joint_pos"]
    act.scale = dict(REBOT_B601_DM_ACTION_SCALE)
    home = cfg.scene.entities["robot"].init_state.joint_pos
    act.clip = {
      name: (home[name] - WRIST_TARGET_HALF_RANGE_RAD, home[name] + WRIST_TARGET_HALF_RANGE_RAD)
      for name in REBOT_B601_DM_ACTION_SCALE
    }
  cfg.rewards["ball_bounce_height"].params["target_height"] = bounce_height
  cfg.rewards["action_rate_l2"].weight = -0.5
  if not play:
    act = cfg.actions["joint_pos"]
    act.frame_drop_rate_range = (0.1, 0.1)
    act.frame_drop_burst_stay = 0.3
    act.hold_obs_on_frame_drop = True
    cfg.events["paddle_mount"].params["tilt_std_deg"] = 0.0
    ball = cfg.observations["actor"].terms["ball_state_camera"].params
    ball.update(
      pos_bias_std=DR2_POS_BIAS_STD_M,
      pos_noise_std=DR2_POS_NOISE_STD_M,
      vel_noise_std=0.0,
      pos_vel_noise_corr=0.0,
      fit_n_max=DR2_FIT_N_MAX,
      fit_n_min=DR2_FIT_N_MIN,
    )
  return cfg


# Wrist DR3 (2026-12-19, docs/gain_occlusion_report_20261219.md).
DR3_WRIST_GAIN_SET: str = "zeta1"
"""rebot_b601_dm_constants.WRIST_GAIN_SETS entry for joint4-6 (joint1-3 unchanged)."""
DR3_OCCLUSION_PROB: float = 0.9
"""Near-paddle occlusion probability at the end of its curriculum (and the default)."""
DR3_OCCLUSION_HEIGHT_M: float = 0.05
DR3_LOST_BALL_EXTRAPOLATE_FRAMES: int = 2
"""Lost frames in a row on which the policy runs on the extrapolated ball."""
DR3_LOST_BALL_MIN_HEIGHT_M: float = 0.02
DR3_LOST_BALL_HOLD_TARGET: bool = False
"""False (adopted 2026-12-19 from the screening): after the extrapolated frames the policy
keeps running on the frozen ball state (ball_obs_age tells its age)."""
DR3_HOME_ANCHOR_WEIGHT: float = 0.3
DR3_ACTION_RATE_WEIGHT: float = -0.5
DR3_BALL_AGE_CAP_FRAMES: int = 10


def rebot_b601_dm_pingpong_wrist_dr3_env_cfg(
  play: bool = False, bounce_height: float = DR2_BOUNCE_HEIGHT_M, all_joints: bool = False
) -> ManagerBasedRlEnvCfg:
  """Wrist DR2 + stiff wrist gains + ball occlusion near the paddle + lost-ball rule.

  Changes from rebot_b601_dm_pingpong_wrist_dr2_env_cfg:

  - Wrist PD gains: WRIST_GAIN_SETS[DR3_WRIST_GAIN_SET] (zeta 1, as stiff as the MIT
    limits allow; the real robot reads them from params/env.yaml).
  - The link4 / link6 convex-hull contact that blocked joint5 is excluded
    (rebot_b601_dm_constants.SPURIOUS_SELF_CONTACTS).
  - Near-paddle occlusion: a frame captured while the ball is within 5 cm above the
    paddle face loses the ball with probability DR3_OCCLUSION_PROB (curriculum term
    ``near_paddle_occlusion``, off by default: turn it on from the command line,
    see scripts/train_wrist_dr3.sh).
  - Lost-ball rule (CameraTriggeredJointPositionActionCfg.lost_ball_*): on the first
    DR3_LOST_BALL_EXTRAPOLATE_FRAMES lost frames in a row the policy runs on the ball
    extrapolated from the last fit; after that the target is held. Random drops and
    post-hit blind steps are lost frames too (the real runner cannot tell them apart).
  - Observation ``ball_obs_age`` (actor and critic): frames since the last fresh ball
    state / 10. New observation size: checkpoints of older tasks cannot be loaded.
  - paddle_home_anchor / action_rate_l2 weights: DR3_HOME_ANCHOR_WEIGHT /
    DR3_ACTION_RATE_WEIGHT.
  """
  from rebot_pingpong.robots.rebot_b601_dm_constants import get_rebot_b601_dm_paddle_cfg
  from mjlab.managers.observation_manager import ObservationTermCfg

  cfg = rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=play, bounce_height=bounce_height, all_joints=all_joints)
  robot = get_rebot_b601_dm_paddle_cfg(DR3_WRIST_GAIN_SET, exclude_spurious_contacts=True)
  robot.init_state = cfg.scene.entities["robot"].init_state
  cfg.scene.entities["robot"] = robot
  act = cfg.actions["joint_pos"]
  act.hold_obs_on_frame_drop = True
  act.lost_ball_extrapolate_frames = DR3_LOST_BALL_EXTRAPOLATE_FRAMES
  act.lost_ball_min_height_m = DR3_LOST_BALL_MIN_HEIGHT_M
  act.lost_ball_hold_target = DR3_LOST_BALL_HOLD_TARGET
  act.near_paddle_occlusion_height_m = DR3_OCCLUSION_HEIGHT_M
  act.near_paddle_occlusion_prob = 0.0 if play else DR3_OCCLUSION_PROB
  age = ObservationTermCfg(
    func=pingpong_mdp.ball_obs_age,
    params={"action_name": "joint_pos", "age_cap_frames": DR3_BALL_AGE_CAP_FRAMES},
  )
  cfg.observations["actor"].terms["ball_obs_age"] = age
  cfg.observations["critic"].terms["ball_obs_age"] = age
  cfg.rewards["paddle_home_anchor"].weight = DR3_HOME_ANCHOR_WEIGHT
  cfg.rewards["action_rate_l2"].weight = DR3_ACTION_RATE_WEIGHT
  if not play:
    cfg.curriculum["near_paddle_occlusion"] = CurriculumTermCfg(
      func=pingpong_mdp.action_cfg_linear_curriculum,
      params={
        "enabled": False,
        "action_name": "joint_pos",
        "attr": "near_paddle_occlusion_prob",
        "start_value": 0.0,
        "end_value": DR3_OCCLUSION_PROB,
        "start_iter": 500,
        "end_iter": 3000,
        "steps_per_iter": 32,
      },
    )
  return cfg


def rebot_b601_dm_pingpong_wrist_dr_train_view_env_cfg(
  base: ManagerBasedRlEnvCfg | None = None,
) -> ManagerBasedRlEnvCfg:
  """Wrist DR training conditions, for watching with `uv run play`.

  Play mode normally turns every disturbance off. This config keeps the training
  environment (rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=False)) with the settings
  at the end of scripts/train_wrist_dr_curriculum.sh (= the "train" condition of
  scripts/eval_policy_robustness.py): frame drops 10 % (burst stay 0.3), post-hit blind
  3..5 steps, bounce direction std 10 deg, paddle mount tilt std 5 deg, ball error
  (bias 3 cm, fit noise 3 cm / 0.3 m/s, latency 10..40 ms), observation corruption.
  Episodes end after 15 s as in training.

  With base = rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=False) the wrist DR2
  defaults are kept instead (only the bounce scatter is fixed at VIEW_BOUNCE_DEG).

  Each disturbance can be changed through an environment variable read when the
  task is registered (so set it on the play command line), for example
    VIEW_POS_NOISE=0 uv run play Mjlab-PingPong-Bounce-Wrist-DR-TrainView-Rebot-B601-DM ...
  VIEW_DROP (rate), VIEW_BURST_STAY, VIEW_BLIND (0 = off), VIEW_BOUNCE_DEG,
  VIEW_TILT_DEG (mount tilt std), VIEW_POS_BIAS [m], VIEW_POS_NOISE [m],
  VIEW_VEL_NOISE [m/s], VIEW_LATENCY_MAX [s] (min stays 10 ms).
  """
  import os

  def f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))

  # base: a training (play=False) config, by default the wrist DR one.
  cfg = base if base is not None else rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=False)
  act = cfg.actions["joint_pos"]
  drop = f("VIEW_DROP", 0.1)
  act.frame_drop_rate_range = (drop, drop)
  act.frame_drop_burst_stay = f("VIEW_BURST_STAY", 0.3)
  if f("VIEW_BLIND", 1.0) == 0.0:
    act.post_hit_drop_steps = None
  act.bounce_dir_std_deg = f("VIEW_BOUNCE_DEG", 10.0)
  cfg.curriculum.pop("bounce_dir_std", None)  # fixed std, no iteration counter in play
  mount = cfg.events["paddle_mount"].params
  mount["tilt_std_deg"] = f("VIEW_TILT_DEG", mount["tilt_std_deg"])
  ball = cfg.observations["actor"].terms["ball_state_camera"].params
  ball["pos_bias_std"] = f("VIEW_POS_BIAS", ball["pos_bias_std"])
  ball["pos_noise_std"] = f("VIEW_POS_NOISE", ball["pos_noise_std"])
  ball["vel_noise_std"] = f("VIEW_VEL_NOISE", ball["vel_noise_std"])  # not with the fit
  lat_min, lat_max = ball["latency_range"]
  ball["latency_range"] = (lat_min, max(lat_min, f("VIEW_LATENCY_MAX", lat_max)))
  return cfg
