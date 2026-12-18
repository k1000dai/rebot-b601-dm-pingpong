"""mjlab ManagerBasedRlEnvCfg for reBot B601-DM ping-pong ball bouncing."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation import mdp as manipulation_mdp
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from rebot_pingpong.robots.rebot_b601_dm_constants import (
  AIR_DENSITY,
  BALL_CONTACT_STIFFNESS,
  DECIMATION,
  GRAVITY_COMPENSATION,
  HOME_PADDLE_CENTER_POS,
  JOINT_MIN_EFFECTIVE_STEP,
  REBOT_B601_DM_ACTION_SCALE,
  RESTITUTION_CALIBRATION,
  RESTITUTION_RANGE,
  SIM_TIMESTEP,
  get_ping_pong_ball_cfg,
  get_rebot_b601_dm_paddle_cfg,
  set_air_medium,
)
from rebot_pingpong.tasks import mdp as pingpong_mdp

PADDLE_MOUNT_TILT_STD_DEG: float = 5.0
"""Per-episode tilt of the paddle in the gripper [deg, std per axis]. The paddle
(body paddle_link) is turned about the handle end around its x (handle) and y
(across the blade) axes, each ~ N(0, std); not about the face normal. Training only."""


def rebot_b601_dm_pingpong_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the mjlab RL environment configuration for reBot B601-DM ping-pong bouncing."""
  # True striking surface center (follows a randomized paddle mount): rewards,
  # contact / hit detection and the critic.
  paddle_site_cfg = SceneEntityCfg("robot", site_names=("paddle_center",))
  # Nominal one (fixed to the gripper): the actor observes the paddle like the real
  # runner, which computes it from the joint angles with the nominal model and so
  # cannot see how the paddle actually sits in the gripper.
  nominal_paddle_site_cfg = SceneEntityCfg("robot", site_names=("nominal_paddle_center",))

  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=velocity_mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=velocity_mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.25, n_max=0.25),
    ),
    # Ball position (relative to paddle) + velocity as the real camera pipeline
    # reports them. The policy runs once per 90 Hz camera frame, so the observation
    # is the ball state `latency` seconds ago (latency drawn per episode).
    # PROVISIONAL latency_range: replace with the measured value (§10 of
    # perception_architecture.md).
    # Measurement error (see ball_state_camera): position ~2.8 cm std in total
    # = 2 cm episode-constant bias (calibration) + 2 cm slowly drifting fit error.
    # The velocity error (0.2 m/s) is the matching parabola-fit error and is
    # correlated with the position fit error. Off in play mode (like corruption).
    # PROVISIONAL: replace with the B-4 measurement (perception_architecture.md §10).
    "ball_state_camera": ObservationTermCfg(
      func=pingpong_mdp.ball_state_camera,
      params={
        "ball_name": "ball",
        "asset_cfg": nominal_paddle_site_cfg,
        "latency_range": (0.010, 0.030),
        "pos_bias_std": 0.0 if play else 0.02,
        "pos_noise_std": 0.0 if play else 0.02,
        "vel_noise_std": 0.0 if play else 0.2,
        "pos_vel_noise_corr": 0.85,
        "noise_corr_time": 0.1,
      },
    ),
    "paddle_pos": ObservationTermCfg(
      func=pingpong_mdp.paddle_pos_base,
      params={"asset_cfg": nominal_paddle_site_cfg},
    ),
    "paddle_normal": ObservationTermCfg(
      func=pingpong_mdp.paddle_normal_base,
      params={"asset_cfg": nominal_paddle_site_cfg},
    ),
    "paddle_lin_vel": ObservationTermCfg(
      func=pingpong_mdp.paddle_lin_vel_base,
      params={"asset_cfg": nominal_paddle_site_cfg},
    ),
    # The action actually sent to the motors (held one after a dropped frame).
    "actions": ObservationTermCfg(
      func=velocity_mdp.last_action, params={"action_name": "joint_pos"}
    ),
  }

  # Asymmetric actor-critic: the critic is only used in training, so it may see the
  # true, undelayed ball state. This makes value estimation easier.
  critic_terms = {
    name: term for name, term in actor_terms.items() if name != "ball_state_camera"
  }
  # The critic sees the true paddle (randomized mount included).
  for name, func in (
    ("paddle_pos", pingpong_mdp.paddle_pos_base),
    ("paddle_normal", pingpong_mdp.paddle_normal_base),
    ("paddle_lin_vel", pingpong_mdp.paddle_lin_vel_base),
  ):
    critic_terms[name] = ObservationTermCfg(func=func, params={"asset_cfg": paddle_site_cfg})
  critic_terms["ball_pos_rel_paddle"] = ObservationTermCfg(
    func=pingpong_mdp.ball_pos_rel_paddle,
    params={"ball_name": "ball", "asset_cfg": paddle_site_cfg},
  )
  critic_terms["ball_lin_vel"] = ObservationTermCfg(
    func=pingpong_mdp.ball_lin_vel_base,
    params={"ball_name": "ball", "asset_cfg": paddle_site_cfg},
  )

  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  actions: dict[str, ActionTermCfg] = {
    # The real policy runs once per camera frame, so the command interval is
    # 1/90 s +- 1/360 s (one physics substep) and a lost frame skips one command.
    # PROVISIONAL frame_drop_prob: replace with the measured drop rate.
    "joint_pos": pingpong_mdp.CameraTriggeredJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=REBOT_B601_DM_ACTION_SCALE,
      use_default_offset=True,
      max_trigger_delay_substeps=1,
      frame_drop_prob=0.01,
      # Recorded in params/env.yaml so the real robot adds the same feed-forward.
      gravity_compensation=GRAVITY_COMPENSATION,
    )
  }

  events = {
    # Air drag strength per env (drag and Magnus both scale with density).
    "air_density": EventTermCfg(
      func=pingpong_mdp.randomize_air_density,
      mode="reset",
      params={"scale_range": (0.6, 1.4), "nominal_density": AIR_DENSITY},
    ),
    # Ball <-> paddle coefficient of restitution e ~ U(0.54, 0.72) per episode
    # (measured on the real paddle: bounce-height ratio 0.4 -> e = sqrt(0.4) ~= 0.63).
    # e is converted to contact damping with a table measured at SIM_TIMESTEP by
    # scripts/verify_assets.py, so it stays correct if dt changes (re-measure!).
    "ball_restitution": EventTermCfg(
      func=pingpong_mdp.randomize_ball_restitution,
      mode="reset",
      params={
        "restitution_range": RESTITUTION_RANGE,
        "calibration": RESTITUTION_CALIBRATION,
        "stiffness": BALL_CONTACT_STIFFNESS,
        "ball_cfg": SceneEntityCfg("ball", geom_names=("ping_pong_ball_collision",)),
        "paddle_cfg": SceneEntityCfg("robot", geom_names=("paddle_blade_collision",)),
      },
    ),
    "reset_base": EventTermCfg(
      func=velocity_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {},
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=velocity_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.05, 0.05),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "reset_ball": EventTermCfg(
      func=pingpong_mdp.reset_ball_above_paddle,
      mode="reset",
      params={
        "ball_name": "ball",
        "base_pos": (
          HOME_PADDLE_CENTER_POS[0],
          HOME_PADDLE_CENTER_POS[1],
          HOME_PADDLE_CENTER_POS[2] + 0.23,
        ),
        "xy_range": (-0.06, 0.06),
        "z_range": (-0.04, 0.06),
        "vel_xy_range": (-0.16, 0.16),
        "vel_z_range": (-0.50, 0.50),
      },
    ),
  }

  # Contact sensors:
  # 1) Ball <-> Paddle blade contact for bounce detection.
  ball_paddle_contact_cfg = ContactSensorCfg(
    name="ball_paddle_contact",
    primary=ContactMatch(
      mode="geom",
      pattern="ping_pong_ball_collision",
      entity="ball",
    ),
    secondary=ContactMatch(
      mode="geom",
      pattern="paddle_blade_collision",
      entity="robot",
    ),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
  )

  # 2) Arm / paddle <-> Ground collision guard.
  arm_ground_collision_cfg = ContactSensorCfg(
    name="arm_ground_collision",
    primary=ContactMatch(
      mode="subtree",
      pattern="link3",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=2,
  )

  rewards = {
    "alive": RewardTermCfg(
      func=pingpong_mdp.alive_bonus,
      weight=0.5,
    ),
    "ball_xy_center": RewardTermCfg(
      func=pingpong_mdp.ball_xy_centering_reward,
      weight=2.0,
      params={
        "std": 0.08,
        "ball_name": "ball",
        "asset_cfg": paddle_site_cfg,
      },
    ),
    "ball_bounce_height": RewardTermCfg(
      func=pingpong_mdp.ball_bounce_height_reward,
      weight=1.5,
      params={
        "target_height": 0.22,
        "std": 0.14,
        "ball_name": "ball",
        "asset_cfg": paddle_site_cfg,
      },
    ),
    "bounce_contact": RewardTermCfg(
      func=pingpong_mdp.bounce_contact_bonus,
      weight=3.0,
      params={
        "sensor_name": "ball_paddle_contact",
        "ball_name": "ball",
        "asset_cfg": paddle_site_cfg,
      },
    ),
    "paddle_upright": RewardTermCfg(
      func=pingpong_mdp.paddle_upright_reward,
      weight=1.0,
      params={"asset_cfg": paddle_site_cfg},
    ),
    "paddle_home_anchor": RewardTermCfg(
      func=pingpong_mdp.paddle_home_anchor_reward,
      weight=0.3,
      params={
        "home_pos": HOME_PADDLE_CENTER_POS,
        "std": 0.15,
        "asset_cfg": paddle_site_cfg,
      },
    ),
    # Horizontal ball speed^2 right after each hit, before the bounce direction
    # scatter (0 = off; the grid search scripts/grid_search_wrist_dr_hvel.sh sets it).
    "post_hit_hvel": RewardTermCfg(
      func=pingpong_mdp.post_hit_ball_hvel_l2,
      weight=0.0,
      params={"ball_name": "ball", "asset_cfg": paddle_site_cfg},
    ),
    "action_rate_l2": RewardTermCfg(
      func=velocity_mdp.action_rate_l2,
      weight=-0.05,
    ),
    # Small target corrections the real arm cannot execute (static friction).
    # Uses the fitted deadbands when actuator_correction_json is set.
    "fine_motion": RewardTermCfg(
      func=pingpong_mdp.fine_motion_penalty,
      weight=-0.5,
      params={"min_effective_step": JOINT_MIN_EFFECTIVE_STEP, "window_steps": 9},
    ),
    "joint_pos_limits": RewardTermCfg(
      func=velocity_mdp.joint_pos_limits,
      weight=-5.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "joint_vel_l2": RewardTermCfg(
      func=velocity_mdp.joint_vel_l2,
      weight=-0.002,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=velocity_mdp.time_out, time_out=True),
    "ball_dropped": TerminationTermCfg(
      func=pingpong_mdp.ball_dropped,
      params={"ball_name": "ball", "min_height": 0.20},
    ),
    "ball_out_of_bounds": TerminationTermCfg(
      func=pingpong_mdp.ball_out_of_bounds,
      params={
        "ball_name": "ball",
        "center_xy": (HOME_PADDLE_CENTER_POS[0], HOME_PADDLE_CENTER_POS[1]),
        "max_radius": 0.45,
        "max_height": 1.60,
      },
    ),
    "arm_ground_collision": TerminationTermCfg(
      func=manipulation_mdp.illegal_contact,
      params={"sensor_name": "arm_ground_collision", "force_threshold": 5.0},
    ),
  }

  # Logged only (TensorBoard: Episode_Metrics/<name>), not part of the reward.
  metrics = {
    # Hits per episode (sum over the episode), averaged over the episodes that
    # ended in each training iteration.
    "hits_per_episode": MetricsTermCfg(
      func=pingpong_mdp.ball_hit_count,
      reduce="sum",
      params={"ball_name": "ball", "asset_cfg": paddle_site_cfg},
    ),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": get_rebot_b601_dm_paddle_cfg(),
        "ball": get_ping_pong_ball_cfg(),
      },
      num_envs=1,
      env_spacing=1.5,
      sensors=(ball_paddle_contact_cfg, arm_ground_collision_cfg),
      spec_fn=set_air_medium,
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=1.4,
      elevation=-15.0,
      azimuth=135.0,
    ),
    sim=SimulationCfg(
      nconmax=40,
      njmax=400,
      mujoco=MujocoCfg(
        timestep=SIM_TIMESTEP,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=DECIMATION,  # 360 Hz physics / 4 = 90 Hz policy control
    episode_length_s=15.0,
  )

  if not play:
    # Paddle tilted in the gripper, drawn per episode.
    cfg.events["paddle_mount"] = EventTermCfg(
      func=pingpong_mdp.randomize_paddle_mount,
      mode="reset",
      params={
        "tilt_std_deg": PADDLE_MOUNT_TILT_STD_DEG,
        # (0, 0): off. Otherwise always tilted forward by U(range) deg (tilt_std_deg 0).
        "forward_tilt_range_deg": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", body_names=("paddle_link",)),
      },
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False

  return cfg
