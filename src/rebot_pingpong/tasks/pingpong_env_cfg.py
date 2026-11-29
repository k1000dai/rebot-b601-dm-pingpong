"""mjlab ManagerBasedRlEnvCfg for reBot B601-DM ping-pong ball bouncing."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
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
  HOME_PADDLE_CENTER_POS,
  REBOT_B601_DM_ACTION_SCALE,
  get_ping_pong_ball_cfg,
  get_rebot_b601_dm_paddle_cfg,
)
from rebot_pingpong.tasks import mdp as pingpong_mdp


def rebot_b601_dm_pingpong_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the mjlab RL environment configuration for reBot B601-DM ping-pong bouncing."""
  paddle_site_cfg = SceneEntityCfg("robot", site_names=("paddle_center",))

  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=velocity_mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=velocity_mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.25, n_max=0.25),
    ),
    "ball_pos_rel_paddle": ObservationTermCfg(
      func=pingpong_mdp.ball_pos_rel_paddle,
      params={"ball_name": "ball", "asset_cfg": paddle_site_cfg},
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "ball_lin_vel": ObservationTermCfg(
      func=pingpong_mdp.ball_lin_vel_base,
      params={"ball_name": "ball", "asset_cfg": paddle_site_cfg},
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "paddle_pos": ObservationTermCfg(
      func=pingpong_mdp.paddle_pos_base,
      params={"asset_cfg": paddle_site_cfg},
    ),
    "paddle_normal": ObservationTermCfg(
      func=pingpong_mdp.paddle_normal_base,
      params={"asset_cfg": paddle_site_cfg},
    ),
    "paddle_lin_vel": ObservationTermCfg(
      func=pingpong_mdp.paddle_lin_vel_base,
      params={"asset_cfg": paddle_site_cfg},
    ),
    "actions": ObservationTermCfg(func=velocity_mdp.last_action),
  }

  critic_terms = {**actor_terms}

  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=REBOT_B601_DM_ACTION_SCALE,
      use_default_offset=True,
    )
  }

  events = {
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
        "xy_range": (-0.03, 0.03),
        "z_range": (-0.04, 0.06),
        "vel_xy_range": (-0.08, 0.08),
        "vel_z_range": (-0.10, 0.10),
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
      weight=0.5,
      params={
        "home_pos": HOME_PADDLE_CENTER_POS,
        "std": 0.15,
        "asset_cfg": paddle_site_cfg,
      },
    ),
    "action_rate_l2": RewardTermCfg(
      func=velocity_mdp.action_rate_l2,
      weight=-0.01,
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
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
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
        timestep=0.0025,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,  # 400 Hz physics / 4 = 100 Hz policy control
    episode_length_s=15.0,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False

  return cfg
