from rebot_pingpong.tasks.mdp.actions import (
  CameraTriggeredJointPositionAction,
  CameraTriggeredJointPositionActionCfg,
)
from rebot_pingpong.tasks.mdp.curriculums import action_cfg_linear_curriculum, bounce_dir_std_curriculum
from rebot_pingpong.tasks.mdp.events import (
  randomize_air_density,
  randomize_ball_restitution,
  randomize_paddle_mount,
  reset_ball_above_paddle,
)
from rebot_pingpong.tasks.mdp.metrics import ball_hit_count
from rebot_pingpong.tasks.mdp.observations import (
  ball_lin_vel_base,
  ball_obs_age,
  ball_pos_rel_paddle,
  ball_state_camera,
  paddle_lin_vel_base,
  paddle_normal_base,
  paddle_pos_base,
)
from rebot_pingpong.tasks.mdp.rewards import (
  alive_bonus,
  ball_bounce_height_reward,
  ball_xy_centering_reward,
  bounce_contact_bonus,
  fine_motion_penalty,
  paddle_home_anchor_reward,
  paddle_upright_reward,
  post_hit_ball_hvel_l2,
)
from rebot_pingpong.tasks.mdp.terminations import (
  ball_dropped,
  ball_out_of_bounds,
)

__all__ = [
  "CameraTriggeredJointPositionAction",
  "CameraTriggeredJointPositionActionCfg",
  "action_cfg_linear_curriculum",
  "ball_obs_age",
  "alive_bonus",
  "ball_bounce_height_reward",
  "ball_dropped",
  "ball_hit_count",
  "ball_lin_vel_base",
  "ball_out_of_bounds",
  "ball_pos_rel_paddle",
  "ball_state_camera",
  "ball_xy_centering_reward",
  "bounce_dir_std_curriculum",
  "bounce_contact_bonus",
  "paddle_home_anchor_reward",
  "paddle_lin_vel_base",
  "paddle_normal_base",
  "paddle_pos_base",
  "paddle_upright_reward",
  "post_hit_ball_hvel_l2",
  "randomize_air_density",
  "randomize_ball_restitution",
  "randomize_paddle_mount",
  "reset_ball_above_paddle",
]
