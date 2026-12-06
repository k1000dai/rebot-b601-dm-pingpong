"""reBot B601-DM ping-pong bouncing package and mjlab task registration."""

from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from rebot_pingpong.tasks.pingpong_env_cfg import rebot_b601_dm_pingpong_env_cfg
from rebot_pingpong.tasks.pingpong_wrist_env_cfg import (
  rebot_b601_dm_pingpong_wrist_dr_env_cfg,
  rebot_b601_dm_pingpong_wrist_env_cfg,
  rebot_b601_dm_pingpong_wrist_slow_env_cfg,
)
from rebot_pingpong.tasks.rl_cfg import rebot_b601_dm_pingpong_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Rebot-B601-DM",
  env_cfg=rebot_b601_dm_pingpong_env_cfg(play=False),
  play_env_cfg=rebot_b601_dm_pingpong_env_cfg(play=True),
  rl_cfg=rebot_b601_dm_pingpong_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)


def _wrist_rl_cfg():
  cfg = rebot_b601_dm_pingpong_ppo_runner_cfg()
  cfg.experiment_name = "rebot_b601_dm_pingpong_wrist"
  return cfg


# Wrist-only bouncing (joint1-3 fixed at HOME); same observation / action layout.
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Wrist-Rebot-B601-DM",
  env_cfg=rebot_b601_dm_pingpong_wrist_env_cfg(play=False),
  play_env_cfg=rebot_b601_dm_pingpong_wrist_env_cfg(play=True),
  rl_cfg=_wrist_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)


def _wrist_dr_rl_cfg():
  cfg = rebot_b601_dm_pingpong_ppo_runner_cfg()
  cfg.experiment_name = "rebot_b601_dm_pingpong_wrist_dr"
  return cfg


# Wrist-only bouncing robust to bursty frame drops, late ball detection and larger
# ball measurement error (see rebot_b601_dm_pingpong_wrist_dr_env_cfg).
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM",
  env_cfg=rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=False),
  play_env_cfg=rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=True),
  rl_cfg=_wrist_dr_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)


def _wrist_slow_rl_cfg():
  cfg = rebot_b601_dm_pingpong_ppo_runner_cfg()
  cfg.experiment_name = "rebot_b601_dm_pingpong_wrist_slow"
  return cfg


# Wrist DR task with a smaller action scale / target range and a target speed limit
# that the real robot applies too (see rebot_b601_dm_pingpong_wrist_slow_env_cfg).
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Wrist-Slow-Rebot-B601-DM",
  env_cfg=rebot_b601_dm_pingpong_wrist_slow_env_cfg(play=False),
  play_env_cfg=rebot_b601_dm_pingpong_wrist_slow_env_cfg(play=True),
  rl_cfg=_wrist_slow_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)
