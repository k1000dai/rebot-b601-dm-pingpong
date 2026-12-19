"""reBot B601-DM ping-pong bouncing package and mjlab task registration."""

from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from rebot_pingpong.tasks.pingpong_env_cfg import rebot_b601_dm_pingpong_env_cfg
from rebot_pingpong.tasks.pingpong_wrist_env_cfg import (
  rebot_b601_dm_pingpong_wrist_dr2_env_cfg,
  rebot_b601_dm_pingpong_wrist_dr3_env_cfg,
  rebot_b601_dm_pingpong_wrist_dr_env_cfg,
  rebot_b601_dm_pingpong_wrist_dr_train_view_env_cfg,
  rebot_b601_dm_pingpong_wrist_env_cfg,
  rebot_b601_dm_pingpong_wrist_slow_env_cfg,
)
from rebot_pingpong.tasks.rl_cfg import make_recurrent, rebot_b601_dm_pingpong_ppo_runner_cfg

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


# Wrist-only bouncing (joint1-2 fixed at HOME); same observation / action layout.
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


# Viewing only: `uv run play` with the wrist DR training disturbances kept on
# (play mode normally turns them off). Same policy / checkpoints as the wrist DR task.
_train_view_cfg = rebot_b601_dm_pingpong_wrist_dr_train_view_env_cfg()
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Wrist-DR-TrainView-Rebot-B601-DM",
  env_cfg=_train_view_cfg,
  play_env_cfg=_train_view_cfg,
  rl_cfg=_wrist_dr_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)


def _wrist_dr2_rl_cfg():
  cfg = rebot_b601_dm_pingpong_ppo_runner_cfg()
  cfg.experiment_name = "rebot_b601_dm_pingpong_wrist_dr2"
  return cfg


# Wrist DR2 (2026-12-18): small ball errors (bias 1 cm, fit noise 0.5 cm, velocity
# error derived from it), no paddle mount tilt, action_rate_l2 -0.5. See
# rebot_b601_dm_pingpong_wrist_dr2_env_cfg and docs/env_conditions_20261218.md.
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Wrist-DR2-Rebot-B601-DM",
  env_cfg=rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=False),
  play_env_cfg=rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=True),
  rl_cfg=_wrist_dr2_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

# Viewing only: the wrist DR2 training conditions in `uv run play`.
_dr2_view_cfg = rebot_b601_dm_pingpong_wrist_dr_train_view_env_cfg(
  rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=False)
)
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Wrist-DR2-TrainView-Rebot-B601-DM",
  env_cfg=_dr2_view_cfg,
  play_env_cfg=_dr2_view_cfg,
  rl_cfg=_wrist_dr2_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)


def _all_joints_dr2_rl_cfg():
  cfg = rebot_b601_dm_pingpong_ppo_runner_cfg()
  cfg.experiment_name = "rebot_b601_dm_pingpong_all_joints_dr2"
  return cfg


# Same conditions as Wrist-DR2, but all six joints move (each clipped to HOME +- 0.8 rad).
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-AllJoints-DR2-Rebot-B601-DM",
  env_cfg=rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=False, all_joints=True),
  play_env_cfg=rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=True, all_joints=True),
  rl_cfg=_all_joints_dr2_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

_all_dr2_view_cfg = rebot_b601_dm_pingpong_wrist_dr_train_view_env_cfg(
  rebot_b601_dm_pingpong_wrist_dr2_env_cfg(play=False, all_joints=True)
)
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-AllJoints-DR2-TrainView-Rebot-B601-DM",
  env_cfg=_all_dr2_view_cfg,
  play_env_cfg=_all_dr2_view_cfg,
  rl_cfg=_all_joints_dr2_rl_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

def _wrist_dr_recurrent_rl_cfg():
  cfg = make_recurrent(rebot_b601_dm_pingpong_ppo_runner_cfg())
  cfg.experiment_name = "rebot_b601_dm_pingpong_wrist_dr_recurrent"
  return cfg


# Same environment as the wrist DR task, with a recurrent (GRU) actor that can infer
# episode-constant errors (paddle mount tilt, ball position bias) from its history.
# See rl_cfg.make_recurrent and docs/recurrent_policy_report_20261218.md.
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Wrist-DR-Recurrent-Rebot-B601-DM",
  env_cfg=rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=False),
  play_env_cfg=rebot_b601_dm_pingpong_wrist_dr_env_cfg(play=True),
  rl_cfg=_wrist_dr_recurrent_rl_cfg(),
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


def _dr3_rl_cfg(experiment: str):
  cfg = rebot_b601_dm_pingpong_ppo_runner_cfg()
  cfg.experiment_name = experiment
  return cfg


# Wrist DR3 (2026-12-19): DR2 + stiff wrist gains (zeta 1 at the MIT limits), the
# link4/link6 hull contact removed, ball occlusion within 5 cm of the paddle, lost-ball
# extrapolation, ball_obs_age observation. See rebot_b601_dm_pingpong_wrist_dr3_env_cfg
# and docs/gain_occlusion_report_20261219.md.
for _joints, _all in (("Wrist", False), ("AllJoints", True)):
  _exp = "rebot_b601_dm_pingpong_%s_dr3" % ("all_joints" if _all else "wrist")
  register_mjlab_task(
    task_id=f"Mjlab-PingPong-Bounce-{_joints}-DR3-Rebot-B601-DM",
    env_cfg=rebot_b601_dm_pingpong_wrist_dr3_env_cfg(play=False, all_joints=_all),
    play_env_cfg=rebot_b601_dm_pingpong_wrist_dr3_env_cfg(play=True, all_joints=_all),
    rl_cfg=_dr3_rl_cfg(_exp),
    runner_cls=ManipulationOnPolicyRunner,
  )
  _view = rebot_b601_dm_pingpong_wrist_dr_train_view_env_cfg(
    rebot_b601_dm_pingpong_wrist_dr3_env_cfg(play=False, all_joints=_all)
  )
  register_mjlab_task(
    task_id=f"Mjlab-PingPong-Bounce-{_joints}-DR3-TrainView-Rebot-B601-DM",
    env_cfg=_view,
    play_env_cfg=_view,
    rl_cfg=_dr3_rl_cfg(_exp),
    runner_cls=ManipulationOnPolicyRunner,
  )
