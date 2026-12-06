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
