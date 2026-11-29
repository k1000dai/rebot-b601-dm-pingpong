"""Seeed Studio reBot B601-DM + Table Tennis Paddle robot constants for mjlab."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator
from mjlab.utils.spec_config import CollisionCfg

##
# Asset paths.
##

_PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
REBOT_B601_DM_PADDLE_XML: Path = (
  _PROJECT_ROOT / "assets" / "rebot_b601_dm_paddle" / "rebot_b601_dm_paddle.xml"
)
PING_PONG_BALL_XML: Path = (
  _PROJECT_ROOT / "assets" / "ping_pong_ball" / "model.xml"
)


def get_rebot_b601_dm_paddle_spec() -> mujoco.MjSpec:
  assert REBOT_B601_DM_PADDLE_XML.exists(), f"Missing {REBOT_B601_DM_PADDLE_XML}"
  return mujoco.MjSpec.from_file(str(REBOT_B601_DM_PADDLE_XML))


def get_ping_pong_ball_spec() -> mujoco.MjSpec:
  """Load standalone ping-pong ball asset and attach a freejoint for dynamic simulation."""
  assert PING_PONG_BALL_XML.exists(), f"Missing {PING_PONG_BALL_XML}"
  spec = mujoco.MjSpec.from_file(str(PING_PONG_BALL_XML))
  root = spec.worldbody.first_body()
  root.add_freejoint(name="ball_freejoint")
  return spec


##
# Damiao actuator parameters (reBot B601-DM: DM-J4340P-2EC on J1-J3, DM-J4310-2EC on J4-J6).
##

# Diagonal joint-space inertias M_ii computed at HOME_KEYFRAME with gripper + TT fingers + paddle.
EFFECTIVE_INERTIAS: dict[str, float] = {
  "joint1": 0.14148,
  "joint2": 0.65426,
  "joint3": 0.31247,
  "joint4": 0.06536,
  "joint5": 0.03205,
  "joint6": 0.01077,
}

ARMATURE_DM_4340 = 0.032
ARMATURE_DM_4310 = 0.0018

DM_4340 = ElectricActuator(
  reflected_inertia=ARMATURE_DM_4340,
  velocity_limit=10.0,
  effort_limit=28.0,
)
DM_4310 = ElectricActuator(
  reflected_inertia=ARMATURE_DM_4310,
  velocity_limit=30.0,
  effort_limit=10.0,
)

# Dynamic bouncing requires crisp response (~4 Hz closed-loop natural frequency).
NATURAL_FREQ = 4.0 * 2.0 * math.pi  # [rad/s]
DAMPING_RATIO = 1.0

_ARM_JOINTS: dict[str, ElectricActuator] = {
  "joint1": DM_4340,
  "joint2": DM_4340,
  "joint3": DM_4340,
  "joint4": DM_4310,
  "joint5": DM_4310,
  "joint6": DM_4310,
}

ARM_ACTUATORS = tuple(
  BuiltinPositionActuatorCfg(
    target_names_expr=(name,),
    stiffness=EFFECTIVE_INERTIAS[name] * NATURAL_FREQ**2,
    damping=2.0 * DAMPING_RATIO * EFFECTIVE_INERTIAS[name] * NATURAL_FREQ,
    effort_limit=motor.effort_limit,
    armature=motor.reflected_inertia,
  )
  for name, motor in _ARM_JOINTS.items()
)

##
# Keyframe config.
##

# Horizontal red-face-up paddle pose (gripper + TT fingers A/B clamping paddle):
# paddle_center world position = (0.469, 0.0, 0.570) m, normal = (0, 0, +1).
HOME_PADDLE_CENTER_POS: tuple[float, float, float] = (0.469, 0.0, 0.570)

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos={
    "joint1": 0.0,
    "joint2": -1.2,
    "joint3": -1.8,
    "joint4": 0.6,
    "joint5": 0.0,
    "joint6": -1.5708,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

# Keep elastic solref on paddle_blade_collision for crisp ball restitution (e ~= 0.80).
PADDLE_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={
    "paddle_blade_collision": 4,
    ".*_collision": 3,
  },
  friction={
    "paddle_blade_collision": (0.70, 0.005, 0.0005),
    ".*_collision": (0.60,),
  },
  solref={
    "paddle_blade_collision": (-12000.0, -15.0),
    ".*_collision": (0.005, 1.0),
  },
  solimp={
    "paddle_blade_collision": (0.95, 0.99, 0.0005),
  },
  priority={
    "paddle_blade_collision": 1,
    ".*": 0,
  },
)

##
# Final entity configs.
##

ARTICULATION = EntityArticulationInfoCfg(
  actuators=ARM_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)


def get_rebot_b601_dm_paddle_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(PADDLE_COLLISION,),
    spec_fn=get_rebot_b601_dm_paddle_spec,
    articulation=ARTICULATION,
  )


def get_ping_pong_ball_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(
        HOME_PADDLE_CENTER_POS[0],
        HOME_PADDLE_CENTER_POS[1],
        HOME_PADDLE_CENTER_POS[2] + 0.22,
      ),
      rot=(1.0, 0.0, 0.0, 0.0),
      lin_vel=(0.0, 0.0, 0.0),
      ang_vel=(0.0, 0.0, 0.0),
    ),
    spec_fn=get_ping_pong_ball_spec,
  )


# Action scale (rad per unit policy output) tuned for fast yet stable paddle control.
REBOT_B601_DM_ACTION_SCALE: dict[str, float] = {
  "joint1": 0.35,
  "joint2": 0.35,
  "joint3": 0.35,
  "joint4": 0.50,
  "joint5": 0.50,
  "joint6": 0.50,
}
