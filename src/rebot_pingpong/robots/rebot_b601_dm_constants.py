"""Seeed Studio reBot B601-DM + Table Tennis Paddle robot constants for mjlab."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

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


##
# Gravity compensation.
##

# When True, the motors add the arm's own gravity torque on top of the PD torque:
#   tau = kp * (q* - q) - kd * dq + g(q)
# so a joint target equal to the current pose holds the arm still instead of sagging
# (without it, HOME sags ~18 cm and tilts the paddle ~20 deg). g(q) is computed from
# the MJCF masses (arm + gripper + paddle; the ball is not included).
#   - Simulation: body gravcomp=1 + joint actuatorgravcomp, so g(q) counts toward the
#     motor torque limit (effort_limit) like on the real motor.
#   - Real robot: g(q) is sent as the MIT-mode feed-forward torque. It is enabled only
#     when the checkpoint's env.yaml says it was trained with it (action cfg field
#     ``gravity_compensation``), so old checkpoints keep running without it.
GRAVITY_COMPENSATION: bool = True


def enable_gravity_compensation(spec: mujoco.MjSpec) -> None:
  """Compensate the weight of every body of the arm spec through its joint motors."""
  for body in spec.bodies:
    if body.name != "world":
      body.gravcomp = 1.0
  for joint in spec.joints:
    joint.actgravcomp = True


def get_rebot_b601_dm_paddle_spec() -> mujoco.MjSpec:
  assert REBOT_B601_DM_PADDLE_XML.exists(), f"Missing {REBOT_B601_DM_PADDLE_XML}"
  spec = mujoco.MjSpec.from_file(str(REBOT_B601_DM_PADDLE_XML))
  if GRAVITY_COMPENSATION:
    enable_gravity_compensation(spec)
  return spec


# Body pairs whose collision geoms touch only because MuJoCo collides the *convex hull*
# of each mesh: link4's hull (a U bracket) encloses part of link6, so link4 / link6 are
# in contact at HOME and anywhere near it (43 % of random wrist poses within HOME
# +-0.8 rad). The contact pushes joint5 / joint6 with up to ~5 Nm and blocks positive
# joint5 motion (a +0.1 rad target step stops at +0.08 rad with kp 248; with the
# wn4hz gains a 0.6 Nm push moves joint5 only 17 mrad instead of 30). The real wrist
# has no such stop. Found 2026-12-19; excluded in the tasks from then on (WRIST_DR3),
# kept in the older tasks so their checkpoints stay reproducible.
SPURIOUS_SELF_CONTACTS: tuple[tuple[str, str], ...] = (("link4", "link6"),)


def get_rebot_b601_dm_paddle_spec_no_spurious_contacts() -> mujoco.MjSpec:
  spec = get_rebot_b601_dm_paddle_spec()
  for b1, b2 in SPURIOUS_SELF_CONTACTS:
    spec.add_exclude(bodyname1=b1, bodyname2=b2)
  return spec


##
# Air (fluid medium) for ball drag. The ball's drag/Magnus coefficients live on its
# collision geom in assets/ping_pong_ball/model.xml (ellipsoid fluid model).
##

AIR_DENSITY: float = 1.204  # kg/m^3, dry air at 20 degC, 1 atm.
AIR_VISCOSITY: float = 1.81e-5  # Pa*s, dynamic viscosity of air at 20 degC.


def set_air_medium(spec: mujoco.MjSpec) -> None:
  """Scene ``spec_fn``: fill the world with air so MuJoCo applies fluid forces.

  MuJoCo Warp only enables fluid forces if density/viscosity are non-zero when the
  model is uploaded, so this must be set at spec level (per-env randomization of
  the density happens later in ``randomize_air_density``).
  """
  spec.option.density = AIR_DENSITY
  spec.option.viscosity = AIR_VISCOSITY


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

# PD gains (kp = stiffness, kd = damping). They must be sendable to the real motors:
# Damiao MIT mode encodes kp in [0, 500] and kd in [0, 5] (12-bit fields of the CAN
# frame), so anything above is silently clipped by the motor protocol.
#
# Wrist (joint4-6): designed from a target closed-loop response,
#   kp = I * wn^2, kd = 2 * zeta * I * wn  (wn = 4 Hz, zeta = 1 at HOME_KEYFRAME).
# These are within the MIT limits.
NATURAL_FREQ = 4.0 * 2.0 * math.pi  # [rad/s]
DAMPING_RATIO = 1.0

# Shoulder/elbow (joint1-3): the same design would need kd = 7.1 / 32.9 / 15.7, above
# the MIT limit. Use the LeRobot reBot B601-DM follower defaults instead, which were
# tried on the real arm with lerobot-teleoperate (LeRobot sets kd = 12, which the
# protocol clips to 5). Linear 1-joint model at HOME: zeta = 0.99 / 0.46 / 0.67,
# wn = 2.8 / 1.3 / 1.9 Hz.
MIT_SAFE_GAINS: dict[str, tuple[float, float]] = {
  "joint1": (45.0, 5.0),
  "joint2": (45.0, 5.0),
  "joint3": (45.0, 5.0),
}

_ARM_JOINTS: dict[str, ElectricActuator] = {
  "joint1": DM_4340,
  "joint2": DM_4340,
  "joint3": DM_4340,
  "joint4": DM_4310,
  "joint5": DM_4310,
  "joint6": DM_4310,
}


def _pd_gains(name: str) -> tuple[float, float]:
  if name in MIT_SAFE_GAINS:
    return MIT_SAFE_GAINS[name]
  inertia = EFFECTIVE_INERTIAS[name]
  return inertia * NATURAL_FREQ**2, 2.0 * DAMPING_RATIO * inertia * NATURAL_FREQ


##
# Wrist gain sets (2026-12-19, docs/gain_occlusion_report_20261219.md).
##

# Joint-space inertia M_ii at HOME_KEYFRAME of the model that is actually simulated:
# MJCF links + gripper + paddle, with the armature of ARM_ACTUATORS (DM-J4310 0.0018,
# DM-J4340 0.032) instead of the MJCF's placeholder armature 0.01. EFFECTIVE_INERTIAS
# above was computed with the placeholder 0.01, which is 4x the whole joint6 inertia
# (0.00252 here vs 0.01077), so a "zeta = 1" design from it is overdamped (joint6
# zeta ~2) in the simulation. Recompute with scripts/check_wrist_gains.py.
SIM_EFFECTIVE_INERTIAS: dict[str, float] = {
  "joint4": 0.05702,
  "joint5": 0.02423,
  "joint6": 0.00252,
}

MIT_KP_MAX: float = 500.0
"""Damiao MIT mode kp range [0, 500] (12-bit field)."""
MIT_KD_MAX: float = 5.0
"""Damiao MIT mode kd range [0, 5] (12-bit field)."""
WRIST_KD_DESIGN_MAX: float = 4.9
"""kd design cap below MIT_KD_MAX: kd is sent as a 12-bit integer over [0, 5]
(step 5/4095 = 0.0012), so the cap only needs a few steps; 0.1 leaves room for a
later change of the inertia estimate without touching the limit."""
WRIST_KP_DESIGN_MAX: float = MIT_KP_MAX
JOINT6_KP_SIM_CAP: float = 200.0
"""joint6 kp cap below the MIT limit, from the simulation's integration error: with
kp 500 (zeta 1 on 0.00252 kg m^2) wn = 445 rad/s, wn * dt = 1.24 at dt = 1/360 s, and a
0.1 rad step overshoots 8.4 % in the training physics but 0.1 % at dt = 1/1440 s (no
divergence, no sustained oscillation). kp 200 (wn dt 0.78) overshoots 1.5 %, so the
simulated wrist responds like the continuous-time (real motor) loop; the 0.6 Nm
residual torque still gives only 3 mrad (scripts/check_wrist_gains.py,
docs/gain_occlusion_report_20261219.md)."""


def mit_max_zeta1_gains(
  inertia: float, kp_max: float = WRIST_KP_DESIGN_MAX, kd_max: float = WRIST_KD_DESIGN_MAX
) -> tuple[float, float]:
  """Largest wn with zeta = 1 such that kp = I wn^2 <= kp_max and kd = 2 I wn <= kd_max."""
  wn = min(kd_max / (2.0 * inertia), math.sqrt(kp_max / inertia))
  return inertia * wn * wn, 2.0 * inertia * wn


WRIST_GAIN_SETS: dict[str, dict[str, tuple[float, float]]] = {
  # Original design (wn = 4 Hz, zeta = 1 on EFFECTIVE_INERTIAS). Every task before
  # 2026-12-19 and every checkpoint trained with them.
  "wn4hz": {name: _pd_gains(name) for name in ("joint4", "joint5", "joint6")},
  # Adopted 2026-12-19 (WRIST_DR3 tasks): zeta = 1 on the simulated inertia, wn as
  # high as kd <= WRIST_KD_DESIGN_MAX allows on joint4/5 (kd-limited) and
  # kp <= JOINT6_KP_SIM_CAP on joint6.
  "zeta1": {
    name: mit_max_zeta1_gains(i, kp_max=JOINT6_KP_SIM_CAP if name == "joint6" else WRIST_KP_DESIGN_MAX)
    for name, i in SIM_EFFECTIVE_INERTIAS.items()
  },
  # Reference: the same with joint6 at the MIT limit kp 500 (8 % overshoot in sim).
  "zeta1_kp500": {name: mit_max_zeta1_gains(i) for name, i in SIM_EFFECTIVE_INERTIAS.items()},
  # Reference: the same rule on EFFECTIVE_INERTIAS (the values first proposed). In sim
  # joint6 is then zeta 2.07 with kd/I*dt = 5.1, and a 0.1 rad step keeps oscillating
  # (14.5 mrad peak-to-peak after 0.4 s): not usable.
  "mitmax_effinertia": {
    name: mit_max_zeta1_gains(EFFECTIVE_INERTIAS[name]) for name in ("joint4", "joint5", "joint6")
  },
}
DEFAULT_WRIST_GAIN_SET: str = "wn4hz"


def arm_pd_gains(wrist_gain_set: str = DEFAULT_WRIST_GAIN_SET) -> dict[str, tuple[float, float]]:
  """(kp, kd) of every arm joint: MIT_SAFE_GAINS on joint1-3, the gain set on joint4-6."""
  if wrist_gain_set not in WRIST_GAIN_SETS:
    raise KeyError(f"Unknown wrist gain set {wrist_gain_set!r}: {sorted(WRIST_GAIN_SETS)}")
  return {**MIT_SAFE_GAINS, **WRIST_GAIN_SETS[wrist_gain_set]}


def make_arm_actuators(
  wrist_gain_set: str = DEFAULT_WRIST_GAIN_SET,
) -> tuple[BuiltinPositionActuatorCfg, ...]:
  gains = arm_pd_gains(wrist_gain_set)
  return tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(name,),
      stiffness=gains[name][0],
      damping=gains[name][1],
      effort_limit=motor.effort_limit,
      armature=motor.reflected_inertia,
    )
    for name, motor in _ARM_JOINTS.items()
  )


ARM_ACTUATORS = make_arm_actuators(DEFAULT_WRIST_GAIN_SET)

##
# Keyframe config.
##

# Horizontal red-face-up paddle pose (gripper + TT fingers A/B clamping paddle):
# paddle_center world position = (0.471, 0.0, 0.570) m, normal = (0, 0, +1).
HOME_PADDLE_CENTER_POS: tuple[float, float, float] = (0.471, 0.0, 0.570)

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos={
    "joint1": 0.0,
    "joint2": -1.2,
    "joint3": -1.8,
    "joint4": 0.6,
    "joint5": 0.0,
    "joint6": 0.0,
  },
  joint_vel={".*": 0.0},
)

##
# Simulation / control timing.
##

# The policy runs at 90 Hz (same rate as the camera). Physics runs DECIMATION times
# faster: 1/360 s ~= 2.78 ms, close to the 2.5 ms the contact model was tuned at.
POLICY_HZ: float = 90.0
DECIMATION: int = 4
SIM_TIMESTEP: float = 1.0 / (POLICY_HZ * DECIMATION)

##
# Ball <-> paddle restitution (coefficient of restitution, e).
##

# The bounce is a spring-damper contact in MuJoCo's "direct" solref mode:
# solref = (-stiffness, -damping). Stiffness is fixed; damping sets how much energy
# the bounce loses, i.e. e. The mapping damping -> e also depends on the timestep
# and on the arm: the paddle is held by the soft PD control of joints 1-3, which gives
# way on impact and absorbs part of the energy. So it is *measured* in the mjlab
# training env, not computed: run
#   uv run python scripts/verify_assets.py --calibrate
# and paste the printed table here whenever SIM_TIMESTEP, the stiffness, solimp,
# the contact settings, the arm PD gains (ARM_ACTUATORS) or the MuJoCo Warp version
# change.
# Stiffness k is per unit mass (acceleration = -k*penetration - b*velocity), so the
# contact "rings" at omega = sqrt(k) ~= 173 rad/s: contact lasts ~18 ms (~6.5 physics
# steps). 12000 was too soft: fast balls (> ~3 m/s) sank through the 10 mm blade and
# came out the other side. e depends on b / (2*sqrt(k)), so b scales with sqrt(k).
BALL_CONTACT_STIFFNESS: float = 30000.0

# (damping, e) pairs. Measured with MuJoCo Warp 3.11 at SIM_TIMESTEP = 1/360 s,
# stiffness 30000, dropping from 0.25 m (impact ~2.2 m/s) onto the paddle held at
# HOME by its PD control + gravity compensation, with no air.  Re-measure whenever
# MuJoCo Warp changes: its contact solver can change this mapping.
# The previous table (max e ~= 0.73) was measured without gravity compensation: the
# arm sagged and tilted the paddle ~20 deg, so the ball bounced off sideways and
# rose less (cos(40 deg) ~= 0.77), which read as a lower e.
RESTITUTION_CALIBRATION: tuple[tuple[float, float], ...] = (
  (0.0, 0.998),
  (2.5, 0.964),
  (5.0, 0.941),
  (10.0, 0.892),
  (15.0, 0.842),
  (20.0, 0.800),
  (25.0, 0.766),
  (30.0, 0.735),
  (35.0, 0.704),
  (40.0, 0.676),
  (45.0, 0.646),
  (50.0, 0.622),
  (55.0, 0.590),
  (60.0, 0.563),
  (65.0, 0.537),
  (70.0, 0.511),
  (75.0, 0.486),
  (80.0, 0.461),
  (85.0, 0.438),
  (90.0, 0.415),
  (95.0, 0.395),
  (100.0, 0.379),
  (105.0, 0.365),
  (110.0, 0.359),
  (115.0, 0.344),
  (120.0, 0.321),
  (125.0, 0.313),
  (130.0, 0.294),
  (135.0, 0.282),
  (140.0, 0.268),
  (145.0, 0.262),
)

# Domain randomization range for e (sampled uniformly per episode) and the nominal
# value used when DR is off (play mode, standalone scripts).
# Real measurement (A-1): ball dropped onto the paddle lying flat on the floor bounced
# back to 0.4x the drop height -> e = sqrt(h1 / h0) = sqrt(0.4) ~= 0.63. The paddle was
# level, so this is the true ball/paddle e, matching how RESTITUTION_CALIBRATION is
# measured (level paddle at HOME). Range is +/-0.09 around it.
RESTITUTION_RANGE: tuple[float, float] = (0.54, 0.72)
NOMINAL_RESTITUTION: float = 0.63


def restitution_to_damping(e: float) -> float:
  """Look up the contact damping that gives restitution ``e`` (linear interpolation)."""
  damping = [d for d, _ in RESTITUTION_CALIBRATION]
  rest = [r for _, r in RESTITUTION_CALIBRATION]
  # e decreases as damping increases, so reverse both for np.interp (needs ascending x).
  return float(np.interp(e, rest[::-1], damping[::-1]))


def ball_contact_solref(e: float) -> tuple[float, float]:
  """Direct-mode solref (-stiffness, -damping) for the ball/paddle contact."""
  return (-BALL_CONTACT_STIFFNESS, -restitution_to_damping(e))


##
# Collision config.
##

# Ball <-> blade solref is set to NOMINAL_RESTITUTION here and randomized per episode
# by the ``ball_restitution`` event. Both geoms get the same value because MuJoCo
# mixes the two geoms' solref (equal priority).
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
    "paddle_blade_collision": ball_contact_solref(NOMINAL_RESTITUTION),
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

# Ball collision: same structure as the XML; only solref is set to the nominal e.
BALL_COLLISION = CollisionCfg(
  geom_names_expr=("ping_pong_ball_collision",),
  contype=1,
  conaffinity=1,
  condim=4,
  priority=1,
  solref=ball_contact_solref(NOMINAL_RESTITUTION),
)

##
# Final entity configs.
##

ARTICULATION = EntityArticulationInfoCfg(
  actuators=ARM_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)


def get_rebot_b601_dm_paddle_cfg(
  wrist_gain_set: str = DEFAULT_WRIST_GAIN_SET, exclude_spurious_contacts: bool = False
) -> EntityCfg:
  articulation = (
    ARTICULATION
    if wrist_gain_set == DEFAULT_WRIST_GAIN_SET
    else EntityArticulationInfoCfg(
      actuators=make_arm_actuators(wrist_gain_set), soft_joint_pos_limit_factor=0.9
    )
  )
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(PADDLE_COLLISION,),
    spec_fn=(
      get_rebot_b601_dm_paddle_spec_no_spurious_contacts
      if exclude_spurious_contacts
      else get_rebot_b601_dm_paddle_spec
    ),
    articulation=articulation,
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
    collisions=(BALL_COLLISION,),
    spec_fn=get_ping_pong_ball_spec,
  )


# Smallest joint-target change [rad] that reliably moves each real joint, used by
# the fine-motion penalty when no actuator correction JSON is loaded (with one,
# the fitted deadbands are used instead). Estimated on the real arm on 2026-12-05:
# sinusoids of 0.02-0.04 rad at 1-3 Hz (tracking gain joint1 0.22-0.28, joint4/5
# 0.63-0.77, joint6 0.03-0.24) and 0.05 / 0.10 rad steps at HOME (joint1 0.05 rad
# -> 40 % of the simulated motion; joint2/3: no motion against gravity).
JOINT_MIN_EFFECTIVE_STEP: tuple[float, ...] = (0.08, 0.10, 0.10, 0.03, 0.03, 0.06)


# Action scale (rad per unit policy output). target = HOME + scale * action.
# joint1-3 have low kp (45), so the target must lead the joint more to produce the
# same torque: 0.5 keeps the action needed for a ~0.9 m/s paddle stroke around 1.7.
REBOT_B601_DM_ACTION_SCALE: dict[str, float] = {
  "joint1": 0.50,
  "joint2": 0.50,
  "joint3": 0.50,
  "joint4": 0.50,
  "joint5": 0.50,
  "joint6": 0.50,
}
