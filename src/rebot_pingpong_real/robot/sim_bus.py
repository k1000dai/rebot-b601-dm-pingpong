"""SimBus: simulated motors that move the arm like the training simulation.

Used by ``run_real.py --no-robot`` (motors.backend = 'sim'). Instead of the real
Damiao motors, a CPU MuJoCo model of the arm is stepped in real time inside the
motor process. The model is built the same way as the mjlab training env:

  - the same MJCF (arm + gripper + paddle, rebot_b601_dm_paddle.xml)
  - one <position> actuator per joint, exactly as mjlab's BuiltinPositionActuator
    (mjlab.utils.spec.create_position_actuator):
      tau = kp * (q* - q) - kd * dq, clamped to +-effort_limit
  - armature / frictionloss / damping overrides of the actuator config
  - gravity compensation through the motors (body gravcomp + actuatorgravcomp) when
    the policy was trained with it
  - the training physics timestep (1/360 s) and integrator (implicitfast)

All these values come from the checkpoint's params/env.yaml (TrainingSpec), so the
simulated arm has the same inertia, gains and torque limits as in training: a large
target offset produces a limited torque and the arm accelerates gradually, instead
of jumping to the target (what the old first-order 'fake' backend did).

Not reproduced: the ball (no contact with the real ball), sim-to-real actuator
corrections (actuator_correction_json), encoder bias and other domain randomization.

Timing: physics is advanced in read() up to the current wall-clock time, in whole
timesteps, with the target of the latest send(). The motor loop runs at ~500 Hz,
so a new target takes effect within one loop (<= ~2 ms), like on the real motors.

Imported lazily by the motor process (mujoco takes a moment to import).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from rebot_pingpong_real.config import JOINT_NAMES, ROBOT_XML
from rebot_pingpong_real.robot.motor_bus import JointFeedback, MotorBus

_INTEGRATORS = {
  "euler": mujoco.mjtIntegrator.mjINT_EULER,
  "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
  "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
  "rk4": mujoco.mjtIntegrator.mjINT_RK4,
}

MAX_CATCH_UP_S = 0.1
"""If the motor loop stalls longer than this, the simulation skips the rest instead
of stepping a long backlog at once (it then runs slightly behind wall-clock time)."""


@dataclass
class SimArmParams:
  """Plain data (picklable) describing the training-env arm. Per joint arrays."""

  kp: list[float]
  kd: list[float]
  effort_limit: list[float]
  """inf = no torque limit."""
  armature: list[float]
  """nan = keep the MJCF value (same for frictionloss / viscous_damping)."""
  frictionloss: list[float] = field(default_factory=lambda: [float("nan")] * 6)
  viscous_damping: list[float] = field(default_factory=lambda: [float("nan")] * 6)
  gravity_compensation: bool = True
  timestep: float = 1.0 / 360.0
  integrator: str = "implicitfast"


def build_sim_arm_model(p: SimArmParams, xml_path: str | Path = ROBOT_XML) -> mujoco.MjModel:
  """Compile the arm model the way the mjlab training env builds it."""
  spec = mujoco.MjSpec.from_file(str(xml_path))
  if p.gravity_compensation:
    # Same as rebot_b601_dm_constants.enable_gravity_compensation.
    for body in spec.bodies:
      if body.name != "world":
        body.gravcomp = 1.0
    for joint in spec.joints:
      joint.actgravcomp = True
  for i, name in enumerate(JOINT_NAMES):
    # Same as mjlab.utils.spec.create_position_actuator (JOINT transmission).
    act = spec.add_actuator(name=name, target=name)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.dyntype = mujoco.mjtDyn.mjDYN_NONE
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = p.kp[i]
    act.biasprm[1] = -p.kp[i]
    act.biasprm[2] = -p.kd[i]
    # Targets beyond the joint limits are allowed (the force is still limited).
    act.inheritrange = 0.0
    act.ctrllimited = False
    if np.isfinite(p.effort_limit[i]):
      act.forcelimited = True
      act.forcerange[:] = np.array([-p.effort_limit[i], p.effort_limit[i]])
    else:
      act.forcelimited = False
    joint = spec.joint(name)
    if np.isfinite(p.armature[i]):
      joint.armature = p.armature[i]
    if np.isfinite(p.frictionloss[i]):
      joint.frictionloss = p.frictionloss[i]
    if np.isfinite(p.viscous_damping[i]):
      joint.damping[0] = p.viscous_damping[i]
  # The link4 / link6 convex hulls touch at HOME and block joint5 (a simulation
  # artifact, rebot_b601_dm_constants.SPURIOUS_SELF_CONTACTS; excluded in training from
  # the DR3 tasks of 2026-12-19 on). The real arm has no such stop.
  spec.add_exclude(bodyname1="link4", bodyname2="link6")
  spec.option.timestep = p.timestep
  spec.option.integrator = _INTEGRATORS[p.integrator]
  model = spec.compile()
  names = tuple(model.joint(i).name for i in range(model.njnt))
  if names != JOINT_NAMES:
    raise ValueError(f"Unexpected joints in {xml_path}: {names}")
  return model


class SimBus(MotorBus):
  """Simulated motors: a MuJoCo arm stepped in real time (see the module docstring).

  Disabled motors freeze the simulated arm (the real arm would fall; with the real
  startup / shutdown sequence the motors are disabled only before enable and at the
  very end). ``set_mit_gain_scale`` scales kp / kd as the soft release does.
  """

  def __init__(self, params: SimArmParams, q_init: np.ndarray):
    self.p = params
    self.model = build_sim_arm_model(params)
    self.data = mujoco.MjData(self.model)
    self.data.qpos[:] = np.asarray(q_init, float)
    self.data.ctrl[:] = self.data.qpos
    mujoco.mj_forward(self.model, self.data)
    self._kp = np.asarray(params.kp, float)
    self._kd = np.asarray(params.kd, float)
    self.dt = float(self.model.opt.timestep)
    self.enabled = False
    self._t_sim = time.monotonic()

  def open(self) -> None:
    self._t_sim = time.monotonic()

  def enable(self) -> None:
    self.enabled = True
    self._t_sim = time.monotonic()  # Physics starts now (the arm was frozen before).

  def disable(self) -> None:
    self.enabled = False

  def send(self, q_target: np.ndarray, tau_ff: np.ndarray | None = None) -> None:
    # Gravity is compensated inside the model (as in training): tau_ff is not used.
    self.data.ctrl[:] = np.asarray(q_target, float)

  def request_feedback(self) -> None:
    pass

  def set_mit_gain_scale(self, scale: float) -> None:
    s = float(np.clip(scale, 0.0, 1.0))
    self.model.actuator_gainprm[:, 0] = self._kp * s
    self.model.actuator_biasprm[:, 1] = -self._kp * s
    self.model.actuator_biasprm[:, 2] = -self._kd * s

  def _advance(self) -> None:
    t = time.monotonic()
    if not self.enabled:
      self._t_sim = t
      return
    if t - self._t_sim > MAX_CATCH_UP_S:
      self._t_sim = t - MAX_CATCH_UP_S
    while self._t_sim + self.dt <= t:
      mujoco.mj_step(self.model, self.data)
      self._t_sim += self.dt

  def read(self) -> JointFeedback:
    self._advance()
    d = self.data
    n = self.model.nu
    # Joint torque from the motors: PD (clamped) + gravity compensation.
    return JointFeedback(
      q=d.qpos.copy(), dq=d.qvel.copy(), tau=d.qfrc_actuator.copy(),
      age_s=np.zeros(n), status=np.ones(n, int),
    )
