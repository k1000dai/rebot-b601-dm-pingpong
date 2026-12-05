"""Gravity torque of the arm + gripper + paddle, from the same MJCF as training.

The simulation compensates the arm's weight through the joint motors (body
``gravcomp`` + joint ``actuatorgravcomp``, see GRAVITY_COMPENSATION in
rebot_b601_dm_constants). On the real arm the same torque g(q) is sent as the
MIT-mode feed-forward term, so both follow

  tau = kp * (q* - q) - kd * dq + g(q).

g(q) is the joint torque that holds the arm still at q against gravity: the bias
force of the equations of motion with zero velocity (no Coriolis terms).

Imported lazily by the motor process (mujoco takes a moment to import).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from rebot_pingpong_real.config import JOINT_NAMES, ROBOT_XML


class GravityModel:
  """Not thread-safe (one MjData). Create one per process."""

  def __init__(self, xml_path: str | Path = ROBOT_XML):
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)
    names = tuple(self.model.joint(i).name for i in range(self.model.njnt))
    if names != JOINT_NAMES:
      raise ValueError(f"Unexpected joints in {xml_path}: {names}")
    self._tau = np.zeros(self.model.nv)

  def __call__(self, q: np.ndarray) -> np.ndarray:
    """Joint torques [Nm] (joint convention of the MJCF) that cancel gravity at q."""
    d = self.data
    d.qpos[:] = q
    d.qvel[:] = 0.0
    mujoco.mj_kinematics(self.model, d)
    mujoco.mj_comPos(self.model, d)
    mujoco.mj_rne(self.model, d, 0, self._tau)  # flg_acc=0, qvel=0 -> gravity only
    return self._tau.copy()
