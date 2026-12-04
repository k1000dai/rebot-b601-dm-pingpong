"""Forward kinematics of the arm + paddle with CPU MuJoCo (same MJCF as training).

Gives the quantities the policy observes about the paddle (site 'paddle_center',
robot base frame = world, as in simulation):
  pos      center of the red striking face
  normal   +z axis of the site (out of the red face)
  lin_vel  linear velocity of the site = J_pos(q) @ dq
and the face orientation for hit detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from rebot_pingpong_real.config import JOINT_NAMES, ROBOT_XML


@dataclass
class PaddleState:
  pos: np.ndarray
  R: np.ndarray
  """Columns: site x (blade length), y (across), z (normal of the red face)."""
  lin_vel: np.ndarray

  @property
  def normal(self) -> np.ndarray:
    return self.R[:, 2]


class ArmKinematics:
  """Not thread-safe (one MjData). Create one per thread / process."""

  def __init__(self, xml_path: str | Path = ROBOT_XML, site: str = "paddle_center"):
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)
    names = tuple(self.model.joint(i).name for i in range(self.model.njnt))
    if names != JOINT_NAMES:
      raise ValueError(f"Unexpected joints in {xml_path}: {names}")
    self.site_id = self.model.site(site).id
    self.lower = self.model.jnt_range[:, 0].copy()
    self.upper = self.model.jnt_range[:, 1].copy()
    self._jacp = np.zeros((3, self.model.nv))

  def paddle(self, q: np.ndarray, dq: np.ndarray | None = None) -> PaddleState:
    d = self.data
    d.qpos[:] = q
    mujoco.mj_kinematics(self.model, d)
    pos = d.site_xpos[self.site_id].copy()
    R = d.site_xmat[self.site_id].reshape(3, 3).copy()
    if dq is None:
      vel = np.zeros(3)
    else:
      mujoco.mj_comPos(self.model, d)  # Needed by mj_jacSite after mj_kinematics.
      mujoco.mj_jacSite(self.model, d, self._jacp, None, self.site_id)
      vel = self._jacp @ dq
    return PaddleState(pos=pos, R=R, lin_vel=vel)
