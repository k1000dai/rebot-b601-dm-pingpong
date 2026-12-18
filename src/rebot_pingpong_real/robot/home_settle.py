"""Break the static friction of a joint that stopped short of HOME.

A joint that comes to HOME from one side stops early, where the PD torque kp*e falls
below the static friction (joint1 of the real arm: +-0.84 deg = 0.66 Nm). A constant
gravity bias cannot remove it (the error flips sign with the approach side).

``HomeSettler`` adds a slowly growing extra torque (an integrator on the error, only
used while arriving at HOME) until the joint breaks away and reaches the target, then
removes it again. The joint stays there because the remaining kp*e is far below the
friction. Joints with ``max_nm == 0`` are not touched.
"""

from __future__ import annotations

import numpy as np


class HomeSettler:
  def __init__(self, max_nm, ki: float, tol_rad: float, timeout_s: float, ramp_off_s: float) -> None:
    self.max_nm = np.abs(np.asarray(max_nm, float))
    self.ki, self.tol, self.timeout_s, self.ramp_off_s = float(ki), float(tol_rad), float(timeout_s), float(ramp_off_s)
    self.tau = np.zeros(6)
    self.t = 0.0
    self.t_off = None
    self.finished = False

  @property
  def enabled(self) -> bool:
    return bool(np.any(self.max_nm > 0.0))

  def update(self, q: np.ndarray, target: np.ndarray, dt: float) -> np.ndarray:
    """Extra feed-forward torque [Nm] for this loop (call every loop; check ``finished``)."""
    dt = min(max(dt, 0.0), 0.02)
    if self.t_off is None:
      self.t += dt
      err = target - q
      active = (self.max_nm > 0.0) & (np.abs(err) > self.tol)
      # Integrate only while outside the tolerance; reset the sign-flipped part (anti-windup)
      self.tau = np.clip(self.tau + np.where(active, self.ki * err * dt, 0.0), -self.max_nm, self.max_nm)
      if not np.any(active) or self.t >= self.timeout_s:
        self.t_off, self.tau_at_off = 0.0, self.tau.copy()
    else:
      self.t_off += dt
      s = max(0.0, 1.0 - self.t_off / max(self.ramp_off_s, 1e-3))
      self.tau = self.tau_at_off * s
      if s <= 0.0:
        self.finished = True
    return self.tau
