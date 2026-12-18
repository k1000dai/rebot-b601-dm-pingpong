"""Gate that decides when the policy may run, to keep it inside its training data.

The policy was trained only on episodes that start like this (pingpong_env_cfg.py,
reset_ball / reset_robot_joints) and end when the ball leaves a 45 cm cylinder around
the HOME paddle center (ball_out_of_bounds):

  ball : 19..29 cm above the HOME paddle center, within +-6 cm horizontally,
         horizontal speed <= 0.16 m/s per axis, vertical speed within +-0.5 m/s
  arm  : HOME +- 0.05 rad, at rest

On the real robot the ball can appear anywhere (carried by hand, rolling on the
table, a false detection), and the policy output for such inputs is unpredictable
(out of distribution, OOD). So:

  start (policy OFF -> ON): the ball and the arm look like the start of a sim episode
  stop  (policy ON -> OFF): the ball is too far horizontally from the HOME paddle center

The start radius is much smaller than the stop radius (hysteresis), so the policy
does not toggle on and off when the ball is near one border.
"""

from __future__ import annotations

import numpy as np

from rebot_pingpong_real.config import ControlCfg
from rebot_pingpong_real.perception.types import BallState


class PolicyGate:
  def __init__(self, cfg: ControlCfg, home_paddle_center: np.ndarray, home_q: np.ndarray):
    if cfg.start_max_xy_m >= cfg.stop_xy_m:
      raise ValueError(
        f"control.start_max_xy_m ({cfg.start_max_xy_m}) must be smaller than "
        f"control.stop_xy_m ({cfg.stop_xy_m})"
      )
    self.cfg = cfg
    self.center = np.asarray(home_paddle_center, float).copy()
    self.home_q = np.asarray(home_q, float).copy()
    self._n_valid = 0
    self._segment = None
    self._static_since: float | None = None

  def observe(self, ball: BallState, t: float) -> None:
    """Call once per frame (valid or not): tracks consecutive valid frames and how long
    a valid ball has been (almost) still."""
    if ball.valid and ball.segment_id == self._segment:
      self._n_valid += 1
    elif ball.valid:
      self._n_valid, self._segment = 1, ball.segment_id
    else:
      self._n_valid, self._segment = 0, None
    still = (
      ball.valid
      and float(np.linalg.norm(ball.vel)) < self.cfg.stop_static_speed_m_s
      and float(ball.pos[2] - self.center[2]) > 0.05
    )
    if not still:
      self._static_since = None
    elif self._static_since is None:
      self._static_since = t
    self._t = t

  def xy_dist(self, ball: BallState) -> float:
    """Horizontal distance [m] between the ball and the HOME paddle center."""
    return float(np.linalg.norm(ball.pos[:2] - self.center[:2]))

  def start_reason(self, ball: BallState, q: np.ndarray, dq: np.ndarray) -> str | None:
    """None if the policy may start now, otherwise why not (for the console / log)."""
    c = self.cfg
    if not ball.valid:
      return "ball invalid"
    if self._n_valid < c.start_min_valid_frames:
      return f"ball valid for {self._n_valid} frames (start >= {c.start_min_valid_frames})"
    d = self.xy_dist(ball)
    if d > c.start_max_xy_m:
      return f"ball {d * 100:.0f} cm from HOME paddle (start <= {c.start_max_xy_m * 100:.0f} cm)"
    h = float(ball.pos[2] - self.center[2])
    lo, hi = c.start_height_range_m
    if not lo <= h <= hi:
      return f"ball {h * 100:.0f} cm above HOME paddle (start {lo * 100:.0f}..{hi * 100:.0f} cm)"
    if c.start_require_falling and ball.vel[2] >= 0.0:
      return f"ball not falling (vz = {ball.vel[2]:+.2f} m/s)"
    v_xy = float(np.linalg.norm(ball.vel[:2]))
    if v_xy > c.start_max_speed_xy_m_s:
      return f"ball horizontal speed {v_xy:.2f} m/s (start <= {c.start_max_speed_xy_m_s:.2f})"
    # A number = same limit for all joints, or a list of 6 (per joint).
    lim = np.broadcast_to(np.asarray(c.start_max_joint_err_rad, float), (6,))
    err_j = np.abs(q - self.home_q)
    if np.any(err_j > lim):
      j = int(np.argmax(err_j - lim))
      return f"joint{j + 1} {err_j[j]:.3f} rad from HOME (start <= {lim[j]:.3f})"
    spd = float(np.max(np.abs(dq)))
    if spd > c.start_max_joint_speed_rad_s:
      return f"arm moving {spd:.2f} rad/s (start <= {c.start_max_joint_speed_rad_s:.2f})"
    return None

  def stop_reason(self, ball: BallState) -> str | None:
    """None if the running policy may continue, otherwise why it must stop.

    Only a valid ball is checked: an invalid one is handled by stop_after_lost_s."""
    if not ball.valid:
      return None
    d = self.xy_dist(ball)
    if d >= self.cfg.stop_xy_m:
      return f"ball {d * 100:.0f} cm from HOME paddle (stop >= {self.cfg.stop_xy_m * 100:.0f} cm)"
    if self._static_since is not None and self._t - self._static_since >= self.cfg.stop_static_s:
      return f"ball still for {(self._t - self._static_since) * 1000:.0f} ms (not in flight)"
    return None
