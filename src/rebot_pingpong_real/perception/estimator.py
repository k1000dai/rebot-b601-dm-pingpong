"""[M4] Ball state from a parabola fit, with segment switching at hits.

perception_architecture.md §5.

Model inside one segment (ball in free flight), with tau = t - t_latest:
    p(tau) = p0 + v0 * tau - 1/2 * g * tau^2 * e_z
so (p0, v0) are directly the position / velocity at the LATEST capture time. Moving
the known gravity term to the left makes it a linear least-squares problem:
    p_i + 1/2 * g * tau_i^2 * e_z = [I, tau_i * I] @ [p0; v0]
Each observation is weighted with the inverse of its 3x3 covariance.

Segments and hits (§5.4, §5.5):
  - A new observation far from the fit's prediction (Mahalanobis distance) is an
    outlier. It is held as "pending" instead of being thrown away.
  - Geometry: the fit's prediction is checked against the racket pose (forward
    kinematics of the measured joint angles). If the ball is about to touch the
    face, a hit-candidate window [t - w, t + w] is opened.
  - k consecutive outliers: a new segment starts from the pending observations.
    Inside a candidate window it is a hit (hit_event). Outside, it is an anomaly
    (edge hit, hand, false detection) and valid = False is held for a short time.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rebot_pingpong_real.config import EstimatorCfg, now
from rebot_pingpong_real.perception.types import BallObservation, BallState


@dataclass
class RacketPose:
  center: np.ndarray
  """Center of the red striking face (site 'paddle_center'), world frame."""
  R: np.ndarray
  """Columns: x along the blade length, y across, z = face normal (red side)."""


RacketPoseFn = Callable[[float], "RacketPose | None"]
"""Racket pose at a given host time [s], or None if unknown."""


@dataclass
class _Fit:
  t0: float
  theta: np.ndarray
  """[p0 (3), v0 (3)] at t0."""
  P: np.ndarray
  """6x6 covariance of theta."""
  n: int


class BallStateEstimator:
  def __init__(
    self,
    cfg: EstimatorCfg,
    ball_radius_m: float,
    racket_pose_fn: RacketPoseFn | None = None,
  ):
    self.cfg = cfg
    self.ball_radius = ball_radius_m
    self.racket_pose_fn = racket_pose_fn
    self._ez = np.array([0.0, 0.0, 1.0])
    self.reset()

  def reset(self) -> None:
    self.segment_id = 0
    self._segment: deque[BallObservation] = deque(maxlen=self.cfg.n_max)
    self._pending: list[BallObservation] = []
    self._fit: _Fit | None = None
    self._windows: list[tuple[float, float]] = []
    self._last_frame_t: float | None = None
    self._last_accept_t: float | None = None
    self._invalid_until = -np.inf
    self._last_state: BallState | None = None
    self._gate: tuple[float, np.ndarray, float] | None = None
    """(d, r, speed) of the outlier test in the current frame, for logs / overlay."""

  # ------------------------------------------------------------------ public

  @property
  def hit_windows(self) -> list[tuple[float, float]]:
    return list(self._windows)

  def predict(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(position, velocity, position covariance) at time t from the current fit."""
    if self._fit is None:
      return None
    return self._predict(self._fit, t)

  def update(self, t_frame: float, obs: BallObservation | None) -> BallState:
    """Call once per camera frame (obs = None if the ball was not found)."""
    cfg = self.cfg
    t_prev = self._last_frame_t
    self._last_frame_t = t_frame
    self._gate = None
    self._windows = [w for w in self._windows if w[1] > t_frame - 1.0]

    # Geometry: did the predicted ball pass near the racket since the last frame?
    if self._fit is not None and self.racket_pose_fn is not None:
      self._check_hit_candidate(t_prev if t_prev is not None else t_frame, t_frame)

    if obs is None:
      if self._last_accept_t is not None and t_frame - self._last_accept_t > cfg.max_gap_s:
        self._start_segment([])
        self._last_accept_t = None
      return self._state(t_frame, valid=False, detected=False, status="no_detection")

    hit = anomaly = False
    if self._is_outlier(obs):
      # The pending outliers must be one physical object: an outlier too far from the
      # previous pending one (faster than max_speed_m_s) restarts the pending list.
      # Otherwise a one-frame false detection (often picked while the ball is merged
      # with the racket at the hit) became the first point of the new segment and
      # spoiled its fit, so the true ball right after the hit turned into an anomaly.
      if self._pending and self._speed(self._pending[-1], obs) > cfg.max_speed_m_s:
        self._pending = []
      self._pending.append(obs)
      if len(self._pending) < cfg.hit_confirm_count:
        return self._state(t_frame, valid=False, detected=True, status="outlier_pending")
      in_window = any(lo <= self._pending[0].t <= hi for lo, hi in self._windows)
      self._start_segment(self._pending)
      self._windows.clear()
      if in_window:
        hit = True
      else:
        anomaly = True
        self._invalid_until = obs.t + cfg.post_anomaly_invalid_s
    else:
      self._pending.clear()
      self._segment.append(obs)
    self._last_accept_t = obs.t
    self._refit()

    valid = self._fit is not None and obs.t >= self._invalid_until
    if valid:
      status = "ok"
    elif self._fit is None:
      status = f"few_points({len(self._segment)}/{cfg.n_min})"
    else:
      status = "after_anomaly"
    return self._state(
      t_frame, valid=valid, detected=True, status=status, hit=hit, anomaly=anomaly
    )

  # ------------------------------------------------------------------ internals

  def _start_segment(self, first_obs: list[BallObservation]) -> None:
    self.segment_id += 1
    self._segment.clear()
    self._segment.extend(first_obs)
    self._pending = []
    self._fit = None

  def _is_outlier(self, obs: BallObservation) -> bool:
    cfg = self.cfg
    if self._fit is not None:
      p, _, cov_p = self._predict(self._fit, obs.t)
      r = obs.p_world - p
      S = cov_p + obs.cov_world + np.eye(3) * cfg.model_sigma_m**2
      d2 = float(r @ np.linalg.solve(S, r))
      self._gate = (float(np.sqrt(d2)), r, float("nan"))
      return d2 > cfg.outlier_mahalanobis**2
    if self._segment:
      speed = self._speed(self._segment[-1], obs)
      self._gate = (float("nan"), np.full(3, np.nan), speed)
      return speed > cfg.max_speed_m_s
    return False

  @staticmethod
  def _speed(a: BallObservation, b: BallObservation) -> float:
    """Speed [m/s] needed to move from observation a to observation b."""
    return float(np.linalg.norm(b.p_world - a.p_world)) / max(abs(b.t - a.t), 1e-4)

  def _refit(self) -> None:
    obs = list(self._segment)
    if len(obs) < self.cfg.n_min:
      self._fit = None
      return
    g = self.cfg.gravity
    t0 = obs[-1].t
    tau = np.array([o.t for o in obs]) - t0  # (n,)
    y = np.stack([o.p_world for o in obs])  # (n, 3)
    y[:, 2] += 0.5 * g * tau * tau
    W = np.linalg.inv(np.stack([o.cov_world for o in obs]))  # (n, 3, 3)
    # With H_i = [I, tau_i I]:  A = sum H^T W H,  b = sum H^T W y   (block form)
    t1, t2 = tau[:, None, None], (tau * tau)[:, None, None]
    Wy = np.einsum("nij,nj->ni", W, y)
    A = np.block([[W.sum(0), (t1 * W).sum(0)], [(t1 * W).sum(0), (t2 * W).sum(0)]])
    b = np.concatenate([Wy.sum(0), (tau[:, None] * Wy).sum(0)])
    try:
      P = np.linalg.inv(A)
    except np.linalg.LinAlgError:
      self._fit = None
      return
    self._fit = _Fit(t0=t0, theta=P @ b, P=P, n=len(obs))

  def _predict(self, fit: _Fit, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = self.cfg.gravity
    tau = t - fit.t0
    p0, v0 = fit.theta[:3], fit.theta[3:]
    p = p0 + v0 * tau - 0.5 * g * tau * tau * self._ez
    v = v0 - g * tau * self._ez
    H = np.hstack([np.eye(3), tau * np.eye(3)])
    return p, v, H @ fit.P @ H.T

  def _check_hit_candidate(self, t_from: float, t_to: float) -> None:
    cfg = self.cfg
    hx, hy = cfg.racket_half_extent_m
    n = max(1, cfg.candidate_substeps)
    for s in np.linspace(t_from, t_to, n + 1)[1:]:
      pose = self.racket_pose_fn(float(s))
      if pose is None:
        continue
      p, _, _ = self._predict(self._fit, float(s))
      local = pose.R.T @ (p - pose.center)
      if (
        abs(local[2]) < self.ball_radius + cfg.hit_normal_margin_m
        and abs(local[0]) < hx + cfg.hit_edge_margin_m
        and abs(local[1]) < hy + cfg.hit_edge_margin_m
      ):
        after = cfg.hit_window_s if cfg.hit_window_after_s is None else cfg.hit_window_after_s
        self._windows.append((float(s) - cfg.hit_window_s, float(s) + after))
        return

  def _state(
    self,
    t_frame: float,
    *,
    valid: bool,
    detected: bool,
    status: str,
    hit: bool = False,
    anomaly: bool = False,
  ) -> BallState:
    st = BallState(
      stamp_capture=t_frame,
      stamp_output=now(),
      valid=valid,
      segment_id=self.segment_id,
      hit_event=hit,
      n_obs=len(self._segment),
      detected=detected,
      anomaly_event=anomaly,
      status=status,
    )
    if self._gate is not None:
      st.gate_d, st.gate_r, st.gate_speed = self._gate[0], self._gate[1].copy(), self._gate[2]
      if not np.isnan(st.gate_d):
        st.status += f" d={st.gate_d:.2f}"
      elif not np.isnan(st.gate_speed):
        st.status += f" v={st.gate_speed:.1f}m/s"
    if self._fit is not None:
      st.stamp_capture = self._fit.t0 if valid else t_frame
      st.pos = self._fit.theta[:3].copy()
      st.vel = self._fit.theta[3:].copy()
      st.cov_pos = self._fit.P[:3, :3].copy()
      st.cov_vel = self._fit.P[3:, 3:].copy()
    self._last_state = st
    return st
