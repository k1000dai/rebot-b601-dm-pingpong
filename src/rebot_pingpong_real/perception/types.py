"""Data passed between the perception stages.

Coordinate frames:
  cam    left imager of the D435 (x right, y down, z forward), meters
  world  robot base frame (z up), meters. The simulation observations use the same
         frame (the robot base sits at the world origin in mjlab).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
  """Pinhole intrinsics of the left imager stream (depth is in the same pixels)."""

  width: int
  height: int
  fx: float
  fy: float
  ppx: float
  ppy: float
  coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
  """Distortion. The D435 left imager / depth streams are rectified, so these should
  be zero; deprojection here assumes that."""

  def deproject(self, u: float, v: float, z: float) -> np.ndarray:
    return np.array([(u - self.ppx) / self.fx * z, (v - self.ppy) / self.fy * z, z])

  def project(self, p_cam: np.ndarray) -> tuple[float, float]:
    return (
      float(self.fx * p_cam[0] / p_cam[2] + self.ppx),
      float(self.fy * p_cam[1] / p_cam[2] + self.ppy),
    )

  def camera_matrix(self) -> np.ndarray:
    return np.array([[self.fx, 0.0, self.ppx], [0.0, self.fy, self.ppy], [0.0, 0.0, 1.0]])


@dataclass
class Frame:
  """One synchronized mono (Y8) + depth (Z16) frame pair."""

  ir: np.ndarray
  """(H, W) uint8 mono image of the left imager."""
  depth: np.ndarray
  """(H, W) uint16 raw depth. Multiply by ``depth_scale`` for meters. 0 = no depth."""
  depth_scale: float
  t_capture: float
  """Capture time [s] on the host clock (middle of exposure if available)."""
  t_received: float
  """Host time when the frame was handed to Python."""
  frame_number: int
  mid_exposure: bool
  """True if ``t_capture`` was shifted to the middle of the exposure."""
  skipped_before: int = 0
  """Frames dropped by ``drain_to_latest`` just before this one."""


@dataclass
class Detection2D:
  """[M1] Ball blob found in the image."""

  u: float
  v: float
  diameter_px: float
  area_px: float
  circularity: float
  z_depth: float | None
  """Median depth [m] of the inner part of the blob (surface of the ball), or None."""
  n_depth_pixels: int
  depth_missing_path: bool
  """True if the blob came from bright pixels without depth (§3.3)."""
  contour: np.ndarray
  n_candidates: int


@dataclass
class BallObservation:
  """[M2 + M3] One 3D measurement of the ball center."""

  t: float
  p_world: np.ndarray
  cov_world: np.ndarray
  p_cam: np.ndarray
  source: str
  """'depth' or 'size' (distance from the apparent diameter only)."""
  z_depth: float | None
  z_size: float


@dataclass
class BallState:
  """[OUT] Perception output (perception_architecture.md §7).

  ``pos`` / ``vel`` are at ``stamp_capture`` (no extrapolation to "now", P8).
  """

  stamp_capture: float
  stamp_output: float
  valid: bool
  segment_id: int
  hit_event: bool
  n_obs: int
  pos: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
  vel: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
  cov_pos: np.ndarray = field(default_factory=lambda: np.full((3, 3), np.nan))
  cov_vel: np.ndarray = field(default_factory=lambda: np.full((3, 3), np.nan))
  detected: bool = False
  """A ball was detected and localized in this frame."""
  anomaly_event: bool = False
  """Consecutive outliers outside a hit window (edge hit, hand, false detection)."""
  status: str = ""
  """Why the state is (in)valid, for logs and the overlay."""
  gate_d: float = float("nan")
  """Outlier test of this frame's observation against the fit: Mahalanobis distance
  sqrt(r^T S^-1 r) [sigma]. Outlier if > outlier_mahalanobis. NaN if not tested."""
  gate_r: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
  """Residual r = observation - fit prediction, world frame [m]. NaN if not tested."""
  gate_speed: float = float("nan")
  """Before the fit exists: speed from the previous point [m/s]. Outlier if
  > max_speed_m_s. NaN if not tested."""
