"""[M2 + M3] 3D ball center and its covariance, in the world (robot base) frame.

perception_architecture.md §4:
  1. Z_depth: median depth of the inner blob (from M1). This is the ball SURFACE.
  2. Z_size = f * D_ball / d_px  (distance from the apparent size)
  3. Reject if Z_depth and Z_size disagree (flying pixels, wrong blob).
     No depth -> use Z_size with a large covariance.
  4. Move from the surface to the center: + radius along the viewing ray.
  5. Deproject (u, v, Z) -> p_cam, then p_world = T_world_cam * p_cam.
  6. Covariance: larger along the depth direction.
"""

from __future__ import annotations

import numpy as np

from rebot_pingpong_real.calibration.extrinsics import Extrinsics
from rebot_pingpong_real.config import LocalizerCfg
from rebot_pingpong_real.perception.types import (
  BallObservation,
  Detection2D,
  Intrinsics,
)


class BallLocalizer:
  def __init__(
    self,
    cfg: LocalizerCfg,
    intrinsics: Intrinsics,
    extrinsics: Extrinsics | None,
    ball_diameter_m: float,
  ):
    self.cfg = cfg
    self.intr = intrinsics
    self.extr = extrinsics
    self.D = ball_diameter_m
    self.last_reject_reason = ""

  def localize(self, det: Detection2D, t_capture: float) -> BallObservation | None:
    cfg, intr = self.cfg, self.intr
    self.last_reject_reason = ""
    f = 0.5 * (intr.fx + intr.fy)

    z_size = f * self.D / max(det.diameter_px, 1e-6)
    sigma_size = z_size * cfg.diameter_sigma_px / max(det.diameter_px, 1e-6)

    if det.z_depth is not None:
      p_surface = intr.deproject(det.u, det.v, det.z_depth)
      ray = p_surface / np.linalg.norm(p_surface)
      p_cam = p_surface + 0.5 * self.D * ray
      z_center = float(p_cam[2])
      if abs(z_center - z_size) > cfg.depth_size_max_sigma * sigma_size + cfg.depth_size_abs_tol_m:
        self.last_reject_reason = "depth_size_mismatch"
        return None
      sigma_z = (
        z_center**2 * cfg.disparity_sigma_px / (intr.fx * cfg.stereo_baseline_m)
        + cfg.depth_sigma_floor_m
      )
      source = "depth"
    else:
      if not cfg.allow_size_only:
        self.last_reject_reason = "no_depth"
        return None
      p_cam = intr.deproject(det.u, det.v, z_size)
      z_center = z_size
      sigma_z = sigma_size
      source = "size"

    cov_cam = self._covariance(det.u, det.v, z_center, sigma_z)
    if self.extr is not None:
      R = self.extr.R
      p_world = self.extr.cam_to_world(p_cam)
      cov_world = R @ cov_cam @ R.T
      box = self.cfg.workspace_box_m
      if box is not None and not (
        np.all(p_world >= np.asarray(box[0])) and np.all(p_world <= np.asarray(box[1]))
      ):
        self.last_reject_reason = "outside_workspace"
        return None
    else:
      p_world, cov_world = p_cam.copy(), cov_cam

    return BallObservation(
      t=t_capture,
      p_world=p_world,
      cov_world=cov_world,
      p_cam=p_cam,
      source=source,
      z_depth=det.z_depth,
      z_size=z_size,
    )

  def _covariance(self, u: float, v: float, z: float, sigma_z: float) -> np.ndarray:
    """Covariance of p_cam = [a*z, b*z, z] with a = (u-ppx)/fx, b = (v-ppy)/fy.

    A depth error dz moves the point along [a, b, 1] (the viewing ray), and the
    centroid error moves it sideways by pixel_sigma * z / f.
    """
    intr = self.intr
    a = (u - intr.ppx) / intr.fx
    b = (v - intr.ppy) / intr.fy
    j = np.array([a, b, 1.0])
    s_lat_x = self.cfg.pixel_sigma * z / intr.fx
    s_lat_y = self.cfg.pixel_sigma * z / intr.fy
    return sigma_z**2 * np.outer(j, j) + np.diag([s_lat_x**2, s_lat_y**2, 0.0])
