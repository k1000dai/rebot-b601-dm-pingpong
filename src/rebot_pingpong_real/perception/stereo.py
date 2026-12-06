"""Soft-synchronised dual-RealSense capture and calibrated triangulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from rebot_pingpong_real.config import CameraCfg
from rebot_pingpong_real.perception.camera import RealSenseCamera
from rebot_pingpong_real.perception.types import Frame, Intrinsics


def list_realsense_devices() -> list[dict[str, str]]:
  """Return connected D400 devices without opening a streaming pipeline."""
  import pyrealsense2 as rs

  context = rs.context()
  return [{
    "name": device.get_info(rs.camera_info.name),
    "serial": device.get_info(rs.camera_info.serial_number),
    "product_line": device.get_info(rs.camera_info.product_line),
  } for device in context.query_devices()]


class SoftSyncedRealSensePair:
  """Two D4xx cameras paired by host/global capture timestamps.

  Software synchronisation cannot remove exposure skew.  Instead, older frames
  are discarded until the skew is below ``max_skew_s``; the returned skew is
  recorded by the caller and may be used to reject fast-ball observations.
  """

  def __init__(self, left_cfg: CameraCfg, right_cfg: CameraCfg, max_skew_s: float = 0.004):
    if not left_cfg.serial or not right_cfg.serial:
      raise ValueError("Both stereo cameras need explicit serial numbers")
    if left_cfg.serial == right_cfg.serial:
      raise ValueError("Stereo camera serial numbers must differ")
    self.left = RealSenseCamera(left_cfg)
    self.right = RealSenseCamera(right_cfg)
    self.max_skew_s = max_skew_s
    self._left: Frame | None = None
    self._right: Frame | None = None

  @property
  def intrinsics(self) -> tuple[Intrinsics, Intrinsics]:
    assert self.left.intrinsics is not None and self.right.intrinsics is not None
    return self.left.intrinsics, self.right.intrinsics

  def start(self) -> None:
    self.left.start()
    try:
      self.right.start()
    except BaseException:
      self.left.stop()
      raise

  def stop(self) -> None:
    self.left.stop()
    self.right.stop()
    self._left = self._right = None

  def read(self, max_attempts: int = 12) -> tuple[Frame, Frame, float] | None:
    """Return nearest-time frames and signed ``right.t - left.t`` [s]."""
    for _ in range(max_attempts):
      if self._left is None:
        self._left = self.left.read()
      if self._right is None:
        self._right = self.right.read()
      if self._left is None or self._right is None:
        return None
      skew = self._right.t_capture - self._left.t_capture
      if abs(skew) <= self.max_skew_s:
        left, right = self._left, self._right
        self._left = self._right = None
        return left, right, skew
      if skew > 0:
        self._left = None
      else:
        self._right = None
    return None


@dataclass
class StereoCalibration:
  """p_right = T_right_left @ p_left for rectified left-imager coordinates."""

  left_serial: str
  right_serial: str
  left: Intrinsics
  right: Intrinsics
  T_right_left: np.ndarray
  meta: dict[str, Any] = field(default_factory=dict)

  @property
  def R(self) -> np.ndarray:
    return self.T_right_left[:3, :3]

  @property
  def t(self) -> np.ndarray:
    return self.T_right_left[:3, 3]

  def triangulate(self, uv_left: tuple[float, float], uv_right: tuple[float, float]) -> np.ndarray:
    """Triangulate a point in the left-camera frame; reject points behind either camera."""
    p1 = self.left.camera_matrix() @ np.c_[np.eye(3), np.zeros(3)]
    p2 = self.right.camera_matrix() @ self.T_right_left[:3]
    homogeneous = cv2.triangulatePoints(
      p1, p2, np.asarray(uv_left, np.float64).reshape(2, 1), np.asarray(uv_right, np.float64).reshape(2, 1)
    )
    point = (homogeneous[:3, 0] / homogeneous[3, 0]).astype(float)
    if point[2] <= 0 or (self.R @ point + self.t)[2] <= 0:
      raise ValueError("Triangulation is behind a camera; check correspondence/calibration")
    return point

  def reprojection_error_px(
    self, point_left: np.ndarray, uv_left: tuple[float, float], uv_right: tuple[float, float]
  ) -> float:
    right = self.R @ point_left + self.t
    ul = np.asarray(self.left.project(point_left))
    ur = np.asarray(self.right.project(right))
    return float(max(np.linalg.norm(ul - uv_left), np.linalg.norm(ur - uv_right)))

  def save(self, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
      "left_serial": self.left_serial, "right_serial": self.right_serial,
      "left_intrinsics": vars(self.left), "right_intrinsics": vars(self.right),
      "T_right_left": self.T_right_left.tolist(), "meta": self.meta,
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

  @staticmethod
  def load(path: str | Path) -> "StereoCalibration":
    data = yaml.safe_load(Path(path).read_text())
    T = np.asarray(data["T_right_left"], dtype=float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
      raise ValueError("T_right_left must be a rigid 4x4 transform")
    return StereoCalibration(
      str(data["left_serial"]), str(data["right_serial"]),
      Intrinsics(**data["left_intrinsics"]), Intrinsics(**data["right_intrinsics"]), T,
      data.get("meta", {}),
    )
