"""Camera extrinsics T_world_cam: save / load as YAML.

T_world_cam is a 4x4 homogeneous transform: p_world = R @ p_cam + t, where
``cam`` is the D435 left imager frame (x right, y down, z forward) and ``world`` is
the robot base frame (z up).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class Extrinsics:
  T_world_cam: np.ndarray
  meta: dict[str, Any] = field(default_factory=dict)

  @property
  def R(self) -> np.ndarray:
    return self.T_world_cam[:3, :3]

  @property
  def t(self) -> np.ndarray:
    return self.T_world_cam[:3, 3]

  @property
  def T_cam_world(self) -> np.ndarray:
    return invert_transform(self.T_world_cam)

  def cam_to_world(self, p_cam: np.ndarray) -> np.ndarray:
    return self.R @ p_cam + self.t

  def world_to_cam(self, p_world: np.ndarray) -> np.ndarray:
    return self.R.T @ (p_world - self.t)

  def save(self, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
      "T_world_cam": [[float(x) for x in row] for row in self.T_world_cam],
      "meta": _plain(self.meta),
    }
    with open(path, "w", encoding="utf-8") as f:
      f.write(
        "# Camera extrinsics written by scripts/calibrate_extrinsics.py\n"
        "# p_world = T_world_cam @ [p_cam, 1]  (world = robot base, z up)\n"
      )
      yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

  @staticmethod
  def load(path: str | Path) -> Extrinsics:
    with open(path, encoding="utf-8") as f:
      data = yaml.safe_load(f)
    T = np.asarray(data["T_world_cam"], dtype=np.float64)
    if T.shape != (4, 4):
      raise ValueError(f"T_world_cam must be 4x4, got {T.shape}")
    R = T[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
      raise ValueError("T_world_cam rotation is not orthonormal.")
    return Extrinsics(T, data.get("meta", {}) or {})


def invert_transform(T: np.ndarray) -> np.ndarray:
  R, t = T[:3, :3], T[:3, 3]
  Ti = np.eye(4)
  Ti[:3, :3] = R.T
  Ti[:3, 3] = -R.T @ t
  return Ti


def _plain(x: Any) -> Any:
  """numpy -> plain Python for YAML."""
  if isinstance(x, dict):
    return {str(k): _plain(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [_plain(v) for v in x]
  if isinstance(x, np.ndarray):
    return _plain(x.tolist())
  if isinstance(x, np.generic):
    return x.item()
  return x
