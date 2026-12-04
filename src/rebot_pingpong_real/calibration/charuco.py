"""ChArUco board: printable A4 image, detection, and the board pose in the camera.

Board frame (OpenCV convention, checked on the generated image):
  origin = the board corner marked "ORIGIN" on the printout (top-left of the image)
  +x     = along the top edge, to the right (arrow "+x")
  +y     = along the left edge, downward on the printout (arrow "+y")
  +z     = into the paper. With the board lying FACE UP on a table, +z points DOWN.

Extrinsics: T_world_cam = T_world_board @ inv(T_cam_board)
  T_cam_board   from solvePnP on the detected corners (this module)
  T_world_board from where the board was placed relative to the robot base
                (measured by hand, configs/charuco.yaml)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

A4_LANDSCAPE_MM = (297.0, 210.0)


@dataclass
class BoardSpec:
  squares_x: int = 6
  squares_y: int = 4
  square_length_m: float = 0.040
  """Measure on the PRINTED board and write the measured value here."""
  marker_length_m: float = 0.030
  dictionary: str = "DICT_4X4_50"

  def make_board(self) -> cv2.aruco.CharucoBoard:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
    return cv2.aruco.CharucoBoard(
      (self.squares_x, self.squares_y), self.square_length_m, self.marker_length_m, d
    )

  @property
  def size_m(self) -> tuple[float, float]:
    return self.squares_x * self.square_length_m, self.squares_y * self.square_length_m


@dataclass
class BoardPlacement:
  """Where the board is, in the robot base frame.

  mode 'face_up': board lying flat, printed side up.
    origin_xyz_m    position of the ORIGIN corner (on the board surface)
    x_axis_yaw_deg  direction of the "+x" arrow, measured from the robot +x axis
                    toward +y (0 = arrow points along robot +x)
  mode 'matrix': T_world_board given directly (4x4), e.g. for a wall-mounted board.
  """

  mode: str = "face_up"
  origin_xyz_m: list[float] = field(default_factory=lambda: [0.30, -0.08, 0.0])
  x_axis_yaw_deg: float = 0.0
  T_world_board: list[list[float]] | None = None

  def transform(self) -> np.ndarray:
    if self.mode == "matrix":
      if self.T_world_board is None:
        raise ValueError("placement.mode = 'matrix' needs T_world_board")
      return np.asarray(self.T_world_board, dtype=np.float64)
    if self.mode != "face_up":
      raise ValueError(f"Unknown placement mode '{self.mode}'")
    c, s = np.cos(np.radians(self.x_axis_yaw_deg)), np.sin(np.radians(self.x_axis_yaw_deg))
    T = np.eye(4)
    # Columns = board axes in the world: x along the arrow, z down (face up), y = z x x.
    T[:3, 0] = [c, s, 0.0]
    T[:3, 1] = [s, -c, 0.0]
    T[:3, 2] = [0.0, 0.0, -1.0]
    T[:3, 3] = self.origin_xyz_m
    return T


def load_charuco_config(path: str | Path) -> tuple[BoardSpec, BoardPlacement]:
  with open(path, encoding="utf-8") as f:
    data = yaml.safe_load(f) or {}
  return BoardSpec(**data.get("board", {})), BoardPlacement(**data.get("placement", {}))


# ---------------------------------------------------------------------- printing


def render_printable(spec: BoardSpec, dpi: int = 300) -> np.ndarray:
  """A4 landscape page (grayscale) with the board centered and axis labels."""
  mm2px = dpi / 25.4
  page_w, page_h = (int(round(v * mm2px)) for v in A4_LANDSCAPE_MM)
  bw_m, bh_m = spec.size_m
  bw, bh = int(round(bw_m * 1000 * mm2px)), int(round(bh_m * 1000 * mm2px))
  if bw > page_w - 2 * 5 * mm2px or bh > page_h - 2 * 12 * mm2px:
    raise ValueError("Board does not fit on A4 landscape with margins.")
  board_img = spec.make_board().generateImage((bw, bh), marginSize=0, borderBits=1)

  page = np.full((page_h, page_w), 255, np.uint8)
  x0, y0 = (page_w - bw) // 2, (page_h - bh) // 2
  page[y0 : y0 + bh, x0 : x0 + bw] = board_img

  font, lw = cv2.FONT_HERSHEY_SIMPLEX, max(2, dpi // 100)
  scale = dpi / 300 * 1.5
  gap = int(4 * mm2px)
  arrow = int(30 * mm2px)
  # Origin mark and +x / +y arrows, outside the board.
  cv2.circle(page, (x0, y0), int(2.5 * mm2px), 0, lw)
  cv2.putText(page, "ORIGIN", (x0 - int(30 * mm2px), y0 - gap), font, scale, 0, lw)
  cv2.arrowedLine(page, (x0, y0 - gap), (x0 + arrow, y0 - gap), 0, lw, tipLength=0.2)
  cv2.putText(page, "+x", (x0 + arrow + gap // 2, y0 - gap + int(2 * mm2px)), font, scale, 0, lw)
  cv2.arrowedLine(page, (x0 - gap, y0), (x0 - gap, y0 + arrow), 0, lw, tipLength=0.2)
  cv2.putText(page, "+y", (x0 - gap - int(5 * mm2px), y0 + arrow + int(6 * mm2px)), font, scale, 0, lw)

  info = (
    f"ChArUco {spec.squares_x}x{spec.squares_y} {spec.dictionary}  "
    f"square {spec.square_length_m * 1000:.1f} mm  marker {spec.marker_length_m * 1000:.1f} mm"
  )
  note = "Print at 100% (actual size, no fit-to-page). Measure one square and put the value in configs/charuco.yaml"
  cv2.putText(page, info, (x0, y0 + bh + int(7 * mm2px)), font, scale * 0.8, 0, lw)
  cv2.putText(page, note, (x0, y0 + bh + int(12 * mm2px)), font, scale * 0.6, 0, max(1, lw - 1))
  return page


def save_printable(spec: BoardSpec, out_prefix: str | Path, dpi: int = 300) -> list[Path]:
  """Write <prefix>.png and <prefix>.pdf (PDF keeps the physical size)."""
  out_prefix = Path(out_prefix)
  out_prefix.parent.mkdir(parents=True, exist_ok=True)
  page = render_printable(spec, dpi)
  png = out_prefix.with_suffix(".png")
  cv2.imwrite(str(png), page)
  paths = [png]
  try:
    from PIL import Image

    pdf = out_prefix.with_suffix(".pdf")
    Image.fromarray(page).save(pdf, "PDF", resolution=float(dpi))
    paths.append(pdf)
  except ImportError:
    print("[charuco] Pillow not installed: PDF skipped (print the PNG at 300 dpi).")
  return paths


# ---------------------------------------------------------------------- detection / pose


@dataclass
class BoardDetection:
  corners: np.ndarray
  """(N, 2) image points of the chessboard corners."""
  ids: np.ndarray
  """(N,) corner ids."""


class CharucoBoardDetector:
  def __init__(self, spec: BoardSpec):
    self.spec = spec
    self.board = spec.make_board()
    self._detector = cv2.aruco.CharucoDetector(self.board)

  def detect(self, gray: np.ndarray, min_corners: int = 6) -> BoardDetection | None:
    corners, ids, _, _ = self._detector.detectBoard(gray)
    if ids is None or corners is None:
      return None
    ids = np.asarray(ids).reshape(-1)
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if len(ids) < min_corners:
      return None
    return BoardDetection(corners=corners, ids=ids)

  def object_points(self, ids: np.ndarray) -> np.ndarray:
    return np.asarray(self.board.getChessboardCorners(), dtype=np.float64)[ids]

  def estimate_pose(
    self, det: BoardDetection, K: np.ndarray, dist: np.ndarray | None = None
  ) -> tuple[np.ndarray, float]:
    """T_cam_board (4x4) and the RMS reprojection error [px]."""
    dist = np.zeros(5) if dist is None else dist
    obj = self.object_points(det.ids)
    img = det.corners
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
      raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.reshape(3)
    return T, rms


def average_transforms(Ts: list[np.ndarray]) -> tuple[np.ndarray, dict[str, Any]]:
  """Mean of rigid transforms (rotation: SVD projection of the summed matrices) and
  how much the individual poses scatter around it."""
  Rs = np.stack([T[:3, :3] for T in Ts])
  ts = np.stack([T[:3, 3] for T in Ts])
  U, _, Vt = np.linalg.svd(Rs.sum(axis=0))
  R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
  t = ts.mean(axis=0)
  angles = [
    np.degrees(np.arccos(np.clip((np.trace(R.T @ Ri) - 1) / 2, -1, 1))) for Ri in Rs
  ]
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = R, t
  stats = {
    "n": len(Ts),
    "translation_std_mm": (ts.std(axis=0) * 1000).tolist(),
    "rotation_dev_deg_max": float(np.max(angles)),
  }
  return T, stats


def draw_axes(img: np.ndarray, K: np.ndarray, T_cam_obj: np.ndarray, length: float, thickness: int = 2) -> None:
  """Draw x (red), y (green), z (blue) axes of a frame given in camera coordinates."""
  rvec = cv2.Rodrigues(T_cam_obj[:3, :3])[0]
  cv2.drawFrameAxes(img, K, np.zeros(5), rvec, T_cam_obj[:3, 3], length, thickness)
