"""[M1] 2D ball detection: bright in the mono image AND in front of the background.

perception_architecture.md §3. No neural network: two masks are combined.

  bright      mono value >= threshold (a white ball under the room light)
  foreground  depth is valid and closer than the background depth by a margin

  candidates = (bright AND foreground)                       # normal path
             OR (bright AND no depth AND brighter than bg)   # depth-missing path (§3.3)
             OR (bright AND no depth AND touching the normal path)  # holes in the ball

Then: morphology, contours, filters on area / circularity / apparent size, and the
candidate nearest to the predicted position (gating) is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rebot_pingpong_real.config import DetectorCfg
from rebot_pingpong_real.perception.types import Detection2D, Frame, Intrinsics


@dataclass
class DetectorDebug:
  """Intermediate images of the last call, for the visualization."""

  bright: np.ndarray | None = None
  foreground: np.ndarray | None = None
  mask: np.ndarray | None = None
  candidates: list[np.ndarray] | None = None
  """Contours that passed the filters."""
  rejected: list[tuple[np.ndarray, str]] | None = None
  """(contour, reason) of blobs that failed a filter."""


class BallDetector:
  def __init__(self, cfg: DetectorCfg, intrinsics: Intrinsics):
    self.cfg = cfg
    self.intr = intrinsics
    self.bg_depth_m: np.ndarray | None = None
    self.bg_ir: np.ndarray | None = None
    self.debug = DetectorDebug()
    self.debug_masks = False
    """Also compute the full-frame foreground mask (for the overlay video only)."""
    k_open = max(1, cfg.open_kernel_px)
    k_close = max(1, cfg.close_kernel_px)
    self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    if cfg.depth_edge_erode_px > 0:
      e = 2 * cfg.depth_edge_erode_px + 1
      self._k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))
    else:
      self._k_erode = None

  # ------------------------------------------------------------------ background

  def build_background(self, frames: list[Frame]) -> None:
    """Per-pixel background from frames WITHOUT the ball (§3.2 step 1).

    Depth: median of the valid samples (0 = no depth is ignored). Pixels that never
    had depth keep 0 ("unknown background"). Mono: median.
    """
    if not frames:
      raise ValueError("No frames for the background.")
    cfg = self.cfg
    scale = frames[0].depth_scale
    shape = frames[0].depth.shape
    # At most 30 frames, evenly spread (enough for a median; sorting more is slow).
    frames = frames[:: max(1, len(frames) // 30)][:30]
    n = len(frames)
    # Median of the valid (non-zero) depth samples, kept in uint16. Each pixel's
    # samples are made contiguous and sorted: zeros come first, so the median of the
    # valid ones is at a known index. (nanmedian on float copies takes seconds and
    # ~0.5 GB, long enough to stall the control process.)
    d = np.ascontiguousarray(np.stack([f.depth.ravel() for f in frames], axis=1))  # (H*W, n)
    d.sort(axis=1)
    n_valid = np.count_nonzero(d, axis=1)
    idx = np.minimum((n - n_valid) + n_valid // 2, n - 1)
    bg_raw = d[np.arange(d.shape[0]), idx]
    bg_raw[n_valid == 0] = 0
    del d
    self.bg_depth_m = (bg_raw.astype(np.float32) * scale).reshape(shape)
    ir = np.ascontiguousarray(np.stack([f.ir.ravel() for f in frames], axis=1))
    ir.sort(axis=1)
    self.bg_ir = ir[:, n // 2].astype(np.int16).reshape(shape)

    # Per-pixel thresholds precomputed in raw sensor units, so that each frame only
    # needs integer comparisons (converting every frame to meters costs ~3 ms).
    self._depth_scale = scale
    max_raw = cfg.max_range_m / scale
    fg_raw = np.where(self.bg_depth_m > 0, (self.bg_depth_m - cfg.bg_margin_m) / scale, max_raw)
    self._fg_below_raw = np.clip(np.minimum(fg_raw, max_raw), 0, 65535).astype(np.uint16)
    self._min_raw = int(np.ceil(cfg.min_range_m / scale))
    dm = np.maximum(self.bg_ir + cfg.depth_missing_min_bg_diff, cfg.brightness_threshold)
    self._dm_ir_min = np.clip(dm, 0, 255).astype(np.uint8)

  # ------------------------------------------------------------------ detection

  def expected_diameter_px(self, z: float) -> float:
    return self.intr.fx * self.cfg.ball_diameter_m / max(z, 1e-6)

  def detect(
    self, frame: Frame, predicted_uv: tuple[float, float] | None = None
  ) -> Detection2D | None:
    if self.bg_depth_m is None:
      raise RuntimeError("build_background() must be called first.")
    cfg = self.cfg
    if frame.depth_scale != self._depth_scale:
      raise ValueError("Depth scale changed since the background was built.")
    depth, ir = frame.depth, frame.ir

    # The ball is bright in both paths, so the depth tests are only evaluated on the
    # (few) bright pixels. Thresholds are precomputed per pixel in raw depth units:
    #   foreground: depth > min range and depth < background - margin
    #               (where the background had no depth: < max range)
    #   depth-missing path: no depth and clearly brighter than the background image
    #   hole filling: no depth, but 8-connected (through other no-depth bright pixels)
    #               to a foreground pixel. Stereo often fails on parts of the
    #               textureless ball (emitter off), which cut holes in its blob and
    #               spoiled circularity / centroid. Bright no-depth spots on the arm
    #               that touch no foreground are NOT admitted by this rule.
    bright = ir >= cfg.brightness_threshold
    idx = np.flatnonzero(bright)
    d = depth.ravel()[idx]
    fg = (d > self._min_raw) & (d < self._fg_below_raw.ravel()[idx])
    keep = fg.copy()
    if cfg.depth_missing_path:
      no_depth = d == 0
      keep |= no_depth & (ir.ravel()[idx] >= self._dm_ir_min.ravel()[idx])
      if cfg.fill_depth_holes and fg.any() and no_depth.any():
        keep |= no_depth & self._touches_foreground(idx, fg | no_depth, fg, depth.shape)
    mask_u8 = np.zeros(depth.shape, np.uint8)
    mask_u8.ravel()[idx[keep]] = 1

    foreground = None
    if self.debug_masks:  # Full-frame foreground only for the visualization.
      foreground = (depth > self._min_raw) & (depth < self._fg_below_raw)
    self.debug = DetectorDebug(
      bright=bright, foreground=foreground, mask=mask_u8, candidates=[], rejected=[]
    )
    # Morphology only inside the bounding box of the mask (usually a few small blobs).
    x, y, w, h = cv2.boundingRect(mask_u8)
    if w == 0 or h == 0:
      return None
    pad = max(self._k_open.shape[0], self._k_close.shape[0])
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(mask_u8.shape[1], x + w + pad), min(mask_u8.shape[0], y + h + pad)
    roi = cv2.morphologyEx(mask_u8[y0:y1, x0:x1], cv2.MORPH_OPEN, self._k_open)
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, self._k_close)
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x0, y0))
    cleaned = np.zeros_like(mask_u8)
    cleaned[y0:y1, x0:x1] = roi
    self.debug.mask = cleaned

    candidates: list[Detection2D] = []
    for c in contours:
      det, reason = self._evaluate(c, depth, frame.depth_scale)
      if det is None:
        self.debug.rejected.append((c, reason))
      else:
        candidates.append(det)
        self.debug.candidates.append(c)

    if not candidates:
      return None
    chosen = self._choose(candidates, predicted_uv)
    if chosen is not None:
      chosen.n_candidates = len(candidates)
    return chosen

  @staticmethod
  def _touches_foreground(
    idx: np.ndarray, member: np.ndarray, fg: np.ndarray, shape: tuple[int, ...]
  ) -> np.ndarray:
    """For each pixel idx[i]: is its 8-connected component of the ``member`` pixels
    one that contains a foreground pixel? (Only the bounding box is labeled.)"""
    ys, xs = np.divmod(idx[member], shape[1])
    y0, x0 = ys.min(), xs.min()
    roi = np.zeros((ys.max() - y0 + 1, xs.max() - x0 + 1), np.uint8)
    roi[ys - y0, xs - x0] = 1
    _, labels = cv2.connectedComponents(roi, connectivity=8)
    lab = np.zeros(idx.shape, np.int32)
    lab[member] = labels[ys - y0, xs - x0]
    fg_labels = np.unique(lab[fg])
    return np.isin(lab, fg_labels[fg_labels > 0])

  def _evaluate(
    self, contour: np.ndarray, depth_raw: np.ndarray, depth_scale: float
  ) -> tuple[Detection2D | None, str]:
    cfg = self.cfg
    area = float(cv2.contourArea(contour))
    if area < cfg.min_area_px:
      return None, "area"
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 4.0 * np.pi * area / max(perimeter * perimeter, 1e-9)
    if circularity < cfg.min_circularity:
      return None, "circularity"

    m = cv2.moments(contour)
    if m["m00"] <= 0:
      return None, "moments"
    u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]

    # Apparent diameter: enclosing circle, or the minor axis if motion-blurred.
    (_, _), radius = cv2.minEnclosingCircle(contour)
    diameter = 2.0 * float(radius)
    if len(contour) >= 5:
      (_, _), axes, _ = cv2.fitEllipse(contour)
      minor, major = min(axes), max(axes)
      if minor > 0 and major / minor > cfg.ellipse_aspect_for_minor_axis:
        diameter = float(minor)

    # Depth: median over the inner part of the blob (rim pixels are often "flying
    # pixels" with a depth between the ball and the background).
    x, y, w, h = cv2.boundingRect(contour)
    blob = np.zeros((h, w), np.uint8)
    cv2.drawContours(blob, [contour - np.array([x, y])], -1, 255, thickness=-1)
    if self._k_erode is not None:
      inner = cv2.erode(blob, self._k_erode)
      if not inner.any():
        inner = blob
    else:
      inner = blob
    roi_depth = depth_raw[y : y + h, x : x + w]
    roi_valid = (roi_depth > 0) & (inner > 0)
    n_depth = int(roi_valid.sum())
    z_depth = (
      float(np.median(roi_depth[roi_valid])) * depth_scale
      if n_depth >= cfg.min_depth_pixels
      else None
    )

    # Size check against the distance.
    if z_depth is not None:
      ratio = diameter / self.expected_diameter_px(z_depth)
      if not (cfg.size_ratio_range[0] <= ratio <= cfg.size_ratio_range[1]):
        return None, "size_vs_depth"
    else:
      d_min = self.expected_diameter_px(cfg.max_range_m) * cfg.size_ratio_range[0]
      d_max = self.expected_diameter_px(cfg.min_range_m) * cfg.size_ratio_range[1]
      if not (d_min <= diameter <= d_max):
        return None, "size"

    depth_missing_path = n_depth == 0
    return (
      Detection2D(
        u=float(u),
        v=float(v),
        diameter_px=diameter,
        area_px=area,
        circularity=float(circularity),
        z_depth=z_depth,
        n_depth_pixels=n_depth,
        depth_missing_path=depth_missing_path,
        contour=contour,
        n_candidates=0,
      ),
      "",
    )

  def _choose(
    self, candidates: list[Detection2D], predicted_uv: tuple[float, float] | None
  ) -> Detection2D | None:
    if predicted_uv is not None:
      # Gating (§3.2 step 6): choose, never reject. A ball far from the prediction
      # (e.g. right after a hit) must reach M4, whose outlier test turns it into a
      # hit confirmation.
      pu, pv = predicted_uv
      return min(candidates, key=lambda c: np.hypot(c.u - pu, c.v - pv))
    # No prediction (start of a segment): the most ball-like blob. Prefer blobs with
    # depth, then the most circular one.
    return max(candidates, key=lambda c: (c.z_depth is not None, c.circularity))
