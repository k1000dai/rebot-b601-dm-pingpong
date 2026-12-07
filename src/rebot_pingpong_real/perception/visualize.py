"""Overlay images to see what the perception did on each frame.

Layout (for a W x H camera image):

  +---------------------------+-------------+
  |                           | masks (1/2) |   red   = bright
  |   mono image + overlay    |             |   green = foreground (depth)
  |        (W x H)            +-------------+   white = final mask
  |                           | depth (1/2) |
  +---------------------------+-------------+

Overlay on the mono image:
  green circle   accepted ball, state valid
  yellow circle  accepted ball, state not valid yet (few points, pending outlier...)
  text "gate"    outlier test of this frame: Mahalanobis d [sigma] and residual r
                 (observation - fit prediction, world frame, mm)
  orange circle  blob found but rejected in 3D (depth vs size mismatch)
  gray contour   other candidates; dark red contour = rejected blobs
  blue cross     position predicted by the fit (gating)
  dots           recent ball positions, colored by trajectory segment
  red border     hit confirmed (a few frames)
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from rebot_pingpong_real.perception.detector import DetectorDebug
from rebot_pingpong_real.perception.pipeline import PerceptionResult

_SEG_COLORS = [
  (255, 128, 0),
  (0, 200, 255),
  (255, 0, 255),
  (0, 255, 128),
  (128, 128, 255),
  (255, 255, 0),
]


class OverlayRenderer:
  def __init__(self, min_range_m: float = 0.2, max_range_m: float = 2.0, trail: int = 45):
    self.min_range = min_range_m
    self.max_range = max_range_m
    self.trail: deque[tuple[float, float, int]] = deque(maxlen=trail)
    self._hit_flash = 0

  def render(self, res: PerceptionResult, debug: DetectorDebug) -> np.ndarray:
    f = res.frame
    h, w = f.ir.shape
    img = cv2.cvtColor(f.ir, cv2.COLOR_GRAY2BGR)

    if debug.rejected:
      cv2.drawContours(img, [c for c, _ in debug.rejected], -1, (0, 0, 140), 1)
    if debug.candidates:
      cv2.drawContours(img, debug.candidates, -1, (160, 160, 160), 1)

    for u, v, seg in self.trail:
      cv2.circle(img, (int(u), int(v)), 2, _SEG_COLORS[seg % len(_SEG_COLORS)], -1)

    if res.predicted_uv is not None:
      pu, pv = (int(round(x)) for x in res.predicted_uv)
      cv2.drawMarker(img, (pu, pv), (255, 80, 0), cv2.MARKER_CROSS, 14, 1)

    det, st = res.detection, res.state
    if det is not None:
      if res.observation is None:
        color = (0, 140, 255)
      elif st.valid:
        color = (0, 220, 0)
      else:
        color = (0, 220, 220)
      center = (int(round(det.u)), int(round(det.v)))
      cv2.circle(img, center, max(2, int(round(det.diameter_px / 2))), color, 2)
      cv2.drawMarker(img, center, color, cv2.MARKER_CROSS, 6, 1)
      if res.observation is not None:
        self.trail.append((det.u, det.v, st.segment_id))

    if st.hit_event:
      self._hit_flash = 8
    if self._hit_flash > 0:
      cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
      cv2.putText(img, "HIT", (w - 80, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
      self._hit_flash -= 1

    self._text(img, self._lines(res))
    side = self._side_panels(res, debug, w, h)
    return np.hstack([img, side])

  def _lines(self, res: PerceptionResult) -> list[str]:
    f, det, obs, st = res.frame, res.detection, res.observation, res.state
    lines = [f"frame {f.frame_number}  skipped {f.skipped_before}  t={f.t_capture:.3f}"]
    if det is None:
      lines.append("no ball")
    else:
      zd = f"{det.z_depth:.3f}" if det.z_depth is not None else "none"
      zs = f"{obs.z_size:.3f}" if obs is not None else "-"
      lines.append(
        f"d={det.diameter_px:.1f}px circ={det.circularity:.2f} "
        f"Zdepth={zd} Zsize={zs} cand={det.n_candidates}"
      )
    if obs is not None:
      p = obs.p_world
      lines.append(f"obs ({obs.source}) = [{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] m")
    if not np.isnan(st.pos).any():
      p, v = st.pos, st.vel
      lines.append(f"fit pos = [{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] m")
      lines.append(f"fit vel = [{v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f}] m/s")
    if not np.isnan(st.gate_d):
      r = st.gate_r * 1e3
      lines.append(
        f"gate d={st.gate_d:.2f}sig  r=[{r[0]:+.1f} {r[1]:+.1f} {r[2]:+.1f}] mm "
        f"|r|={np.linalg.norm(r):.1f}mm"
      )
    elif not np.isnan(st.gate_speed):
      lines.append(f"gate (no fit yet) speed={st.gate_speed:.2f} m/s")
    lines.append(
      f"valid={int(st.valid)} seg={st.segment_id} n={st.n_obs} {st.status}"
    )
    t = res.timings_ms
    lines.append(f"{t.get('total', 0):.2f} ms (detect {t.get('detect', 0):.2f})")
    return lines

  @staticmethod
  def _text(img: np.ndarray, lines: list[str]) -> None:
    y = 18
    for line in lines:
      cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
      cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
      y += 18

  def _side_panels(self, res: PerceptionResult, debug: DetectorDebug, w: int, h: int) -> np.ndarray:
    hw, hh = w // 2, h // 2
    masks = np.zeros((h, w, 3), np.uint8)
    if debug.bright is not None:
      masks[..., 2] = debug.bright.astype(np.uint8) * 200
    if debug.foreground is not None:
      masks[..., 1] = debug.foreground.astype(np.uint8) * 200
    if debug.mask is not None:
      masks[debug.mask > 0] = (255, 255, 255)
    masks = cv2.resize(masks, (hw, hh), interpolation=cv2.INTER_NEAREST)
    cv2.putText(masks, "R:bright G:foreground W:mask", (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    f = res.frame
    d = f.depth.astype(np.float32) * f.depth_scale
    norm = np.clip((d - self.min_range) / (self.max_range - self.min_range), 0, 1)
    depth = cv2.applyColorMap((255 - norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    depth[d <= 0] = 0
    depth = cv2.resize(depth, (hw, hh), interpolation=cv2.INTER_NEAREST)
    cv2.putText(depth, f"depth {self.min_range:.1f}-{self.max_range:.1f} m (black=none)",
                (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return np.vstack([masks, depth])
