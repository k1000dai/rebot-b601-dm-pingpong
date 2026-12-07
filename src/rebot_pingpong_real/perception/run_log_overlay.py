"""Robot panel under the perception overlay: joints and policy output from a real run.

``scripts/run_real.py`` saves one row per camera frame in ``frame_log.npz`` (joint
angles q, dq, the policy action, the joint target, policy on/off...). When the same
run was recorded with ``--record``, ``scripts/test_ball_detection.py --run-log`` draws
that row under each video frame.

Matching a video frame to a log row:
  frame  by camera frame_number (main camera, camera.db3). Exact. Frames without a
         row (background capture, frames skipped by the runner) show the last row
         before them.
  time   by capture time t_capture (second camera, camera_aux.db3, whose frame
         numbers are its own): the last row captured at or before the frame.
The panel says how far the row is from the frame ("exact" or "-2 fr" / "-11 ms").

Panel (degrees for angles):
  q    measured joint angle (motor process, latest state when the frame was handled)
  tgt  joint target sent to the motors
  err  tgt - q (how far the arm lags the target)
  act  raw policy action (target = default_joint_pos + act * action_scale). Held
       from the last policy step when the policy did not run on this frame.
  dq   measured joint velocity [deg/s]
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_LINE_H = 20


class RunLogOverlay:
  def __init__(self, path: str | Path, sync: str = "frame", frame_period_s: float = 1 / 90):
    path = Path(path)
    if path.is_dir():
      path = path / "frame_log.npz"
    if sync not in ("frame", "time"):
      raise ValueError(f"sync must be 'frame' or 'time', got {sync!r}")
    with np.load(path, allow_pickle=False) as z:
      self.log = {k: z[k] for k in z.files}
    self.path = path
    self.sync = sync
    self.frame_period_s = frame_period_s
    key = "frame_number" if sync == "frame" else "t_capture"
    self._key = np.asarray(self.log[key], float)
    self._order = np.argsort(self._key, kind="stable")
    self._sorted = self._key[self._order]
    self.n_joints = np.asarray(self.log["q"]).shape[1]
    self.n_exact = self.n_near = self.n_none = 0

  def __len__(self) -> int:
    return len(self._key)

  def lookup(self, frame_number: int, t_capture: float) -> tuple[int | None, str]:
    """(row index, description of the offset) of the log row for a video frame."""
    x = float(frame_number) if self.sync == "frame" else t_capture
    k = int(np.searchsorted(self._sorted, x, side="right")) - 1
    if k < 0:
      self.n_none += 1
      return None, "before the log"
    i = int(self._order[k])
    dx = x - self._sorted[k]
    if self.sync == "frame":
      exact = dx == 0
      off = "exact" if exact else f"-{int(dx)} fr"
    else:
      exact = dx <= 0.5 * self.frame_period_s
      off = f"-{dx * 1e3:.0f} ms"
    if exact:
      self.n_exact += 1
    else:
      self.n_near += 1
    return i, off

  def render(self, frame_number: int, t_capture: float, width: int) -> np.ndarray:
    n = self.n_joints
    img = np.zeros((_LINE_H * 8 + 6, width, 3), np.uint8)
    i, off = self.lookup(frame_number, t_capture)
    if i is None:
      self._put(img, 0, "run log: no row yet (before the run started)", (160, 160, 160))
      return img
    g = self._row(i)

    active, ran, pred = bool(g("active", False)), bool(g("ran_policy", False)), bool(g("predicted", False))
    head = "POLICY ON" if active else "POLICY OFF"
    color = (0, 220, 0) if active else (160, 160, 160)
    gate = str(g("gate", "")) or "-"
    t_inf = float(g("t_inference_ms", np.nan))
    self._put(img, 0, f"{head}  ran_policy={int(ran)}  predicted={int(pred)}  gate: {gate}", color)
    self._put(
      img, 1,
      f"log row: frame {int(g('frame_number', -1))} ({off})  live valid={int(bool(g('valid', False)))} "
      f"seg={int(g('segment', -1))}  infer " + ("-" if np.isnan(t_inf) else f"{t_inf:.2f} ms"),
      (200, 200, 200),
    )

    q = np.degrees(np.asarray(g("q"), float))
    tgt = np.degrees(np.asarray(g("target", np.full(n, np.nan)), float))
    act = np.asarray(g("action", np.full(n, np.nan)), float)
    dq = np.degrees(np.asarray(g("dq", np.full(n, np.nan)), float))
    rows = [
      ("", [f"J{j + 1}" for j in range(n)], "", (200, 200, 200)),
      ("q", [f"{v:+7.1f}" for v in q], "deg", (255, 255, 255)),
      ("tgt", [f"{v:+7.1f}" for v in tgt], "deg", (255, 255, 255)),
      ("err", [f"{v:+7.1f}" for v in tgt - q], "deg  (tgt - q)", (0, 220, 255)),
      ("act", [f"{v:+7.2f}" for v in act], "raw" + ("" if ran else "  (held)"),
       (255, 200, 120) if ran else (150, 150, 150)),
    ]
    for r, (label, cells, unit, c) in enumerate(rows):
      self._row_text(img, 2 + r, label, cells, unit, c)
    self._row_text(img, 7, "dq", [f"{v:+7.0f}" for v in dq], "deg/s", (200, 200, 200))
    return img

  def summary(self) -> str:
    what = "frame_number" if self.sync == "frame" else "t_capture"
    return (
      f"run log matched by {what}: exact {self.n_exact}, nearest earlier row "
      f"{self.n_near}, no row {self.n_none}"
    )

  # ------------------------------------------------------------------ internals

  def _row(self, i: int):
    def get(key: str, default=None):
      v = self.log.get(key)
      return default if v is None else v[i]

    return get

  @staticmethod
  def _put(img: np.ndarray, line: int, text: str, color) -> None:
    y = 18 + line * _LINE_H
    cv2.putText(img, text, (8, y), _FONT, 0.5, color, 1, cv2.LINE_AA)

  @staticmethod
  def _row_text(img: np.ndarray, line: int, label: str, cells: list[str], unit: str, color) -> None:
    y = 18 + line * _LINE_H
    cv2.putText(img, label, (8, y), _FONT, 0.5, color, 1, cv2.LINE_AA)
    x = 50
    for s in cells:
      cv2.putText(img, s, (x, y), _FONT, 0.5, color, 1, cv2.LINE_AA)
      x += 80
    cv2.putText(img, unit, (x + 4, y), _FONT, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
