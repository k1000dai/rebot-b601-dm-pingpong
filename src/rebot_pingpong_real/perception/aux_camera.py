"""Second camera that adds ball observations to the main pipeline's estimator.

Each camera detects and localizes the ball on its own (mono + depth, its own
background and extrinsics), so the two need no frame pairing: every observation is a
world-frame point with a host-clock capture time. A reader thread processes the
second camera's frames and queues the observations; the main loop hands the ones
older than its current frame to the estimator before processing the frame, so the
parabola fit sees both cameras in time order. The policy stays triggered by the main
camera (90 Hz, as in training).

Why: from one viewpoint the ball is lost whenever it overlaps the white paddle or the
arm (2026-12-06 13:43 run: valid ball in ~1/3 of the frames while the policy ran,
mostly near the paddle). A second viewpoint sees it there.
"""

from __future__ import annotations

import collections
import copy
import threading
from pathlib import Path

from rebot_pingpong_real.calibration.extrinsics import Extrinsics
from rebot_pingpong_real.config import RealRobotCfg
from rebot_pingpong_real.perception.camera import RealSenseCamera
from rebot_pingpong_real.perception.detector import BallDetector
from rebot_pingpong_real.perception.localizer import BallLocalizer
from rebot_pingpong_real.perception.types import BallObservation, Frame


class AuxCamera:
  def __init__(
    self,
    cfg: RealRobotCfg,
    serial: str,
    extrinsics: Extrinsics,
    record_path: str | Path | None = None,
    max_queue: int = 64,
  ):
    cam_cfg = copy.deepcopy(cfg.camera)
    cam_cfg.serial = serial
    # Setting the visual preset on the D435i (firmware 5.12) intermittently fails
    # with "Device or resource busy" (2026-12-06); its calibration was taken without
    # the preset too (calibrate_extrinsics.py), so leave it at the device default.
    cam_cfg.visual_preset = None
    self.cfg = cfg
    self.cam = RealSenseCamera(cam_cfg, record_path=record_path)
    self.extr = extrinsics
    self.detector: BallDetector | None = None
    self.localizer: BallLocalizer | None = None
    self._queue: collections.deque[BallObservation] = collections.deque(maxlen=max_queue)
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None
    self.n_frames = 0
    self.n_detected = 0
    self.n_obs = 0
    self.last_frame_t = 0.0

  def start(self) -> None:
    self.cam.start()
    D = self.cfg.detector.ball_diameter_m
    self.detector = BallDetector(self.cfg.detector, self.cam.intrinsics)
    self.localizer = BallLocalizer(self.cfg.localizer, self.cam.intrinsics, self.extr, D)

  def build_background(self, n: int) -> list[Frame]:
    frames = self.cam.read_many(n)
    self.detector.build_background(frames)
    for f in frames[:30]:  # first-call costs
      self.detector.detect(f)
    return frames

  def start_thread(self) -> None:
    self._thread = threading.Thread(target=self._loop, name="aux_camera", daemon=True)
    self._thread.start()

  def _loop(self) -> None:
    while not self._stop.is_set():
      f = self.cam.read()
      if f is None:
        continue
      self.n_frames += 1
      self.last_frame_t = f.t_capture
      det = self.detector.detect(f)
      if det is None:
        continue
      self.n_detected += 1
      obs = self.localizer.localize(det, f.t_capture)
      if obs is None:
        continue
      self.n_obs += 1
      with self._lock:
        self._queue.append(obs)

  def take_until(self, t: float) -> list[BallObservation]:
    """Observations captured at or before ``t``, oldest first (removed from the queue)."""
    out = []
    with self._lock:
      while self._queue and self._queue[0].t <= t:
        out.append(self._queue.popleft())
    return out

  def clear(self) -> None:
    with self._lock:
      self._queue.clear()

  def stop(self) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=1.0)
    self.cam.stop()
