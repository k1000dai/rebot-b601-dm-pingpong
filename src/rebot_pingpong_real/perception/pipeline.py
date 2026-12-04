"""Perception pipeline: Frame -> M1 -> M2/M3 -> M4 -> BallState.

Runs single-threaded, once per camera frame (the per-frame work is one chain where
each step needs the previous one, so splitting it into threads or processes would
only add hand-over latency).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from rebot_pingpong_real.calibration.extrinsics import Extrinsics
from rebot_pingpong_real.config import RealRobotCfg
from rebot_pingpong_real.perception.detector import BallDetector
from rebot_pingpong_real.perception.estimator import BallStateEstimator, RacketPoseFn
from rebot_pingpong_real.perception.localizer import BallLocalizer
from rebot_pingpong_real.perception.types import (
  BallObservation,
  BallState,
  Detection2D,
  Frame,
  Intrinsics,
)


@dataclass
class PerceptionResult:
  frame: Frame
  state: BallState
  detection: Detection2D | None
  observation: BallObservation | None
  predicted_uv: tuple[float, float] | None
  reject_reason: str
  timings_ms: dict[str, float] = field(default_factory=dict)


class PerceptionPipeline:
  def __init__(
    self,
    cfg: RealRobotCfg,
    intrinsics: Intrinsics,
    extrinsics: Extrinsics | None,
    racket_pose_fn: RacketPoseFn | None = None,
  ):
    """``extrinsics=None`` keeps everything in the camera frame. The parabola fit
    then has the wrong gravity direction, so only M1/M2 results are meaningful."""
    self.cfg = cfg
    self.intr = intrinsics
    self.extr = extrinsics
    D = cfg.detector.ball_diameter_m
    self.detector = BallDetector(cfg.detector, intrinsics)
    self.localizer = BallLocalizer(cfg.localizer, intrinsics, extrinsics, D)
    self.estimator = BallStateEstimator(cfg.estimator, 0.5 * D, racket_pose_fn)

  def build_background(self, frames: list[Frame]) -> None:
    self.detector.build_background(frames)

  def warmup(self, frames: list[Frame]) -> None:
    """Run every stage a few times so that first-call costs (tens of ms) are paid
    before the robot depends on the loop. Leaves the estimator reset."""
    for f in frames[:30]:
      self.detector.detect(f)
    cov = np.eye(3) * 1e-5
    for k in range(20):
      t = k / 90.0
      p = np.array([0.4, 0.0, 0.9 - 4.9 * t * t])
      self.estimator.update(t, BallObservation(t, p, cov, p, "depth", 1.0, 1.0))
      self.predicted_uv(t)
    self.estimator.reset()

  def predicted_uv(self, t: float) -> tuple[float, float] | None:
    pred = self.estimator.predict(t)
    if pred is None:
      return None
    p_world = pred[0]
    p_cam = self.extr.world_to_cam(p_world) if self.extr is not None else p_world
    if p_cam[2] <= 0.05:
      return None
    return self.intr.project(p_cam)

  def process(self, frame: Frame) -> PerceptionResult:
    t0 = time.perf_counter()
    uv = self.predicted_uv(frame.t_capture)
    det = self.detector.detect(frame, uv)
    t1 = time.perf_counter()
    obs = self.localizer.localize(det, frame.t_capture) if det is not None else None
    reject = self.localizer.last_reject_reason if det is not None and obs is None else ""
    t2 = time.perf_counter()
    state = self.estimator.update(frame.t_capture, obs)
    if reject:
      state.status = f"{reject}; {state.status}"
    t3 = time.perf_counter()
    return PerceptionResult(
      frame=frame,
      state=state,
      detection=det,
      observation=obs,
      predicted_uv=uv,
      reject_reason=reject,
      timings_ms={
        "detect": (t1 - t0) * 1e3,
        "localize": (t2 - t1) * 1e3,
        "estimate": (t3 - t2) * 1e3,
        "total": (t3 - t0) * 1e3,
      },
    )
