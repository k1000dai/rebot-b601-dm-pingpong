"""What the real policy loop does on a frame without a valid ball state.

Mirrors the simulation (src/rebot_pingpong/tasks/mdp/observations.py, ball_state_camera
fit mode, and CameraTriggeredJointPositionActionCfg.lost_ball_*), with the settings
read from the checkpoint's params/env.yaml (TrainingSpec.lost_ball_*):

  valid ball state (fresh)  -> observe it, run the policy, use its action; lost = 0
  invalid (lost += 1):
    lost <= extrapolate_frames, the estimator has a fit, and the ball predicted at
    the frame's capture time is > min_height_m above the paddle center (world z)
                            -> observe the prediction, run the policy, use its action
    otherwise, hold_target  -> do not run the policy, keep the previous target
               not hold     -> run the policy on the last observed ball state (frozen)
                               and use its action ("ball_obs_age" tells how old it is)

``lost`` counts frames since the last valid state (camera frames processed while the
policy is active), like the simulation's counter, and feeds the ``ball_obs_age``
observation (min(lost, cap) / cap).

Checkpoints trained before 2026-12-19 (extrapolate_frames = -1 in their env.yaml) were
trained with "invalid -> hold the target"; for them the runner keeps its former rule
(control.predict_max_s: predict for at most that long while above the paddle + 2 cm,
else hold). predict_max_s = 0 reproduces their training exactly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

FRESH, EXTRAPOLATED, FROZEN, HOLD = "fresh", "extrapolated", "frozen", "hold"


@dataclass
class LostBallStep:
  mode: str
  """FRESH / EXTRAPOLATED / FROZEN: run the policy on (pos, vel); HOLD: do not."""
  pos: np.ndarray | None
  vel: np.ndarray | None
  lost_frames: int
  """Frames since the last valid ball state (0 on a fresh frame)."""

  @property
  def run_policy(self) -> bool:
    return self.mode != HOLD


PredictFn = Callable[[float], "tuple[np.ndarray, np.ndarray, np.ndarray] | None"]
"""Estimator prediction at a capture time: (pos, vel, cov) or None without a fit."""


class LostBallRule:
  def __init__(
    self,
    extrapolate_frames: int,
    min_height_m: float = 0.02,
    hold_target: bool = True,
    legacy_predict_max_s: float = 0.0,
  ):
    self.k = int(extrapolate_frames)
    self.min_height = float(min_height_m)
    self.hold_target = bool(hold_target)
    self.legacy_predict_max_s = float(legacy_predict_max_s)
    self.reset()

  @property
  def legacy(self) -> bool:
    return self.k < 0

  def reset(self) -> None:
    """Call when the policy starts (a new episode)."""
    self.lost = 0
    self._lost_since: float | None = None
    self._last_pos: np.ndarray | None = None
    self._last_vel: np.ndarray | None = None

  def step(
    self,
    valid: bool,
    pos: np.ndarray,
    vel: np.ndarray,
    t_capture: float,
    paddle_z: float,
    predict: PredictFn,
  ) -> LostBallStep:
    if valid:
      self.lost = 0
      self._lost_since = None
      self._last_pos, self._last_vel = np.asarray(pos, float), np.asarray(vel, float)
      return LostBallStep(FRESH, self._last_pos, self._last_vel, 0)

    self.lost += 1
    if self._lost_since is None:
      self._lost_since = t_capture
    if self.legacy:
      # Former runner rule (time limit, no frame count).
      if self.legacy_predict_max_s > 0 and t_capture - self._lost_since <= self.legacy_predict_max_s:
        pr = predict(t_capture)
        if pr is not None and pr[0][2] - paddle_z > 0.02:
          return LostBallStep(EXTRAPOLATED, np.asarray(pr[0]), np.asarray(pr[1]), self.lost)
      return LostBallStep(HOLD, None, None, self.lost)

    if self.lost <= self.k:
      pr = predict(t_capture)
      if pr is not None and pr[0][2] - paddle_z > self.min_height:
        self._last_pos, self._last_vel = np.asarray(pr[0], float), np.asarray(pr[1], float)
        return LostBallStep(EXTRAPOLATED, self._last_pos, self._last_vel, self.lost)
    if self.hold_target or self._last_pos is None:
      return LostBallStep(HOLD, None, None, self.lost)
    return LostBallStep(FROZEN, self._last_pos, self._last_vel, self.lost)
