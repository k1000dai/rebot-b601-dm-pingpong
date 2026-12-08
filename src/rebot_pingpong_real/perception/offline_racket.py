"""Racket pose for OFFLINE replays, so that hit detection (M4) works as on the robot.

On the robot, runner.py gives the estimator a function t -> racket pose computed from
the joint-state history (forward kinematics). scripts/test_ball_detection.py replays a
.db3 without the robot, so it has no joint states and every bounce on the racket was
reported as an "anomaly" instead of a hit. Two sources of joint angles are offered:

  from_run_log  q of frame_log.npz (run_real.py), interpolated in time. q there is the
                latest joint state when the frame was handled, so it is stamped with
                t_perception (t_capture if absent): a few ms later than the true
                sample time, negligible for the hit window (+-hit_window_s).
  fixed         one joint vector for the whole recording (e.g. run_real.py --hold-home
                when its frame_log.npz is not available). home_q() gives the HOME pose.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rebot_pingpong_real.perception.estimator import RacketPose, RacketPoseFn
from rebot_pingpong_real.robot.kinematics import ArmKinematics


def home_q() -> np.ndarray:
  """HOME joint angles [rad] of the training (the pose run_real.py holds with --hold-home)."""
  from rebot_pingpong.robots.rebot_b601_dm_constants import HOME_KEYFRAME  # imports mjlab: slow

  from rebot_pingpong_real.config import JOINT_NAMES

  return np.array([HOME_KEYFRAME.joint_pos[j] for j in JOINT_NAMES], float)


def fixed(q: np.ndarray) -> RacketPoseFn:
  p = ArmKinematics().paddle(np.asarray(q, float))
  pose = RacketPose(center=p.pos, R=p.R)
  return lambda t: pose


def from_run_log(path: str | Path, max_gap_s: float = 0.05) -> RacketPoseFn:
  path = Path(path)
  if path.is_dir():
    path = path / "frame_log.npz"
  with np.load(path, allow_pickle=False) as z:
    key = "t_perception" if "t_perception" in z.files else "t_capture"
    ts = np.asarray(z[key], float)
    qs = np.asarray(z["q"], float)
  order = np.argsort(ts, kind="stable")
  ts, qs = ts[order], qs[order]
  kin = ArmKinematics()

  def pose_at(t: float) -> RacketPose | None:
    # Outside the log, or inside a long gap of it (robot process not logging): unknown.
    k = int(np.searchsorted(ts, t))
    if k == 0 or k == len(ts):
      if not (len(ts) and min(abs(t - ts[0]), abs(t - ts[-1])) <= max_gap_s):
        return None
    elif ts[k] - ts[k - 1] > 2 * max_gap_s:
      return None
    q = np.array([np.interp(t, ts, qs[:, j]) for j in range(qs.shape[1])])
    p = kin.paddle(q)
    return RacketPose(center=p.pos, R=p.R)

  return pose_at
