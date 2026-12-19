"""Build the actor observation on the real robot, term by term as in simulation.

The policy only sees a vector of numbers; it works on the robot only if each number
means the same thing as in training. Each function below mirrors one observation
term of src/rebot_pingpong/tasks/pingpong_env_cfg.py (robot base frame = world):

  joint_pos          q - q_HOME                       (mjlab joint_pos_rel)
  joint_vel          dq                               (mjlab joint_vel_rel)
  ball_state_camera  [ball_pos - paddle_pos_now, ball_vel]   ball at capture time
  paddle_pos         paddle center                    (forward kinematics)
  paddle_normal      +z of the paddle_center site
  paddle_lin_vel     J_pos(q) @ dq at the paddle center
  actions            the last RAW action actually applied (before scale/offset)
  ball_obs_age       min(frames since the last valid ball state, cap) / cap
                     (policy/lost_ball.py; cap from env.yaml, 2026-12-19)

The term order comes from the training run's env.yaml (TrainingSpec), and an
unknown term name is an error.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rebot_pingpong_real.perception.types import BallState
from rebot_pingpong_real.policy.loader import TrainingSpec, _resolve_per_joint
from rebot_pingpong_real.robot.kinematics import PaddleState


@dataclass
class ObsInputs:
  q: np.ndarray
  dq: np.ndarray
  paddle: PaddleState
  ball: BallState
  last_action: np.ndarray
  default_q: np.ndarray
  ball_lost_frames: int = 0
  age_cap_frames: int = 10


def _ball_state(x: ObsInputs) -> np.ndarray:
  return np.concatenate([x.ball.pos - x.paddle.pos, x.ball.vel])


TERMS: dict[str, tuple[int, Callable[[ObsInputs], np.ndarray]]] = {
  "joint_pos": (6, lambda x: x.q - x.default_q),
  "joint_vel": (6, lambda x: x.dq),
  "ball_state_camera": (6, _ball_state),
  "ball_pos_rel_paddle": (3, lambda x: x.ball.pos - x.paddle.pos),
  "ball_lin_vel": (3, lambda x: x.ball.vel),
  "paddle_pos": (3, lambda x: x.paddle.pos),
  "paddle_normal": (3, lambda x: x.paddle.normal),
  "paddle_lin_vel": (3, lambda x: x.paddle.lin_vel),
  "actions": (6, lambda x: x.last_action),
  "ball_obs_age": (1, lambda x: np.array([min(max(x.ball_lost_frames, 0), x.age_cap_frames) / x.age_cap_frames])),
}


class ObservationBuilder:
  def __init__(self, spec: TrainingSpec):
    unknown = [t.name for t in spec.obs_terms if t.name not in TERMS]
    if unknown:
      raise KeyError(
        f"The policy uses observation terms the real robot cannot build yet: {unknown}. "
        f"Add them to TERMS in {__file__}."
      )
    self.spec = spec
    self.terms = spec.obs_terms
    self.dim = sum(TERMS[t.name][0] for t in self.terms)
    self.slices: dict[str, slice] = {}
    i = 0
    for t in self.terms:
      n = TERMS[t.name][0]
      self.slices[t.name] = slice(i, i + n)
      i += n

  def build(
    self,
    q: np.ndarray,
    dq: np.ndarray,
    paddle: PaddleState,
    ball: BallState,
    last_action: np.ndarray,
    ball_lost_frames: int = 0,
  ) -> np.ndarray:
    x = ObsInputs(
      q, dq, paddle, ball, last_action, self.spec.default_joint_pos,
      ball_lost_frames, self.spec.ball_age_cap_frames,
    )
    parts = []
    for t in self.terms:
      n, fn = TERMS[t.name]
      v = np.asarray(fn(x), dtype=np.float64).reshape(n)
      if t.clip is not None:  # mjlab order: clip, then scale.
        v = np.clip(v, t.clip[0], t.clip[1])
      if t.scale is not None:
        s = t.scale
        v = v * (_resolve_per_joint(s) if isinstance(s, dict) else np.asarray(s, float))
      parts.append(v)
    obs = np.concatenate(parts).astype(np.float32)
    if not np.all(np.isfinite(obs)):
      raise ValueError(f"Non-finite observation: {obs}")
    return obs
