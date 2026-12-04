"""Observation terms for ping-pong ball bouncing on reBot B601-DM."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_inv

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_PADDLE_CFG = SceneEntityCfg("robot", site_names=("paddle_center",))


def ball_pos_rel_paddle(
  env: ManagerBasedRlEnv,
  ball_name: str = "ball",
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Ball position relative to paddle_center expressed in robot base frame (B, 3)."""
  robot: Entity = env.scene[asset_cfg.name]
  ball: Entity = env.scene[ball_name]
  paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  ball_pos_w = ball.data.root_link_pos_w
  rel_w = ball_pos_w - paddle_pos_w
  base_quat_w = robot.data.root_link_quat_w
  return quat_apply(quat_inv(base_quat_w), rel_w)


def ball_lin_vel_base(
  env: ManagerBasedRlEnv,
  ball_name: str = "ball",
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Ball linear velocity expressed in robot base frame (B, 3)."""
  robot: Entity = env.scene[asset_cfg.name]
  ball: Entity = env.scene[ball_name]
  ball_vel_w = ball.data.root_link_lin_vel_w
  base_quat_w = robot.data.root_link_quat_w
  return quat_apply(quat_inv(base_quat_w), ball_vel_w)


def paddle_pos_base(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Paddle center position relative to robot base in robot base frame (B, 3)."""
  robot: Entity = env.scene[asset_cfg.name]
  paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  base_pos_w = robot.data.root_link_pos_w
  base_quat_w = robot.data.root_link_quat_w
  return quat_apply(quat_inv(base_quat_w), paddle_pos_w - base_pos_w)


def paddle_normal_base(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Unit normal (+Z) of the red striking face in robot base frame (B, 3)."""
  robot: Entity = env.scene[asset_cfg.name]
  paddle_quat_w = robot.data.site_quat_w[:, asset_cfg.site_ids].squeeze(1)
  base_quat_w = robot.data.root_link_quat_w
  z_axis = torch.zeros((env.num_envs, 3), device=env.device, dtype=paddle_quat_w.dtype)
  z_axis[:, 2] = 1.0
  normal_w = quat_apply(paddle_quat_w, z_axis)
  return quat_apply(quat_inv(base_quat_w), normal_w)


def paddle_lin_vel_base(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Paddle center linear velocity expressed in robot base frame (B, 3)."""
  robot: Entity = env.scene[asset_cfg.name]
  paddle_vel_w = robot.data.site_vel_w[:, asset_cfg.site_ids].squeeze(1)[:, :3]
  base_quat_w = robot.data.root_link_quat_w
  return quat_apply(quat_inv(base_quat_w), paddle_vel_w)


class ball_state_camera:
  """Ball state as the real perception pipeline would report it (B, 6).

  Returns ``[ball_pos_rel_paddle (3), ball_lin_vel (3)]`` in the robot base frame,
  i.e. the same layout as the ``ball_pos_rel_paddle`` + ``ball_lin_vel_base`` terms,
  but the ball part is delayed like the real camera pipeline:

  - On the real robot the policy runs each time a 90 Hz camera frame arrives
    (camera-triggered control), so every policy step sees exactly one new frame:
    no frame is seen twice or skipped (frame drops are modeled in the action term,
    ``CameraTriggeredJointPositionAction``).
  - The frame was captured ``latency`` seconds before the policy step. The latency
    is drawn per episode from ``latency_range``. It should be the measured time from
    capture (exposure center) to the motor command, *minus* the command-timing
    jitter that the action term adds (0..1 physics substep, mean ~1.4 ms).
  - Ball position and velocity share the same capture time (the real pipeline
    estimates both from the same parabola fit). The paddle position used for the
    relative vector is the *current* one, since it comes from the joint encoders.

  The ball state at the capture time is linearly interpolated from a history of
  policy-rate samples (error g*dt^2/8 < 0.2 mm in free flight at 90 Hz).
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    params = cfg.params
    lat_min, lat_max = params.get("latency_range", (0.010, 0.030))
    self._step_dt = float(env.step_dt)
    self._hist_len = int(math.ceil(lat_max / self._step_dt)) + 2

    n, dev = env.num_envs, env.device
    self._pos_hist = torch.zeros((n, self._hist_len, 3), device=dev)
    self._vel_hist = torch.zeros((n, self._hist_len, 3), device=dev)
    self._latency = torch.zeros(n, device=dev)
    self._arange = torch.arange(n, device=dev)
    self._lat_range = (lat_min, lat_max)
    self.reset(None)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = self._arange
    k = len(env_ids)
    dev = self._latency.device
    self._latency[env_ids] = torch.empty(k, device=dev).uniform_(*self._lat_range)
    # History is backfilled on the first call after reset (episode step 0).

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    ball_name: str = "ball",
    asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
    latency_range: tuple[float, float] = (0.010, 0.030),
  ) -> torch.Tensor:
    del latency_range  # Read once in __init__.
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]
    L, dt = self._hist_len, self._step_dt

    # 1) Record the true ball state for this policy step (idempotent per step).
    step = env.episode_length_buf.to(torch.long)
    ball_pos_w = ball.data.root_link_pos_w
    ball_vel_w = ball.data.root_link_lin_vel_w
    slot = step % L
    self._pos_hist[self._arange, slot] = ball_pos_w
    self._vel_hist[self._arange, slot] = ball_vel_w
    fresh = step == 0
    if fresh.any():
      self._pos_hist[fresh] = ball_pos_w[fresh].unsqueeze(1).expand(-1, L, -1)
      self._vel_hist[fresh] = ball_vel_w[fresh].unsqueeze(1).expand(-1, L, -1)

    # 2) Capture time of the frame that triggered this policy step.
    t = step.to(ball_pos_w.dtype) * dt
    t_cap = torch.clamp(t - self._latency, min=0.0)  # Before the episode: initial state.
    t_cap = torch.maximum(t_cap, t - (L - 2) * dt)  # Stay inside the history.

    # 3) Interpolate the ball state at the capture time.
    s = t_cap / dt
    j0 = torch.floor(s).to(torch.long)
    j1 = torch.minimum(j0 + 1, step)
    w = (s - j0.to(s.dtype)).unsqueeze(-1)
    p0 = self._pos_hist[self._arange, j0 % L]
    p1 = self._pos_hist[self._arange, j1 % L]
    v0 = self._vel_hist[self._arange, j0 % L]
    v1 = self._vel_hist[self._arange, j1 % L]
    ball_pos_cam = p0 + w * (p1 - p0)
    ball_vel_cam = v0 + w * (v1 - v0)

    # 4) Express like the undelayed terms (paddle position is current).
    paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    base_quat_inv = quat_inv(robot.data.root_link_quat_w)
    rel = quat_apply(base_quat_inv, ball_pos_cam - paddle_pos_w)
    vel = quat_apply(base_quat_inv, ball_vel_cam)
    return torch.cat([rel, vel], dim=-1)
