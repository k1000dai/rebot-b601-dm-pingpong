"""Reward terms for continuous ping-pong ball bouncing ('tonton') on reBot B601-DM."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_PADDLE_CFG = SceneEntityCfg("robot", site_names=("paddle_center",))


def alive_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Constant survival bonus while the ball remains in play."""
  return torch.ones(env.num_envs, device=env.device)


def ball_xy_centering_reward(
  env: ManagerBasedRlEnv,
  std: float = 0.08,
  ball_name: str = "ball",
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Gaussian reward for keeping the paddle horizontally centered under the ball."""
  robot: Entity = env.scene[asset_cfg.name]
  ball: Entity = env.scene[ball_name]
  paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  ball_pos_w = ball.data.root_link_pos_w
  xy_err_sq = torch.sum(torch.square(ball_pos_w[:, :2] - paddle_pos_w[:, :2]), dim=-1)
  return torch.exp(-xy_err_sq / (std**2))


def ball_bounce_height_reward(
  env: ManagerBasedRlEnv,
  target_height: float = 0.22,
  std: float = 0.14,
  min_active_speed: float = 0.15,
  ball_name: str = "ball",
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Reward rhythmic bouncing above the paddle while discouraging static balancing.

  Combines a height kernel around target_height above the paddle with a smooth
  gate requiring vertical motion (|vz| > 0) or sufficient air height so the policy
  learns to tap ('tonton') rather than catch and hold the ball still.
  """
  robot: Entity = env.scene[asset_cfg.name]
  ball: Entity = env.scene[ball_name]
  paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  ball_pos_w = ball.data.root_link_pos_w
  ball_vz = ball.data.root_link_lin_vel_w[:, 2]

  rel_z = ball_pos_w[:, 2] - paddle_pos_w[:, 2]
  above_paddle = (rel_z > 0.025).float()
  height_kernel = torch.exp(-torch.square(rel_z - target_height) / (std**2))

  # Gate out resting on the paddle (rel_z ~= 0.02 and |vz| ~= 0).
  in_air_or_moving = torch.clamp(
    torch.maximum((rel_z - 0.03) / 0.05, torch.abs(ball_vz) / min_active_speed),
    0.0,
    1.0,
  )
  return above_paddle * height_kernel * in_air_or_moving


def bounce_contact_bonus(
  env: ManagerBasedRlEnv,
  sensor_name: str = "ball_paddle_contact",
  ball_name: str = "ball",
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
  min_upward_vel: float = 0.35,
  max_xy_offset: float = 0.075,
) -> torch.Tensor:
  """Event reward for a clean centered upward bounce off the paddle surface."""
  sensor: ContactSensor = env.scene[sensor_name]
  robot: Entity = env.scene[asset_cfg.name]
  ball: Entity = env.scene[ball_name]

  assert sensor.data.found is not None
  in_contact = torch.any(sensor.data.found > 0, dim=-1)

  paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  ball_pos_w = ball.data.root_link_pos_w
  xy_dist = torch.norm(ball_pos_w[:, :2] - paddle_pos_w[:, :2], dim=-1)
  centered = xy_dist < max_xy_offset

  ball_vz = ball.data.root_link_lin_vel_w[:, 2]
  paddle_vz = robot.data.site_vel_w[:, asset_cfg.site_ids].squeeze(1)[:, 2]
  upward_bounce = (ball_vz > min_upward_vel) | (paddle_vz > 0.10)

  return (in_contact & centered & upward_bounce).float()


def paddle_upright_reward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Reward keeping the red striking face pointing straight up (+Z in world frame)."""
  robot: Entity = env.scene[asset_cfg.name]
  paddle_quat_w = robot.data.site_quat_w[:, asset_cfg.site_ids].squeeze(1)
  z_axis = torch.zeros((env.num_envs, 3), device=env.device, dtype=paddle_quat_w.dtype)
  z_axis[:, 2] = 1.0
  normal_w = quat_apply(paddle_quat_w, z_axis)
  # Map normal_z in [-1, 1] -> [0, 1] sharply near +1.
  return torch.clamp(normal_w[:, 2], 0.0, 1.0) ** 4


def paddle_home_anchor_reward(
  env: ManagerBasedRlEnv,
  home_pos: tuple[float, float, float] = (0.447, 0.0, 0.570),
  std: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
) -> torch.Tensor:
  """Gentle Gaussian anchor keeping the paddle near its dexterous workspace center."""
  robot: Entity = env.scene[asset_cfg.name]
  paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
  base_pos_w = robot.data.root_link_pos_w
  paddle_rel = paddle_pos_w - base_pos_w
  target = torch.tensor(home_pos, device=env.device, dtype=paddle_rel.dtype)
  err_sq = torch.sum(torch.square(paddle_rel - target), dim=-1)
  return torch.exp(-err_sq / (std**2))


def fine_motion_penalty(
  env: ManagerBasedRlEnv,
  min_effective_step: tuple[float, ...],
  window_steps: int = 9,
  action_name: str = "joint_pos",
  deadband_scale: float = 2.0,
  min_step_floor: float = 0.01,
) -> torch.Tensor:
  """Penalize small joint-target corrections that the real arm cannot execute.

  Static friction makes a real joint ignore target changes below some size. For
  each joint, ``d`` = change of its target over the last ``window_steps`` policy
  steps and ``x = |d| / step``; the penalty is ``4 x (1 - x)`` for ``x < 1`` and 0
  otherwise: zero when the target holds still or moves decisively, maximal for a
  correction of half the step. Averaged over the joints, in [0, 1].

  ``step`` per joint: when the action term loads an actuator correction
  (``actuator_correction_json``, fitted on the real arm by
  scripts/fit_sim_to_real_actuator.py), ``max(deadband_scale * deadband_rad,
  min_step_floor)`` of that joint; otherwise ``min_effective_step``.
  """
  term = env.action_manager.get_term(action_name)
  target = term._processed_actions  # joint targets [rad], (N, J)
  n, j = target.shape
  key = f"_fine_motion_{action_name}"
  state = getattr(env, key, None)
  if state is None or state["hist"].shape != (n, window_steps, j):
    step = torch.tensor(min_effective_step, device=target.device, dtype=target.dtype).clone()
    for c in getattr(term, "_corrections", []):
      step[int(c["index"])] = max(deadband_scale * float(c["deadband_rad"]), min_step_floor)
    state = {"hist": target.unsqueeze(1).repeat(1, window_steps, 1).clone(), "step": step}
    setattr(env, key, state)
  hist = state["hist"]
  # Episode start: forget the previous episode's targets.
  fresh = env.episode_length_buf <= 1
  hist[fresh] = target[fresh].unsqueeze(1)
  x = (target - hist[:, 0]).abs() / state["step"]
  p = torch.where(x < 1.0, 4.0 * x * (1.0 - x), torch.zeros_like(x))
  hist[:, :-1] = hist[:, 1:].clone()
  hist[:, -1] = target
  return p.mean(dim=-1)
