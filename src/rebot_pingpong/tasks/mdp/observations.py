"""Observation terms for ping-pong ball bouncing on reBot B601-DM."""

from __future__ import annotations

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
