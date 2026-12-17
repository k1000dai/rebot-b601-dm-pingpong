"""Metric terms (logged only, not used as rewards) for ping-pong ball bouncing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_PADDLE_CFG = SceneEntityCfg("robot", site_names=("paddle_center",))


class ball_hit_count:
  """1.0 on the policy step where the paddle hits the ball, else 0.0 (B,).

  A hit is the same event as in CameraTriggeredJointPositionAction and
  post_hit_ball_hvel_l2: the ball's vz turns from < 0 to > 0 within ``hit_radius``
  of the (true) paddle center. Use with ``reduce="sum"`` to log hits per episode.

  The previous vz is kept per env and cleared on reset, so the first step of an
  episode never counts as a hit. vz is read from qvel (current), like
  post_hit_ball_hvel_l2.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg
    self._last_vz = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._last_vz[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    ball_name: str = "ball",
    asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
    hit_radius: float = 0.08,
  ) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]
    vz = ball.data.data.qvel[:, ball.data.indexing.free_joint_v_adr[2]]
    paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    near = torch.norm(ball.data.root_link_pos_w - paddle_pos_w, dim=-1) < hit_radius
    hit = near & (self._last_vz < 0.0) & (vz > 0.0)
    self._last_vz = vz.clone()
    return hit.float()
