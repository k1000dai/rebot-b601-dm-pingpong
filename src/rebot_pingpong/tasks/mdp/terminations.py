"""Termination terms for ping-pong ball bouncing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def ball_dropped(
  env: ManagerBasedRlEnv,
  ball_name: str = "ball",
  min_height: float = 0.20,
) -> torch.Tensor:
  """Terminate if the ping-pong ball falls below min_height."""
  ball: Entity = env.scene[ball_name]
  return ball.data.root_link_pos_w[:, 2] < min_height


def ball_out_of_bounds(
  env: ManagerBasedRlEnv,
  ball_name: str = "ball",
  center_xy: tuple[float, float] = (0.447, 0.0),
  max_radius: float = 0.45,
  max_height: float = 1.60,
) -> torch.Tensor:
  """Terminate if the ball leaves the reachable horizontal cylinder or flies too high."""
  ball: Entity = env.scene[ball_name]
  rel_pos = ball.data.root_link_pos_w - env.scene.env_origins
  center = torch.tensor(center_xy, device=env.device, dtype=rel_pos.dtype)
  xy_dist = torch.norm(rel_pos[:, :2] - center, dim=-1)
  return (xy_dist > max_radius) | (rel_pos[:, 2] > max_height)
