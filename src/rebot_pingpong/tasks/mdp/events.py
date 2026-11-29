"""Reset and domain randomization events for ping-pong ball bouncing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def reset_ball_above_paddle(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  ball_name: str = "ball",
  base_pos: tuple[float, float, float] = (0.447, 0.0, 0.80),
  xy_range: tuple[float, float] = (-0.03, 0.03),
  z_range: tuple[float, float] = (-0.05, 0.05),
  vel_xy_range: tuple[float, float] = (-0.08, 0.08),
  vel_z_range: tuple[float, float] = (-0.15, 0.15),
) -> None:
  """Spawn the ping-pong ball above the home paddle pose with small perturbations."""
  if len(env_ids) == 0:
    return

  ball: Entity = env.scene[ball_name]
  n = len(env_ids)
  device = env.device

  origins = env.scene.env_origins[env_ids]
  pos = origins + torch.tensor(base_pos, device=device, dtype=origins.dtype)

  pos[:, 0] += torch.empty(n, device=device).uniform_(*xy_range)
  pos[:, 1] += torch.empty(n, device=device).uniform_(*xy_range)
  pos[:, 2] += torch.empty(n, device=device).uniform_(*z_range)

  quat = torch.zeros((n, 4), device=device, dtype=origins.dtype)
  quat[:, 0] = 1.0
  pose = torch.cat([pos, quat], dim=-1)

  vel = torch.zeros((n, 6), device=device, dtype=origins.dtype)
  vel[:, 0] = torch.empty(n, device=device).uniform_(*vel_xy_range)
  vel[:, 1] = torch.empty(n, device=device).uniform_(*vel_xy_range)
  vel[:, 2] = torch.empty(n, device=device).uniform_(*vel_z_range)

  ball.write_root_link_pose_to_sim(pose, env_ids=env_ids)
  ball.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
