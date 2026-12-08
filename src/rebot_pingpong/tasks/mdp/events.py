"""Reset and domain randomization events for ping-pong ball bouncing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp

from mjlab.entity import Entity
from mjlab.envs.mdp import dr as mjlab_dr
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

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


def randomize_air_density(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  scale_range: tuple[float, float] = (0.6, 1.4),
  nominal_density: float = 1.204,
) -> None:
  """Per-env domain randomization of the air drag strength.

  The ball's drag (and Magnus lift) is proportional to ``density * coefficient``.
  MuJoCo Warp stores the fluid coefficients once for all envs but the medium density
  per env, so scaling the density per env is how we randomize "how strong air drag
  is". The range covers uncertainty in Cd (~0.4-0.55), air density, and model error.

  On the first call the scalar ``opt.density`` is replaced by a per-env array and the
  CUDA graphs are re-captured (captured graphs keep pointers to the old array).
  Later calls only write into that array in place, so no re-capture is needed.
  """
  sim = env.sim
  opt = sim.wp_model.opt
  if opt.density.shape[0] != env.num_envs:
    current = float(opt.density.numpy()[0])
    if current <= 0.0:
      raise ValueError(
        "Air density is 0 at model upload, so MuJoCo Warp disabled fluid forces. "
        "Set it in the scene spec (SceneCfg.spec_fn=set_air_medium)."
      )
    opt.density = wp.full(
      env.num_envs, current, dtype=wp.float32, device=sim.wp_device
    )
    sim.create_graph()

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  density = wp.to_torch(opt.density)
  scale = torch.empty(len(env_ids), device=density.device).uniform_(*scale_range)
  density[env_ids.to(density.device)] = nominal_density * scale


@requires_model_fields("geom_solref")
def randomize_ball_restitution(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  restitution_range: tuple[float, float],
  calibration: tuple[tuple[float, float], ...],
  stiffness: float,
  ball_cfg: SceneEntityCfg,
  paddle_cfg: SceneEntityCfg,
) -> None:
  """Per-env domain randomization of the ball <-> paddle coefficient of restitution.

  A target ``e`` is drawn uniformly from ``restitution_range`` and converted to the
  contact damping with the measured ``calibration`` table ((damping, e) pairs, see
  ``scripts/verify_assets.py --calibrate``). The result ``(-stiffness, -damping)`` is
  written to ``geom_solref`` of the geoms in ``ball_cfg`` and ``paddle_cfg`` (MuJoCo
  mixes both geoms' solref, so they must agree). They are separate arguments (not a
  tuple) because mjlab only resolves geom names for top-level SceneEntityCfg params.

  ``@requires_model_fields`` makes mjlab allocate a separate ``geom_solref`` per env
  before the CUDA graph is captured, so writing into it here needs no re-capture.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.to(env.device, dtype=torch.long)
  if len(env_ids) == 0:
    return

  # Calibration as ascending-e tensors for piecewise linear interpolation.
  table = sorted(calibration, key=lambda de: de[1])
  e_tab = torch.tensor([e for _, e in table], device=env.device)
  d_tab = torch.tensor([d for d, _ in table], device=env.device)
  lo, hi = restitution_range
  if lo < e_tab[0] or hi > e_tab[-1]:
    raise ValueError(
      f"restitution_range {restitution_range} is outside the calibrated range "
      f"[{e_tab[0]:.3f}, {e_tab[-1]:.3f}]. Extend RESTITUTION_CALIBRATION."
    )

  e = torch.empty(len(env_ids), device=env.device).uniform_(lo, hi)
  k = torch.searchsorted(e_tab, e).clamp(1, len(e_tab) - 1)
  w = (e - e_tab[k - 1]) / (e_tab[k] - e_tab[k - 1])
  damping = d_tab[k - 1] + w * (d_tab[k] - d_tab[k - 1])

  solref = env.sim.model.geom_solref  # (num_envs, ngeom, 2)
  for cfg in (ball_cfg, paddle_cfg):
    entity: Entity = env.scene[cfg.name]
    geom_ids = entity.indexing.geom_ids[cfg.geom_ids]
    for gid in geom_ids.tolist():
      solref[env_ids, gid, 0] = -stiffness
      solref[env_ids, gid, 1] = -damping


def _sample_gaussian_mean_std(
  mean: torch.Tensor, std: torch.Tensor, shape: tuple[int, ...], device: str
) -> torch.Tensor:
  return mean + std * torch.randn(shape, device=device)


# mjlab's built-in "gaussian" ignores ``shape`` when mean / std are tensors (as the DR
# functions pass them) and returns a single value, so body_quat fails with it.
_GAUSSIAN_MEAN_STD = mjlab_dr.Distribution(name="gaussian_mean_std", sample=_sample_gaussian_mean_std)


@requires_model_fields("body_quat", recompute=RecomputeLevel.set_const_0)
def randomize_paddle_mount(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  tilt_std_deg: float,
  asset_cfg: SceneEntityCfg,
  forward_tilt_range_deg: tuple[float, float] = (0.0, 0.0),
) -> None:
  """Tilt the paddle in the gripper: rotate body ``asset_cfg`` (paddle_link) about its
  origin (the handle end) by roll, pitch ~ N(0, ``tilt_std_deg``) each (about the
  handle axis x and across the blade y; no turn about the face normal z).

  If ``forward_tilt_range_deg`` is not (0, 0), the paddle is instead always tilted
  forward: pitch ~ U(range) [deg] about +y, roll 0 (``tilt_std_deg`` must be 0). At
  HOME the paddle frame is aligned with the world frame (x: handle -> blade, away from
  the robot), so a positive pitch turns the face normal toward +x and a ball dropped
  from straight above bounces forward.

  The rotation is composed with the body's default orientation, so it does not
  accumulate over resets. Sites on the paddle (paddle_center) follow; sites on the
  gripper (nominal_paddle_center) do not.
  """
  lo, hi = forward_tilt_range_deg
  if (lo, hi) != (0.0, 0.0):
    if tilt_std_deg != 0.0:
      raise ValueError("Set tilt_std_deg to 0 when forward_tilt_range_deg is used")
    mjlab_dr.body_quat(
      env,
      env_ids,
      roll_range=(0.0, 0.0),
      pitch_range=(math.radians(lo), math.radians(hi)),
      yaw_range=(0.0, 0.0),
      distribution="uniform",
      asset_cfg=asset_cfg,
    )
    return
  std = math.radians(tilt_std_deg)
  mjlab_dr.body_quat(
    env,
    env_ids,
    roll_range=(0.0, std),  # (mean, std) for this distribution
    pitch_range=(0.0, std),
    yaw_range=(0.0, 0.0),
    distribution=_GAUSSIAN_MEAN_STD,
    asset_cfg=asset_cfg,
  )
