"""Curriculum terms for ping-pong ball bouncing on reBot B601-DM."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def bounce_dir_std_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  enabled: bool = False,
  action_name: str = "joint_pos",
  start_deg: float = 0.0,
  end_deg: float = 10.0,
  start_iter: int = 500,
  end_iter: int = 2500,
  steps_per_iter: int = 32,
) -> float | None:
  """Raise the bounce direction scatter std linearly with the training iteration.

  Sets ``bounce_dir_std_deg`` of the CameraTriggeredJointPositionAction term to
  ``start_deg`` until ``start_iter``, then linearly to ``end_deg`` at ``end_iter``,
  then keeps it. Disabled (``enabled`` False) the term changes nothing, so
  ``--env.actions.joint-pos.bounce-dir-std-deg`` keeps working.

  The iteration is estimated as ``env.common_step_counter / steps_per_iter``
  (``steps_per_iter`` = the runner's ``num_steps_per_env``). ``common_step_counter``
  starts at 0 in every training process, so a resumed run restarts the schedule.
  mjlab calls this on every reset (almost every step with thousands of envs).
  A bounce scatter mixture (``bounce_dir_std_mix_deg``) takes precedence over the
  value set here.
  """
  del env_ids
  if not enabled:
    return None
  it = env.common_step_counter / steps_per_iter
  if end_iter > start_iter:
    frac = min(max((it - start_iter) / (end_iter - start_iter), 0.0), 1.0)
  else:
    frac = 1.0 if it >= start_iter else 0.0
  std = start_deg + frac * (end_deg - start_deg)
  env.action_manager.get_term(action_name).cfg.bounce_dir_std_deg = float(std)
  return float(std)
