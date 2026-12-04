"""Action terms for ping-pong ball bouncing on reBot B601-DM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class CameraTriggeredJointPositionActionCfg(JointPositionActionCfg):
  """Joint position targets sent by a policy that runs once per camera frame.

  On the real robot the policy runs when a camera frame arrives, so the time between
  two motor commands follows the frame arrival times, not a perfect clock. This term
  reproduces that on top of the fixed-rate simulation (see the class docstring).
  """

  max_trigger_delay_substeps: int = 1
  """Each policy step, the new target reaches the motors 0..this many physics
  substeps after the nominal step boundary (uniform). With 1 and a 360 Hz physics,
  the command interval becomes 1/90 s +- 1/360 s."""

  frame_drop_prob: float = 0.0
  """Probability that a camera frame is lost. The policy does not run for that frame,
  so the motors keep the previous target until the next frame (1/90 s later)."""

  def build(self, env: ManagerBasedRlEnv) -> CameraTriggeredJointPositionAction:
    return CameraTriggeredJointPositionAction(self, env)


class CameraTriggeredJointPositionAction(JointPositionAction):
  """Joint position action with camera-triggered timing jitter and frame drops.

  mjlab steps every env with the same number of physics substeps (``decimation``), so
  the policy period itself cannot differ per env. Instead, the moment the new target
  is applied is shifted inside the step:

    substep:     0     1     2     3   | 0     1     2     3
    delay = 0:  NEW   NEW   NEW   NEW  |
    delay = 1:  old   NEW   NEW   NEW  |

  The delay is drawn per env and per step from {0, ..., max_trigger_delay_substeps}.
  With a max of 1, the time between two target updates is 3, 4 or 5 substeps
  (1/90 s +- 1/360 s). A dropped frame keeps the old target for the whole step.

  ``raw_action`` holds the action that was actually applied, so an observation
  ``last_action(action_name=...)`` shows the held action after a dropped frame, as the
  real policy would (it never computed the discarded one).
  """

  cfg: CameraTriggeredJointPositionActionCfg

  def __init__(self, cfg: CameraTriggeredJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    n, dev = self.num_envs, self.device
    # Before the first policy step the motors hold the default pose (raw action 0).
    self._processed_actions = self._target_from_raw(self._raw_actions).clone()
    self._prev_target = self._processed_actions.clone()
    self._delay = torch.zeros(n, dtype=torch.long, device=dev)
    self._substep = 0

  def _target_from_raw(self, raw: torch.Tensor) -> torch.Tensor:
    target = raw * self._scale + self._offset
    if self.cfg.clip is not None:
      target = torch.clamp(target, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
    return target

  def process_actions(self, actions: torch.Tensor) -> None:
    # Target that the motors hold right now (set during the previous step).
    applied_target = self._processed_actions.clone()
    applied_raw = self._raw_actions.clone()
    super().process_actions(actions)

    n, dev = self.num_envs, self.device
    if self.cfg.frame_drop_prob > 0.0:
      dropped = torch.rand(n, device=dev) < self.cfg.frame_drop_prob
      self._raw_actions[dropped] = applied_raw[dropped]
      self._processed_actions[dropped] = applied_target[dropped]

    self._prev_target = applied_target
    self._delay = torch.randint(
      0, self.cfg.max_trigger_delay_substeps + 1, (n,), device=dev
    )
    self._substep = 0

  def apply_actions(self) -> None:
    # Called once per physics substep: switch to the new target after the delay.
    use_new = (self._substep >= self._delay).unsqueeze(-1)
    target = torch.where(use_new, self._processed_actions, self._prev_target)
    self._substep += 1
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    self._entity.set_joint_position_target(
      target - encoder_bias, joint_ids=self._target_ids
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)  # raw action -> 0
    if env_ids is None:
      env_ids = slice(None)
    # A new episode starts holding the default pose, not the last episode's target.
    default = self._target_from_raw(torch.zeros_like(self._raw_actions))
    self._processed_actions[env_ids] = default[env_ids]
    self._prev_target[env_ids] = default[env_ids]
    self._delay[env_ids] = 0
