"""Action terms for ping-pong ball bouncing on reBot B601-DM."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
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

  frame_drop_rate_range: tuple[float, float] | None = None
  """If set, overrides ``frame_drop_prob``: each episode draws its own long-run drop
  rate from this range, and drops come in bursts (see ``frame_drop_burst_stay``).
  Models the real robot, where the policy only runs on frames with a valid ball
  state, so a detection that keeps failing for a few frames skips several policy
  steps in a row (2026-12-06 run: ~2/3 of the frames had no valid ball)."""

  frame_drop_burst_stay: float = 0.0
  """Probability that the frame after a dropped frame is dropped too (Markov chain;
  mean burst length 1 / (1 - stay)); the long-run drop rate stays the episode's rate.
  0 = independent drops. Only with ``frame_drop_rate_range``. (Before 2026-12-17 this
  was silently capped at the episode's drop rate, so drops never came in bursts.)"""

  post_hit_drop_steps: tuple[int, int] | None = None
  """If set, after each hit (ball moving down -> up within ``post_hit_radius`` of the
  paddle) the next n policy steps are dropped, n drawn per hit from this range
  (inclusive). Models the real camera losing the ball while it touches / leaves the
  paddle (it merges with the paddle in the mono image and depth), during which the
  policy does not run and the motors hold the last target."""

  max_target_speed_rad_s: dict[str, float] | None = None
  """Per joint (regex keys): cap on how fast the target sent to the motors may move
  [rad/s]. Every physics substep the motor target moves toward the policy target by
  at most ``speed x physics_dt`` (a ramp), so no command, however large and however
  long after the previous one (dropped frames), moves it faster. The real motor
  process applies the same ramp every loop (motors.max_target_speed_rad_s; it takes
  the smaller of the two), so a policy trained with it sees no sim-to-real
  difference from the limit (2026-12-06: the unlimited wrist policy moved its target
  by the full 1.6 rad clip range in one step, and the real wrist reached ~13 rad/s).
  Joints without an entry are not limited."""

  bounce_dir_std_deg: float = 0.0
  """If > 0, right after each hit (same detection as ``post_hit_drop_steps``) the
  ball's velocity is turned by a random angle, keeping its speed: tilt angle
  |N(0, std)| [deg] away from the current direction, toward a uniformly random
  azimuth. Models the real bounce direction scattering (paddle rubber, ball seam,
  spin) that the rigid sim contact does not reproduce. Detected once per policy
  step, so the change is applied up to one step (1/90 s) after the bounce."""

  bounce_dir_std_mix_deg: tuple[float, ...] = ()
  """If not empty, the std of the bounce direction scatter is drawn per hit from these
  values [deg] with probabilities ``bounce_dir_std_mix_probs`` (e.g. (1, 10, 20) with
  (0.75, 0.125, 0.125): most bounces are clean, some scatter widely). The tilt is then
  |N(0, drawn std)| as with ``bounce_dir_std_deg``, which must be 0 when this is set."""

  bounce_dir_std_mix_probs: tuple[float, ...] = ()
  """Probabilities of ``bounce_dir_std_mix_deg`` (same length, sum 1)."""

  hold_obs_on_frame_drop: bool = False
  """If True, whether a frame is dropped (random drop or post-hit blind step) is
  decided *before* the observations of that policy step are computed (right after the
  previous step's physics; same random draws and hit detection, only earlier), and
  ``ball_state_camera`` then repeats the last seen ball state on dropped frames
  instead of showing the new one. Without it, the policy is still evaluated on the
  fresh camera observation of a dropped frame and only its action is discarded: an
  MLP is unaffected, but a recurrent actor folds into its hidden state ball
  information the real robot never gets (no valid detection on that frame, in
  particular right after a hit). False (default) keeps the original behavior
  bit for bit (added 2026-12-18)."""

  near_paddle_occlusion_prob: float = 0.0
  """Probability that the ball is not detected on a frame captured while it is within
  ``near_paddle_occlusion_height_m`` above the (true) paddle face and within
  ``near_paddle_occlusion_radius_m`` of the face center (paddle frame), on top of the
  random drops and post-hit blind steps. Models the reflection / merging with the
  racket that hides the ball just before (and right after) a hit. Drawn per frame;
  evaluated by ``ball_state_camera`` (fit mode) at the frame's capture time. Can be
  raised during training by ``action_cfg_linear_curriculum``. Added 2026-12-19."""

  near_paddle_occlusion_height_m: float = 0.05
  """Ball center height above the paddle face (along its normal) below which the ball
  can be occluded [m]. Balls up to one radius below the face count too."""

  near_paddle_occlusion_radius_m: float = 0.10
  """Horizontal (in-face) distance from the face center within which the ball can be
  occluded [m] (blade radius ~7.5 cm + ball radius 2 cm)."""

  lost_ball_extrapolate_frames: int = -1
  """What the policy does on a frame without a fresh valid ball state (no detection:
  random drop, post-hit blind step, near-paddle occlusion; or a fit that is not valid
  yet). -1 (default, every task before 2026-12-19): the frame is dropped: the target
  is held and the observation repeats the last state. >= 0: during the first this
  many such frames in a row, the ball state extrapolated from the last valid fit
  (parabola with known gravity, at the frame's capture time) is observed and the
  policy runs and its action is used, as long as the extrapolated ball is at least
  ``lost_ball_min_height_m`` above the paddle center (an extrapolation below the
  paddle means a hit happened and the fit is stale). Otherwise see
  ``lost_ball_hold_target``. The real runner applies the same rule with the value
  in params/env.yaml (needs ``ball_state_camera`` fit mode and
  ``hold_obs_on_frame_drop``)."""

  lost_ball_min_height_m: float = 0.02
  """Guard of the extrapolation: extrapolated ball z - paddle center z [m] (world)."""

  lost_ball_hold_target: bool = True
  """With ``lost_ball_extrapolate_frames`` >= 0, on lost frames that are not
  extrapolated: True = hold the target (the policy's action is discarded); False = run
  the policy on the last shown ball state (frozen) and use its action; the policy
  can tell from the ``ball_obs_age`` observation how stale it is."""

  post_hit_radius: float = 0.08
  """Ball-to-paddle-center distance [m] within which a vz sign change counts as a hit."""

  paddle_site: str = "paddle_center"
  ball_name: str = "ball"

  gravity_compensation: bool = False
  """Whether the robot model compensates its own weight through the joint motors
  (``GRAVITY_COMPENSATION`` in rebot_b601_dm_constants). The compensation itself is
  set in the robot spec; this field records it in params/env.yaml so the real robot
  adds the same gravity feed-forward torque, and is checked against the model."""

  actuator_correction_json: str | None = None
  """Optional actuator correction JSON.

  A single file produced by ``fit_sim_to_real_actuator.py`` corrects one joint.
  A cycle manifest can instead contain ``{"corrections": [...]}``, where each
  item has that same schema, to correct several joints at once.  This is disabled
  by default so existing checkpoints remain reproducible.
  """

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
    # The real robot trusts this field, so it must describe the simulated model.
    jnt_ids = self._entity.indexing.joint_ids[self._target_ids].cpu().numpy()
    model_gravcomp = bool(env.sim.mj_model.jnt_actgravcomp[jnt_ids].all())
    if model_gravcomp != cfg.gravity_compensation:
      raise ValueError(
        f"gravity_compensation={cfg.gravity_compensation} in the action cfg, but the "
        f"robot model has actuator gravity compensation={model_gravcomp}"
      )
    n, dev = self.num_envs, self.device
    # Before the first policy step the motors hold the default pose (raw action 0).
    self._processed_actions = self._target_from_raw(self._raw_actions).clone()
    self._prev_target = self._processed_actions.clone()
    self._delay = torch.zeros(n, dtype=torch.long, device=dev)
    self._drop_rate = torch.zeros(n, device=dev)
    self._dropped_last = torch.zeros(n, dtype=torch.bool, device=dev)
    self._post_hit_left = torch.zeros(n, dtype=torch.long, device=dev)
    self._last_ball_vz = torch.zeros(n, device=dev)
    # hold_obs_on_frame_drop: drop decision of the coming policy step, made when its
    # observations are computed (see frame_dropped_now()).
    self._pending_drop: torch.Tensor | None = None
    self._pending_valid = False
    # Hits found by the latest _decide_drop() (read by the ball fit estimator of
    # ball_state_camera), and extra holds it requests for the coming step.
    self._hit_last = torch.zeros(n, dtype=torch.bool, device=dev)
    self._extra_hold: torch.Tensor | None = None
    # Frames since the last fresh valid ball state (set by ball_state_camera's fit
    # estimator, read by the ball_obs_age observation and the evaluation scripts).
    self.ball_lost_frames = torch.zeros(n, dtype=torch.long, device=dev)
    self.ball_occluded_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.ball_extrapolated_now = torch.zeros(n, dtype=torch.bool, device=dev)
    if cfg.lost_ball_extrapolate_frames >= 0 and not cfg.hold_obs_on_frame_drop:
      raise ValueError("lost_ball_extrapolate_frames >= 0 needs hold_obs_on_frame_drop=True")
    mix = cfg.bounce_dir_std_mix_deg
    if mix:
      if cfg.bounce_dir_std_deg > 0.0:
        raise ValueError("Set bounce_dir_std_deg to 0 when bounce_dir_std_mix_deg is used")
      probs = cfg.bounce_dir_std_mix_probs
      if len(probs) != len(mix) or abs(sum(probs) - 1.0) > 1e-6 or min(probs) < 0.0:
        raise ValueError(
          f"bounce_dir_std_mix_probs {probs} must have one probability (>= 0, sum 1) "
          f"per value of bounce_dir_std_mix_deg {mix}"
        )
    self._bounce_mix_std = torch.tensor(mix, dtype=torch.float32, device=env.device)
    self._bounce_mix_probs = torch.tensor(
      cfg.bounce_dir_std_mix_probs if mix else (), dtype=torch.float32, device=env.device
    )
    # Hits are always detected: bounce_dir_std_deg may be raised during training by a
    # curriculum term (bounce_dir_std_curriculum), even if it starts at 0.
    self._paddle_site_id = self._entity.find_sites(cfg.paddle_site)[0][0]
    self._ramp = self._processed_actions.clone()
    self._max_speed = None
    if cfg.max_target_speed_rad_s is not None:
      from mjlab.utils.lab_api.string import resolve_matching_names_values

      self._max_speed = torch.full((n, len(self._target_names)), float("inf"), device=dev)
      idx, _, val = resolve_matching_names_values(cfg.max_target_speed_rad_s, self._target_names)
      self._max_speed[:, idx] = torch.tensor(val, device=dev)
    self._substep = 0
    self._physics_dt = float(env.physics_dt)
    self._corrections: list[dict[str, float | int]] = []
    self._correction_q = self._processed_actions.clone()
    self._correction_dq = torch.zeros_like(self._processed_actions)
    if cfg.actuator_correction_json is not None:
      path = Path(cfg.actuator_correction_json)
      data = json.loads(path.read_text())
      entries = data["corrections"] if "corrections" in data else [data]
      if not isinstance(entries, list) or not entries:
        raise ValueError(f"Actuator correction {path} has no corrections")
      required = {"joint", "tau_s", "gain_per_s", "deadband_rad"}
      target_ids = self._target_ids.tolist()
      seen: set[int] = set()
      for item in entries:
        missing = required - set(item)
        if missing:
          raise ValueError(f"Actuator correction {path} is missing {sorted(missing)}")
        joint_id = int(item["joint"]) - 1
        if joint_id in seen:
          raise ValueError(f"Actuator correction {path} specifies joint {joint_id + 1} twice")
        if joint_id not in target_ids:
          raise ValueError(f"Correction joint {joint_id + 1} is not part of this action term")
        seen.add(joint_id)
        self._corrections.append({
          "index": target_ids.index(joint_id),
          "tau_s": float(item["tau_s"]),
          "gain_per_s": float(item["gain_per_s"]),
          "deadband_rad": float(item["deadband_rad"]),
          "gravity_sin_per_s": float(item.get("gravity_sin_per_s", 0.0)),
          "gravity_cos_per_s": float(item.get("gravity_cos_per_s", 0.0)),
          "cable_bias_per_s": float(item.get("cable_bias_per_s", 0.0)),
          "cable_coulomb_per_s": float(item.get("cable_coulomb_per_s", 0.0)),
          "cable_viscous_per_s": float(item.get("cable_viscous_per_s", 0.0)),
          "payload_phase_joint_ids": tuple(int(j) - 1 for j in item.get("payload_phase_joint_ids", [])),
          "payload_sin_per_s": float(item.get("payload_sin_per_s", 0.0)),
          "payload_cos_per_s": float(item.get("payload_cos_per_s", 0.0)),
        })
      print(f"[action] loaded {len(self._corrections)} sim-to-real actuator correction(s): {path}", flush=True)

  def _target_from_raw(self, raw: torch.Tensor) -> torch.Tensor:
    target = raw * self._scale + self._offset
    if self.cfg.clip is not None:
      target = torch.clamp(target, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
    return target

  def _scatter_bounce(self, ball, env_ids: torch.Tensor) -> None:
    """Turn the ball velocity of ``env_ids`` by a random angle, keeping its speed.

    Reads / writes the free joint's linear qvel (world frame) directly: the
    ``root_link_*_vel_w`` properties come from ``cvel``, which lags qvel until the
    next forward pass. The angular velocity (spin) is left unchanged.
    """
    qvel = ball.data.data.qvel
    lin_adr = ball.data.indexing.free_joint_v_adr[:3]
    v = qvel[env_ids][:, lin_adr]
    speed = torch.norm(v, dim=-1, keepdim=True).clamp(min=1e-6)
    u = v / speed
    # Two unit vectors perpendicular to u (helper axis: world x if u is near z).
    helper = torch.zeros_like(u)
    helper[:, 2] = 1.0
    near_z = u[:, 2].abs() > 0.9
    helper[near_z] = torch.tensor([1.0, 0.0, 0.0], device=u.device, dtype=u.dtype)
    e1 = torch.nn.functional.normalize(torch.cross(u, helper, dim=-1), dim=-1)
    e2 = torch.cross(u, e1, dim=-1)
    k = env_ids.shape[0]
    if self._bounce_mix_std.numel() > 0:
      # Std drawn per hit from the mixture.
      idx = torch.multinomial(self._bounce_mix_probs, k, replacement=True)
      std = self._bounce_mix_std[idx].unsqueeze(-1).to(u.dtype)
    else:
      std = self.cfg.bounce_dir_std_deg
    tilt = torch.deg2rad(torch.randn(k, 1, device=u.device, dtype=u.dtype).abs() * std)
    phi = torch.rand(k, 1, device=u.device) * (2.0 * torch.pi)
    d = torch.cos(phi) * e1 + torch.sin(phi) * e2
    new_v = speed * (torch.cos(tilt) * u + torch.sin(tilt) * d)
    qvel[env_ids.unsqueeze(-1), lin_adr.unsqueeze(0)] = new_v

  def frame_dropped_now(self) -> torch.Tensor | None:
    """(B,) bool: is the frame of the coming policy step dropped? Only with
    ``hold_obs_on_frame_drop`` (else None). Decided once per policy step, on the
    first call (from the observation term, after the previous step's physics);
    process_actions() then applies that same decision."""
    if not self.cfg.hold_obs_on_frame_drop:
      return None
    if not self._pending_valid:
      self._pending_drop = self._decide_drop()
      self._pending_valid = True
    return self._pending_drop

  def hit_now(self) -> torch.Tensor | None:
    """(B,) bool: was a hit detected for the coming policy step (by the same
    decision as frame_dropped_now())? Only with ``hold_obs_on_frame_drop``."""
    if self.frame_dropped_now() is None:
      return None
    return self._hit_last

  def request_hold(self, mask: torch.Tensor) -> None:
    """Hold the target (discard the action) of the coming policy step where ``mask``
    is True, on top of the frame drops. Used by ball_state_camera's fit estimator
    when the ball state is not valid (as the real runner holds its target)."""
    self._extra_hold = mask.clone()

  def process_actions(self, actions: torch.Tensor) -> None:
    # Target that the motors hold right now (set during the previous step).
    applied_target = self._processed_actions.clone()
    applied_raw = self._raw_actions.clone()
    super().process_actions(actions)

    if self.cfg.hold_obs_on_frame_drop and self._pending_valid:
      dropped = self._pending_drop
    else:
      dropped = self._decide_drop()
    self._pending_valid = False
    if self.cfg.lost_ball_extrapolate_frames >= 0:
      # The ball estimator (ball_state_camera) decides which lost frames hold the
      # target (request_hold); a missed detection alone does not.
      dropped = None
    if self._extra_hold is not None:
      dropped = self._extra_hold if dropped is None else (dropped | self._extra_hold)
      self._extra_hold = None
    if dropped is not None:
      self._raw_actions[dropped] = applied_raw[dropped]
      self._processed_actions[dropped] = applied_target[dropped]

    self._prev_target = applied_target
    self._delay = torch.randint(
      0, self.cfg.max_trigger_delay_substeps + 1, (self.num_envs,), device=self.device
    )
    self._substep = 0

  def _decide_drop(self) -> torch.Tensor | None:
    """Draw this step's frame drops, detect hits (bounce scatter, post-hit blind steps).

    Returns the (B,) bool drop mask, or None when no drop model is on."""
    n, dev = self.num_envs, self.device
    dropped = None
    if self.cfg.frame_drop_rate_range is not None:
      # Two-state Markov chain with stationary drop rate r and P(drop | drop) = stay.
      # burst_stay 0: independent drops (stay = r). The start probability below keeps
      # the long-run rate at r for any stay (valid while it is <= 1, i.e. r <= 0.5).
      stay = (
        torch.full_like(self._drop_rate, self.cfg.frame_drop_burst_stay)
        if self.cfg.frame_drop_burst_stay > 0.0
        else self._drop_rate
      )
      start = torch.clamp(self._drop_rate * (1.0 - stay) / (1.0 - self._drop_rate).clamp(min=1e-6), max=1.0)
      p = torch.where(self._dropped_last, stay, start)
      dropped = torch.rand(n, device=dev) < p
      # Never drop the first step of an episode (the policy must act once to start).
      dropped &= self._env.episode_length_buf > 0
      self._dropped_last = dropped
    elif self.cfg.frame_drop_prob > 0.0:
      dropped = torch.rand(n, device=dev) < self.cfg.frame_drop_prob
    # Hit detection (see __init__).
    ball = self._env.scene[self.cfg.ball_name]
    vz = ball.data.root_link_lin_vel_w[:, 2]
    paddle = self._entity.data.site_pos_w[:, self._paddle_site_id]
    near = torch.norm(ball.data.root_link_pos_w - paddle, dim=-1) < self.cfg.post_hit_radius
    hit = near & (self._last_ball_vz < 0.0) & (vz > 0.0) & (self._env.episode_length_buf > 0)
    self._last_ball_vz = vz.clone()
    self._hit_last = hit
    scatter = self.cfg.bounce_dir_std_deg > 0.0 or self._bounce_mix_std.numel() > 0
    if scatter and bool(hit.any()):
      self._scatter_bounce(ball, hit.nonzero(as_tuple=True)[0])
    if self.cfg.post_hit_drop_steps is not None:
      lo, hi = self.cfg.post_hit_drop_steps
      n_new = torch.randint(lo, hi + 1, (n,), device=dev)
      self._post_hit_left = torch.where(hit, n_new, self._post_hit_left)
      blind = self._post_hit_left > 0
      self._post_hit_left = torch.clamp(self._post_hit_left - 1, min=0)
      dropped = blind if dropped is None else (dropped | blind)
    return dropped

  def apply_actions(self) -> None:
    # Called once per physics substep: switch to the new target after the delay.
    use_new = (self._substep >= self._delay).unsqueeze(-1)
    target = torch.where(use_new, self._processed_actions, self._prev_target)
    if self._max_speed is not None:
      cap = self._max_speed * self._physics_dt
      self._ramp = self._ramp + torch.clamp(target - self._ramp, min=-cap, max=cap)
      target = self._ramp
    if self._corrections:
      target = target.clone()
      for c in self._corrections:
        i = int(c["index"])
        q, dq, desired = self._correction_q[:, i], self._correction_dq[:, i], target[:, i]
        error = desired - q
        width = 2e-4
        deadband = float(c["deadband_rad"])
        drive = torch.tanh(error / width) * torch.nn.functional.softplus(
          (error.abs() - deadband) / width
        ) * width
        # v1 correction JSONs supply zero defaults, while v2 adds the observed
        # distal-payload gravity and cable-drag terms.
        pose_load = (
          float(c["gravity_sin_per_s"]) * torch.sin(q)
          + float(c["gravity_cos_per_s"]) * torch.cos(q)
          + float(c["cable_bias_per_s"])
          - float(c["cable_coulomb_per_s"]) * torch.tanh(dq / 0.02)
          - float(c["cable_viscous_per_s"]) * dq
        )
        phase_ids = c["payload_phase_joint_ids"]
        if phase_ids:
          target_ids = self._target_ids.tolist()
          if any(joint_id not in target_ids for joint_id in phase_ids):
            raise ValueError("Payload phase joint is not part of this action term")
          phase = sum(target[:, target_ids.index(joint_id)] for joint_id in phase_ids)
          pose_load = pose_load + (
            float(c["payload_sin_per_s"]) * torch.sin(phase)
            + float(c["payload_cos_per_s"]) * torch.cos(phase)
          )
        decay = torch.exp(torch.full_like(q, -self._physics_dt / float(c["tau_s"])))
        dq_next = decay * dq + (1.0 - decay) * (float(c["gain_per_s"]) * drive + pose_load)
        q_next = q + self._physics_dt * dq_next
        target[:, i] = q_next
        self._correction_q[:, i], self._correction_dq[:, i] = q_next, dq_next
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
    self._ramp[env_ids] = default[env_ids]
    self._post_hit_left[env_ids] = 0
    self._last_ball_vz[env_ids] = 0.0
    self._hit_last[env_ids] = False
    self.ball_lost_frames[env_ids] = 0
    self.ball_occluded_now[env_ids] = False
    self.ball_extrapolated_now[env_ids] = False
    if self._extra_hold is not None:
      self._extra_hold[env_ids] = False
    if self._pending_valid and self._pending_drop is not None:
      self._pending_drop[env_ids] = False  # a new episode never drops its first frame
    if self.cfg.frame_drop_rate_range is not None:
      lo, hi = self.cfg.frame_drop_rate_range
      k = self._drop_rate[env_ids].shape[0]
      self._drop_rate[env_ids] = torch.empty(k, device=self.device).uniform_(lo, hi)
      self._dropped_last[env_ids] = False
    self._correction_q[env_ids] = default[env_ids]
    self._correction_dq[env_ids] = 0.0
