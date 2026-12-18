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

  Measurement error (added to the delayed state, per axis, Gaussian):

  - ``pos_bias_std``: position offset that is constant for the whole episode
    (camera extrinsic calibration error, depth scale error).
  - ``pos_noise_std`` / ``vel_noise_std``: error of the parabola fit. The real
    pipeline fits a sliding window of frames, so consecutive outputs share most of
    their data and the error drifts slowly instead of jumping every frame. This is
    modeled as an AR(1) process with correlation time ``noise_corr_time``.
  - ``pos_vel_noise_corr``: correlation between the position and velocity fit errors.
    For a least-squares line fit evaluated at the newest frame, both errors come from
    the same residuals: with N = 15 frames at 90 Hz, corr ~ 0.85 and
    sigma_v / sigma_p ~ 11 1/s (so 2 cm <-> ~0.2 m/s).

  All zero = no noise (used in play mode).

  Fit estimator (``fit_n_max`` > 0; needs ``hold_obs_on_frame_drop`` on the action
  term ``action_name``): instead of adding a lumped error to the true state, the term
  runs the real estimator's logic (rebot_pingpong_real.perception.estimator,
  BallStateEstimator._refit) on simulated detections:

  - Every frame that is not dropped (random drop or post-hit blind step) gives one
    detection: the ball position at its capture time + ``pos_bias_std`` offset
    (constant per episode) + white noise ``pos_noise_std`` per axis and frame (stereo
    detection error of a single frame). Velocities are never measured.
  - Position and velocity are the least-squares fit, with known gravity, of
    p(tau) = p0 + v0 tau - g tau^2 / 2 e_z over the last ``fit_n_max`` detections of
    the current segment, evaluated at the newest one (equal weights; real:
    estimator.n_max 15). The bias passes into the position but not the velocity.
  - A hit starts a new segment (the real estimator switches segments at hits);
    detections captured before the hit are not used. Until the segment has
    ``fit_n_min`` detections (real: estimator.n_min 3) the state is not valid: the
    action of that step is discarded (target held), as the real runner holds its
    target when the predicted ball is at the paddle. Dropped frames show the last
    state (the action is discarded anyway).
  - At the episode start the segment is filled with ``fit_n_max`` detections of the
    ball's ballistic past (the real policy starts only once the fit is valid).
  - ``vel_noise_std``, ``pos_vel_noise_corr`` and ``noise_corr_time`` are not used.

  Frame drops: if the action term ``action_name`` has ``hold_obs_on_frame_drop``,
  on a dropped frame (random drop or post-hit blind step) this term repeats the ball
  state (world frame, error included) of the last frame that was not dropped; the
  relative vector still uses the current paddle (encoders are always read).
  Otherwise (default) every step shows the new frame, as before.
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

    # Measurement error model.
    self._pos_bias_std = float(params.get("pos_bias_std", 0.0))
    self._pos_noise_std = float(params.get("pos_noise_std", 0.0))
    self._vel_noise_std = float(params.get("vel_noise_std", 0.0))
    rho = float(params.get("pos_vel_noise_corr", 0.0))
    if not -1.0 <= rho <= 1.0:
      raise ValueError(f"pos_vel_noise_corr must be in [-1, 1], got {rho}")
    self._rho, self._rho_c = rho, math.sqrt(1.0 - rho * rho)
    tau = float(params.get("noise_corr_time", 0.1))
    # AR(1): z <- a*z + sqrt(1-a^2)*eps keeps z ~ N(0, 1) at every step.
    self._ar_a = math.exp(-self._step_dt / tau) if tau > 0.0 else 0.0
    self._ar_b = math.sqrt(1.0 - self._ar_a**2)
    self._pos_bias = torch.zeros((n, 3), device=dev)
    self._z = torch.zeros((n, 2, 3), device=dev)  # [0]: position, [1]: velocity driver.
    self._last_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    # hold_obs_on_frame_drop: ball state shown at the previous / current step.
    self._held_pos = torch.zeros((n, 3), device=dev)
    self._held_vel = torch.zeros((n, 3), device=dev)
    self._shown_pos = torch.zeros((n, 3), device=dev)
    self._shown_vel = torch.zeros((n, 3), device=dev)
    self._shown_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    # Fit estimator.
    self._fit_n_max = int(params.get("fit_n_max", 0))
    self._fit_n_min = int(params.get("fit_n_min", 3))
    self._g = float(params.get("gravity", 9.80))
    self._action_name = str(params.get("action_name", "joint_pos"))
    if self._fit_n_max > 0:
      if not 2 <= self._fit_n_min <= self._fit_n_max:
        raise ValueError(f"need 2 <= fit_n_min <= fit_n_max, got {self._fit_n_min}, {self._fit_n_max}")
      N = self._fit_n_max
      self._seg_p = torch.zeros((n, N, 3), device=dev)  # detections (ring buffer)
      self._seg_t = torch.zeros((n, N), device=dev)  # their capture times [s]
      self._seg_n = torch.zeros(n, dtype=torch.long, device=dev)  # count in segment
      self._seg_w = torch.zeros(n, dtype=torch.long, device=dev)  # next write slot
      self._seg_t_start = torch.zeros(n, device=dev)  # captures before this are ignored
      self._fit_step = torch.full((n,), -1, dtype=torch.long, device=dev)
      self._fit_out = torch.zeros((n, 2, 3), device=dev)  # shown [pos, vel] (world)
    self.reset(None)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = self._arange
    k = len(env_ids)
    dev = self._latency.device
    self._latency[env_ids] = torch.empty(k, device=dev).uniform_(*self._lat_range)
    self._pos_bias[env_ids] = self._pos_bias_std * torch.randn((k, 3), device=dev)
    self._z[env_ids] = torch.randn((k, 2, 3), device=dev)  # Start in steady state.
    self._last_step[env_ids] = -1
    self._shown_step[env_ids] = -1
    if self._fit_n_max > 0:
      self._fit_step[env_ids] = -1
    # History is backfilled on the first call after reset (episode step 0).

  @staticmethod
  def _frame_dropped(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor | None:
    """Drop mask of the coming policy step, or None (no hold / no such term yet)."""
    am = getattr(env, "action_manager", None)
    if am is None or action_name not in am.active_terms:
      return None
    term = am.get_term(action_name)
    fn = getattr(term, "frame_dropped_now", None)
    return fn() if fn is not None else None

  def _measurement_error(self, step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Advance the AR(1) state once per policy step (the term may be evaluated twice).
    new = (step != self._last_step).unsqueeze(-1).unsqueeze(-1)
    z_next = self._ar_a * self._z + self._ar_b * torch.randn_like(self._z)
    self._z = torch.where(new, z_next, self._z)
    self._last_step = step.clone()
    z_pos, z_vel = self._z[:, 0], self._z[:, 1]
    pos_err = self._pos_bias + self._pos_noise_std * z_pos
    vel_err = self._vel_noise_std * (self._rho * z_pos + self._rho_c * z_vel)
    return pos_err, vel_err

  def _fit_estimate(
    self,
    env: ManagerBasedRlEnv,
    step: torch.Tensor,
    t_cap: torch.Tensor,
    true_pos: torch.Tensor,
    true_vel: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit estimator (see the class docstring). Returns world-frame (pos, vel) shown
    for this policy step; idempotent within a step."""
    am = env.action_manager
    term = am.get_term(self._action_name)
    dropped = term.frame_dropped_now()
    hit = term.hit_now()
    if dropped is None or hit is None:
      raise ValueError(
        "ball_state_camera fit_n_max > 0 needs hold_obs_on_frame_drop=True on the "
        f"action term '{self._action_name}'"
      )
    new = step != self._fit_step
    if not bool(new.any()):
      return self._fit_out[:, 0], self._fit_out[:, 1]
    N, dev = self._fit_n_max, step.device
    g = self._g
    n_env = step.shape[0]

    # Episode start: fill the segment with the ballistic past of the initial state.
    start = new & (step == 0)
    if bool(start.any()):
      k = torch.arange(N - 1, -1, -1, device=dev, dtype=true_pos.dtype) * self._step_dt  # oldest first
      tau = -k  # (N,)
      past = true_pos[:, None, :] + true_vel[:, None, :] * tau[None, :, None]
      past[..., 2] -= 0.5 * g * tau[None, :] ** 2
      noise = self._pos_noise_std * torch.randn((n_env, N, 3), device=dev)
      det = past + self._pos_bias[:, None, :] + noise
      m = start
      self._seg_p[m] = det[m]
      self._seg_t[m] = t_cap[m].unsqueeze(-1) + tau[None, :].expand(n_env, -1)[m]
      self._seg_n[m] = N
      self._seg_w[m] = 0
      self._seg_t_start[m] = -1e9

    # A hit starts a new segment; detections captured before it are ignored.
    h = new & hit & ~start
    if bool(h.any()):
      self._seg_n[h] = 0
      self._seg_t_start[h] = step[h].to(t_cap.dtype) * self._step_dt

    # New detection on frames that are not dropped (the start frame is already in).
    add = new & ~dropped & ~start & (t_cap >= self._seg_t_start)
    if bool(add.any()):
      det = true_pos + self._pos_bias + self._pos_noise_std * torch.randn_like(true_pos)
      idx = self._arange[add]
      w = self._seg_w[add]
      self._seg_p[idx, w] = det[add]
      self._seg_t[idx, w] = t_cap[add]
      self._seg_w[add] = (w + 1) % N
      self._seg_n[add] = torch.clamp(self._seg_n[add] + 1, max=N)

    # Least squares with known gravity over the newest seg_n detections, at the newest.
    newest = (self._seg_w - 1) % N
    t0 = self._seg_t[self._arange, newest]
    age = (newest.unsqueeze(-1) - torch.arange(N, device=dev).unsqueeze(0)) % N  # 0 = newest
    used = (age < self._seg_n.unsqueeze(-1)).to(true_pos.dtype)  # (B, N)
    tau = (self._seg_t - t0.unsqueeze(-1)) * used
    y = self._seg_p.clone()
    y[..., 2] = y[..., 2] + 0.5 * g * tau**2
    s0 = used.sum(-1)
    s1 = (used * tau).sum(-1)
    s2 = (used * tau * tau).sum(-1)
    sy = (used.unsqueeze(-1) * y).sum(1)
    sty = ((used * tau).unsqueeze(-1) * y).sum(1)
    det_a = (s0 * s2 - s1 * s1).clamp(min=1e-12).unsqueeze(-1)
    p0 = (s2.unsqueeze(-1) * sy - s1.unsqueeze(-1) * sty) / det_a
    v0 = (s0.unsqueeze(-1) * sty - s1.unsqueeze(-1) * sy) / det_a
    valid = self._seg_n >= self._fit_n_min

    # Shown state: the new fit on detected valid frames, else the last one.
    show = new & ~dropped & valid
    self._fit_out[show, 0] = p0[show]
    self._fit_out[show, 1] = v0[show]
    # Not valid on a frame that is not dropped: the real runner holds its target.
    hold = new & ~dropped & ~valid
    term.request_hold(hold)
    self._fit_step = torch.where(new, step, self._fit_step)
    return self._fit_out[:, 0], self._fit_out[:, 1]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    ball_name: str = "ball",
    asset_cfg: SceneEntityCfg = _DEFAULT_PADDLE_CFG,
    latency_range: tuple[float, float] = (0.010, 0.030),
    pos_bias_std: float = 0.0,
    pos_noise_std: float = 0.0,
    vel_noise_std: float = 0.0,
    pos_vel_noise_corr: float = 0.0,
    noise_corr_time: float = 0.1,
    fit_n_max: int = 0,
    fit_n_min: int = 3,
    gravity: float = 9.80,
    action_name: str = "joint_pos",
  ) -> torch.Tensor:
    # All read once in __init__.
    del latency_range, pos_bias_std, pos_noise_std, vel_noise_std
    del pos_vel_noise_corr, noise_corr_time, fit_n_max, fit_n_min, gravity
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

    if self._fit_n_max > 0:
      ball_pos_cam, ball_vel_cam = self._fit_estimate(env, step, t_cap, ball_pos_cam, ball_vel_cam)
      paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
      base_quat_inv = quat_inv(robot.data.root_link_quat_w)
      rel = quat_apply(base_quat_inv, ball_pos_cam - paddle_pos_w)
      vel = quat_apply(base_quat_inv, ball_vel_cam)
      return torch.cat([rel, vel], dim=-1)

    # 3b) Measurement error (world frame, i.e. the camera/robot calibration frame).
    pos_err, vel_err = self._measurement_error(step)
    ball_pos_cam = ball_pos_cam + pos_err
    ball_vel_cam = ball_vel_cam + vel_err

    # 3c) Dropped frame (hold_obs_on_frame_drop only): repeat the last seen state.
    dropped = self._frame_dropped(env, action_name)
    if dropped is not None:
      new_step = step != self._shown_step
      # First call of a policy step: what was shown last step is the held state.
      m = new_step.unsqueeze(-1)
      self._held_pos = torch.where(m, self._shown_pos, self._held_pos)
      self._held_vel = torch.where(m, self._shown_vel, self._held_vel)
      self._shown_step = step.clone()
      d = (dropped & (step > 0)).unsqueeze(-1)
      ball_pos_cam = torch.where(d, self._held_pos, ball_pos_cam)
      ball_vel_cam = torch.where(d, self._held_vel, ball_vel_cam)
      self._shown_pos, self._shown_vel = ball_pos_cam.clone(), ball_vel_cam.clone()

    # 4) Express like the undelayed terms (paddle position is current).
    paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    base_quat_inv = quat_inv(robot.data.root_link_quat_w)
    rel = quat_apply(base_quat_inv, ball_pos_cam - paddle_pos_w)
    vel = quat_apply(base_quat_inv, ball_vel_cam)
    return torch.cat([rel, vel], dim=-1)
