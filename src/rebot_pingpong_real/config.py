"""Configuration for the real-robot pipeline.

All tunable values live in one YAML file (default: ``configs/real_robot.yaml``).
Each section maps to one dataclass below. Values not written in the YAML keep the
defaults here, and unknown keys are an error (so a typo does not silently keep the
default).
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ROBOT_XML: Path = (
  PROJECT_ROOT / "assets" / "rebot_b601_dm_paddle" / "rebot_b601_dm_paddle.xml"
)
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "real_robot.yaml"

JOINT_NAMES: tuple[str, ...] = (
  "joint1",
  "joint2",
  "joint3",
  "joint4",
  "joint5",
  "joint6",
)


def now() -> float:
  """Host wall-clock time [s] used for every cross-process timestamp.

  librealsense's "global time" maps camera timestamps to the host system clock
  (milliseconds since the epoch), so joint states and commands are stamped with the
  same clock to compare them with capture times.
  """
  return time.time()


@dataclass
class CameraCfg:
  serial: str | None = None
  """Serial number of the D435. None = first device found."""
  width: int = 848
  height: int = 480
  fps: int = 90
  emitter_enabled: bool = False
  """IR projector. OFF by design (perception_architecture.md P3)."""
  visual_preset: str | None = "high_accuracy"
  """Depth preset name (rs.rs400_visual_preset member) or None to keep the current one.
  Applied first, because a preset may change exposure and emitter settings."""
  auto_exposure: bool = False
  exposure_us: float = 1000.0
  """Manual exposure [us] (perception_architecture.md §2.1: about 1 ms)."""
  gain: float | None = None
  """Manual gain (D435: 16..248). None keeps the current value."""
  global_time: bool = True
  """Map frame timestamps to the host clock (see ``now``)."""
  mid_exposure_timestamp: bool = True
  """Shift the timestamp to the middle of the exposure using frame metadata
  (sensor_timestamp). Falls back to the plain timestamp if metadata is missing."""
  drain_to_latest: bool = True
  """Live mode: if several frames are queued, skip to the newest one (the skipped
  frames count as drops). Playback mode always processes every frame."""
  frame_timeout_ms: int = 1000


@dataclass
class DetectorCfg:
  """M1: 2D ball detection on the mono image + depth foreground (§3)."""

  ball_diameter_m: float = 0.040
  min_range_m: float = 0.20
  max_range_m: float = 3.0
  bg_margin_m: float = 0.05
  """A pixel is foreground if it is this much closer than the background depth."""
  brightness_threshold: int = 120
  """Mono (Y8) value above which a pixel counts as bright. Tune with
  scripts/test_ball_detection.py."""
  depth_missing_path: bool = True
  """Also accept bright pixels without depth (§3.3), if they are brighter than the
  background mono image by ``depth_missing_min_bg_diff``."""
  depth_missing_min_bg_diff: int = 40
  fill_depth_holes: bool = True
  """With depth_missing_path: also accept bright pixels without depth that are
  8-connected (through other such pixels) to a foreground pixel, i.e. holes where
  stereo failed on the ball. Isolated bright no-depth spots are not affected."""
  open_kernel_px: int = 3
  close_kernel_px: int = 5
  min_area_px: int = 12
  min_circularity: float = 0.55
  """4*pi*area/perimeter^2. 1 for a perfect disk; motion blur lowers it."""
  ellipse_aspect_for_minor_axis: float = 1.25
  """If the fitted ellipse is more elongated than this, the blob is treated as
  motion-blurred and its minor axis is used as the apparent diameter (§3.2)."""
  size_ratio_range: tuple[float, float] = (0.6, 1.6)
  """Allowed apparent diameter / expected diameter (expected from depth)."""
  depth_edge_erode_px: int = 2
  """Shrink the blob by this many pixels before taking the depth median, to avoid
  flying pixels at the rim (§4)."""
  min_depth_pixels: int = 5


@dataclass
class LocalizerCfg:
  """M2 + M3: 3D position and covariance (§4)."""

  pixel_sigma: float = 0.5
  """Centroid error [px] (lateral position error = pixel_sigma * Z / f)."""
  disparity_sigma_px: float = 0.08
  """Stereo subpixel error [px]. Depth error = Z^2 * sigma / (f * baseline)."""
  stereo_baseline_m: float = 0.050
  depth_sigma_floor_m: float = 0.002
  diameter_sigma_px: float = 1.0
  """Error of the apparent diameter [px], used for the size-based distance."""
  depth_size_max_sigma: float = 3.0
  """Reject when |Z_depth - Z_size| > this * sigma(Z_size) + depth_size_abs_tol_m."""
  depth_size_abs_tol_m: float = 0.02
  allow_size_only: bool = True
  """If the ball has no depth, use the distance from its apparent size (large
  covariance) instead of dropping the observation."""
  workspace_box_m: list[list[float]] | None = None
  """[[x_min, y_min, z_min], [x_max, y_max, z_max]] in the robot frame: observations
  outside are dropped (people / objects far from the paddle). None = no limit."""


@dataclass
class EstimatorCfg:
  """M4: windowed weighted least-squares parabola fit + hit detection (§5)."""

  gravity: float = 9.80
  n_max: int = 15
  """Number of most recent observations of the segment used in the fit."""
  n_min: int = 4
  """Fewer observations in the segment -> valid = False."""
  outlier_mahalanobis: float = 3.0
  model_sigma_m: float = 0.003
  """Extra position error [m] added in the outlier test for model errors (drag)."""
  max_speed_m_s: float = 8.0
  """Before the fit is available (fewer than n_min points), a new point implying a
  faster motion than this from the previous point counts as an outlier."""
  prefit_outlier_restart: bool = True
  """If an outlier (max_speed_m_s) arrives before the fit exists, restart the segment
  from it instead of holding it as pending: the 1..n_min-1 earlier points are not
  trusted enough to decide a hit / anomaly."""
  hit_confirm_count: int = 2
  """Consecutive outliers needed to confirm a hit (or an anomaly)."""
  hit_window_s: float = 0.05
  """A hit candidate at time t opens the window [t - w, t + w_after]."""
  hit_window_after_s: float | None = None
  """w_after of the hit window (None = hit_window_s). The ball is often lost while it
  touches the racket (merged with it in the mask), so its first observation after the
  hit can come after t + hit_window_s and the hit became an anomaly."""
  hit_normal_margin_m: float = 0.02
  hit_edge_margin_m: float = 0.01
  racket_half_extent_m: tuple[float, float] = (0.0595, 0.055)
  """Half length / half width of the striking face (paddle_blade_collision box)."""
  candidate_substeps: int = 4
  """Times checked for a hit candidate between two frames."""
  max_gap_s: float = 0.10
  """If no observation was accepted for this long, the segment is restarted."""
  post_anomaly_invalid_s: float = 0.05
  """valid = False this long after consecutive outliers outside a hit window."""


@dataclass
class PolicyCfg:
  device: str = "cpu"
  """'cpu' or 'cuda'. Measure both (perception_architecture.md §10.5 D-1)."""
  num_threads: int | None = 1
  """torch.set_num_threads on CPU. None keeps the torch default."""
  velocity_obs: str = "frame_mean"
  """Velocity the policy observes: 'frame_mean' = (q - q_prev_frame) / dt (mean over the last camera frame
  interval; removes the aliased >45 Hz vibration of the real arm), 'raw' = the motor-reported dq."""


@dataclass
class ControlCfg:
  background_frames: int = 90
  """Frames (no ball in view, robot at HOME) used to build the background model."""
  stop_after_lost_s: float = 1.0
  """If the ball state stays invalid this long, the policy stops and the arm is
  brought back to HOME (like an episode reset in simulation)."""
  home_ramp_s: float = 1.0
  motor_ready_timeout_s: float = 60.0

  # Policy gate (safety.PolicyGate): run the policy only on inputs close to the
  # training data. Distances are from the paddle center at the HOME pose.
  start_max_xy_m: float = 0.10
  """Start: the ball is at most this far horizontally (sim spawn: +-6 cm per axis)."""
  start_height_range_m: tuple[float, float] = (0.12, 0.60)
  """Start: the ball is this high above the paddle (sim spawn: 19..29 cm). The lower
  end keeps a late detection (ball first seen just above the paddle, already fast)
  from starting the policy in an "about to hit" state it never started from."""
  start_min_valid_frames: int = 3
  """Start: the ball has been valid for this many consecutive frames of the same
  segment (a one-off false detection cannot start the policy). With 5 frames a ball
  dropped from ~22 cm was already below 15 cm when it became eligible (13:34 run)."""
  start_require_falling: bool = True
  """Start: the ball moves down (a ball still in the hand or tossed up does not count)."""
  start_max_speed_xy_m_s: float = 0.5
  """Start: horizontal ball speed (sim spawn: <= 0.16 m/s per axis)."""
  start_max_joint_err_rad: float | list[float] = 0.10
  """Start: every joint is this close to HOME (sim reset: HOME +- 0.05 rad)."""
  start_max_joint_speed_rad_s: float = 0.2
  """Start: the arm is (almost) at rest (sim reset: zero joint velocity)."""
  stop_xy_m: float = 0.30
  """Stop: a valid ball this far horizontally stops the policy and returns to HOME
  (sim ends the episode at 45 cm). Must be larger than start_max_xy_m."""
  stop_static_speed_m_s: float = 0.3
  stop_static_s: float = 0.15
  """Stop: a valid ball slower than stop_static_speed_m_s for stop_static_s while it is
  more than 5 cm above the HOME paddle is not a ball in flight (a hand, a false
  detection). A real ball is that slow only for ~0.06 s around its apex."""
  predict_max_s: float = 0.15
  """While the policy runs and the ball is briefly invalid (missed detection), the
  policy keeps running every frame on the ball state predicted by the parabola fit,
  for at most this long. The prediction stops at the paddle: once the predicted
  ball would be at/below the paddle surface, the policy holds its last target until
  the ball is seen again (as after a hit in training). 0 = hold on every invalid
  frame (old behavior)."""


@dataclass
class JointMotorCfg:
  name: str
  motor_id: int
  feedback_id: int
  model: str
  """motorbridge Damiao model string: '4340P' or '4310'."""
  direction: int = 1
  """+1 or -1. q_motor = direction * q_joint + offset_rad. MUST be checked on the
  real arm (scripts/check_joints.py) before running a policy."""
  offset_rad: float = 0.0


def _default_joint_motors() -> list[JointMotorCfg]:
  # IDs from the Seeed wiki (CAN ID 0x01..0x06, master/feedback ID 0x11..0x16).
  models = ("4340P", "4340P", "4340P", "4310", "4310", "4310")
  return [
    JointMotorCfg(name=n, motor_id=i + 1, feedback_id=0x11 + i, model=m)
    for i, (n, m) in enumerate(zip(JOINT_NAMES, models))
  ]


@dataclass
class MotorCfg:
  backend: str = "motorbridge"
  """'motorbridge' (real arm), 'sim' (no arm: a MuJoCo arm that moves like the training
  simulation, see robot/sim_bus.py) or 'fake' (no arm: joints follow the target with a
  first-order lag; much faster than the real / simulated arm)."""
  serial_port: str = "/dev/ttyACM0"
  baud: int = 921600
  mode: str = "mit"
  """'mit' (motor-side PD: tau = kp*(q*-q) + kd*(0-dq)) or 'pos_vel' (motor-side
  position/velocity loop). See docs/real_robot_guide.md about the gains."""
  mit_kp: list[float] | None = None
  """Per joint. None = the stiffness of the training environment (params/env.yaml)."""
  mit_kd: list[float] | None = None
  """Per joint. None = the damping of the training environment."""
  mit_kp_max: float = 500.0
  mit_kd_max: float = 5.0
  """Damiao MIT-mode limits (DM-J4340P / DM-J4310 manuals). Gains above them are an
  error, not silently clipped, because the arm would then move differently from the
  simulation."""
  gravity_bias_nm: list[float] | None = None
  """Per joint constant torque [Nm] added to the gravity feed-forward g(q) (MIT mode,
  only with gravity compensation). Corrects the difference between the real weight
  of the arm/paddle and the MJCF, so the arm settles at HOME as in simulation.
  Measured by scripts/calibrate_home_gravity.py (README_real_calib.md). None = 0."""
  pos_vel_vlim: list[float] = field(default_factory=lambda: [5.0, 5.0, 5.0, 3.0, 3.0, 3.0])
  """POS_VEL mode velocity limit per joint [rad/s] (Seeed rebotarm_dm.yaml values)."""
  joints: list[JointMotorCfg] = field(default_factory=_default_joint_motors)
  loop_hz: float = 500.0
  """Motor loop rate. A new command is also sent as soon as it arrives."""
  poll_feedback: bool = False
  """Call Controller.poll_feedback_once() every loop (if feedback does not update)."""
  watchdog_timeout_s: float = 0.05
  """Once the policy has started sending commands, a gap longer than this freezes the
  arm at its current position and stops the run."""
  feedback_timeout_s: float = 0.05
  max_target_step_rad: float = 0.5
  """Safety clamp on the change of the target between two commands."""
  max_joint_speed_rad_s: list[float] | None = None
  """Speed clip per joint [rad/s] on the MEASURED joint speed. A joint above it gets
  its target replaced by its measured angle (only kd damping and gravity
  feed-forward act) until it is below the limit again. None = off. Measure the
  simulated speeds with scripts/measure_sim_joint_speed.py."""
  joint_limit_margin_rad: float = 0.05
  max_target_from_home_rad_all: list[float] | None = None
  """Replaces ``max_target_from_home_rad`` when the checkpoint is an all-joints policy
  (its run directory name has the token 'all', see scripts/run_real.py). A 'wrist'
  checkpoint keeps ``max_target_from_home_rad``. None = no replacement."""
  max_target_from_home_rad: list[float] | None = None
  """Per joint: targets are kept within HOME +- this [rad] (on top of the joint
  limits). Bounds a runaway policy output (e.g. after a false ball detection) to a
  region near HOME. None = joint limits only. Must cover what the policy needs: a
  policy trained with a target clip (params/env.yaml) is unaffected if this is
  wider than that clip."""
  max_target_speed_rad_s: list[float] | None = None
  """Per joint: cap on how fast the target sent to the motors may move [rad/s]. Every
  loop the sent target ramps toward the policy target at most this fast (as in
  training: CameraTriggeredJointPositionActionCfg.max_target_speed_rad_s). The runner
  uses the smaller of this and the checkpoint's training limit. None = no ramp."""
  """Targets are kept this far inside the MJCF joint limits."""
  startup_limit_tolerance_rad: float = 0.2
  """At start, a joint this far outside its limit means the zero/direction is wrong."""
  homing_speed_rad_s: float = 0.3
  home_settle_max_nm: list[float] | None = None
  """Per joint: max extra torque [Nm] used to break static friction when arriving at HOME
  (robot/home_settle.py). 0 = off for that joint. None = off. Real arm only."""
  home_settle_ki: float = 20.0
  """Growth of the extra torque per error [Nm / (rad s)]."""
  home_settle_tol_deg: float = 0.1
  home_settle_timeout_s: float = 8.0
  home_settle_ramp_off_s: float = 0.5
  rest_pose: list[float] | None = None
  """Pose to move to before the motors are disabled at the end. None = HOME."""
  soft_disable_duration_s: float = 2.0
  """MIT mode only: gradually reduce holding gains over this duration before
  disabling the motors. Set 0 only when an immediate torque cut is required."""
  soft_disable_min_gain_scale: float = 0.05
  """Final fraction of MIT kp/kd immediately before disable.  Keep this non-zero
  so the arm releases gradually from the rest pose rather than dropping at once."""
  disable_on_exit: bool = True
  log_max_s: float = 600.0
  log_flush_s: float = 5.0
  """Write motor_log.npz / frame_log.npz every this many seconds during the run
  (in a background thread), so a crash, kill or power cut still leaves the log up to
  the last few seconds. 0 = only at the end."""


@dataclass
class RealRobotCfg:
  camera: CameraCfg = field(default_factory=CameraCfg)
  detector: DetectorCfg = field(default_factory=DetectorCfg)
  localizer: LocalizerCfg = field(default_factory=LocalizerCfg)
  estimator: EstimatorCfg = field(default_factory=EstimatorCfg)
  policy: PolicyCfg = field(default_factory=PolicyCfg)
  control: ControlCfg = field(default_factory=ControlCfg)
  motors: MotorCfg = field(default_factory=MotorCfg)


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
  if data is None:
    data = {}
  fields = {f.name: f for f in dataclasses.fields(cls)}
  unknown = set(data) - set(fields)
  if unknown:
    raise KeyError(f"Unknown key(s) in '{where}': {sorted(unknown)}")
  kwargs: dict[str, Any] = {}
  for name, value in data.items():
    f = fields[name]
    default = (
      f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
    )
    if dataclasses.is_dataclass(default) and isinstance(value, dict):
      kwargs[name] = _build(type(default), value, f"{where}.{name}")
    elif name == "joints" and cls is MotorCfg:
      kwargs[name] = [JointMotorCfg(**j) for j in value]
    elif isinstance(default, tuple) and isinstance(value, list):
      kwargs[name] = tuple(value)
    else:
      kwargs[name] = value
  return cls(**kwargs)


def load_config(path: str | Path | None = None) -> RealRobotCfg:
  """Load the YAML config. ``None`` loads ``configs/real_robot.yaml``."""
  path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
  with open(path, encoding="utf-8") as f:
    data = yaml.safe_load(f) or {}
  return _build(RealRobotCfg, data, "config")


def to_dict(cfg: Any) -> dict[str, Any]:
  """Dataclass -> plain dict (to send to the motor process or save in logs)."""
  return dataclasses.asdict(cfg)


def motor_cfg_from_dict(data: dict[str, Any]) -> MotorCfg:
  data = dict(data)
  data["joints"] = [JointMotorCfg(**j) for j in data["joints"]]
  return MotorCfg(**data)
