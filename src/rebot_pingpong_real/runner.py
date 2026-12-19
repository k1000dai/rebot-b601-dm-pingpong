"""Process 1: camera -> perception -> policy -> joint target (one step per frame).

The policy runs once per 90 Hz camera frame (camera-triggered control), exactly as
modeled in simulation (ball_state_camera + CameraTriggeredJointPositionAction):

  frame arrives
    -> perception: ball pos/vel at the frame's CAPTURE time (no extrapolation)
    -> latest joint state from the motor process -> forward kinematics (paddle)
    -> if the ball state is valid: observation -> policy -> new joint target
       else: keep the previous target (decided: treated like a dropped frame)
    -> write the target to shared memory and wake the motor process

Episodes: the policy starts at the first valid ball state that passes the start
condition of safety.PolicyGate (ball near and above the HOME paddle and falling, arm
at rest at HOME, like a reset in simulation; last action = 0). It stops, and the
target ramps back to HOME, when a valid ball is control.stop_xy_m or farther from the
HOME paddle center, or when the ball stays invalid for control.stop_after_lost_s.
"""

from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import os
import threading
import time
from pathlib import Path

import numpy as np

from rebot_pingpong_real.calibration.extrinsics import Extrinsics
from rebot_pingpong_real.config import RealRobotCfg, now, to_dict
from rebot_pingpong_real.perception.camera import RealSenseCamera
from rebot_pingpong_real.perception.estimator import RacketPose
from rebot_pingpong_real.perception.pipeline import PerceptionPipeline
from rebot_pingpong_real.policy.loader import TrainedPolicy
from rebot_pingpong_real.policy.lost_ball import LostBallRule
from rebot_pingpong_real.policy.observation import ObservationBuilder
from rebot_pingpong_real.robot.kinematics import ArmKinematics
from rebot_pingpong_real.robot.motor_process import MotorProcessArgs, motor_process_main
from rebot_pingpong_real.robot.shared_state import MotorStatus, SharedRobotState
from rebot_pingpong_real.safety import PolicyGate


NO_ARM_BACKENDS = ("fake", "sim")
"""Motor backends without the real arm (run_real.py --no-robot)."""


def sim_arm_params(spec, kp: np.ndarray, kd: np.ndarray) -> dict:
  """backend 'sim': the training-env arm for SimBus (fields of SimArmParams)."""
  if spec.actuator_correction_json:
    print("[runner] WARNING: the checkpoint was trained with an actuator correction "
          f"({spec.actuator_correction_json}); the simulated motors do not reproduce it.")
  return dict(
    kp=kp.tolist(), kd=kd.tolist(),
    effort_limit=spec.effort_limit.tolist(), armature=spec.armature.tolist(),
    frictionloss=spec.frictionloss.tolist(), viscous_damping=spec.viscous_damping.tolist(),
    gravity_compensation=bool(spec.gravity_compensation),
    timestep=float(spec.sim_timestep), integrator=spec.sim_integrator,
  )


def resolve_gains(cfg: RealRobotCfg, policy: TrainedPolicy) -> tuple[np.ndarray, np.ndarray]:
  """Motor gains: the config if set, otherwise the PD gains of the training env."""
  m = cfg.motors
  kp = np.asarray(m.mit_kp, float) if m.mit_kp is not None else policy.spec.stiffness.copy()
  kd = np.asarray(m.mit_kd, float) if m.mit_kd is not None else policy.spec.damping.copy()
  if m.mode == "mit":
    over = (kp > m.mit_kp_max) | (kd > m.mit_kd_max)
    if np.any(over):
      msg = (
        "MIT-mode gains exceed the Damiao limits "
        f"(kp <= {m.mit_kp_max}, kd <= {m.mit_kd_max}) on joints "
        f"{(np.flatnonzero(over) + 1).tolist()}: kp={np.round(kp, 2).tolist()} "
        f"kd={np.round(kd, 2).tolist()}. The arm would not move like the simulation. "
        "Set motors.mit_kp / mit_kd (and retrain with the same gains) or use "
        "motors.mode: pos_vel. See docs/real_robot_guide.md."
      )
      if m.backend in NO_ARM_BACKENDS:
        print(f"[runner] WARNING (ignored with the {m.backend} backend): {msg}")
      else:
        raise ValueError(msg)
  elif policy.spec.gravity_compensation and m.backend not in NO_ARM_BACKENDS:
    raise ValueError(
      "The policy was trained with gravity compensation, which needs the MIT-mode "
      "feed-forward torque: set motors.mode: mit."
    )
  return kp, kd


class _FrameLog:
  def __init__(self):
    self.rows: dict[str, list] = {}

  def add(self, **kw) -> None:
    for k, v in kw.items():
      self.rows.setdefault(k, []).append(v)

  def _snapshot(self) -> dict[str, np.ndarray]:
    return {k: np.asarray(v[:]) for k, v in self.rows.items()}

  @staticmethod
  def _write(path: Path, data: dict[str, np.ndarray]) -> None:
    tmp = f"{path}.tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)

  def save(self, path: Path) -> None:
    th = getattr(self, "_flush_thread", None)
    if th is not None:
      th.join()
    self._write(path, self._snapshot())

  def flush_async(self, path: Path) -> None:
    """Save the rows so far in a background thread (see motors.log_flush_s)."""
    th = getattr(self, "_flush_thread", None)
    if (th is not None and th.is_alive()) or not self.rows:
      return
    n = min(len(v) for v in self.rows.values())  # rows of one frame are added together
    data = {k: np.asarray(v[:n]) for k, v in self.rows.items()}
    self._flush_thread = threading.Thread(target=self._write, args=(path, data), daemon=True)
    self._flush_thread.start()


class RealRobotRunner:
  def __init__(
    self,
    cfg: RealRobotCfg,
    checkpoint: str | Path,
    extrinsics_path: str | Path,
    log_dir: str | Path,
    record_bag: bool = False,
    show: bool = False,
    aux_serial: str | None = None,
    aux_extrinsics_path: str | Path | None = None,
    hold_home: bool = False,
  ):
    self.cfg = cfg
    self.hold_home = hold_home
    """Never start the policy: the arm stays at HOME (camera / perception / logs run as
    usual). For recording ball drops with the paddle at HOME."""
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    self.record_bag = record_bag
    if (aux_serial is None) != (aux_extrinsics_path is None):
      raise ValueError("The second camera needs both its serial and its extrinsics.")
    self.aux_serial = aux_serial
    self.aux_extr = Extrinsics.load(aux_extrinsics_path) if aux_extrinsics_path else None
    self.show = show

    self.policy = TrainedPolicy(checkpoint, cfg.policy.device, cfg.policy.num_threads)
    print(f"[runner] checkpoint {checkpoint} (iteration {self.policy.iteration})")
    print("[runner] training spec " + self.policy.spec.summary())
    if self.policy.is_recurrent:
      print(
        "[runner] recurrent actor: hidden state reset at every policy start. It advances "
        "only on frames where the policy runs (in training it advances every 1/90 s, "
        "dropped frames included); keep control.predict_max_s > 0 so that missed "
        "detections still run the policy on the predicted ball."
      )
    spec = self.policy.spec
    # Frames without a valid ball (policy/lost_ball.py): the rule of the training env
    # (params/env.yaml), or the former predict_max_s rule for older checkpoints.
    self.lost_rule = LostBallRule(
      spec.lost_ball_extrapolate_frames, spec.lost_ball_min_height_m,
      spec.lost_ball_hold_target, legacy_predict_max_s=cfg.control.predict_max_s,
    )
    if self.lost_rule.legacy and cfg.control.predict_max_s > 0:
      print(
        f"[runner] NOTE: this checkpoint was trained holding its target on every frame "
        f"without a valid ball; control.predict_max_s = {cfg.control.predict_max_s} runs it "
        "on predicted balls instead (set 0 to match the training exactly)."
      )
    self.builder = ObservationBuilder(self.policy.spec)
    if self.builder.dim != self.policy.obs_dim:
      raise ValueError(f"Observation size {self.builder.dim} != policy input {self.policy.obs_dim}")
    self.extr = Extrinsics.load(extrinsics_path)
    self.kin = ArmKinematics()
    self.kin_hit = ArmKinematics()  # Separate MjData for the hit-detection queries.
    self.home = self.policy.spec.default_joint_pos.copy()
    home_center = self.kin.paddle(self.home).pos
    self.gate = PolicyGate(cfg.control, home_center, self.home)
    print(f"[runner] HOME paddle center {np.round(home_center, 3).tolist()} m: policy starts "
          f"within {cfg.control.start_max_xy_m * 100:.0f} cm, stops at {cfg.control.stop_xy_m * 100:.0f} cm")
    self.kp, self.kd = resolve_gains(cfg, self.policy)
    # Target speed cap: the smaller of the training limit (params/env.yaml) and the
    # config, applied by the motor process with the time since the previous command
    # (as in training). A policy trained with the cap relies on it.
    spec_cap = self.policy.spec.max_target_speed
    if spec_cap is not None:
      cfg_cap = cfg.motors.max_target_speed_rad_s
      cap = spec_cap if cfg_cap is None else np.minimum(spec_cap, np.asarray(cfg_cap, float))
      cfg.motors.max_target_speed_rad_s = [float(c) if np.isfinite(c) else 1e3 for c in cap]
      print(f"[runner] target speed cap [rad/s]: {cfg.motors.max_target_speed_rad_s}")
    self.shm: SharedRobotState | None = None
    self.proc: mp.Process | None = None

  # ------------------------------------------------------------------ motor process

  def _start_motor_process(self) -> None:
    self.shm = SharedRobotState(create=True)
    ctx = mp.get_context("spawn")
    self.cmd_event = ctx.Event()
    args = MotorProcessArgs(
      shm_name=self.shm.name,
      motor_cfg=to_dict(self.cfg.motors),
      home=self.home.tolist(),
      kp=self.kp.tolist(),
      kd=self.kd.tolist(),
      lower=self.kin.lower.tolist(),
      upper=self.kin.upper.tolist(),
      log_path=str(self.log_dir / "motor_log.npz"),
      # Same feed-forward as the training env (read from the run's env.yaml). Not
      # with the no-arm backends: 'sim' compensates gravity inside its model.
      gravity_compensation=(
        self.policy.spec.gravity_compensation and self.cfg.motors.backend not in NO_ARM_BACKENDS
      ),
      sim_arm=(
        sim_arm_params(self.policy.spec, self.kp, self.kd)
        if self.cfg.motors.backend == "sim" else None
      ),
    )
    self.proc = ctx.Process(target=motor_process_main, args=(args, self.cmd_event), name="motor")
    self.proc.start()

    print("[runner] waiting for the motors (HOMING -> READY)...")
    t_end = time.monotonic() + self.cfg.control.motor_ready_timeout_s
    while time.monotonic() < t_end:
      st = self.shm.status
      if st == MotorStatus.READY:
        print("[runner] motors READY at HOME")
        return
      if st in (MotorStatus.ERROR, MotorStatus.STOPPED) or not self.proc.is_alive():
        raise RuntimeError(f"Motor process failed: {self.shm.error or st.name}")
      time.sleep(0.05)
    raise TimeoutError("Motors did not become READY in time.")

  def _stop_motor_process(self) -> None:
    if self.shm is None:
      return
    self.shm.request_shutdown()
    self.cmd_event.set()
    if self.proc is not None:
      print("[runner] waiting for the motor process to bring the arm to rest...")
      self.proc.join(timeout=60.0)
      if self.proc.is_alive():
        print("[runner] WARNING: motor process did not exit; terminating it")
        self.proc.terminate()
    if self.shm.error:
      print(f"[runner] motor process reported: {self.shm.error}")
    self.shm.close()
    self.shm = None

  # ------------------------------------------------------------------ helpers

  def _racket_pose_at(self, t: float) -> RacketPose | None:
    """Paddle pose at host time t, from the joint-state history (for hit detection)."""
    ts, qs = self.shm.joint_history(512)
    if len(ts) < 2 or t < ts[0] - 0.02 or t > ts[-1] + 0.05:
      return None
    q = np.array([np.interp(t, ts, qs[:, j]) for j in range(qs.shape[1])])
    p = self.kin_hit.paddle(q)
    return RacketPose(center=p.pos, R=p.R)

  def _write(self, target: np.ndarray, frame) -> int:
    n = self.shm.write_command(target, now(), frame.t_capture, frame.frame_number)
    self.cmd_event.set()
    return n

  # ------------------------------------------------------------------ main

  def run(self) -> None:
    cfg = self.cfg
    (self.log_dir / "config.json").write_text(json.dumps(to_dict(cfg), indent=2, default=str))
    (self.log_dir / "training_spec.txt").write_text(self.policy.spec.summary())
    # The extrinsics used for this run: replays (test_ball_detection.py) must use the
    # same T_world_cam, and configs/extrinsics.yaml may be recalibrated later.
    self.extr.save(self.log_dir / "extrinsics.yaml")
    if self.aux_extr is not None:
      self.aux_extr.save(self.log_dir / "extrinsics_aux.yaml")
    flog = _FrameLog()
    last_flush = now()
    cam = RealSenseCamera(cfg.camera, record_path=self.log_dir / "camera.db3" if self.record_bag else None)
    renderer = None
    aux = None
    if self.aux_serial is not None:
      from rebot_pingpong_real.perception.aux_camera import AuxCamera

      aux = AuxCamera(cfg, self.aux_serial, self.aux_extr,
                      record_path=self.log_dir / "camera_aux.db3" if self.record_bag else None)
    try:
      self._start_motor_process()
      cam.start()
      if aux is not None:
        aux.start()
        print(f"[runner] second camera {self.aux_serial} started")
      pipe = PerceptionPipeline(cfg, cam.intrinsics, self.extr, self._racket_pose_at)
      if self.show:
        from rebot_pingpong_real.perception.visualize import OverlayRenderer

        renderer = OverlayRenderer(cfg.detector.min_range_m, 2.0)
        pipe.detector.debug_masks = True

      input("\n[runner] Remove the ball from the camera view, then press Enter (background)...")
      bg_frames = cam.read_many(cfg.control.background_frames)
      pipe.build_background(bg_frames)
      if aux is not None:
        aux.build_background(cfg.control.background_frames)
      # Warm-up: the first OpenCV / numpy / MuJoCo calls are much slower than the
      # later ones (tens of ms), which would trip the motor watchdog at the first ball.
      pipe.warmup(bg_frames)
      js = self.shm.latest_joint_state()
      for _ in range(30):
        p = self.kin.paddle(js[1], js[2])
        self._racket_pose_at(js[0])
        dummy = pipe.estimator.update(0.0, None)  # an invalid BallState
        dummy.pos, dummy.vel = p.pos + 0.2, np.zeros(3)
        self.policy(self.builder.build(js[1], js[2], p, dummy, np.zeros(len(self.home)), 0))
      self.policy.reset()  # recurrent actor: forget the warm-up inputs
      pipe.estimator.reset()
      print("[runner] background ready.")
      if aux is not None:
        aux.start_thread()
      if self.hold_home:
        input("[runner] HOLD-HOME: the policy never starts, the arm stays at HOME. "
              "Press Enter to begin. Ctrl+C to stop.\n")
      else:
        input("[runner] Press Enter to arm. The policy starts when a ball is seen. Ctrl+C to stop.\n")
      if aux is not None:
        aux.clear()

      target = self.home.copy()
      last_action = np.zeros(len(self.home))
      active = False
      lost_since: float | None = None
      lost_frames = 0
      ball_mode = ""
      ramp: tuple[np.ndarray, float] | None = None
      last_gate_msg, last_gate_print = "", 0.0
      self._vel_prev = None
      n_frames = 0
      while True:
        frame = cam.read()
        if not self.proc.is_alive():
          raise RuntimeError("Motor process died.")
        st_motor = self.shm.status
        if st_motor in (MotorStatus.HOLD, MotorStatus.ERROR, MotorStatus.STOPPED):
          raise RuntimeError(f"Motor process is {st_motor.name}: {self.shm.error}")
        if frame is None:
          print("[runner] WARNING: camera timeout")
          continue
        n_frames += 1

        # Second camera: its observations up to this frame's capture time go into the
        # estimator first, in time order (older than the last update are dropped).
        n_aux, aux_pos = 0, np.full(3, np.nan)
        if aux is not None:
          for o in aux.take_until(frame.t_capture):
            t_last = pipe.estimator._last_frame_t
            if t_last is not None and o.t <= t_last:
              continue
            pipe.estimator.update(o.t, o)
            n_aux, aux_pos = n_aux + 1, o.p_world

        res = pipe.process(frame)
        t_perc = now()
        js = self.shm.latest_joint_state()
        t_js, q, dq, _ = js
        # Velocity the POLICY observes (joint_vel, paddle_lin_vel). The motor-reported dq sampled at one instant
        # aliases the arm's >45 Hz vibration into the 90 Hz observation and makes the policy flip joint4's
        # target every frame (docs/j4_oscillation_investigation_20261219.md). 'frame_mean' = mean velocity
        # over the time since the previous frame, which is what the smooth simulated dq corresponds to.
        dq_obs = dq
        if cfg.policy.velocity_obs == "frame_mean":
          if self._vel_prev is not None and 0.004 < t_js - self._vel_prev[0] < 0.05:
            dq_obs = (q - self._vel_prev[1]) / (t_js - self._vel_prev[0])
          self._vel_prev = (t_js, q.copy())
        paddle = self.kin.paddle(q, dq_obs)
        ball = res.state
        t_inf_ms = np.nan
        ran_policy = False

        # Policy gate (safety.py): start only on sim-like inputs, stop on a far ball.
        self.gate.observe(ball, frame.t_capture)
        gate_msg = ""
        if self.hold_home:
          gate_msg = "hold_home"
        elif active:
          stop = self.gate.stop_reason(ball)
          if stop is not None:
            active, ramp, lost_since = False, (target.copy(), now()), None
            gate_msg = stop
            print(f"[runner] policy OFF ({stop}): returning to HOME")
        elif ball.valid:
          why = "returning to HOME" if ramp is not None else self.gate.start_reason(ball, q, dq)
          if why is None:
            active, last_action = True, np.zeros_like(last_action)
            # New episode: a recurrent actor starts from a zero hidden state, as in
            # training (every episode starts at HOME with last action 0).
            self.policy.reset()
            self.lost_rule.reset()
            print(f"[runner] ball in start zone: policy ON (segment {ball.segment_id})")
          else:
            gate_msg = why
            t_now = time.monotonic()
            if why != last_gate_msg and t_now - last_gate_print > 0.5:
              print(f"[runner] waiting to start: {why}")
              last_gate_msg, last_gate_print = why, t_now

        predicted = False
        run_now = False
        ball_mode = ""
        if active:
          # Frames without a valid ball state follow the training env's rule
          # (policy/lost_ball.py): extrapolate the fit for a few frames while the ball
          # is above the paddle, then hold the target (or run on the frozen state).
          lb = self.lost_rule.step(
            ball.valid, ball.pos, ball.vel, frame.t_capture, float(paddle.pos[2]),
            pipe.estimator.predict,
          )
          lost_frames, ball_mode = lb.lost_frames, lb.mode
          run_now = lb.run_policy
          if run_now and not ball.valid:
            ball = dataclasses.replace(ball, pos=np.asarray(lb.pos), vel=np.asarray(lb.vel))
            predicted = True
          if ball.valid:
            lost_since = None
        if active and run_now:
          obs = self.builder.build(q, dq_obs, paddle, ball, last_action, lost_frames)
          t0 = time.perf_counter()
          action = self.policy(obs)
          t_inf_ms = (time.perf_counter() - t0) * 1e3
          last_action = action
          target = self.policy.action_to_target(action)
          ran_policy = True
        if active and not ball.valid:
          # Whatever the lost-ball mode (hold / extrapolated / frozen), stop after
          # stop_after_lost_s without a valid ball state.
          lost_since = lost_since if lost_since is not None else frame.t_capture
          if frame.t_capture - lost_since > cfg.control.stop_after_lost_s:
            active, ramp = False, (target.copy(), now())
            print("[runner] ball lost: policy OFF, returning to HOME")
        if ramp is not None:
          s = min(1.0, (now() - ramp[1]) / cfg.control.home_ramp_s)
          target = ramp[0] + s * (self.home - ramp[0])
          if s >= 1.0:
            ramp = None

        cmd_no = self._write(target, frame)
        t_cmd = now()

        flog.add(
          frame_number=frame.frame_number, skipped_before=frame.skipped_before,
          t_capture=frame.t_capture, t_received=frame.t_received, t_perception=t_perc,
          t_command=t_cmd, command_number=cmd_no,
          detected=ball.detected, valid=ball.valid, segment=ball.segment_id,
          hit=ball.hit_event, anomaly=ball.anomaly_event, active=active, ran_policy=ran_policy, predicted=predicted,
          lost_frames=lost_frames, ball_mode=ball_mode,
          gate=gate_msg, ball_home_xy=self.gate.xy_dist(ball),
          ball_pos=ball.pos, ball_vel=ball.vel, q=q, dq=dq, paddle_pos=paddle.pos,
          main_obs=res.observation.p_world if res.observation is not None else np.full(3, np.nan),
          aux_n=n_aux, aux_pos=aux_pos,
          action=last_action, target=target,
          t_detect_ms=res.timings_ms["detect"], t_localize_ms=res.timings_ms["localize"],
          t_estimate_ms=res.timings_ms["estimate"], t_inference_ms=t_inf_ms,
        )

        flush_s = cfg.motors.log_flush_s
        if flush_s > 0 and t_cmd - last_flush > flush_s:
          flog.flush_async(self.log_dir / "frame_log.npz")
          last_flush = t_cmd

        if renderer is not None and n_frames % 3 == 0:
          import cv2

          cv2.imshow("run_real", renderer.render(res, pipe.detector.debug))
          if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    except KeyboardInterrupt:
      print("\n[runner] Ctrl+C")
    finally:
      self._stop_motor_process()
      cam.stop()
      if aux is not None:
        aux.stop()
        print(f"[runner] second camera: {aux.n_frames} frames, ball detected in "
              f"{aux.n_detected}, 3D observations {aux.n_obs}")
      if flog.rows:
        flog.save(self.log_dir / "frame_log.npz")
      print(f"[runner] logs in {self.log_dir}")
