"""Process 2: motor communication, safety and joint-state publishing.

State machine (SharedRobotState.status):

  STARTING ─> HOMING ─> READY ─> RUNNING ─> SHUTTING_DOWN ─> STOPPED
                 (min-jerk   (hold   (follow      (min-jerk to rest_pose,
                  to HOME)    HOME)   commands)    then disable motors)
                                        │
                                        └─> HOLD   watchdog: no command for
                                                   watchdog_timeout_s -> freeze at
                                                   the measured position
  any state ─> ERROR  (fault code, stale feedback, exception): hold the last target
                      and wait for the shutdown request

Joint speed brake (every loop, every state): a joint whose measured speed is above
motors.max_joint_speed_rad_s gets its target replaced by its measured angle, so the
PD stops pushing and only the damping (kd * (0 - dq)) and the gravity feed-forward
act on it. It is released as soon as the joint is below the limit again, so it acts
as a speed clip, not as a stop.

Loop: wake up when process 1 signals a new command (so it reaches the motors right
away), or every 1/loop_hz to keep the feedback flowing. Each loop:
read command -> safety checks -> send target -> read feedback -> publish state.

This module must stay light to import (no torch / mujoco / mjlab): it runs in its own
process and should start in well under a second.
"""

from __future__ import annotations

import os
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rebot_pingpong_real.config import motor_cfg_from_dict, now
from rebot_pingpong_real.robot.motor_bus import (
  DAMIAO_FAULT_MIN_STATUS,
  FakeBus,
  MotorbridgeBus,
  MotorBus,
)
from rebot_pingpong_real.robot.shared_state import MotorStatus, SharedRobotState


@dataclass
class MotorProcessArgs:
  """Everything the motor process needs, as picklable plain data."""

  shm_name: str
  motor_cfg: dict[str, Any]
  home: list[float]
  kp: list[float]
  kd: list[float]
  lower: list[float]
  """Joint limits from the MJCF [rad]."""
  upper: list[float]
  log_path: str | None
  gravity_compensation: bool = False
  """Add the arm's gravity torque g(q) as MIT feed-forward (as in training)."""
  sim_arm: dict[str, Any] | None = None
  """backend 'sim' only: the training-env arm (fields of sim_bus.SimArmParams)."""


class _MinJerk:
  def __init__(self, q0: np.ndarray, q1: np.ndarray, speed: float, t0: float):
    self.q0, self.q1, self.t0 = q0.copy(), q1.copy(), t0
    self.T = max(1.0, float(np.max(np.abs(q1 - q0))) / max(speed, 1e-3))

  def __call__(self, t: float) -> tuple[np.ndarray, bool]:
    s = min(max((t - self.t0) / self.T, 0.0), 1.0)
    a = 10 * s**3 - 15 * s**4 + 6 * s**5
    return self.q0 + a * (self.q1 - self.q0), s >= 1.0


class _Log:
  def __init__(self, n: int):
    self.n = n
    self.k = 0
    self.t = np.zeros(n)
    self.q = np.zeros((n, 6))
    self.dq = np.zeros((n, 6))
    self.tau = np.zeros((n, 6))
    self.target = np.zeros((n, 6))
    self.age = np.zeros(n)
    self.status = np.zeros(n, np.int8)
    self.braked = np.zeros((n, 6), bool)
    self.dispatch: list[tuple[int, int, float, float, float]] = []

  def add(self, t, q, dq, tau, target, age, status, braked) -> None:
    if self.k >= self.n:
      return
    k = self.k
    self.t[k], self.q[k], self.dq[k], self.tau[k] = t, q, dq, tau
    self.target[k], self.age[k], self.status[k] = target, age, int(status)
    self.braked[k] = braked
    self.k += 1

  def _snapshot(self) -> dict[str, np.ndarray]:
    k = self.k
    return dict(
      t=self.t[:k].copy(), q=self.q[:k].copy(), dq=self.dq[:k].copy(),
      tau=self.tau[:k].copy(), target=self.target[:k].copy(),
      feedback_age=self.age[:k].copy(), status=self.status[:k].copy(),
      # True where the speed brake replaced that joint's target by its angle
      # (the motor got q instead of target in that loop).
      braked=self.braked[:k].copy(),
      # One row per command that reached the motors:
      # command number, frame number, t_capture, t_written (proc 1), t_dispatched.
      dispatch=np.array(self.dispatch, dtype=np.float64).reshape(-1, 5),
    )

  @staticmethod
  def _write(path: str, data: dict[str, np.ndarray]) -> None:
    # Write to a temporary file and rename, so a kill during the write never leaves
    # a broken log (the previous flush stays readable).
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)

  def save(self, path: str) -> None:
    self._write(path, self._snapshot())

  def flush_async(self, path: str) -> threading.Thread | None:
    """Save a copy of the log so far in a background thread (non-blocking for the
    motor loop: only the copy is done here). Skipped while a previous one runs."""
    busy = getattr(self, "_flush_thread", None)
    if busy is not None and busy.is_alive():
      return None
    th = threading.Thread(target=self._write, args=(path, self._snapshot()), daemon=True)
    th.start()
    self._flush_thread = th
    return th


class MotorProcess:
  def __init__(self, args: MotorProcessArgs, cmd_event):
    self.a = args
    self.cfg = motor_cfg_from_dict(args.motor_cfg)
    self.cmd_event = cmd_event
    self.home = np.asarray(args.home, float)
    self.lo = np.asarray(args.lower, float) + self.cfg.joint_limit_margin_rad
    self.hi = np.asarray(args.upper, float) - self.cfg.joint_limit_margin_rad
    self.cmd_lo, self.cmd_hi = self.lo, self.hi
    if self.cfg.max_target_from_home_rad is not None:
      r = np.asarray(self.cfg.max_target_from_home_rad, float)
      # Only for policy commands (_safe). Startup, homing, hold and shutdown use the
      # joint limits: clipping the start pose into this range made the initial target
      # jump from the folded pose to the range edge (shoulder/elbow ~5 rad/s at start).
      self.cmd_lo = np.maximum(self.lo, self.home - r)
      self.cmd_hi = np.minimum(self.hi, self.home + r)
    self.max_speed = (
      None if self.cfg.max_target_speed_rad_s is None
      else np.asarray(self.cfg.max_target_speed_rad_s, float)
    )
    self.rest = np.asarray(self.cfg.rest_pose, float) if self.cfg.rest_pose else self.home
    self.period = 1.0 / self.cfg.loop_hz
    self.shm = SharedRobotState(args.shm_name)
    self.log = _Log(int(self.cfg.loop_hz * self.cfg.log_max_s))
    self.bus: MotorBus | None = None
    self.enabled = False
    self.status = MotorStatus.STARTING
    self.target = self.home.copy()
    self.q = self.home.copy()
    self.dq = np.zeros(6)
    self.n_step_clamped = 0
    self.n_ramp_limited = 0
    self.goal = self.home.copy()
    self.max_joint_speed = (
      None if self.cfg.max_joint_speed_rad_s is None
      else np.asarray(self.cfg.max_joint_speed_rad_s, float)
    )
    mjs = self.max_joint_speed
    if mjs is not None and (mjs.shape != (6,) or np.any(mjs <= 0)):
      raise ValueError(f"max_joint_speed_rad_s must be 6 positive values: {mjs}")
    self.braked = np.zeros(6, bool)
    self.n_brake_loops = np.zeros(6, int)
    self.peak_speed = np.zeros(6)
    self._parent_pid = os.getppid()
    self.settle_tau: np.ndarray | None = None
    self.gravity = None
    if args.gravity_compensation:
      if self.cfg.mode != "mit":
        raise ValueError("gravity_compensation needs motors.mode = 'mit'")
      from rebot_pingpong_real.robot.gravity import GravityModel  # imports mujoco

      self.gravity = GravityModel()
      bias = self.cfg.gravity_bias_nm
      self.gravity_bias = np.zeros(6) if bias is None else np.asarray(bias, float)
      if self.gravity_bias.shape != (6,):
        raise ValueError(f"gravity_bias_nm must have 6 values: {bias}")
      if np.any(self.gravity_bias):
        print(f"[motor] gravity bias [Nm]: {self.gravity_bias.tolist()}", flush=True)

  # ------------------------------------------------------------------ helpers

  def _set_status(self, s: MotorStatus) -> None:
    if s != self.status:
      print(f"[motor] {self.status.name} -> {s.name}", flush=True)
    self.status = s
    self.shm.set_status(s, now())

  def _fail(self, msg: str) -> None:
    print(f"[motor] ERROR: {msg}", flush=True)
    self.shm.set_error(msg)
    self._set_status(MotorStatus.ERROR)

  def _parent_alive(self) -> bool:
    """Process 1 still exists. When a parent dies, the child is re-parented, so its
    parent PID changes. (A heartbeat from a thread of process 1 is NOT used: long
    numpy calls there can hold the GIL for seconds and fake a death.) A process 1
    that hangs is caught by the command watchdog instead."""
    alive = os.getppid() == self._parent_pid
    if not alive:
      print("[motor] process 1 is gone", flush=True)
    return alive

  def _should_stop(self) -> bool:
    if self.shm.shutdown_requested:
      print("[motor] shutdown requested by process 1", flush=True)
      return True
    return not self._parent_alive()

  def _safe(self, target: np.ndarray) -> np.ndarray:
    """Joint limits / HOME range and the cap on how far one command may move the goal."""
    t = np.clip(target, self.cmd_lo, self.cmd_hi)
    cap = np.full(6, self.cfg.max_target_step_rad)
    step = np.clip(t - self.goal, -cap, cap)
    if np.any(np.abs(step - (t - self.goal)) > 1e-9):
      self.n_step_clamped += 1
    return self.goal + step

  def _ramp(self, dt: float) -> None:
    """Move the sent target toward the policy goal at <= max_target_speed_rad_s
    (every loop, as the training env does every physics substep)."""
    if self.max_speed is None:
      self.target = self.goal.copy()
      return
    cap = self.max_speed * min(max(dt, 0.0), 0.01)
    d = self.goal - self.target
    if np.any(np.abs(d) > cap + 1e-12):
      self.n_ramp_limited += 1
    self.target = self.target + np.clip(d, -cap, cap)

  def _brake(self, target: np.ndarray) -> np.ndarray:
    """Speed clip: joints faster than the limit get target = measured angle."""
    if self.max_joint_speed is None:
      self.braked[:] = False
      return target
    self.braked = np.abs(self.dq) > self.max_joint_speed
    if not np.any(self.braked):
      return target
    self.n_brake_loops += self.braked
    return np.where(self.braked, self.q, target)

  def _send(self, target: np.ndarray) -> None:
    # g(q) at the latest measured angles (one loop old, like the simulated
    # gravcomp that uses the current state).
    tau_ff = None if self.gravity is None else self.gravity(self.q) + self.gravity_bias
    if self.settle_tau is not None:
      tau_ff = self.settle_tau if tau_ff is None else tau_ff + self.settle_tau
    self.bus.send(self._brake(target), tau_ff)

  def _io(self, t_loop: float) -> bool:
    """Send the target, read and publish feedback. False if feedback is bad."""
    self._send(self.target)
    fb = self.bus.read()
    t = now()
    if fb is None:
      self._fail("no feedback from some motor")
      return False
    age = float(np.max(fb.age_s))
    self.q, self.dq = fb.q, fb.dq
    self.peak_speed = np.maximum(self.peak_speed, np.abs(fb.dq))
    self.shm.write_joint_state(t - age, fb.q, fb.dq, fb.tau)
    self.log.add(t, fb.q, fb.dq, fb.tau, self.target, age, self.status, self.braked)
    if self.status not in (MotorStatus.ERROR,):
      if age > self.cfg.feedback_timeout_s:
        self._fail(f"stale feedback ({age * 1000:.0f} ms)")
        return False
      faults = fb.status >= DAMIAO_FAULT_MIN_STATUS
      if isinstance(self.bus, MotorbridgeBus) and np.any(faults):
        self._fail(f"motor fault status {fb.status.tolist()}")
        return False
    return True

  def _sleep_until_next(self, t_loop: float) -> None:
    timeout = max(0.0, t_loop + self.period - now())
    if self.cmd_event.wait(timeout):
      self.cmd_event.clear()

  def _run_trajectory(self, goal: np.ndarray, stop_on_shutdown: bool) -> bool:
    # Start from the target being held, not the measured angle: under gravity / load
    # the measured angle sags below the target, and restarting from it suddenly
    # drops the holding torque (seen at shutdown: shoulder fell 9 deg in 0.4 s).
    # At startup the held target is the measured start pose, so this is the same.
    traj = _MinJerk(self.target, goal, self.cfg.homing_speed_rad_s, now())
    while True:
      t = now()
      self.target, done = traj(t)
      if not self._io(t):
        return False
      if done:
        return True
      if stop_on_shutdown and (self._should_stop()):
        return False
      self._sleep_until_next(t)

  def _settle_at_home(self) -> bool:
    """Real arm only: break the static friction of joints that stopped short of HOME."""
    c = self.cfg
    if c.home_settle_max_nm is None or not isinstance(self.bus, MotorbridgeBus):
      return True
    from rebot_pingpong_real.robot.home_settle import HomeSettler

    st = HomeSettler(c.home_settle_max_nm, c.home_settle_ki, np.radians(c.home_settle_tol_deg),
                     c.home_settle_timeout_s, c.home_settle_ramp_off_s)
    if not st.enabled:
      return True
    err0 = np.degrees(self.target - self.q)
    print(f"[motor] settling at HOME (friction breakaway); error [deg] {np.round(err0, 2).tolist()}", flush=True)
    self.settle_tau = np.zeros(6)
    t_prev = now()
    try:
      while not st.finished:
        t = now()
        self.settle_tau = st.update(self.q, self.target, t - t_prev)
        t_prev = t
        if not self._io(t):
          return False
        if self._should_stop():
          return False
        self._sleep_until_next(t)
    finally:
      self.settle_tau = None
    print(f"[motor] settled; error [deg] {np.round(np.degrees(self.target - self.q), 2).tolist()}", flush=True)
    return True

  def _soft_disable(self) -> None:
    """Release MIT holding torque gradually after reaching the rest pose."""
    assert self.bus is not None
    cfg = self.cfg
    if cfg.mode != "mit" or cfg.soft_disable_duration_s <= 0.0:
      self.bus.disable()
      return
    n = max(2, int(cfg.soft_disable_duration_s * cfg.loop_hz))
    scales = np.linspace(1.0, cfg.soft_disable_min_gain_scale, n)
    print(
      f"[motor] soft release over {cfg.soft_disable_duration_s:.1f}s "
      f"to {cfg.soft_disable_min_gain_scale:.0%} MIT gains",
      flush=True,
    )
    try:
      for scale in scales:
        self.bus.set_mit_gain_scale(float(scale))
        t = now()
        self._send(self.rest)
        fb = self.bus.read()
        if fb is not None:
          self.q, self.dq = fb.q, fb.dq
          self.shm.write_joint_state(t, fb.q, fb.dq, fb.tau)
        self._sleep_until_next(t)
    finally:
      self.bus.set_mit_gain_scale(1.0)
      self.bus.disable()

  # ------------------------------------------------------------------ main

  def run(self) -> None:
    try:
      self._startup()
      if self.status == MotorStatus.READY:
        self._main_loop()
    except Exception:
      self._fail("exception in motor process:\n" + traceback.format_exc())
      self._hold_until_shutdown()
    finally:
      try:
        self._shutdown()
      except Exception:
        print("[motor] exception during shutdown:\n" + traceback.format_exc(), flush=True)
      if self.bus is not None:
        self.bus.close()
      if self.a.log_path:
        busy = getattr(self.log, "_flush_thread", None)
        if busy is not None:
          busy.join()
        self.log.save(self.a.log_path)
        print(f"[motor] log saved: {self.a.log_path}", flush=True)
      self.shm.close()

  def _startup(self) -> None:
    cfg = self.cfg
    self._set_status(MotorStatus.STARTING)
    if cfg.backend == "fake":
      self.bus = FakeBus(self.home + 0.05)
    elif cfg.backend == "sim":
      from rebot_pingpong_real.robot.sim_bus import SimArmParams, SimBus  # imports mujoco

      if self.a.sim_arm is None:
        raise ValueError("backend 'sim' needs MotorProcessArgs.sim_arm")
      self.bus = SimBus(SimArmParams(**self.a.sim_arm), self.home + 0.05)
    elif cfg.backend == "motorbridge":
      self.bus = MotorbridgeBus(cfg, np.asarray(self.a.kp), np.asarray(self.a.kd))
    else:
      raise ValueError(f"Unknown motor backend '{cfg.backend}'")
    self.bus.open()

    fb = self.bus.wait_feedback(1.0)
    q0 = fb.q
    tol = cfg.startup_limit_tolerance_rad
    lo, hi = np.asarray(self.a.lower) - tol, np.asarray(self.a.upper) + tol
    bad = (q0 < lo) | (q0 > hi)
    if np.any(bad):
      raise RuntimeError(
        f"Joint angles at start are outside the limits: q={np.round(q0, 3).tolist()} "
        f"(joints {np.flatnonzero(bad) + 1}). The zero position or direction is probably "
        "wrong: check with scripts/check_joints.py. Motors were NOT enabled."
      )
    self.q = q0.copy()
    self.target = np.clip(q0, self.lo, self.hi)
    self.bus.enable()
    self.enabled = True
    self._set_status(MotorStatus.HOMING)
    if not self._run_trajectory(self.home, stop_on_shutdown=True):
      return
    if not self._settle_at_home():
      return
    self._set_status(MotorStatus.READY)

  def _main_loop(self) -> None:
    cfg = self.cfg
    last_number = 0
    last_cmd_t = now()
    last_flush_t = last_loop_t = last_cmd_t
    self.goal = self.target.copy()
    while True:
      t = now()
      if self._should_stop():
        return
      dispatched: tuple | None = None
      cmd = self.shm.read_command()
      if cmd is not None and cmd[0] != last_number:
        number, t_written, t_capture, frame_number, target = cmd
        last_number, last_cmd_t = number, t
        if self.status == MotorStatus.READY:
          self._set_status(MotorStatus.RUNNING)
        if self.status == MotorStatus.RUNNING:
          self.goal = self._safe(target)
          dispatched = (number, frame_number, t_capture, t_written)
      if self.status == MotorStatus.RUNNING:
        self._ramp(t - last_loop_t)
      last_loop_t = t
      if self.status == MotorStatus.RUNNING and t - last_cmd_t > cfg.watchdog_timeout_s:
        self.target = np.clip(self.q, self.lo, self.hi)
        self.goal = self.target.copy()
        self.shm.set_error(f"watchdog: no command for {(t - last_cmd_t) * 1000:.0f} ms")
        self._set_status(MotorStatus.HOLD)
      if not self._io(t):
        self._hold_until_shutdown()
        return
      if dispatched is not None:
        t_sent = now()
        self.shm.set_dispatched(dispatched[0], t_sent)
        self.log.dispatch.append((*dispatched, t_sent))
      if self.a.log_path and cfg.log_flush_s > 0 and t - last_flush_t > cfg.log_flush_s:
        self.log.flush_async(self.a.log_path)
        last_flush_t = t
      self._sleep_until_next(t)

  def _hold_until_shutdown(self) -> None:
    """After an error: keep sending the last target until process 1 asks to stop."""
    if self.bus is None:
      return
    while not self.shm.shutdown_requested and self._parent_alive():
      t = now()
      try:
        self._send(self.target)
        fb = self.bus.read()
        if fb is not None:
          self.q, self.dq = fb.q, fb.dq
          self.shm.write_joint_state(t, fb.q, fb.dq, fb.tau)
      except Exception:
        pass
      self._sleep_until_next(t)

  def _shutdown(self) -> None:
    if self.bus is None or not self.enabled:
      return  # Motors were never enabled: nothing to bring back.
    self._set_status(MotorStatus.SHUTTING_DOWN)
    if self.n_step_clamped:
      print(f"[motor] target step was clamped {self.n_step_clamped} times", flush=True)
    if self.n_ramp_limited:
      print(f"[motor] target speed cap was active in {self.n_ramp_limited} loops", flush=True)
    print(f"[motor] peak joint speed [rad/s]: {np.round(self.peak_speed, 2).tolist()}", flush=True)
    if self.max_joint_speed is not None:
      ms = self.n_brake_loops / self.cfg.loop_hz * 1e3
      print(
        f"[motor] speed brake (limit {self.max_joint_speed.tolist()} rad/s) was on for "
        f"{np.round(ms, 1).tolist()} ms per joint",
        flush=True,
      )
    try:
      ok = self._run_trajectory(self.rest, stop_on_shutdown=False)
    except Exception:
      ok = False
    if not ok:
      print("[motor] could not reach the rest pose", flush=True)
    if self.cfg.disable_on_exit:
      self._soft_disable()
      print("[motor] motors disabled", flush=True)
    self._set_status(MotorStatus.STOPPED)


def motor_process_main(args: MotorProcessArgs, cmd_event) -> None:
  """Entry point of process 2 (multiprocessing 'spawn' target)."""
  MotorProcess(args, cmd_event).run()
