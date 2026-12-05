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

Loop: wake up when process 1 signals a new command (so it reaches the motors right
away), or every 1/loop_hz to keep the feedback flowing. Each loop:
read command -> safety checks -> send target -> read feedback -> publish state.

This module must stay light to import (no torch / mujoco / mjlab): it runs in its own
process and should start in well under a second.
"""

from __future__ import annotations

import os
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
    self.dispatch: list[tuple[int, int, float, float, float]] = []

  def add(self, t, q, dq, tau, target, age, status) -> None:
    if self.k >= self.n:
      return
    k = self.k
    self.t[k], self.q[k], self.dq[k], self.tau[k] = t, q, dq, tau
    self.target[k], self.age[k], self.status[k] = target, age, int(status)
    self.k += 1

  def save(self, path: str) -> None:
    k = self.k
    d = np.array(self.dispatch, dtype=np.float64).reshape(-1, 5)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
      path,
      t=self.t[:k], q=self.q[:k], dq=self.dq[:k], tau=self.tau[:k],
      target=self.target[:k], feedback_age=self.age[:k], status=self.status[:k],
      # One row per command that reached the motors:
      # command number, frame number, t_capture, t_written (proc 1), t_dispatched.
      dispatch=d,
    )


class MotorProcess:
  def __init__(self, args: MotorProcessArgs, cmd_event):
    self.a = args
    self.cfg = motor_cfg_from_dict(args.motor_cfg)
    self.cmd_event = cmd_event
    self.home = np.asarray(args.home, float)
    self.lo = np.asarray(args.lower, float) + self.cfg.joint_limit_margin_rad
    self.hi = np.asarray(args.upper, float) - self.cfg.joint_limit_margin_rad
    self.rest = np.asarray(self.cfg.rest_pose, float) if self.cfg.rest_pose else self.home
    self.period = 1.0 / self.cfg.loop_hz
    self.shm = SharedRobotState(args.shm_name)
    self.log = _Log(int(self.cfg.loop_hz * self.cfg.log_max_s))
    self.bus: MotorBus | None = None
    self.enabled = False
    self.status = MotorStatus.STARTING
    self.target = self.home.copy()
    self.q = self.home.copy()
    self.n_step_clamped = 0
    self._parent_pid = os.getppid()
    self.gravity = None
    if args.gravity_compensation:
      if self.cfg.mode != "mit":
        raise ValueError("gravity_compensation needs motors.mode = 'mit'")
      from rebot_pingpong_real.robot.gravity import GravityModel  # imports mujoco

      self.gravity = GravityModel()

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
    """Joint limits and a cap on how far one command may move the target."""
    t = np.clip(target, self.lo, self.hi)
    step = np.clip(t - self.target, -self.cfg.max_target_step_rad, self.cfg.max_target_step_rad)
    if np.any(np.abs(step - (t - self.target)) > 1e-9):
      self.n_step_clamped += 1
    return self.target + step

  def _send(self, target: np.ndarray) -> None:
    # g(q) at the latest measured angles (one loop old, like the simulated
    # gravcomp that uses the current state).
    tau_ff = None if self.gravity is None else self.gravity(self.q)
    self.bus.send(target, tau_ff)

  def _io(self, t_loop: float) -> bool:
    """Send the target, read and publish feedback. False if feedback is bad."""
    self._send(self.target)
    fb = self.bus.read()
    t = now()
    if fb is None:
      self._fail("no feedback from some motor")
      return False
    age = float(np.max(fb.age_s))
    self.q = fb.q
    self.shm.write_joint_state(t - age, fb.q, fb.dq, fb.tau)
    self.log.add(t, fb.q, fb.dq, fb.tau, self.target, age, self.status)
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
    traj = _MinJerk(self.q, goal, self.cfg.homing_speed_rad_s, now())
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
          self.q = fb.q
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
        self.log.save(self.a.log_path)
        print(f"[motor] log saved: {self.a.log_path}", flush=True)
      self.shm.close()

  def _startup(self) -> None:
    cfg = self.cfg
    self._set_status(MotorStatus.STARTING)
    if cfg.backend == "fake":
      self.bus = FakeBus(self.home + 0.05)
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
    self._set_status(MotorStatus.READY)

  def _main_loop(self) -> None:
    cfg = self.cfg
    last_number = 0
    last_cmd_t = now()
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
          self.target = self._safe(target)
          dispatched = (number, frame_number, t_capture, t_written)
      if self.status == MotorStatus.RUNNING and t - last_cmd_t > cfg.watchdog_timeout_s:
        self.target = np.clip(self.q, self.lo, self.hi)
        self.shm.set_error(f"watchdog: no command for {(t - last_cmd_t) * 1000:.0f} ms")
        self._set_status(MotorStatus.HOLD)
      if not self._io(t):
        self._hold_until_shutdown()
        return
      if dispatched is not None:
        t_sent = now()
        self.shm.set_dispatched(dispatched[0], t_sent)
        self.log.dispatch.append((*dispatched, t_sent))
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
          self.q = fb.q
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
