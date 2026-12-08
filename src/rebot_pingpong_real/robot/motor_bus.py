"""Motor bus: the only place that talks to the motors.

  MotorbridgeBus  real arm: Damiao motors through the USB2CAN serial bridge, using
                  Seeed's motorbridge SDK (Rust core, Python binding).
  FakeBus         no arm: each joint follows its target with a first-order lag.
                  For running camera + perception + policy before risking the arm.
  SimBus          no arm: a MuJoCo arm with the training-env actuators, stepped in
                  real time (sim_bus.py). Moves like the simulation (run_real --no-robot).

Joint vs motor angles (per joint, from the config):
  q_motor = direction * q_joint + offset_rad
The policy, the shared memory and the kinematics use JOINT angles (same convention
as the MJCF); only this file sees motor angles.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rebot_pingpong_real.config import MotorCfg

DAMIAO_FAULT_MIN_STATUS = 8
"""Damiao status codes 0x08..0x0E are faults (over/under voltage, over current,
over temperature, communication loss, overload)."""


@dataclass
class JointFeedback:
  q: np.ndarray
  dq: np.ndarray
  tau: np.ndarray
  age_s: np.ndarray
  """How old each motor's latest feedback is."""
  status: np.ndarray


class MotorBus:
  def open(self) -> None: ...
  def enable(self) -> None: ...
  def disable(self) -> None: ...
  def send(self, q_target: np.ndarray, tau_ff: np.ndarray | None = None) -> None:
    """Joint targets [rad] and optional feed-forward joint torques [Nm]."""
  def read(self) -> JointFeedback | None: ...
  def request_feedback(self) -> None: ...
  def set_mit_gain_scale(self, scale: float) -> None: ...
  def close(self) -> None: ...

  def wait_feedback(self, timeout_s: float = 1.0) -> JointFeedback:
    """Ask every motor for its state (works while disabled) and wait for answers."""
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end:
      self.request_feedback()
      time.sleep(0.01)
      fb = self.read()
      if fb is not None:
        return fb
    raise TimeoutError("No feedback from all motors (power, wiring, IDs, serial port?)")


class MotorbridgeBus(MotorBus):
  def __init__(self, cfg: MotorCfg, kp: np.ndarray, kd: np.ndarray):
    self.cfg = cfg
    self.kp = np.asarray(kp, float)
    self.kd = np.asarray(kd, float)
    self._base_kp = self.kp.copy()
    self._base_kd = self.kd.copy()
    self._mit_gain_scale = 1.0
    self.dir = np.array([j.direction for j in cfg.joints], float)
    self.off = np.array([j.offset_rad for j in cfg.joints], float)
    self.vlim = np.asarray(cfg.pos_vel_vlim, float)
    self._ctrl = None
    self._motors: list = []

  def open(self) -> None:
    from motorbridge import Controller

    self._ctrl = Controller.from_dm_serial(self.cfg.serial_port, int(self.cfg.baud))
    self._motors = [
      self._ctrl.add_damiao_motor(j.motor_id, j.feedback_id, j.model) for j in self.cfg.joints
    ]

  def enable(self) -> None:
    from motorbridge import Mode

    mode = {"mit": Mode.MIT, "pos_vel": Mode.POS_VEL}[self.cfg.mode]
    self._ctrl.enable_all()
    for m in self._motors:
      m.ensure_mode(mode, 1000)

  def disable(self) -> None:
    if self._ctrl is not None:
      self._ctrl.disable_all()

  def send(self, q_target: np.ndarray, tau_ff: np.ndarray | None = None) -> None:
    q_motor = self.dir * np.asarray(q_target, float) + self.off
    if self.cfg.mode == "mit":
      # tau = kp * (q* - q) + kd * (0 - dq) + tau_ff: the same PD as the simulation
      # actuator, plus the gravity compensation when the policy was trained with it.
      # tau_ff is scaled with the gains so a soft release also releases it.
      ff = np.zeros(len(self._motors)) if tau_ff is None else self.dir * np.asarray(tau_ff, float)
      for i, m in enumerate(self._motors):
        m.send_mit(
          float(q_motor[i]), 0.0,
          float(self._base_kp[i] * self._mit_gain_scale),
          float(self._base_kd[i] * self._mit_gain_scale),
          float(ff[i] * self._mit_gain_scale),
        )
    else:
      if tau_ff is not None:
        raise ValueError("Feed-forward torque needs motors.mode = 'mit'")
      for i, m in enumerate(self._motors):
        m.send_pos_vel(float(q_motor[i]), float(self.vlim[i]))

  def request_feedback(self) -> None:
    for m in self._motors:
      m.request_feedback()

  def set_mit_gain_scale(self, scale: float) -> None:
    """Scale holding stiffness/damping for a controlled MIT-mode release."""
    self._mit_gain_scale = float(np.clip(scale, 0.0, 1.0))

  def read(self) -> JointFeedback | None:
    if self.cfg.poll_feedback:
      self._ctrl.poll_feedback_once()
    n = len(self._motors)
    pos, vel, tau, age, status = (np.zeros(n) for _ in range(5))
    for i, m in enumerate(self._motors):
      snap = m.get_state_snapshot()
      if snap is None:
        return None
      s = snap.state
      pos[i], vel[i], tau[i] = s.pos, s.vel, s.torq
      age[i], status[i] = snap.feedback_age_s, s.status_code
    return JointFeedback(
      q=(pos - self.off) * self.dir,
      dq=vel * self.dir,
      tau=tau * self.dir,
      age_s=age,
      status=status.astype(int),
    )

  def close(self) -> None:
    for m in self._motors:
      try:
        m.close()
      except Exception:
        pass
    self._motors = []
    if self._ctrl is not None:
      try:
        self._ctrl.close()
      finally:
        self._ctrl = None


class FakeBus(MotorBus):
  """Joints follow the target as a first-order system (time constant ``tau_s``)."""

  def __init__(self, q_init: np.ndarray, tau_s: float = 0.05):
    self.q = np.asarray(q_init, float).copy()
    self.dq = np.zeros_like(self.q)
    self.target = self.q.copy()
    self.tau_s = tau_s
    self.enabled = False
    self._t = time.monotonic()

  def open(self) -> None:
    self._t = time.monotonic()

  def enable(self) -> None:
    self.enabled = True

  def disable(self) -> None:
    self.enabled = False

  def send(self, q_target: np.ndarray, tau_ff: np.ndarray | None = None) -> None:
    # The first-order model already follows the target exactly: no gravity to cancel.
    self.target = np.asarray(q_target, float).copy()

  def request_feedback(self) -> None:
    pass

  def set_mit_gain_scale(self, scale: float) -> None:
    pass

  def read(self) -> JointFeedback:
    t = time.monotonic()
    dt = max(t - self._t, 1e-6)
    self._t = t
    q_prev = self.q.copy()
    if self.enabled:
      self.q += (self.target - self.q) * (1.0 - np.exp(-dt / self.tau_s))
    self.dq = (self.q - q_prev) / dt
    n = len(self.q)
    return JointFeedback(self.q.copy(), self.dq.copy(), np.zeros(n), np.zeros(n), np.ones(n, int))

  def close(self) -> None:
    pass
