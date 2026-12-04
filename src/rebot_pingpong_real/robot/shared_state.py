"""Shared memory between process 1 (camera/perception/policy) and process 2 (motors).

No locks: each block has exactly one writer.

  joint-state ring   writer: motor process   (t, q, dq, tau) every motor loop
  command            writer: process 1       (target q, capture time, frame number)
  status             writer: motor process   (state machine, error)
  control flags      writer: process 1       (shutdown request)

Consistency without locks:
  - Ring: an entry is written completely BEFORE the write counter is increased, so a
    reader never sees a half-written entry (it only reads entries < counter).
  - Command (seqlock): the writer makes ``seq`` odd, writes the data, then makes it
    even. A reader copies the data and retries if ``seq`` was odd or changed.
"""

from __future__ import annotations

import enum
from multiprocessing import shared_memory

import numpy as np

N_JOINTS = 6
RING_LEN = 2048  # 4 s at 500 Hz: enough history for hit detection (~0.1 s needed).

# float64 layout --------------------------------------------------------------
_STATE_W = 1 + 3 * N_JOINTS  # t, q, dq, tau
_OFF_RING = 0
_OFF_CMD = _OFF_RING + RING_LEN * _STATE_W
_CMD_W = 3 + N_JOINTS  # t_written, t_capture, frame_number, target
_OFF_MISC = _OFF_CMD + _CMD_W
_MISC_W = 4  # spare, t_status, t_last_dispatch, spare
_N_F64 = _OFF_MISC + _MISC_W
# int64 layout ----------------------------------------------------------------
_I_RING_COUNT = 0
_I_CMD_SEQ = 1
_I_STATUS = 2
_I_ERROR = 3
_I_SHUTDOWN = 4
_I_DISPATCHED_SEQ = 5
_N_I64 = 8
_ERR_LEN = 256


class MotorStatus(enum.IntEnum):
  STARTING = 0
  HOMING = 1
  READY = 2
  """Holding HOME, waiting for the first command."""
  RUNNING = 3
  """Following commands from process 1 (watchdog active)."""
  HOLD = 4
  """Watchdog tripped: frozen at the measured position. Restart needed."""
  SHUTTING_DOWN = 5
  STOPPED = 6
  ERROR = 7


class SharedRobotState:
  def __init__(self, name: str | None = None, create: bool = False):
    size = _N_F64 * 8 + _N_I64 * 8 + _ERR_LEN
    if create:
      self.shm = shared_memory.SharedMemory(create=True, size=size)
    else:
      # The motor process is started by multiprocessing, so it shares the parent's
      # resource tracker: attaching does not make the block disappear when the child
      # exits. Only the creator (process 1) unlinks it.
      self.shm = shared_memory.SharedMemory(name=name)
    self.owner = create
    buf = self.shm.buf
    self._f = np.ndarray((_N_F64,), np.float64, buf, 0)
    self._i = np.ndarray((_N_I64,), np.int64, buf, _N_F64 * 8)
    self._err = np.ndarray((_ERR_LEN,), np.uint8, buf, _N_F64 * 8 + _N_I64 * 8)
    self._ring = self._f[_OFF_RING:_OFF_CMD].reshape(RING_LEN, _STATE_W)
    self._cmd = self._f[_OFF_CMD : _OFF_CMD + _CMD_W]
    self._misc = self._f[_OFF_MISC : _OFF_MISC + _MISC_W]
    if create:
      self._f[:] = 0.0
      self._i[:] = 0
      self._err[:] = 0

  @property
  def name(self) -> str:
    return self.shm.name

  def close(self) -> None:
    # Drop numpy views first, otherwise SharedMemory.close() raises BufferError.
    del self._ring, self._cmd, self._misc, self._f, self._i, self._err
    self.shm.close()
    if self.owner:
      self.shm.unlink()

  # ------------------------------------------------------------------ joint states (writer: motors)

  def write_joint_state(self, t: float, q: np.ndarray, dq: np.ndarray, tau: np.ndarray) -> None:
    k = int(self._i[_I_RING_COUNT])
    row = self._ring[k % RING_LEN]
    row[0] = t
    row[1 : 1 + N_JOINTS] = q
    row[1 + N_JOINTS : 1 + 2 * N_JOINTS] = dq
    row[1 + 2 * N_JOINTS :] = tau
    self._i[_I_RING_COUNT] = k + 1  # Publish after the entry is complete.

  def latest_joint_state(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
    k = int(self._i[_I_RING_COUNT])
    if k == 0:
      return None
    row = self._ring[(k - 1) % RING_LEN].copy()
    return row[0], row[1 : 1 + N_JOINTS], row[1 + N_JOINTS : 1 + 2 * N_JOINTS], row[1 + 2 * N_JOINTS :]

  def joint_history(self, max_entries: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """(t (n,), q (n, 6)) of the newest entries, oldest first."""
    k = int(self._i[_I_RING_COUNT])
    n = min(k, max_entries, RING_LEN - 16)  # Keep away from the slot being written.
    if n == 0:
      return np.zeros(0), np.zeros((0, N_JOINTS))
    idx = np.arange(k - n, k) % RING_LEN
    rows = self._ring[idx].copy()
    return rows[:, 0], rows[:, 1 : 1 + N_JOINTS]

  # ------------------------------------------------------------------ command (writer: process 1)

  def write_command(self, target: np.ndarray, t_written: float, t_capture: float, frame_number: int) -> int:
    seq = int(self._i[_I_CMD_SEQ])
    self._i[_I_CMD_SEQ] = seq + 1  # odd: writing
    self._cmd[0] = t_written
    self._cmd[1] = t_capture
    self._cmd[2] = float(frame_number)
    self._cmd[3:] = target
    self._i[_I_CMD_SEQ] = seq + 2  # even: done
    return (seq + 2) // 2

  def read_command(self) -> tuple[int, float, float, int, np.ndarray] | None:
    """(command number, t_written, t_capture, frame_number, target) or None if none yet."""
    for _ in range(100):
      s1 = int(self._i[_I_CMD_SEQ])
      if s1 % 2:
        continue
      data = self._cmd.copy()
      if int(self._i[_I_CMD_SEQ]) == s1:
        if s1 == 0:
          return None
        return s1 // 2, data[0], data[1], int(data[2]), data[3:]
    return None

  # ------------------------------------------------------------------ status (writer: motors)

  @property
  def status(self) -> MotorStatus:
    return MotorStatus(int(self._i[_I_STATUS]))

  def set_status(self, status: MotorStatus, t: float) -> None:
    self._misc[1] = t
    self._i[_I_STATUS] = int(status)

  def set_error(self, message: str) -> None:
    data = message.encode("utf-8")[: _ERR_LEN - 1]
    self._err[:] = 0
    self._err[: len(data)] = np.frombuffer(data, np.uint8)
    self._i[_I_ERROR] = 1

  @property
  def error(self) -> str:
    if not self._i[_I_ERROR]:
      return ""
    return bytes(self._err).split(b"\0", 1)[0].decode("utf-8", errors="replace")

  def set_dispatched(self, command_number: int, t: float) -> None:
    self._misc[2] = t
    self._i[_I_DISPATCHED_SEQ] = command_number

  # ------------------------------------------------------------------ control (writer: process 1)

  def request_shutdown(self) -> None:
    self._i[_I_SHUTDOWN] = 1

  @property
  def shutdown_requested(self) -> bool:
    return bool(self._i[_I_SHUTDOWN])
