"""Convert frame_log.npz of a real-robot run to a CSV (one row per camera frame).

  uv run python scripts/export_run_log_csv.py logs/real/20261205_153000
  # -> logs/real/20261205_153000/frame_log.csv

The values are the ones the runner actually used online (ball state given to the
policy, joint angles, action, target...), unlike test_ball_detection.py on
camera.db3, which recomputes the perception offline.

Vector fields are split into one column per component:
  ball_pos / ball_vel / paddle_pos  -> <name>_x, _y, _z   (world frame, m and m/s)
  q / dq / action / target          -> <name>_joint1 ... (rad, rad/s)
Extra columns:
  t_s          time since the first frame [s] (from t_capture)
  latency_ms   t_command - t_capture [ms]
The frame_number column matches the frame numbers of camera.db3 (--record).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

XYZ_FIELDS = ("ball_pos", "ball_vel", "paddle_pos")
JOINT_FIELDS = ("q", "dq", "action", "target")


def _component_names(name: str, width: int) -> list[str]:
  if name in XYZ_FIELDS and width == 3:
    return [f"{name}_{c}" for c in "xyz"]
  if name in JOINT_FIELDS:
    return [f"{name}_joint{i + 1}" for i in range(width)]
  return [f"{name}_{i}" for i in range(width)]


def build_columns(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  """Flatten the npz arrays to 1-D columns of the same length, in a readable order."""
  n = min(len(v) for v in data.values())  # a flush may cut the last frame short
  cols: dict[str, np.ndarray] = {}
  if "t_capture" in data:
    t = data["t_capture"][:n].astype(float)
    cols["t_s"] = t - t[0]
  if "t_capture" in data and "t_command" in data:
    cols["latency_ms"] = (data["t_command"][:n] - data["t_capture"][:n]) * 1e3
  for name, arr in data.items():
    arr = arr[:n]
    if arr.ndim == 1:
      cols[name] = arr
    else:
      arr = arr.reshape(n, -1)
      for j, col in enumerate(_component_names(name, arr.shape[1])):
        cols[col] = arr[:, j]
  return cols


def _fmt(v) -> str:
  if isinstance(v, (bool, np.bool_)):
    return str(int(v))
  if isinstance(v, (float, np.floating)):
    return "" if not np.isfinite(v) else repr(float(v))  # full precision (timestamps)
  return str(v)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("log_dir", type=Path, help="logs/real/<date_time>")
  ap.add_argument("--out", type=Path, default=None, help="Default: <log_dir>/frame_log.csv")
  args = ap.parse_args()

  src = args.log_dir / "frame_log.npz"
  if not src.exists():
    raise SystemExit(f"Not found: {src}")
  with np.load(src) as npz:
    data = {k: npz[k] for k in npz.files}
  cols = build_columns(data)
  out = args.out or args.log_dir / "frame_log.csv"

  names = list(cols)
  n = len(next(iter(cols.values())))
  with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(names)
    for i in range(n):
      w.writerow([_fmt(cols[c][i]) for c in names])

  valid = cols.get("valid")
  extra = f", ball state valid in {int(np.sum(valid))} frames" if valid is not None else ""
  print(f"[export] {n} frames, {len(names)} columns{extra}")
  print(f"[export] -> {out}")


if __name__ == "__main__":
  main()
