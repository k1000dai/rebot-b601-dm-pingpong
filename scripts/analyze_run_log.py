"""Timing analysis of a real-robot run (perception_architecture.md §10, B-1..B-3, D-1, D-2).

  uv run python scripts/analyze_run_log.py logs/real/20261205_153000

Reads frame_log.npz (process 1) and motor_log.npz (process 2):
  B-1  latency: capture (mid-exposure) -> command sent to the motors, and its parts
  B-2  frame arrival interval (should stay within 1/90 s +- 1/360 s)
  B-3  frame drops (gaps in the camera frame numbers)
  D-1  policy inference time
  D-2  perception time per stage
and suggests a ``latency_range`` for ball_state_camera in pingpong_env_cfg.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

JITTER_MEAN_MS = 1.4  # Mean command-timing jitter already modeled by the action term.


def stats(x: np.ndarray, unit: str = "ms") -> str:
  x = np.asarray(x, float)
  x = x[np.isfinite(x)]
  if x.size == 0:
    return "(no data)"
  return (f"n={x.size:6d}  median {np.median(x):7.2f}  p5 {np.percentile(x, 5):7.2f}  "
          f"p95 {np.percentile(x, 95):7.2f}  p99 {np.percentile(x, 99):7.2f}  max {x.max():7.2f} {unit}")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("log_dir", type=Path)
  args = ap.parse_args()

  F = np.load(args.log_dir / "frame_log.npz")
  M = np.load(args.log_dir / "motor_log.npz")
  ms = 1e3

  print("== B-1  latency (ms) ==")
  d = M["dispatch"]  # number, frame_number, t_capture, t_written, t_dispatched
  ran = F["ran_policy"].astype(bool)
  policy_cmds = set(F["command_number"][ran].astype(int).tolist())
  mask = np.array([int(n) in policy_cmds for n in d[:, 0]], bool) if len(d) else np.zeros(0, bool)
  total = (d[:, 4] - d[:, 2]) * ms
  print(f"capture -> motors (all commands)    {stats(total)}")
  print(f"capture -> motors (policy steps)    {stats(total[mask])}")
  print(f"  capture -> frame received          {stats((F['t_received'] - F['t_capture']) * ms)}")
  print(f"  received -> perception done        {stats((F['t_perception'] - F['t_received']) * ms)}")
  print(f"  perception -> command written      {stats((F['t_command'] - F['t_perception']) * ms)}")
  print(f"  command written -> sent to motors  {stats((d[:, 4] - d[:, 3]) * ms)}")
  sel = total[mask] if mask.any() else total
  if sel.size:
    lo = max(0.0, (np.percentile(sel, 1) - JITTER_MEAN_MS) * 0.9) / ms
    hi = (np.percentile(sel, 99) - JITTER_MEAN_MS) * 1.1 / ms
    print(f"suggested latency_range = ({lo:.3f}, {hi:.3f})  "
          f"[p1/p99 minus the {JITTER_MEAN_MS} ms jitter mean, widened by 10%]")

  print("\n== B-2  frame interval (ms) ==")
  for key in ("t_capture", "t_received"):
    dt = np.diff(F[key]) * ms
    print(f"{key:12s} {stats(dt)}")
  dt = np.diff(F["t_received"]) * ms
  frac = np.mean(np.abs(dt - 1000 / 90) <= 1000 / 360) if dt.size else np.nan
  print(f"within 1/90 s +- 1/360 s: {frac * 100:.1f} %  (else consider max_trigger_delay_substeps = 2)")

  print("\n== B-3  frame drops ==")
  fn = F["frame_number"].astype(np.int64)
  gaps = np.maximum(np.diff(fn) - 1, 0)
  n_lost = int(gaps.sum())
  print(f"frames processed {len(fn)}, lost {n_lost} ({n_lost / max(1, n_lost + len(fn)) * 100:.2f} %), "
        f"skipped by drain_to_latest {int(F['skipped_before'].sum())}")
  valid = F["valid"].astype(bool)
  active = F["active"].astype(bool)
  if active.any():
    print(f"while the policy was active: valid {valid[active].mean() * 100:.1f} % of frames "
          f"(invalid frames hold the previous target)")

  print("\n== D-1  policy inference (ms) ==")
  print(f"inference  {stats(F['t_inference_ms'])}")
  print("\n== D-2  perception (ms) ==")
  for k in ("t_detect_ms", "t_localize_ms", "t_estimate_ms"):
    print(f"{k:16s} {stats(F[k])}")

  print("\n== motor loop ==")
  print(f"loop interval   {stats(np.diff(M['t']) * ms)}")
  print(f"feedback age    {stats(M['feedback_age'] * ms)}")
  print(f"hits {int(F['hit'].sum())}, anomalies {int(F['anomaly'].sum())}, segments {int(F['segment'].max()) if len(F['segment']) else 0}")


if __name__ == "__main__":
  main()
