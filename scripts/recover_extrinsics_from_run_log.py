"""Recover the camera extrinsics a run_real.py run actually used, from its own logs.

Why: test_ball_detection.py replays a run with --extrinsics. If that file is not the
one the robot used (the camera was moved and recalibrated, or the file was restored
from git), every 3D position is wrong: the ball is tens of cm away from the racket, so
hits become anomalies, and gravity points in a wrong direction, so the parabola fit
throws good observations out as outliers. Runs recorded after this script was added
also save their extrinsics as <run>/extrinsics.yaml.

How: frame_log.npz stores the observation of every frame in the WORLD frame
(main_obs). Replaying the .db3 gives the same detections in the CAMERA frame. The
rigid transform between the two point sets (Kabsch, with outlier trimming because a
few frames pick another blob) is T_world_cam.

Usage:
  uv run python scripts/recover_extrinsics_from_run_log.py --run-log logs/real/<run>
  # writes logs/real/<run>/extrinsics_recovered.yaml; then
  uv run python scripts/test_ball_detection.py --bag logs/real/<run>/camera.db3 \
      --extrinsics logs/real/<run>/extrinsics_recovered.yaml --run-log logs/real/<run>
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import numpy as np

from rebot_pingpong_real.calibration.extrinsics import Extrinsics
from rebot_pingpong_real.config import load_config
from rebot_pingpong_real.perception.camera import RealSenseCamera
from rebot_pingpong_real.perception.pipeline import PerceptionPipeline


def kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """R, t minimizing sum |R a_i + t - b_i|^2."""
  ca, cb = a.mean(0), b.mean(0)
  u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
  d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
  r = vt.T @ d @ u.T
  return r, cb - r @ ca


def robust_kabsch(a: np.ndarray, b: np.ndarray, iters: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  keep = np.ones(len(a), bool)
  for _ in range(iters):
    r, t = kabsch(a[keep], b[keep])
    res = np.linalg.norm(a @ r.T + t - b, axis=1)
    keep = res < max(0.01, 3.0 * float(np.median(res[keep])))
  return r, t, res


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--run-log", required=True, type=Path, help="Folder with frame_log.npz (and camera.db3)")
  ap.add_argument("--bag", type=Path, default=None, help="Default: <run-log>/camera.db3")
  ap.add_argument("--config", type=Path, default=None)
  ap.add_argument("--out", type=Path, default=None, help="Default: <run-log>/extrinsics_recovered.yaml")
  ap.add_argument("--max-pairs", type=int, default=400, help="Stop reading the bag after this many pairs")
  args = ap.parse_args()

  bag = args.bag or args.run_log / "camera.db3"
  out = args.out or args.run_log / "extrinsics_recovered.yaml"
  with np.load(args.run_log / "frame_log.npz", allow_pickle=False) as z:
    logged = {int(f): p for f, p in zip(z["frame_number"], z["main_obs"]) if not np.isnan(p).any()}
  if len(logged) < 10:
    raise SystemExit(f"Only {len(logged)} logged observations: not enough.")
  last = max(logged)

  cfg = load_config(args.config)
  cam = RealSenseCamera(cfg.camera, bag_path=bag)
  cam.start()
  bg = cam.read_many(cfg.control.background_frames)
  pipe = PerceptionPipeline(cfg, cam.intrinsics, None)  # No extrinsics: positions in the camera frame.
  pipe.build_background(bg)
  p_cam, p_world = [], []
  try:
    while (frame := cam.read()) is not None and len(p_cam) < args.max_pairs:
      if frame.frame_number > last:
        break
      res = pipe.process(frame)
      if frame.frame_number in logged and res.observation is not None and res.observation.source == "depth":
        p_cam.append(res.observation.p_cam)
        p_world.append(logged[frame.frame_number])
  finally:
    cam.stop()
  if len(p_cam) < 10:
    raise SystemExit(f"Only {len(p_cam)} pairs found.")
  a, b = np.array(p_cam), np.array(p_world)
  r, t, res = robust_kabsch(a, b)
  inl = res < max(0.01, 3.0 * float(np.median(res)))
  T = np.eye(4)
  T[:3, :3], T[:3, 3] = r, t
  print(f"[recover] pairs {len(a)}, inliers {inl.sum()}, residual median {np.median(res[inl]) * 1e3:.2f} mm, "
        f"p90 {np.percentile(res[inl], 90) * 1e3:.2f} mm")
  print(f"[recover] camera position in the world: {np.round(t, 4).tolist()} m")
  meta = {
    "recovered_by": "scripts/recover_extrinsics_from_run_log.py",
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
    "run_log": str(args.run_log),
    "pairs": int(len(a)),
    "inliers": int(inl.sum()),
    "residual_median_mm": float(np.median(res[inl]) * 1e3),
  }
  Extrinsics(T, meta).save(out)
  print(f"[recover] saved {out}")


if __name__ == "__main__":
  main()
