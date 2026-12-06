"""Calibrate two D4xx left imagers with a fixed ChArUco board.

The output is the inter-camera transform used for triangulation.  Keep both
cameras and the board fixed during capture.  This command does not touch motors.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from rebot_pingpong_real.calibration.charuco import CharucoBoardDetector, average_transforms, load_charuco_config
from rebot_pingpong_real.calibration.extrinsics import invert_transform
from rebot_pingpong_real.calibration.extrinsics import Extrinsics
from rebot_pingpong_real.config import PROJECT_ROOT, load_config
from rebot_pingpong_real.perception.stereo import SoftSyncedRealSensePair, StereoCalibration, list_realsense_devices
from rebot_pingpong_real.perception.types import Intrinsics


def _intrinsics_from_extrinsics(extr: Extrinsics) -> Intrinsics:
  meta = extr.meta
  item = meta.get("intrinsics", {})
  resolution = meta.get("resolution", [])
  if not all(key in item for key in ("fx", "fy", "ppx", "ppy")) or len(resolution) != 2:
    raise ValueError("Extrinsics lacks resolution/intrinsics metadata; recalibrate with the current script")
  return Intrinsics(int(resolution[0]), int(resolution[1]), **{k: float(item[k]) for k in ("fx", "fy", "ppx", "ppy")})


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--left-serial", default="825312073024")
  parser.add_argument("--right-serial", default="138422075876")
  parser.add_argument("--left-extrinsics", type=Path,
                      help="Independent T_world_left produced by calibrate_extrinsics.py")
  parser.add_argument("--right-extrinsics", type=Path,
                      help="Independent T_world_right produced by calibrate_extrinsics.py")
  parser.add_argument("--charuco", type=Path, default=PROJECT_ROOT / "configs" / "charuco.yaml")
  parser.add_argument("--config", type=Path, default=None)
  parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "configs" / "stereo_realsense.yaml")
  parser.add_argument("--frames", type=int, default=30)
  parser.add_argument("--max-skew-ms", type=float, default=4.0)
  parser.add_argument("--no-window", action="store_true")
  args = parser.parse_args()
  if bool(args.left_extrinsics) != bool(args.right_extrinsics):
    raise SystemExit("Provide both --left-extrinsics and --right-extrinsics, or neither")
  if args.left_extrinsics:
    left, right = Extrinsics.load(args.left_extrinsics), Extrinsics.load(args.right_extrinsics)
    # p_right = inv(T_world_right) @ T_world_left @ p_left.
    T = invert_transform(right.T_world_cam) @ left.T_world_cam
    calibration = StereoCalibration(
      args.left_serial, args.right_serial, _intrinsics_from_extrinsics(left), _intrinsics_from_extrinsics(right), T,
      {"created": datetime.now().isoformat(timespec="seconds"), "method": "independent_world_extrinsics",
       "left_extrinsics": str(args.left_extrinsics), "right_extrinsics": str(args.right_extrinsics)},
    )
    calibration.save(args.out)
    print(f"saved: {args.out}\nbaseline: {np.linalg.norm(T[:3, 3]):.4f} m")
    return
  print("[stereo] devices:", list_realsense_devices())
  cfg = load_config(args.config).camera
  left_cfg, right_cfg = copy.deepcopy(cfg), copy.deepcopy(cfg)
  left_cfg.serial, right_cfg.serial = args.left_serial, args.right_serial
  left_cfg.emitter_enabled = right_cfg.emitter_enabled = False
  pair = SoftSyncedRealSensePair(left_cfg, right_cfg, args.max_skew_ms / 1000.0)
  spec, _ = load_charuco_config(args.charuco)
  board = CharucoBoardDetector(spec)
  transforms, rmses, skews = [], [], []
  pair.start()
  try:
    while len(transforms) < args.frames:
      synced = pair.read()
      if synced is None:
        continue
      left, right, skew = synced
      dl, dr = board.detect(left.ir), board.detect(right.ir)
      view = np.hstack([cv2.cvtColor(left.ir, cv2.COLOR_GRAY2BGR), cv2.cvtColor(right.ir, cv2.COLOR_GRAY2BGR)])
      if dl is not None and dr is not None:
        Tl, el = board.estimate_pose(dl, pair.intrinsics[0].camera_matrix())
        Tr, er = board.estimate_pose(dr, pair.intrinsics[1].camera_matrix())
        if el <= 0.7 and er <= 0.7:
          transforms.append(Tr @ invert_transform(Tl))
          rmses.extend([el, er]); skews.append(skew)
      cv2.putText(view, f"pairs {len(transforms)}/{args.frames}  skew {skew * 1e3:+.2f} ms", (10, 25),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
      if not args.no_window:
        cv2.imshow("calibrate_stereo_realsense", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
          return
  finally:
    pair.stop(); cv2.destroyAllWindows()
  T, spread = average_transforms(transforms)
  calibration = StereoCalibration(
    args.left_serial, args.right_serial, *pair.intrinsics, T,
    {"created": datetime.now().isoformat(timespec="seconds"), "pairs": len(transforms),
     "reprojection_rms_px_median": float(np.median(rmses)), "pair_skew_ms_abs_p95": float(np.percentile(np.abs(skews), 95) * 1e3),
     "pose_scatter": spread},
  )
  calibration.save(args.out)
  print(f"saved: {args.out}\nbaseline: {np.linalg.norm(T[:3, 3]):.4f} m\nspread: {spread}")


if __name__ == "__main__":
  main()
