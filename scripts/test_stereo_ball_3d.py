"""Detect a ball in two D4xx cameras and print its triangulated 3D position.

Keep the ball out of view for the initial background frames.  The cameras need
``calibrate_stereo_realsense.py`` output first.  This diagnostic never opens the
motor bus.
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from rebot_pingpong_real.config import load_config
from rebot_pingpong_real.perception.detector import BallDetector
from rebot_pingpong_real.perception.stereo import SoftSyncedRealSensePair, StereoCalibration


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--calibration", required=True, type=Path)
  parser.add_argument("--config", type=Path, default=None)
  parser.add_argument("--seconds", type=float, default=30.0)
  parser.add_argument("--fps", type=int, default=30,
                      help="Shared rate. USB2 D4xx supports 640x480 at 30fps, not 90fps.")
  parser.add_argument("--background-frames", type=int, default=60)
  parser.add_argument("--max-skew-ms", type=float, default=4.0)
  parser.add_argument("--max-reproj-px", type=float, default=2.0)
  parser.add_argument("--width", type=int, default=None,
                      help="Use this common live width instead of calibration resolution")
  parser.add_argument("--height", type=int, default=None,
                      help="Use this common live height instead of calibration resolution")
  parser.add_argument("--no-window", action="store_true")
  args = parser.parse_args()
  calibration = StereoCalibration.load(args.calibration)
  cfg = load_config(args.config)
  left_cfg, right_cfg = copy.deepcopy(cfg.camera), copy.deepcopy(cfg.camera)
  left_cfg.serial, right_cfg.serial = calibration.left_serial, calibration.right_serial
  # The two D4xx cameras may have different USB links.  Use the respective
  # calibration resolution; intrinsics and triangulation remain valid per camera.
  if (args.width is None) != (args.height is None):
    raise SystemExit("Specify both --width and --height, or neither")
  if args.width is None:
    left_cfg.width, left_cfg.height = calibration.left.width, calibration.left.height
    right_cfg.width, right_cfg.height = calibration.right.width, calibration.right.height
  else:
    left_cfg.width = right_cfg.width = args.width
    left_cfg.height = right_cfg.height = args.height
  left_cfg.fps = right_cfg.fps = args.fps
  left_cfg.visual_preset = right_cfg.visual_preset = None
  left_cfg.emitter_enabled = right_cfg.emitter_enabled = False
  pair = SoftSyncedRealSensePair(left_cfg, right_cfg, args.max_skew_ms / 1000.0)
  pair.start()
  try:
    # Extrinsic geometry is resolution-independent.  Query the actual stream K
    # here so a camera need not be re-calibrated merely to change resolution.
    calibration = replace(calibration, left=pair.intrinsics[0], right=pair.intrinsics[1])
    backgrounds = []
    while len(backgrounds) < args.background_frames:
      item = pair.read()
      if item is not None:
        backgrounds.append(item)
    det_l, det_r = BallDetector(cfg.detector, pair.intrinsics[0]), BallDetector(cfg.detector, pair.intrinsics[1])
    det_l.build_background([left for left, _, _ in backgrounds])
    det_r.build_background([right for _, right, _ in backgrounds])
    print("[stereo-test] background ready; show the ball (q to quit).")
    start = time.monotonic()
    while time.monotonic() - start < args.seconds:
      item = pair.read()
      if item is None:
        continue
      left, right, skew = item
      dl, dr = det_l.detect(left), det_r.detect(right)
      text = f"skew {skew * 1e3:+.2f}ms  ball not paired"
      if dl is not None and dr is not None:
        try:
          p = calibration.triangulate((dl.u, dl.v), (dr.u, dr.v))
          err = calibration.reprojection_error_px(p, (dl.u, dl.v), (dr.u, dr.v))
          if err <= args.max_reproj_px:
            text = f"p_left=[{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}] m  reproj={err:.2f}px"
            print(text, flush=True)
          else:
            text = f"reprojection reject {err:.2f}px"
        except ValueError as exc:
          text = str(exc)
      if not args.no_window:
        left_view = cv2.cvtColor(left.ir, cv2.COLOR_GRAY2BGR)
        right_view = cv2.cvtColor(right.ir, cv2.COLOR_GRAY2BGR)
        # Calibration may use different valid D4xx resolutions (e.g. USB3 left,
        # USB2 right). Resize only for display; triangulation uses native pixels.
        if right_view.shape[0] != left_view.shape[0]:
          width = round(right_view.shape[1] * left_view.shape[0] / right_view.shape[0])
          right_view = cv2.resize(right_view, (width, left_view.shape[0]))
        view = np.hstack([left_view, right_view])
        cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
        cv2.imshow("test_stereo_ball_3d", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
          break
  finally:
    pair.stop(); cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
