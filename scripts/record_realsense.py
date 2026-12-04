"""Record the D435 mono (Y8) + depth (Z16) streams to a .bag file.

The camera settings (848x480, 90 fps, emitter OFF, manual exposure...) come from the
``camera`` section of the config, so the recording looks exactly like what the
perception sees on the robot.

Usage (keep the ball OUT of view for the first ~1 s: those frames become the
background model in scripts/test_ball_detection.py):

  uv run python scripts/record_realsense.py --out recordings/drop_01.bag --seconds 10
  uv run python scripts/record_realsense.py --out recordings/drop_01.bag --exposure-us 2000

Press q (in the preview window) or Ctrl+C to stop early.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from rebot_pingpong_real.config import load_config
from rebot_pingpong_real.perception.camera import RealSenseCamera


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--out", required=True, type=Path, help="Output .bag path")
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--config", type=Path, default=None)
  ap.add_argument("--exposure-us", type=float, default=None, help="Override exposure")
  ap.add_argument("--gain", type=float, default=None, help="Override gain")
  ap.add_argument("--emitter", action="store_true", help="Turn the IR projector ON (experiment B-6)")
  ap.add_argument("--no-preview", action="store_true", help="Do not show the preview window")
  args = ap.parse_args()

  cfg = load_config(args.config)
  if args.exposure_us is not None:
    cfg.camera.exposure_us = args.exposure_us
    cfg.camera.auto_exposure = False
  if args.gain is not None:
    cfg.camera.gain = args.gain
  if args.emitter:
    cfg.camera.emitter_enabled = True
  # Preview drawing must not make us fall behind; recording itself is done by
  # librealsense for every frame, independently of what we read here.
  cfg.camera.drain_to_latest = True

  cam = RealSenseCamera(cfg.camera, record_path=args.out)
  print(f"[record] writing {args.out}  ({cfg.camera.width}x{cfg.camera.height} @ {cfg.camera.fps} fps, "
        f"emitter={'ON' if cfg.camera.emitter_enabled else 'OFF'}, exposure={cfg.camera.exposure_us} us)")
  print("[record] keep the ball out of view for the first second (background).")
  n = 0
  numbers: list[int] = []
  t_start = time.time()
  try:
    with cam:
      while time.time() - t_start < args.seconds:
        f = cam.read()
        if f is None:
          print("[record] WARNING: frame timeout")
          continue
        n += 1
        numbers.append(f.frame_number)
        if not args.no_preview:
          d = f.depth.astype(np.float32) * f.depth_scale
          depth_vis = cv2.applyColorMap(
            (255 - np.clip(d / 2.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET
          )
          depth_vis[d <= 0] = 0
          view = np.hstack([cv2.cvtColor(f.ir, cv2.COLOR_GRAY2BGR), depth_vis])
          cv2.putText(view, f"REC {time.time() - t_start:5.1f}s  (q: stop)", (10, 25),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
          cv2.imshow("record_realsense", view)
          if cv2.waitKey(1) & 0xFF == ord("q"):
            break
  except KeyboardInterrupt:
    pass
  finally:
    cv2.destroyAllWindows()

  if numbers:
    span = numbers[-1] - numbers[0] + 1
    print(f"[record] preview read {n} frames; frame numbers span {span}. "
          "(Preview may skip frames; the .bag has all frames the camera delivered.)")
  print(f"[record] saved {args.out}")


if __name__ == "__main__":
  main()
