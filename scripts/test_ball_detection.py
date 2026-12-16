"""Check that the mono sensor + depth detect a MOVING ping-pong ball (real camera data).

Runs the real perception pipeline (M1 -> M4, the same code as on the robot) on a
.db3 recorded with scripts/record_realsense.py, and saves:

  <out>.mp4         every frame with the detection drawn on it (see the legend in
                    src/rebot_pingpong_real/perception/visualize.py)
  <out>_frames.csv  one row per frame (detection, 3D position, fit, timings)
  <out>_summary.json + printed summary (detection rate, depth holes, timings...)

The first --bg-frames frames of the recording must NOT contain the ball: they become
the background model (as at robot start-up).

Usage:
  uv run python scripts/test_ball_detection.py --bag recordings/drop_01.db3 \
      --extrinsics configs/extrinsics.yaml
  # without extrinsics: detection and camera-frame 3D only (the parabola fit
  # needs the world frame to know where "down" is)

  # recording of a real run (run_real.py --record): also draw the joints and the
  # policy output of that run under each frame (from frame_log.npz)
  uv run python scripts/test_ball_detection.py --bag logs/real/<run>/camera.db3 \
      --extrinsics configs/extrinsics.yaml --run-log logs/real/<run>

Hit detection (M4) needs the racket pose, as on the robot. Its joint angles come from
the first of:
  1. --run-log
  2. frame_log.npz next to the bag (run_real.py --record saves both in one folder)
  3. --racket-q-deg (fixed joint angles)
  4. the HOME pose of the training (fixed; right for a --hold-home run only)
Without a racket pose every bounce on the racket would be an "anomaly" (valid = 0 for
post_anomaly_invalid_s) instead of a hit.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from rebot_pingpong_real.calibration.extrinsics import Extrinsics
from rebot_pingpong_real.config import load_config
from rebot_pingpong_real.perception import offline_racket
from rebot_pingpong_real.perception.camera import RealSenseCamera
from rebot_pingpong_real.perception.pipeline import PerceptionPipeline
from rebot_pingpong_real.perception.run_log_overlay import RunLogOverlay
from rebot_pingpong_real.perception.visualize import OverlayRenderer


def _pct(x: list[float], q: float) -> float | None:
  return float(np.percentile(x, q)) if x else None


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--bag", required=True, type=Path)
  ap.add_argument("--config", type=Path, default=None)
  ap.add_argument("--extrinsics", type=Path, default=None)
  ap.add_argument("--out", type=Path, default=None, help="Output prefix (default: next to the bag)")
  ap.add_argument("--bg-frames", type=int, default=None, help="Default: control.background_frames")
  ap.add_argument("--video-fps", type=float, default=30.0,
                  help="Playback speed of the mp4 (90 = real time, 30 = 3x slow motion)")
  ap.add_argument("--depth-max", type=float, default=2.0, help="Depth color range max [m]")
  ap.add_argument("--threshold", type=int, default=None, help="Override detector.brightness_threshold")
  ap.add_argument("--run-log", type=Path, default=None,
                  help="frame_log.npz (or its folder) of the run_real.py run that recorded the bag: "
                       "draw joint angles and policy output under each frame")
  ap.add_argument("--sync", choices=["auto", "frame", "time"], default="auto",
                  help="How to match frames to log rows: frame_number (main camera) or capture "
                       "time (second camera). auto: time if the bag name contains 'aux'")
  ap.add_argument("--racket-q-deg", type=float, nargs="+", default=None, metavar="DEG",
                  help="Fixed joint angles [deg] for the racket pose (hit detection) when there "
                       "is no run log. Default: the HOME pose of the training")
  args = ap.parse_args()

  cfg = load_config(args.config)
  if args.threshold is not None:
    cfg.detector.brightness_threshold = args.threshold
  n_bg = args.bg_frames if args.bg_frames is not None else cfg.control.background_frames
  out = args.out if args.out is not None else args.bag.with_suffix("")
  out.parent.mkdir(parents=True, exist_ok=True)
  extr = Extrinsics.load(args.extrinsics) if args.extrinsics else None
  if extr is None:
    print("[test] no extrinsics: 3D is in the camera frame; ignore the fit (valid/vel).")

  cam = RealSenseCamera(cfg.camera, bag_path=args.bag)
  cam.start()
  print(f"[test] intrinsics: {cam.intrinsics}")
  bg = cam.read_many(n_bg)
  if len(bg) < n_bg:
    raise SystemExit(f"Recording too short for {n_bg} background frames.")
  log_next_to_bag = args.bag.parent / "frame_log.npz"
  # Observations of the recorded run (world frame), to check that --extrinsics is the
  # one the robot used: with another file every 3D position (and the hit detection)
  # is wrong. scripts/recover_extrinsics_from_run_log.py recovers the right one.
  log_for_check = args.run_log if args.run_log is not None else (log_next_to_bag if log_next_to_bag.exists() else None)
  logged_obs: dict[int, np.ndarray] = {}
  if log_for_check is not None and extr is not None:
    lp = Path(log_for_check)
    with np.load(lp / "frame_log.npz" if lp.is_dir() else lp, allow_pickle=False) as z:
      if "main_obs" in z.files:
        logged_obs = {int(f): o for f, o in zip(z["frame_number"], z["main_obs"]) if not np.isnan(o).any()}
  obs_vs_log: list[float] = []
  if args.run_log is not None:
    racket_src = "run_log"
    racket_pose_fn = offline_racket.from_run_log(args.run_log)
    print(f"[test] racket pose: joint angles of {args.run_log}")
  elif log_next_to_bag.exists():
    racket_src = "run_log"
    racket_pose_fn = offline_racket.from_run_log(log_next_to_bag)
    print(f"[test] racket pose: joint angles of {log_next_to_bag}")
  elif args.racket_q_deg is not None:
    racket_src = "fixed"
    racket_pose_fn = offline_racket.fixed(np.deg2rad(args.racket_q_deg))
    print(f"[test] racket pose: fixed q = {args.racket_q_deg} deg")
  else:
    racket_src = "home"
    q_home = offline_racket.home_q()
    racket_pose_fn = offline_racket.fixed(q_home)
    print(f"[test] racket pose: HOME q = {np.round(np.rad2deg(q_home), 1).tolist()} deg "
          "(no run log: correct only if the arm stayed at HOME, e.g. --hold-home)")
  if extr is None:
    print("[test] WARNING: hit detection needs --extrinsics (racket pose is in the world frame).")
  pipe = PerceptionPipeline(cfg, cam.intrinsics, extr, racket_pose_fn)
  pipe.build_background(bg)
  pipe.detector.debug_masks = True  # Foreground panel in the video (adds ~0.5 ms).
  renderer = OverlayRenderer(cfg.detector.min_range_m, args.depth_max)
  run_log = None
  if args.run_log is not None:
    sync = args.sync if args.sync != "auto" else ("time" if "aux" in args.bag.name else "frame")
    run_log = RunLogOverlay(args.run_log, sync=sync, frame_period_s=1.0 / cfg.camera.fps)
    print(f"[test] run log: {run_log.path} ({len(run_log)} rows, {run_log.n_joints} joints, sync by {sync})")

  video_path = out.with_suffix(".mp4")
  writer = None
  rows: list[dict] = []
  frame_numbers: list[int] = [f.frame_number for f in bg]
  timings: dict[str, list[float]] = {}
  rejects: Counter[str] = Counter()
  sources: Counter[str] = Counter()
  ratios: list[float] = []
  residuals: list[np.ndarray] = []
  n_hit = n_anomaly = n_valid = 0

  try:
    while (frame := cam.read()) is not None:
      res = pipe.process(frame)
      frame_numbers.append(frame.frame_number)
      for k, v in res.timings_ms.items():
        timings.setdefault(k, []).append(v)
      det, obs, st = res.detection, res.observation, res.state
      if res.reject_reason:
        rejects[res.reject_reason] += 1
      if obs is not None:
        sources[obs.source] += 1
        if obs.source == "depth" and frame.frame_number in logged_obs:
          obs_vs_log.append(float(np.linalg.norm(obs.p_world - logged_obs[frame.frame_number])))
      if det is not None and det.z_depth is not None:
        ratios.append(det.diameter_px / pipe.detector.expected_diameter_px(det.z_depth))
      if st.valid:
        n_valid += 1
        if obs is not None:
          residuals.append(obs.p_world - st.pos)
      n_hit += int(st.hit_event)
      n_anomaly += int(st.anomaly_event)

      img = renderer.render(res, pipe.detector.debug)
      if run_log is not None:
        img = np.vstack([img, run_log.render(frame.frame_number, frame.t_capture, img.shape[1])])
      if writer is None:
        h, w = img.shape[:2]
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.video_fps, (w, h))
      writer.write(img)

      rows.append({
        "frame_number": frame.frame_number,
        "t_capture": f"{frame.t_capture:.6f}",
        "detected": int(det is not None),
        "u": f"{det.u:.2f}" if det else "",
        "v": f"{det.v:.2f}" if det else "",
        "diameter_px": f"{det.diameter_px:.2f}" if det else "",
        "circularity": f"{det.circularity:.3f}" if det else "",
        "z_depth": f"{det.z_depth:.4f}" if det and det.z_depth is not None else "",
        "n_depth_px": det.n_depth_pixels if det else "",
        "z_size": f"{obs.z_size:.4f}" if obs else "",
        "source": obs.source if obs else "",
        "reject": res.reject_reason,
        "obs_x": f"{obs.p_world[0]:.4f}" if obs else "",
        "obs_y": f"{obs.p_world[1]:.4f}" if obs else "",
        "obs_z": f"{obs.p_world[2]:.4f}" if obs else "",
        "valid": int(st.valid),
        "segment": st.segment_id,
        "hit": int(st.hit_event),
        "anomaly": int(st.anomaly_event),
        "status": st.status,
        "pos_x": f"{st.pos[0]:.4f}", "pos_y": f"{st.pos[1]:.4f}", "pos_z": f"{st.pos[2]:.4f}",
        "vel_x": f"{st.vel[0]:.4f}", "vel_y": f"{st.vel[1]:.4f}", "vel_z": f"{st.vel[2]:.4f}",
        "t_total_ms": f"{res.timings_ms['total']:.3f}",
      })
  finally:
    cam.stop()
    if writer is not None:
      writer.release()

  if not rows:
    raise SystemExit("No frames after the background.")

  with open(f"{out}_frames.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

  # Frames missed while tracking: frames without detection between two detections
  # less than 10 frames apart (i.e. the ball was most likely in view).
  det_idx = [i for i, r in enumerate(rows) if r["detected"]]
  missed_tracking = sum(b - a - 1 for a, b in zip(det_idx, det_idx[1:]) if 1 < b - a <= 10)
  tracked_span = sum(b - a for a, b in zip(det_idx, det_idx[1:]) if b - a <= 10)
  gaps = np.diff(frame_numbers)
  n = len(rows)
  n_det = len(det_idx)
  res_arr = np.array(residuals) if residuals else np.zeros((0, 3))
  summary = {
    "bag": str(args.bag),
    "frames_processed": n,
    "background_frames": n_bg,
    "frames_lost_in_recording": int(np.sum(np.maximum(gaps - 1, 0))),
    "playback_stalls_waited_out": cam.playback_stalls,
    "detected_frames": n_det,
    "detected_rate_all_frames": n_det / n,
    "missed_while_tracking": int(missed_tracking),
    "missed_while_tracking_rate": missed_tracking / tracked_span if tracked_span else None,
    "observations_by_source": dict(sources),
    "depth_missing_rate_of_detections": sources.get("size", 0) / n_det if n_det else None,
    "rejected_in_3d": dict(rejects),
    "diameter_ratio_measured_over_expected": {
      "p10": _pct(ratios, 10), "median": _pct(ratios, 50), "p90": _pct(ratios, 90),
    },
    "valid_frames": n_valid,
    "hits": n_hit,
    "anomalies": n_anomaly,
    "segments": rows[-1]["segment"],
    "fit_residual_rms_m": res_arr.std(axis=0).tolist() if len(res_arr) else None,
    "timing_ms": {k: {"median": _pct(v, 50), "p99": _pct(v, 99), "max": max(v)} for k, v in timings.items()},
    "mid_exposure_timestamp": cam.mid_exposure_supported,
    "world_frame": extr is not None,
    "extrinsics": str(args.extrinsics) if args.extrinsics else None,
    "obs_vs_run_log_m": {
      "n": len(obs_vs_log), "median": _pct(obs_vs_log, 50), "p90": _pct(obs_vs_log, 90),
    },
    "racket_pose": racket_src,
  }
  with open(f"{out}_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

  print(json.dumps(summary, indent=2))
  if obs_vs_log and np.median(obs_vs_log) > 0.02:
    print(f"[test] WARNING: the 3D observations differ from the recorded run by "
          f"{np.median(obs_vs_log) * 100:.0f} cm (median). --extrinsics is probably not the file the "
          "robot used: try scripts/recover_extrinsics_from_run_log.py.")
  if run_log is not None:
    print(f"[test] {run_log.summary()}")
  print(f"[test] video   : {video_path}  ({args.video_fps:g} fps; recording is {cfg.camera.fps} fps)")
  print(f"[test] frames  : {out}_frames.csv")
  print(f"[test] summary : {out}_summary.json")


if __name__ == "__main__":
  main()
