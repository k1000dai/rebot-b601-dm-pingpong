"""Camera extrinsics T_world_cam with a ChArUco board placed at a known position.

Steps (details: docs/calibration_guide.md):

  1. board    make the printable A3 board (PNG + PDF)
       uv run python scripts/calibrate_extrinsics.py board --out docs/charuco_a3
  2. (print at 100%, measure a square, place the board, write configs/charuco.yaml)
  3. capture  detect the board, estimate T_cam_board, combine with the placement
       uv run python scripts/calibrate_extrinsics.py capture --out configs/extrinsics.yaml
  4. check    overlay the world frame / board / HOME paddle on the live image at the
              operating resolution; click a pixel to print its world coordinates
       uv run python scripts/calibrate_extrinsics.py check --extrinsics configs/extrinsics.yaml
     add --move-home [--checkpoint model_XXXX.pt] to also move the real arm to HOME while checking
     (returns to rest_pose and releases on quit)

The mono (left imager) stream is used: it is the camera the perception uses, and its
pixels are the depth pixels. The IR projector stays OFF (its dots would disturb the
marker detection). The camera frame is the same for every resolution of this
stream, so the board can be captured at 1280x720 (bigger markers in pixels) and
used at 848x480; ``check`` verifies this.
"""

from __future__ import annotations

import argparse
import copy
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from rebot_pingpong_real.calibration.charuco import (
  BoardSpec,
  CharucoBoardDetector,
  average_transforms,
  draw_axes,
  load_charuco_config,
  save_printable,
)
from rebot_pingpong_real.calibration.extrinsics import Extrinsics, invert_transform
from rebot_pingpong_real.config import PROJECT_ROOT, load_config
from rebot_pingpong_real.perception.camera import RealSenseCamera

DEFAULT_CHARUCO = PROJECT_ROOT / "configs" / "charuco.yaml"
WIN = "calibrate_extrinsics"


def _camera_cfg(args, width: int, height: int, fps: int):
  cfg = copy.deepcopy(load_config(args.config).camera)
  if getattr(args, "serial", None):
    cfg.serial = args.serial
  cfg.width, cfg.height, cfg.fps = width, height, fps
  cfg.emitter_enabled = False
  if getattr(args, "no_visual_preset", False):
    cfg.visual_preset = None
  cfg.auto_exposure = not args.manual_exposure
  cfg.drain_to_latest = True
  return cfg


def _depth_at(depth_m: np.ndarray, u: float, v: float, r: int = 2) -> float | None:
  h, w = depth_m.shape
  x, y = int(round(u)), int(round(v))
  patch = depth_m[max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)]
  valid = patch[patch > 0]
  return float(np.median(valid)) if valid.size >= 3 else None


def _project(K: np.ndarray, T_cam_world: np.ndarray, p_world: np.ndarray) -> tuple[int, int] | None:
  p = T_cam_world[:3, :3] @ p_world + T_cam_world[:3, 3]
  if p[2] <= 0.05:
    return None
  uv = K @ (p / p[2])
  return int(round(uv[0])), int(round(uv[1]))


# ---------------------------------------------------------------------- board


def cmd_board(args) -> None:
  spec = BoardSpec(**{k: v for k, v in vars(args).items() if k in BoardSpec.__dataclass_fields__ and v is not None})
  for p in save_printable(spec, args.out, args.dpi):
    print(f"[board] wrote {p}")
  print(f"[board] {spec}")
  print("[board] Print at 100% (actual size). Then measure one square and write it in configs/charuco.yaml.")


# ---------------------------------------------------------------------- capture


def cmd_capture(args) -> None:
  spec, placement = load_charuco_config(args.charuco)
  if args.world_board_matrix is None:
    T_world_board = placement.transform()
    placement_meta = vars(placement)
  else:
    T_world_board = np.asarray(args.world_board_matrix, dtype=float).reshape(4, 4)
    if not np.allclose(T_world_board[3], [0, 0, 0, 1]):
      raise ValueError("--world-board-matrix must be a rigid 4x4 homogeneous transform")
    placement_meta = {"mode": "matrix_override", "T_world_board": T_world_board.tolist()}
  detector = CharucoBoardDetector(spec)
  cam = RealSenseCamera(_camera_cfg(args, args.width, args.height, args.fps))
  cam.start()
  K = cam.intrinsics.camera_matrix()
  print(f"[capture] {args.width}x{args.height}  intrinsics {cam.intrinsics}")
  print(f"[capture] board {spec}\n[capture] placement {placement_meta}")
  print("[capture] SPACE: collect frames (keep the camera and board still)   q: quit")

  collecting = args.auto
  poses: list[np.ndarray] = []
  errs: list[float] = []
  depth_checks: list[float] = []
  last_img = None
  try:
    while len(poses) < args.frames:
      f = cam.read()
      if f is None:
        continue
      img = cv2.cvtColor(f.ir, cv2.COLOR_GRAY2BGR)
      det = detector.detect(f.ir, min_corners=args.min_corners)
      status = "board not found"
      if det is not None:
        T_cb, rms = detector.estimate_pose(det, K)
        cv2.aruco.drawDetectedCornersCharuco(img, det.corners.reshape(-1, 1, 2).astype(np.float32),
                                             det.ids.reshape(-1, 1))
        draw_axes(img, K, T_cb, spec.square_length_m * 2)
        status = f"{len(det.ids)} corners  reproj {rms:.2f}px  dist {np.linalg.norm(T_cb[:3, 3]):.3f} m"
        if collecting and rms <= args.max_reproj_px:
          poses.append(T_cb)
          errs.append(rms)
          # Depth cross-check: depth at each corner vs. the PnP distance. A constant
          # ratio != 1 means the square size in configs/charuco.yaml is wrong.
          obj = detector.object_points(det.ids)
          z_pnp = (T_cb[:3, :3] @ obj.T).T[:, 2] + T_cb[2, 3]
          dm = f.depth.astype(np.float32) * f.depth_scale
          for (u, v), zp in zip(det.corners, z_pnp):
            zd = _depth_at(dm, u, v)
            if zd is not None:
              depth_checks.append(zd / zp)
          last_img = img.copy()
      cv2.putText(img, status + (f"  collecting {len(poses)}/{args.frames}" if collecting else "  SPACE: collect"),
                  (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
      if not args.no_window:
        cv2.imshow(WIN, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
          print("[capture] aborted")
          return
        if key == ord(" "):
          collecting = True
  finally:
    cam.stop()
    cv2.destroyAllWindows()

  T_cam_board, spread = average_transforms(poses)
  T_world_cam = T_world_board @ invert_transform(T_cam_board)
  cam_pos = T_world_cam[:3, 3]
  view_dir = T_world_cam[:3, 2]
  depth_ratio = float(np.median(depth_checks)) if depth_checks else None

  print("\n========== result ==========")
  print(f"frames used          : {len(poses)}  (reprojection RMS median {np.median(errs):.3f} px)")
  print(f"pose scatter         : translation std {np.round(spread['translation_std_mm'], 2)} mm, "
        f"rotation max dev {spread['rotation_dev_deg_max']:.3f} deg")
  print(f"board distance       : {np.linalg.norm(T_cam_board[:3, 3]):.3f} m")
  if depth_ratio is not None:
    print(f"depth / PnP distance : {depth_ratio:.4f}  (should be ~1.00; ~{1 / depth_ratio:.3f} x square size if not)")
  print(f"camera position      : {np.round(cam_pos, 4)} m (robot base frame)")
  print(f"camera looks toward  : {np.round(view_dir, 3)}  (z component < 0 = looking down)")
  print("T_world_cam =\n" + np.array2string(T_world_cam, precision=5, suppress_small=True))
  if depth_ratio is not None and abs(depth_ratio - 1) > 0.03:
    print("WARNING: depth and board distance differ by more than 3%: check the printed square size.")

  meta = {
    "created": datetime.now().isoformat(timespec="seconds"),
    "resolution": [args.width, args.height],
    "intrinsics": {"fx": cam.intrinsics.fx, "fy": cam.intrinsics.fy, "ppx": cam.intrinsics.ppx, "ppy": cam.intrinsics.ppy},
    "board": vars(spec),
    "placement": placement_meta,
    "frames": len(poses),
    "reprojection_rms_px_median": float(np.median(errs)),
    "pose_scatter": spread,
    "depth_over_pnp_median": depth_ratio,
    "T_cam_board": T_cam_board,
  }
  Extrinsics(T_world_cam, meta).save(args.out)
  print(f"[capture] saved {args.out}")
  if last_img is not None:
    snap = Path(args.out).with_suffix(".png")
    cv2.imwrite(str(snap), last_img)
    print(f"[capture] snapshot {snap}")


# ---------------------------------------------------------------------- check


def _home_arm_process(cfg, checkpoint, home, ready, stop, failed) -> None:
  """Child process: MIT-mode loop of calibrate_home_gravity.py (same gains / gravity feed-forward as
  run_real.py). Moves to HOME, holds until ``stop``, then rest_pose -> soft release.

  Runs in its own process so that camera / GUI work in the parent cannot starve the ~200 Hz loop
  (a thread there gave 'stale feedback' errors)."""
  import calibrate_home_gravity as chg
  from rebot_pingpong_real.robot.kinematics import ArmKinematics

  m = cfg.motors
  kin = ArmKinematics()
  spec = chg.load_gains(checkpoint)
  kp = np.asarray(m.mit_kp, float) if m.mit_kp is not None else spec.stiffness.copy()
  kd = np.asarray(m.mit_kd, float) if m.mit_kd is not None else spec.damping.copy()
  bias = np.zeros(6) if m.gravity_bias_nm is None else np.asarray(m.gravity_bias_nm, float)
  arm = chg.Arm(m, kp, kd, bool(spec.gravity_compensation), bias, log_n=1)

  # A single late / missing feedback is retried; only a long run of them (or a motor fault) aborts.
  raw_step, bad = arm.step, [0]

  def step() -> None:
    try:
      raw_step()
      bad[0] = 0
    except RuntimeError as ex:
      msg = str(ex)
      if (msg.startswith("stale feedback") or msg.startswith("no feedback")) and bad[0] < 10:
        bad[0] += 1
        print(f"[check] arm: {msg} (retry {bad[0]}/10)")
        return
      raise

  arm.step = step
  try:
    arm.bus.open()
    q0 = arm.bus.wait_feedback(1.0).q
    tol = m.startup_limit_tolerance_rad
    if np.any((q0 < kin.lower - tol) | (q0 > kin.upper + tol)):
      raise RuntimeError(f"Start angles outside the limits: {np.round(q0, 3).tolist()}. "
                         "Motors NOT enabled. Check scripts/check_joints.py.")
    arm.q = q0.copy()
    arm.target = np.clip(q0, kin.lower + m.joint_limit_margin_rad, kin.upper - m.joint_limit_margin_rad)
    arm.bus.enable()
    arm.enabled = True
  except Exception as ex:
    print(f"[check] arm start ERROR: {ex}")
    failed.set()
    ready.set()
    try:
      arm.bus.close()
    except Exception:
      pass
    return
  ready.set()
  try:
    print("[check] moving the arm to HOME ...")
    arm.move(home, m.homing_speed_rad_s)
    print("[check] arm at HOME (held until you quit)")
    while not stop.is_set():
      arm.step()
  except Exception as ex:
    print(f"[check] arm ERROR: {ex}")
  finally:
    try:
      rest = np.asarray(m.rest_pose, float) if m.rest_pose else home
      print("[check] moving the arm to the rest pose ...")
      bad[0] = 0
      arm.move(rest, m.homing_speed_rad_s)
    except Exception as ex:
      print(f"[check] could not reach the rest pose: {ex}")
    arm.soft_release()
    print("[check] motors disabled")
    try:
      arm.bus.close()
    except Exception:
      pass


class HomeHolder:
  """Moves the real arm to HOME in a child process and holds it until stop()."""

  def __init__(self, cfg, checkpoint: Path | None, home: np.ndarray):
    import multiprocessing as mp

    m = cfg.motors
    if m.backend != "motorbridge" or m.mode != "mit":
      raise SystemExit("--move-home needs motors.backend: motorbridge and motors.mode: mit")
    ctx = mp.get_context("spawn")
    self._ready, self._stop, self._failed = ctx.Event(), ctx.Event(), ctx.Event()
    self._proc = ctx.Process(target=_home_arm_process,
                             args=(cfg, checkpoint, np.asarray(home, float), self._ready, self._stop, self._failed),
                             daemon=True)

  def start(self) -> None:
    self._proc.start()
    if not self._ready.wait(timeout=120.0) or self._failed.is_set():
      self._stop.set()
      self._proc.join(timeout=5.0)
      raise SystemExit("Could not start the arm (see the messages above). Motors NOT moved.")

  def stop(self) -> None:
    self._stop.set()
    self._proc.join(timeout=60.0)
    if self._proc.is_alive():
      print("[check] WARNING: the arm process did not finish; terminating it")
      self._proc.terminate()


def cmd_check(args) -> None:
  cfg = load_config(args.config)
  extr = Extrinsics.load(args.extrinsics)
  T_cam_world = extr.T_cam_world
  spec = placement = detector = None
  if Path(args.charuco).exists():
    spec, placement = load_charuco_config(args.charuco)
    detector = CharucoBoardDetector(spec)

  # HOME paddle (forward kinematics) for a visual check against the real arm.
  from rebot_pingpong_real.robot.kinematics import ArmKinematics

  kin = ArmKinematics()
  home = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0]) if args.home is None else np.array(args.home)
  paddle = kin.paddle(home)
  hx, hy = cfg.estimator.racket_half_extent_m
  paddle_corners = [paddle.pos + paddle.R @ np.array([sx * hx, sy * hy, 0.0])
                    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

  holder = None
  if args.move_home:
    holder = HomeHolder(cfg, args.checkpoint, home)
    holder.start()

  cc = _camera_cfg(args, cfg.camera.width, cfg.camera.height, cfg.camera.fps)
  cam = RealSenseCamera(cc)
  try:
    cam.start()
  except BaseException:
    if holder is not None:
      holder.stop()
    raise
  K = cam.intrinsics.camera_matrix()
  clicked: list[tuple[int, int]] = []
  cv2.namedWindow(WIN)
  cv2.setMouseCallback(WIN, lambda e, x, y, *_: clicked.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
  print("[check] click a pixel: world coordinates from depth.   s: screenshot   q: quit")
  marks: list[tuple[tuple[int, int], np.ndarray]] = []
  try:
    while True:
      f = cam.read()
      if f is None:
        continue
      img = cv2.cvtColor(f.ir, cv2.COLOR_GRAY2BGR)
      dm = f.depth.astype(np.float32) * f.depth_scale

      draw_axes(img, K, T_cam_world, 0.10, 2)  # Robot base frame (world origin).
      o = _project(K, T_cam_world, np.zeros(3))
      if o:
        cv2.putText(img, "base", (o[0] + 5, o[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

      pts = [_project(K, T_cam_world, p) for p in paddle_corners]
      if all(pts):
        cv2.polylines(img, [np.array(pts)], True, (0, 255, 255), 1)
      c = _project(K, T_cam_world, paddle.pos)
      if c:
        cv2.drawMarker(img, c, (0, 255, 255), cv2.MARKER_CROSS, 10, 1)
        cv2.putText(img, "HOME paddle", (c[0] + 6, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

      line = ""
      if detector is not None:
        T_wb = placement.transform()
        det = detector.detect(f.ir, min_corners=4)
        if det is not None:
          obj = detector.object_points(det.ids)
          pred = [_project(K, T_cam_world, T_wb[:3, :3] @ p + T_wb[:3, 3]) for p in obj]
          errs = [np.hypot(p[0] - u, p[1] - v) for p, (u, v) in zip(pred, det.corners) if p]
          for p, (u, v) in zip(pred, det.corners):
            cv2.circle(img, (int(u), int(v)), 3, (0, 255, 0), 1)
            if p:
              cv2.drawMarker(img, p, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 6, 1)
          if errs:
            line = f"board corners: predicted (magenta) vs detected (green): mean {np.mean(errs):.2f}px max {np.max(errs):.2f}px"

      for x, y in clicked:
        z = _depth_at(dm, x, y)
        if z is None:
          print(f"[check] pixel ({x},{y}): no depth")
          continue
        p_world = extr.cam_to_world(cam.intrinsics.deproject(x, y, z))
        print(f"[check] pixel ({x},{y}) depth {z:.3f} m -> world [{p_world[0]:+.4f} {p_world[1]:+.4f} {p_world[2]:+.4f}] m")
        marks.append(((x, y), p_world))
      clicked.clear()
      for (x, y), p in marks[-5:]:
        cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
        cv2.putText(img, f"[{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}]", (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

      cv2.putText(img, line, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
      cv2.imshow(WIN, img)
      key = cv2.waitKey(1) & 0xFF
      if key == ord("q"):
        break
      if key == ord("s"):
        p = Path(args.extrinsics).with_name("check_" + datetime.now().strftime("%H%M%S") + ".png")
        cv2.imwrite(str(p), img)
        print(f"[check] saved {p}")
  finally:
    cam.stop()
    cv2.destroyAllWindows()
    if holder is not None:
      holder.stop()


# ---------------------------------------------------------------------- main


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--config", type=Path, default=None, help="Default: configs/real_robot.yaml")
  sub = ap.add_subparsers(dest="cmd", required=True)

  b = sub.add_parser("board", help="Write the printable A3 board")
  b.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "charuco_a3")
  b.add_argument("--dpi", type=int, default=300)
  b.add_argument("--squares-x", dest="squares_x", type=int)
  b.add_argument("--squares-y", dest="squares_y", type=int)
  b.add_argument("--square-length-m", dest="square_length_m", type=float)
  b.add_argument("--marker-length-m", dest="marker_length_m", type=float)
  b.add_argument("--dictionary", type=str)

  c = sub.add_parser("capture", help="Estimate T_world_cam")
  c.add_argument("--charuco", type=Path, default=DEFAULT_CHARUCO)
  c.add_argument("--serial", help="RealSense serial; required when multiple cameras are connected")
  c.add_argument("--out", type=Path, default=PROJECT_ROOT / "configs" / "extrinsics.yaml")
  c.add_argument("--width", type=int, default=1280)
  c.add_argument("--height", type=int, default=720)
  c.add_argument("--fps", type=int, default=30)
  c.add_argument("--frames", type=int, default=30)
  c.add_argument("--min-corners", type=int, default=8)
  c.add_argument("--max-reproj-px", type=float, default=1.0)
  c.add_argument("--auto", action="store_true", help="Start collecting immediately")
  c.add_argument("--no-window", action="store_true", help="No preview (implies --auto)")
  c.add_argument("--manual-exposure", action="store_true", help="Keep the config exposure instead of auto exposure")
  c.add_argument("--no-visual-preset", action="store_true",
                 help="Do not set the D4xx visual preset (needed by some USB2 connections)")
  c.add_argument("--world-board-matrix", type=float, nargs=16, metavar="T",
                 help="Optional row-major T_world_board override; avoids changing charuco.yaml")

  k = sub.add_parser("check", help="Overlay the calibration on the live image")
  k.add_argument("--extrinsics", type=Path, default=PROJECT_ROOT / "configs" / "extrinsics.yaml")
  k.add_argument("--serial", help="RealSense serial; required when multiple cameras are connected")
  k.add_argument("--charuco", type=Path, default=DEFAULT_CHARUCO)
  k.add_argument("--home", type=float, nargs=6, default=None, help="Joint angles of the drawn paddle [rad]")
  k.add_argument("--manual-exposure", action="store_true")
  k.add_argument("--no-visual-preset", action="store_true")
  k.add_argument("--move-home", action="store_true",
                 help="Move the real arm to HOME (slowly) while checking; on quit it returns to rest_pose "
                      "and releases. Moves the arm!")
  k.add_argument("--checkpoint", type=Path, default=None,
                 help="With --move-home: model_XXXX.pt of a training run (for the PD gains). "
                      "Default: read the gains from the current code (slow)")

  args = ap.parse_args()
  if args.cmd == "capture" and args.no_window:
    args.auto = True
  {"board": cmd_board, "capture": cmd_capture, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
  main()
