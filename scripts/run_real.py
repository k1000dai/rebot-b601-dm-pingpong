"""Run a trained policy on the real reBot B601-DM with the D435 perception.

  uv run python scripts/run_real.py \
      --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
      --extrinsics configs/extrinsics.yaml

  # Without the arm (motors simulated by a MuJoCo arm with the training-env actuators,
  # so it moves like in training): camera + perception + policy only, to check the
  # whole loop before powering the arm.
  uv run python scripts/run_real.py --checkpoint ... --extrinsics ... --no-robot --show

  # Arm held at HOME, the policy never starts: record ball drops on the HOME paddle
  # (camera.db3 + frame_log.npz) for scripts/test_ball_detection.py --run-log.
  uv run python scripts/run_real.py --checkpoint ... --extrinsics ... --hold-home --record

Two processes are started (see docs/real_robot_guide.md):
  process 1 (this one): camera -> perception -> policy -> joint target, per frame
  process 2 (motors)  : motorbridge I/O, joint states, watchdog, homing / rest pose

Logs: logs/real/<date_time>/ (frame_log.npz, motor_log.npz, config.json, ...).
Analyze with scripts/analyze_run_log.py.
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

from rebot_pingpong_real.config import PROJECT_ROOT, load_config
from rebot_pingpong_real.runner import RealRobotRunner


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", required=True, type=Path, help="model_XXXX.pt of a training run")
  ap.add_argument("--extrinsics", required=True, type=Path, help="Output of calibrate_extrinsics.py capture")
  ap.add_argument("--config", type=Path, default=None, help="Default: configs/real_robot.yaml")
  ap.add_argument("--no-robot", action="store_true",
                  help="No arm: simulated motors (a MuJoCo arm that moves like the training env)")
  ap.add_argument("--no-robot-backend", choices=("sim", "fake"), default="sim",
                  help="With --no-robot: 'sim' (default, training-env dynamics) or 'fake' "
                       "(first-order lag, the old behavior)")
  ap.add_argument("--record", action="store_true", help="Also record the camera to camera.db3 in the log dir")
  ap.add_argument("--show", action="store_true",
                  help="Show the perception overlay (every 3rd frame; adds CPU load)")
  ap.add_argument("--log-dir", type=Path, default=None)
  ap.add_argument("--aux-serial", default=None,
                  help="Serial of a second RealSense whose ball observations are added to the estimator")
  ap.add_argument("--aux-extrinsics", type=Path, default=None,
                  help="Extrinsics of the second camera (calibrate_extrinsics.py capture --serial ...)")
  ap.add_argument("--hold-home", action="store_true",
                  help="Never start the policy: hold the arm at HOME (perception and logs run as usual)")
  args = ap.parse_args()

  cfg = load_config(args.config)
  if args.no_robot:
    cfg.motors.backend = args.no_robot_backend
  # Joint target limits depend on the policy type, taken from the checkpoint's run directory
  # name: a token 'all' = all-joints policy (joint1/2 move), 'wrist' = wrist policy.
  tokens = set(re.split(r"[^a-z0-9]+", args.checkpoint.resolve().parent.name.lower()))
  is_all, is_wrist = "all" in tokens, "wrist" in tokens
  if is_all and not is_wrist and cfg.motors.max_target_from_home_rad_all is not None:
    cfg.motors.max_target_from_home_rad = list(cfg.motors.max_target_from_home_rad_all)
    print(f"[run_real] all-joints checkpoint: max_target_from_home_rad = {cfg.motors.max_target_from_home_rad}")
  elif is_wrist and not is_all:
    print(f"[run_real] wrist checkpoint: max_target_from_home_rad = {cfg.motors.max_target_from_home_rad}")
  else:
    print("[run_real] WARNING: cannot tell 'all' / 'wrist' from the checkpoint directory name "
          f"'{args.checkpoint.resolve().parent.name}'; using max_target_from_home_rad = "
          f"{cfg.motors.max_target_from_home_rad}")
  log_dir = args.log_dir or PROJECT_ROOT / "logs" / "real" / datetime.now().strftime("%Y%m%d_%H%M%S")
  # Which checkpoint this run used (path relative to the project root when it is inside it).
  ckpt = args.checkpoint.resolve()
  try:
    ckpt = ckpt.relative_to(PROJECT_ROOT)
  except ValueError:
    pass
  log_dir.mkdir(parents=True, exist_ok=True)
  (log_dir / "model.txt").write_text(f"{ckpt}\n")
  runner = RealRobotRunner(cfg, args.checkpoint, args.extrinsics, log_dir, record_bag=args.record, show=args.show,
                           aux_serial=args.aux_serial, aux_extrinsics_path=args.aux_extrinsics,
                           hold_home=args.hold_home)
  runner.run()


if __name__ == "__main__":
  main()
