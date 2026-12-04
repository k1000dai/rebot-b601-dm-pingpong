"""Check joint zero positions and directions BEFORE running anything on the arm.

The motors stay DISABLED (no torque). Move the arm by hand and compare:
  - the joint angles printed here (joint convention of the MJCF / simulation)
  - the MuJoCo viewer, which shows the model at those angles

If a joint moves the wrong way in the viewer, flip its ``direction`` in
configs/real_robot.yaml (motors.joints[i].direction). If it is offset by a constant,
set ``offset_rad`` (q_motor = direction * q_joint + offset_rad), or redo the motor
zero calibration (Seeed wiki).

  uv run python scripts/check_joints.py
  uv run python scripts/check_joints.py --no-viewer
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from rebot_pingpong_real.config import JOINT_NAMES, ROBOT_XML, load_config
from rebot_pingpong_real.robot.kinematics import ArmKinematics
from rebot_pingpong_real.robot.motor_bus import MotorbridgeBus


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--config", type=Path, default=None)
  ap.add_argument("--no-viewer", action="store_true")
  ap.add_argument("--hz", type=float, default=20.0)
  args = ap.parse_args()

  cfg = load_config(args.config)
  kin = ArmKinematics()
  n = len(JOINT_NAMES)
  bus = MotorbridgeBus(cfg.motors, np.zeros(n), np.zeros(n))
  bus.open()
  viewer = None
  try:
    fb = bus.wait_feedback(1.0)
    print("[check] connected. Motors are DISABLED (move the arm by hand). Ctrl+C to quit.")
    if not args.no_viewer:
      import mujoco
      import mujoco.viewer

      viewer = mujoco.viewer.launch_passive(kin.model, kin.data)
    while viewer is None or viewer.is_running():
      bus.request_feedback()
      time.sleep(1.0 / args.hz)
      fb = bus.read()
      if fb is None:
        continue
      p = kin.paddle(fb.q)
      outside = (fb.q < kin.lower) | (fb.q > kin.upper)
      deg = " ".join(f"{np.degrees(x):+7.1f}" for x in fb.q)
      flag = f"  OUTSIDE LIMIT: joints {np.flatnonzero(outside) + 1}" if outside.any() else ""
      print(f"\rq[deg] {deg} | paddle [{p.pos[0]:+.3f} {p.pos[1]:+.3f} {p.pos[2]:+.3f}] m{flag}   ",
            end="", flush=True)
      if viewer is not None:
        with viewer.lock():
          kin.data.qpos[:] = fb.q
          mujoco.mj_forward(kin.model, kin.data)
        viewer.sync()
  except KeyboardInterrupt:
    pass
  finally:
    print()
    if viewer is not None:
      viewer.close()
    bus.close()
  print(f"(model: {ROBOT_XML})")


if __name__ == "__main__":
  main()
