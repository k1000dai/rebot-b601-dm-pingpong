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

Fix a zero-point offset of one joint (e.g. joint1 looks ~10 deg off to the right at HOME):
hold the joint BY HAND exactly at its true zero (joint1: the arm straight along the base +x axis,
e.g. aligned with the board edge / a ruler), then
  uv run python scripts/check_joints.py --zero-joint 1          # print the new offset_rad
  uv run python scripts/check_joints.py --zero-joint 1 --write  # and write it to the config
The new offset is the motor angle read now: q_motor = direction * 0 + offset_rad.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np

from rebot_pingpong_real.config import JOINT_NAMES, ROBOT_XML, load_config
from rebot_pingpong_real.robot.kinematics import ArmKinematics
from rebot_pingpong_real.robot.motor_bus import MotorbridgeBus


def _zero_joint(args, cfg, bus) -> None:
  from rebot_pingpong_real.config import DEFAULT_CONFIG_PATH

  i = args.zero_joint - 1
  j = cfg.motors.joints[i]
  bus.wait_feedback(1.0)
  qs = []
  for _ in range(40):
    bus.request_feedback()
    time.sleep(0.05)
    fb = bus.read()
    if fb is not None:
      qs.append(fb.q[i])
  if len(qs) < 20:
    raise SystemExit("no feedback")
  qs = np.array(qs)
  q_read = float(qs.mean())
  if qs.std() > np.radians(0.3):
    raise SystemExit(f"joint{args.zero_joint} is moving (std {np.degrees(qs.std()):.2f} deg): hold it still")
  # q_joint = direction * (q_motor - offset) -> at the true zero q_motor = offset_new
  q_motor = j.direction * q_read + j.offset_rad
  print(f"[zero] joint{args.zero_joint}: reads {np.degrees(q_read):+.2f} deg now (direction {j.direction}, "
        f"offset_rad {j.offset_rad:+.4f})")
  print(f"[zero] -> new offset_rad = {q_motor:+.4f}  (was {j.offset_rad:+.4f}; change {np.degrees(q_motor - j.offset_rad):+.2f} deg)")
  if not args.write:
    print("[zero] not written (add --write).")
    return
  path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
  text = path.read_text(encoding="utf-8")
  pat = re.compile(rf"^(\s*- \{{name: {j.name},.*?offset_rad: )[-+0-9.eE]+(\}})", re.M)
  if not pat.search(text):
    raise SystemExit(f"Could not find the {j.name} line in {path}")
  path.write_text(pat.sub(lambda m: f"{m.group(1)}{q_motor:.4f}{m.group(2)}", text, count=1), encoding="utf-8")
  print(f"[zero] wrote offset_rad {q_motor:.4f} to {path}")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--config", type=Path, default=None)
  ap.add_argument("--no-viewer", action="store_true")
  ap.add_argument("--hz", type=float, default=20.0)
  ap.add_argument("--zero-joint", type=int, default=None, choices=range(1, 7), metavar="N",
                  help="Treat the current pose of joint N as its zero and compute offset_rad")
  ap.add_argument("--write", action="store_true", help="With --zero-joint: write offset_rad to the config")
  args = ap.parse_args()

  cfg = load_config(args.config)
  kin = ArmKinematics()
  n = len(JOINT_NAMES)
  bus = MotorbridgeBus(cfg.motors, np.zeros(n), np.zeros(n))
  bus.open()
  if args.zero_joint is not None:
    try:
      _zero_joint(args, cfg, bus)
    finally:
      bus.close()
    return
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
