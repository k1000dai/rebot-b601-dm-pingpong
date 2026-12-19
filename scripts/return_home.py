"""Move the arm slowly to HOME from wherever it is and keep holding it (torque stays ON).

  uv run python scripts/return_home.py --i-understand-this-moves-the-arm
Uses the homing speed of configs/real_robot.yaml (motors.homing_speed_rad_s) and the training PD gains of --checkpoint
(default: the DR3 wrist run). Read-only check first with --dry-run (prints the current pose and the distance to HOME).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
from rebot_pingpong_real.config import load_config
from rebot_pingpong_real.robot.gravity import GravityModel
from rebot_pingpong_real.robot.motor_bus import MotorbridgeBus
sys.path.insert(0, str(Path(__file__).parent)); import sim_real_step_test as st

ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--i-understand-this-moves-the-arm", action="store_true")
a = ap.parse_args(); cfg = load_config(None)
KP = np.array([45.0, 45.0, 45.0, 105.27, 247.73, 200.0]); KD = np.array([5.0, 5.0, 5.0, 4.9, 4.9, 1.42])
bus = MotorbridgeBus(cfg.motors, KP, KD); bus.open(); fb = bus.wait_feedback(1.0)
print("pose", np.round(fb.q, 3), "| distance to HOME", np.round(fb.q - st.HOME, 3))
if a.dry_run: bus.close(); sys.exit(0)
if not a.i_understand_this_moves_the_arm: bus.close(); sys.exit("add --i-understand-this-moves-the-arm")
g = GravityModel(); bus.enable(); st._ramp(bus, fb.q, st.HOME, cfg.motors.homing_speed_rad_s, 200.0, [], g)
print("at HOME, holding (torque ON)."); 
try:
  while True:
    s = bus.read(); bus.send(st.HOME, g(s.q)); time.sleep(0.005)
except KeyboardInterrupt:
  pass
finally:
  bus.close()
