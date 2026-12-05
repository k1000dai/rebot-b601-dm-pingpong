"""Run a guarded sim-to-real identification cycle for one joint.

Each round performs:
  1. a small, envelope-limited real-robot vibration test;
  2. fitting of the actuator correction from all collected logs;
  3. an optional short PPO run whose simulator uses that correction JSON.

The hardware step requires the explicit acknowledgement flag. Every vibration
returns to the measured starting pose and uses the configured gradual release.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


# Covers low frequency, larger displacement, and higher frequency without
# exceeding the limits enforced by sim_real_step_test.py.
EXCITATIONS = (
  (0.02, 1.0),
  (0.03, 2.0),
  (0.04, 2.0),
  (0.02, 3.0),
)


def run(command: list[str]) -> None:
  print("+", " ".join(command), flush=True)
  subprocess.run(command, check=True)


def latest_vibration(directory: Path, before: set[Path]) -> Path:
  new = set(directory.glob("real_vibration_*.npz")) - before
  if len(new) != 1:
    raise RuntimeError(f"Expected one new vibration log, found {sorted(map(str, new))}")
  return new.pop()


def logs_for_joint(directory: Path, joint: int) -> list[Path]:
  """Return only real logs whose embedded zero-based joint index matches."""
  result = []
  for path in sorted(directory.glob("real_*.npz")):
    try:
      with np.load(path) as data:
        if {"joint", "t", "q", "target"}.issubset(data.files) and int(data["joint"]) == joint - 1:
          result.append(path)
    except (OSError, ValueError, KeyError):
      continue
  return result


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--joint", type=int, choices=range(1, 7), default=6)
  ap.add_argument("--rounds", type=int, default=2, choices=range(1, len(EXCITATIONS) + 1))
  ap.add_argument("--duration", type=float, default=4.0)
  ap.add_argument("--ramp", type=float, default=0.5)
  ap.add_argument("--fit-epochs", type=int, default=3000)
  ap.add_argument("--train-iterations", type=int, default=0,
                  help="Optional PPO iterations after each fit; 0 only identifies the correction.")
  ap.add_argument("--num-envs", type=int, default=256)
  ap.add_argument("--config", type=Path, default=None)
  ap.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  args = ap.parse_args()
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("Refusing hardware cycles: add --i-understand-this-moves-the-arm")

  root = Path(__file__).resolve().parents[1]
  step_script = root / "scripts" / "sim_real_step_test.py"
  fit_script = root / "scripts" / "fit_sim_to_real_actuator.py"
  logs_dir = root / "logs" / "step_test"
  all_logs = logs_for_joint(logs_dir, args.joint)
  if not all_logs:
    raise RuntimeError(f"No usable real logs for joint {args.joint}")

  for round_idx, (amplitude, frequency) in enumerate(EXCITATIONS[:args.rounds], start=1):
    before = set(logs_dir.glob("real_vibration_*.npz"))
    command = [
      sys.executable, str(step_script), "vibrate",
      "--joint", str(args.joint), "--amplitude", str(amplitude),
      "--frequency-hz", str(frequency), "--duration", str(args.duration),
      "--ramp", str(args.ramp), "--i-understand-this-moves-the-arm",
    ]
    if args.config is not None:
      command += ["--config", str(args.config)]
    run(command)
    new_log = latest_vibration(logs_dir, before)
    all_logs.append(new_log)

    output = root / "logs" / "system_id" / f"cycle_{time.strftime('%Y%m%d_%H%M%S')}_round{round_idx}"
    run([
      sys.executable, str(fit_script), *map(str, all_logs),
      "--joint", str(args.joint), "--epochs", str(args.fit_epochs), "--out-dir", str(output),
    ])
    correction = output / "actuator_correction.json"
    print(f"[cycle] correction for round {round_idx}: {correction}", flush=True)

    if args.train_iterations > 0:
      run([
        "train", "Mjlab-PingPong-Bounce-Rebot-B601-DM",
        "--env.scene.num-envs", str(args.num_envs),
        "--env.actions.joint-pos.actuator-correction-json", str(correction),
        "--agent.max-iterations", str(args.train_iterations),
        "--agent.save-interval", str(args.train_iterations),
        "--agent.experiment-name", f"corrected_joint{args.joint}_round{round_idx}",
      ])


if __name__ == "__main__":
  main()
