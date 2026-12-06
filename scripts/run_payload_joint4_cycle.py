"""Calibrate the joint4 residual caused by a distal paddle payload and cable.

The standard gravity model already includes the paddle mass.  This experiment
learns the remaining torque caused by the real paddle's centre-of-mass/fixture
error and cable routing.  It varies the shoulder/elbow slightly around HOME,
then applies only a small joint4 sine.  Every trial returns to its measured
initial pose and softly disables before the next one.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


HOME = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0])
# These keep the wrist near its known-safe HOME while rotating the distal-load
# gravity direction through two symmetric shoulder/elbow configurations.
CENTERS = (
  HOME + np.array([0.0, -0.15, +0.15, 0.0, 0.0, 0.0]),
  HOME,
  HOME + np.array([0.0, +0.15, -0.15, 0.0, 0.0, 0.0]),
)
EXCITATIONS = ((0.02, 1.0), (0.03, 2.0))


def write_status(path: Path, value: dict[str, object]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(value, indent=2) + "\n")
  temporary.replace(path)


def run(command: list[str]) -> None:
  print("+", " ".join(command), flush=True)
  subprocess.run(command, check=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--duration", type=float, default=4.0)
  parser.add_argument("--ramp", type=float, default=0.5)
  parser.add_argument("--fit-epochs", type=int, default=5000)
  parser.add_argument("--train-iterations", type=int, default=100)
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--base-correction-manifest", type=Path, required=True)
  parser.add_argument("--run-dir", type=Path, default=None)
  parser.add_argument("--config", type=Path, default=None)
  parser.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  args = parser.parse_args()
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("Refusing hardware cycles: add --i-understand-this-moves-the-arm")

  root = Path(__file__).resolve().parents[1]
  run_dir = args.run_dir or root / "logs" / "sim_to_real_cycles" / f"payload_joint4_{time.strftime('%Y%m%d_%H%M%S')}"
  status = run_dir / "status.json"
  logs_dir = root / "logs" / "step_test"
  plan = [(center, amplitude, frequency) for center in CENTERS for amplitude, frequency in EXCITATIONS]
  state: dict[str, object] = {"state": "running", "joint": 4, "completed": 0, "planned_trials": len(plan)}
  write_status(status, state)
  logs: list[Path] = []
  try:
    for number, (center, amplitude, frequency) in enumerate(plan, start=1):
      state.update({"phase": "hardware_identification", "current_trial": number, "center_pose": center.tolist()})
      write_status(status, state)
      before = set(logs_dir.glob("real_vibration_*.npz"))
      command = [
        sys.executable, str(root / "scripts" / "sim_real_step_test.py"), "vibrate",
        "--joint", "4", "--center-pose", *map(str, center),
        "--amplitude", str(amplitude), "--frequency-hz", str(frequency),
        "--duration", str(args.duration), "--ramp", str(args.ramp),
        "--i-understand-this-moves-the-arm",
      ]
      if args.config is not None:
        command.extend(["--config", str(args.config)])
      run(command)
      new = set(logs_dir.glob("real_vibration_*.npz")) - before
      if len(new) != 1:
        raise RuntimeError(f"expected one new trace, found {sorted(map(str, new))}")
      logs.append(new.pop())
      state["completed"] = number
      write_status(status, state)

    fit_dir = run_dir / "fit"
    run([
      sys.executable, str(root / "scripts" / "fit_sim_to_real_actuator.py"),
      *map(str, logs), "--joint", "4", "--epochs", str(args.fit_epochs),
      "--pose-aware", "--payload-only", "--payload-phase-joints", "2", "3", "4", "--out-dir", str(fit_dir),
    ])
    base = json.loads(args.base_correction_manifest.read_text())
    fitted = json.loads((fit_dir / "actuator_correction.json").read_text())
    corrections = {int(item["joint"]): item for item in base["corrections"]}
    corrections[4] = fitted
    manifest = {"model": "sim_to_real_actuator_manifest_v3", "corrections": [corrections[j] for j in sorted(corrections)]}
    manifest_path = run_dir / "actuator_corrections.json"
    write_status(manifest_path, manifest)
    if args.train_iterations > 0:
      state["phase"] = "corrected_simulation_training"
      write_status(status, state)
      run([
        "train", "Mjlab-PingPong-Bounce-Rebot-B601-DM",
        "--env.scene.num-envs", str(args.num_envs),
        "--env.actions.joint-pos.actuator-correction-json", str(manifest_path),
        "--agent.max-iterations", str(args.train_iterations),
        "--agent.save-interval", str(args.train_iterations),
        "--agent.experiment-name", "payload_aware_joint4",
      ])
  except BaseException as exc:
    state.update({"state": "failed", "error": f"{type(exc).__name__}: {exc}"})
    write_status(status, state)
    raise
  state.update({"state": "complete", "phase": "complete", "correction_manifest": str(manifest_path)})
  write_status(status, state)
  print(f"[payload-joint4] complete; status: {status}", flush=True)


if __name__ == "__main__":
  main()
