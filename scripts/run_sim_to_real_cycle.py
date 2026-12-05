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
import json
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


def write_status(path: Path, **values: object) -> None:
  """Write progress atomically so an unattended job has an inspectable state."""
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(values, indent=2) + "\n")
  temporary.replace(path)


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
  ap.add_argument("--include-existing-logs", action="store_true",
                  help=("Also fit older logs. Disabled by default so a new, consistent "
                        "excitation sweep is not distorted by traces from another setup."))
  ap.add_argument("--run-dir", type=Path, default=None,
                  help="Directory for immutable cycle status and correction manifest.")
  ap.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  args = ap.parse_args()
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("Refusing hardware cycles: add --i-understand-this-moves-the-arm")

  root = Path(__file__).resolve().parents[1]
  step_script = root / "scripts" / "sim_real_step_test.py"
  fit_script = root / "scripts" / "fit_sim_to_real_actuator.py"
  logs_dir = root / "logs" / "step_test"
  all_logs = logs_for_joint(logs_dir, args.joint) if args.include_existing_logs else []
  # A fresh joint has no prior trace.  Its first guarded vibration becomes the
  # initial training datum before fitting, so a full-arm run need not rely on
  # old logs whose provenance may be unknown.

  run_dir = args.run_dir or root / "logs" / "sim_to_real_cycles" / (
    f"joint{args.joint}_{time.strftime('%Y%m%d_%H%M%S')}"
  )
  status_path = run_dir / "status.json"
  correction_history: list[dict[str, object]] = []
  write_status(
    status_path, state="running", joint=args.joint, requested_rounds=args.rounds,
    completed_rounds=0, train_iterations=args.train_iterations,
    include_existing_logs=args.include_existing_logs, initial_log_count=len(all_logs), corrections=[],
  )

  try:
    for round_idx, (amplitude, frequency) in enumerate(EXCITATIONS[:args.rounds], start=1):
      write_status(
        status_path, state="running", phase="hardware_identification", joint=args.joint,
        requested_rounds=args.rounds, completed_rounds=round_idx - 1,
        current_round=round_idx, corrections=correction_history,
      )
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
      result = json.loads(correction.read_text())
      correction_history.append({
        "round": round_idx, "path": str(correction),
        "aggregate_rmse_deg": result["aggregate_rmse_deg"],
        "correction": result,
      })
      # A manifest is accepted by the action term and lets later multi-joint runs
      # train against every correction collected so far.
      manifest = {
        "model": "sim_to_real_actuator_manifest_v1",
        "joint": args.joint,
        "latest_round": round_idx,
        "corrections": [item["correction"] for item in correction_history[-1:]],
        "history": correction_history,
      }
      manifest_path = run_dir / "actuator_corrections.json"
      manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

      if args.train_iterations > 0:
        write_status(
          status_path, state="running", phase="corrected_simulation_training", joint=args.joint,
          requested_rounds=args.rounds, completed_rounds=round_idx - 1,
          current_round=round_idx, corrections=correction_history,
        )
        run([
          "train", "Mjlab-PingPong-Bounce-Rebot-B601-DM",
          "--env.scene.num-envs", str(args.num_envs),
          "--env.actions.joint-pos.actuator-correction-json", str(manifest_path),
          "--agent.max-iterations", str(args.train_iterations),
          "--agent.save-interval", str(args.train_iterations),
          "--agent.experiment-name", f"corrected_joint{args.joint}_round{round_idx}",
        ])
      write_status(
        status_path, state="running", phase="round_complete", joint=args.joint,
        requested_rounds=args.rounds, completed_rounds=round_idx,
        current_round=round_idx, corrections=correction_history,
      )
  except BaseException as exc:
    write_status(
      status_path, state="failed", joint=args.joint, requested_rounds=args.rounds,
      completed_rounds=len(correction_history), error=f"{type(exc).__name__}: {exc}",
      corrections=correction_history,
    )
    raise
  write_status(
    status_path, state="complete", joint=args.joint, requested_rounds=args.rounds,
    completed_rounds=args.rounds, corrections=correction_history,
    correction_manifest=str(run_dir / "actuator_corrections.json"),
  )
  print(f"[cycle] complete; status: {status_path}", flush=True)


if __name__ == "__main__":
  main()
