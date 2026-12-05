"""Identify payload gravity and cable drag from safe multi-pose vibration tests.

Only one joint moves at a time.  Each test first moves slowly to its center
pose, vibrates by at most 0.04 rad, returns to its measured initial pose, and
softly disables.  The fitted v2 correction is merged with optional base
correction manifests before a short corrected-simulator PPO run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


EXCITATIONS = ((0.02, 1.0), (0.03, 2.0))


def write_json(path: Path, value: dict[str, object]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(value, indent=2) + "\n")
  temporary.replace(path)


def run(command: list[str]) -> None:
  print("+", " ".join(command), flush=True)
  subprocess.run(command, check=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--joint", type=int, choices=range(1, 7), default=2)
  parser.add_argument("--center-offsets", type=float, nargs="+", default=[-0.20, 0.0, 0.20])
  parser.add_argument("--duration", type=float, default=4.0)
  parser.add_argument("--ramp", type=float, default=0.5)
  parser.add_argument("--fit-epochs", type=int, default=5000)
  parser.add_argument("--train-iterations", type=int, default=100)
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--base-correction-manifest", type=Path, nargs="*", default=[])
  parser.add_argument("--run-dir", type=Path, default=None)
  parser.add_argument("--config", type=Path, default=None)
  parser.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  args = parser.parse_args()
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("Refusing hardware cycles: add --i-understand-this-moves-the-arm")

  root = Path(__file__).resolve().parents[1]
  run_dir = args.run_dir or root / "logs" / "sim_to_real_cycles" / (
    f"pose_aware_joint{args.joint}_{time.strftime('%Y%m%d_%H%M%S')}"
  )
  status = run_dir / "status.json"
  logs_dir = root / "logs" / "step_test"
  traces: list[Path] = []
  plan = [(offset, amplitude, frequency) for offset in args.center_offsets for amplitude, frequency in EXCITATIONS]
  state: dict[str, object] = {"state": "running", "joint": args.joint, "plan": plan, "completed": 0}
  write_json(status, state)
  try:
    for index, (offset, amplitude, frequency) in enumerate(plan, start=1):
      state.update({"phase": "hardware_identification", "current": index})
      write_json(status, state)
      before = set(logs_dir.glob("real_vibration_*.npz"))
      command = [
        sys.executable, str(root / "scripts" / "sim_real_step_test.py"), "vibrate",
        "--joint", str(args.joint), "--center-offset", str(offset),
        "--amplitude", str(amplitude), "--frequency-hz", str(frequency),
        "--duration", str(args.duration), "--ramp", str(args.ramp),
        "--i-understand-this-moves-the-arm",
      ]
      if args.config is not None:
        command.extend(["--config", str(args.config)])
      run(command)
      new = set(logs_dir.glob("real_vibration_*.npz")) - before
      if len(new) != 1:
        raise RuntimeError(f"expected one new log, found {sorted(map(str, new))}")
      traces.append(new.pop())
      state["completed"] = index
      write_json(status, state)

    fit_dir = run_dir / "fit"
    run([
      sys.executable, str(root / "scripts" / "fit_sim_to_real_actuator.py"),
      *map(str, traces), "--joint", str(args.joint), "--epochs", str(args.fit_epochs),
      "--pose-aware", "--out-dir", str(fit_dir),
    ])
    fitted = json.loads((fit_dir / "actuator_correction.json").read_text())
    merged: dict[int, dict[str, object]] = {}
    for path in args.base_correction_manifest:
      source = json.loads(path.read_text())
      for item in source.get("corrections", [source]):
        merged[int(item["joint"])] = item
    merged[args.joint] = fitted
    manifest = {
      "model": "sim_to_real_actuator_manifest_v2",
      "corrections": [merged[joint] for joint in sorted(merged)],
      "pose_aware_joint": args.joint,
      "sources": [str(path) for path in args.base_correction_manifest] + [str(fit_dir)],
    }
    manifest_path = run_dir / "actuator_corrections.json"
    write_json(manifest_path, manifest)
    if args.train_iterations > 0:
      state.update({"phase": "all_joint_corrected_simulation_training"})
      write_json(status, state)
      run([
        "train", "Mjlab-PingPong-Bounce-Rebot-B601-DM",
        "--env.scene.num-envs", str(args.num_envs),
        "--env.actions.joint-pos.actuator-correction-json", str(manifest_path),
        "--agent.max-iterations", str(args.train_iterations),
        "--agent.save-interval", str(args.train_iterations),
        "--agent.experiment-name", f"pose_aware_joint{args.joint}",
      ])
  except BaseException as exc:
    state.update({"state": "failed", "error": f"{type(exc).__name__}: {exc}"})
    write_json(status, state)
    raise
  state.update({"state": "complete", "phase": "complete", "correction_manifest": str(manifest_path)})
  write_json(status, state)
  print(f"[pose-aware-cycle] complete; status: {status}", flush=True)


if __name__ == "__main__":
  main()
