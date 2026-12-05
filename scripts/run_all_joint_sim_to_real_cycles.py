"""Run guarded, sequential sim-to-real identification for several reBot joints.

This is deliberately a *sequential* runner: the arm has one USB motor bus, and
each child run returns to its measured initial pose and softly disables before
the next joint is enabled.  A failed child stops the sequence; it never proceeds
to an untested joint.

The physical motion remains the bounded identification sine from
``sim_real_step_test.py``.  It is not a deployment of the learned ping-pong
policy, which needs camera/extrinsic validation first.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def write_json(path: Path, value: dict[str, object]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(value, indent=2) + "\n")
  temporary.replace(path)


def correction_entries(path: Path) -> list[dict[str, object]]:
  """Read either one fitted correction or an aggregate manifest."""
  data = json.loads(path.read_text())
  entries = data.get("corrections", [data])
  if not isinstance(entries, list):
    raise ValueError(f"{path}: corrections must be a list")
  return entries


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--joints", type=int, nargs="+", choices=range(1, 7), default=[1, 2, 3, 4, 5])
  parser.add_argument("--rounds", type=int, choices=range(1, 5), default=2)
  parser.add_argument("--duration", type=float, default=4.0)
  parser.add_argument("--ramp", type=float, default=0.5)
  parser.add_argument("--fit-epochs", type=int, default=3000)
  parser.add_argument("--train-iterations", type=int, default=100)
  parser.add_argument("--final-train-iterations", type=int, default=0,
                      help="Optional PPO iterations using all fitted joint corrections together.")
  parser.add_argument("--base-correction-manifest", type=Path, nargs="*", default=[],
                      help="Existing corrections retained when refining only selected joints.")
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--config", type=Path, default=None)
  parser.add_argument("--run-dir", type=Path, default=None)
  parser.add_argument("--i-understand-this-moves-the-arm", action="store_true")
  args = parser.parse_args()
  if not args.i_understand_this_moves_the_arm:
    raise SystemExit("Refusing hardware cycles: add --i-understand-this-moves-the-arm")
  if len(set(args.joints)) != len(args.joints):
    raise SystemExit("--joints must not contain duplicates")

  root = Path(__file__).resolve().parents[1]
  run_dir = args.run_dir or root / "logs" / "sim_to_real_cycles" / (
    f"all_joints_{time.strftime('%Y%m%d_%H%M%S')}"
  )
  status_path = run_dir / "status.json"
  state: dict[str, object] = {
    "state": "running", "requested_joints": args.joints, "completed_joints": [],
    "train_iterations_per_round": args.train_iterations, "children": {},
  }
  write_json(status_path, state)

  try:
    for joint in args.joints:
      child_dir = run_dir / f"joint{joint}"
      state.update({"phase": "joint_cycle", "current_joint": joint})
      write_json(status_path, state)
      command = [
        sys.executable, str(root / "scripts" / "run_sim_to_real_cycle.py"),
        "--joint", str(joint), "--rounds", str(args.rounds),
        "--duration", str(args.duration), "--ramp", str(args.ramp),
        "--fit-epochs", str(args.fit_epochs), "--train-iterations", str(args.train_iterations),
        "--num-envs", str(args.num_envs), "--run-dir", str(child_dir),
        "--i-understand-this-moves-the-arm",
      ]
      if args.config is not None:
        command.extend(["--config", str(args.config)])
      print("+", " ".join(command), flush=True)
      subprocess.run(command, check=True)
      child_manifest = child_dir / "actuator_corrections.json"
      child = json.loads(child_manifest.read_text())
      children = state["children"]
      assert isinstance(children, dict)
      children[str(joint)] = {
        "status": str(child_dir / "status.json"),
        "correction": str(child_manifest),
        "latest": child["corrections"],
      }
      completed = state["completed_joints"]
      assert isinstance(completed, list)
      completed.append(joint)
      write_json(status_path, state)
  except BaseException as exc:
    state.update({"state": "failed", "error": f"{type(exc).__name__}: {exc}"})
    write_json(status_path, state)
    raise

  children = state["children"]
  assert isinstance(children, dict)
  merged: dict[int, dict[str, object]] = {}
  for path in args.base_correction_manifest:
    for correction in correction_entries(path):
      merged[int(correction["joint"])] = correction
  for joint in args.joints:
    merged[joint] = children[str(joint)]["latest"][0]
  all_corrections = [merged[joint] for joint in sorted(merged)]
  combined = {
    "model": "sim_to_real_actuator_manifest_v1",
    "joints": args.joints,
    "corrections": all_corrections,
    "source_run": str(run_dir),
    "base_correction_manifests": [str(path) for path in args.base_correction_manifest],
  }
  combined_path = run_dir / "all_joint_actuator_corrections.json"
  write_json(combined_path, combined)
  if args.final_train_iterations > 0:
    state.update({"phase": "all_joint_corrected_simulation_training"})
    write_json(status_path, state)
    command = [
      "train", "Mjlab-PingPong-Bounce-Rebot-B601-DM",
      "--env.scene.num-envs", str(args.num_envs),
      "--env.actions.joint-pos.actuator-correction-json", str(combined_path),
      "--agent.max-iterations", str(args.final_train_iterations),
      "--agent.save-interval", str(args.final_train_iterations),
      "--agent.experiment-name", "corrected_all_joints",
    ]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)
  state.update({
    "state": "complete", "phase": "complete",
    "combined_correction": str(combined_path),
  })
  write_json(status_path, state)
  print(f"[all-joint-cycle] complete; status: {status_path}", flush=True)


if __name__ == "__main__":
  main()
