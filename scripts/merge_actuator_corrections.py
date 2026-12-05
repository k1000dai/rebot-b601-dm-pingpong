"""Combine single-joint or manifest correction JSON files into one manifest.

When the same joint appears more than once, the rightmost input wins.  This is
useful after re-identifying only a subset of joints while retaining the other
validated corrections.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED = {"joint", "tau_s", "gain_per_s", "deadband_rad"}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("inputs", type=Path, nargs="+", help="single correction or manifest JSON files")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--require-joints", type=int, nargs="*", choices=range(1, 7), default=[])
  args = parser.parse_args()

  merged: dict[int, dict[str, object]] = {}
  for path in args.inputs:
    data = json.loads(path.read_text())
    entries = data.get("corrections", [data])
    if not isinstance(entries, list):
      raise ValueError(f"{path}: corrections must be a list")
    for item in entries:
      missing = REQUIRED - set(item)
      if missing:
        raise ValueError(f"{path}: correction missing {sorted(missing)}")
      joint = int(item["joint"])
      merged[joint] = item
  missing = set(args.require_joints) - set(merged)
  if missing:
    raise SystemExit(f"missing requested joint corrections: {sorted(missing)}")
  result = {
    "model": "sim_to_real_actuator_manifest_v1",
    "corrections": [merged[joint] for joint in sorted(merged)],
    "sources": [str(path) for path in args.inputs],
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(result, indent=2) + "\n")
  print(f"saved: {args.out} ({len(merged)} joints)")


if __name__ == "__main__":
  main()
