#!/usr/bin/env python3
"""Compare training runs of different experiments (e.g. MLP vs recurrent actor).

For every run directory given (or every run under the experiment dirs whose name
contains --match), prints the mean of the last --tail iterations of:

  hits      Episode_Metrics/hits_per_episode
  ep_len    Train/mean_episode_length [steps]
  reward    Train/mean_reward
  arate_r   Episode_Reward/action_rate_l2 (per episode, already weighted)
  std       Policy/mean_std (if logged)
  iters     last logged iteration

and draws one PNG with hits / episode length / reward / action_rate curves of all
runs overlaid (EMA smoothed), so runs trained with different conditions can be put
side by side. The numbers come from training (each run's own condition); use
eval_policy_robustness.py to compare under identical conditions.

  uv run python scripts/compare_training_runs.py \\
      logs/rsl_rl/rebot_b601_dm_pingpong_wrist_dr_curriculum \\
      logs/rsl_rl/rebot_b601_dm_pingpong_wrist_dr_curriculum_recurrent \\
      --match 2026121 --out logs/grid/compare.png --tsv logs/grid/compare.tsv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_training_rewards import (  # noqa: E402
  GRID,
  SURFACE,
  TEXT,
  TEXT_2,
  ema,
  load_scalars,
  plt,
)

TAGS = {
  "hits": "Episode_Metrics/hits_per_episode",
  "ep_len": "Train/mean_episode_length",
  "reward": "Train/mean_reward",
  "arate_r": "Episode_Reward/action_rate_l2",
  "std": "Policy/mean_std",
}
COLORS = ["#257de0", "#f47230", "#00b894", "#b558d6", "#d6a000", "#e0457b", "#5b6b7a",
          "#2f9e44", "#8f5a2a", "#0b7285"]


def find_runs(paths: list[Path], match: str) -> list[Path]:
  runs = []
  for p in paths:
    if list(p.glob("events.out.tfevents*")):
      runs.append(p)
    else:
      runs += sorted(d for d in p.iterdir() if d.is_dir() and match in d.name
                     and list(d.glob("events.out.tfevents*")))
  return runs


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("paths", nargs="+", type=Path, help="run dirs or experiment dirs")
  ap.add_argument("--match", default="")
  ap.add_argument("--tail", type=int, default=200)
  ap.add_argument("--smooth", type=float, default=0.95)
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--tsv", type=Path, default=None)
  args = ap.parse_args()

  runs = find_runs(args.paths, args.match)
  rows, data = [], {}
  for r in runs:
    s = load_scalars(r)
    data[r] = s
    row = {"run": r.name}
    for k, tag in TAGS.items():
      if tag in s and s[tag][1]:
        row[k] = float(np.mean(s[tag][1][-args.tail:]))
      else:
        row[k] = float("nan")
    row["iters"] = s[TAGS["reward"]][0][-1] if TAGS["reward"] in s else -1
    rows.append(row)

  cols = ["hits", "ep_len", "reward", "arate_r", "std", "iters"]
  lines = ["\t".join(["run"] + cols)]
  for row in rows:
    lines.append("\t".join([row["run"]] + [f"{row[c]:.4g}" for c in cols]))
  print("\n".join(lines))
  if args.tsv:
    args.tsv.parent.mkdir(parents=True, exist_ok=True)
    args.tsv.write_text("\n".join(lines) + "\n")

  if args.out:
    keys = ["hits", "ep_len", "reward", "arate_r"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), facecolor=SURFACE)
    for ax, k in zip(axes.flat, keys):
      for i, r in enumerate(runs):
        tag = TAGS[k]
        if tag not in data[r]:
          continue
        x, y = data[r][tag]
        ax.plot(x, ema(y, args.smooth), color=COLORS[i % len(COLORS)], lw=1.4,
                ls="-" if "gru" in r.name else "--", label=r.name.split("_", 2)[-1])
      ax.set_title(f"{TAGS[k]} (EMA {args.smooth})", color=TEXT, fontsize=10)
      ax.grid(color=GRID)
      ax.tick_params(colors=TEXT_2)
      ax.set_xlabel("iteration", color=TEXT_2)
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
  main()
