"""Plot training curves (rewards, episode length) from TensorBoard logs as PNG.

Two modes:

  run   One training run -> <run_dir>/reward_curves.png (or --out).
        Small multiples: mean reward, mean episode length and every reward term
        (Episode_Reward/*), one panel each.

        uv run python scripts/plot_training_rewards.py run logs/rsl_rl/<exp>/<run>

  grid  Grid search runs named ..._bounce<B>_arate<A>_mount<M>[_hvel<H>] -> one PNG
        per metric. Panels: one row per action_rate_l2 weight, one column per (paddle
        mount tilt, post-hit horizontal speed penalty weight); in each panel one line
        per bounce direction std.

        uv run python scripts/plot_training_rewards.py grid logs/rsl_rl/<exp> \
            --match <grid id> --out-dir logs/grid/<grid id>

Curves are smoothed with an exponential moving average (--smooth, 0 = off); the raw
values are drawn faintly behind the smoothed line.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # No display needed (GPU server).
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import (  # noqa: E402
  EventAccumulator,
)

# Light theme of the reference chart palette (dataviz skill, references/palette.md).
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
# Categorical slots 1-3 (blue, orange, aqua): the three that pass the all-pairs
# colorblind checks; line styles add a second, non-color cue.
SERIES = ["#257de0", "#f47230", "#00b894"]
LINESTYLES = ["-", "--", ":"]

MAIN_TAGS = ["Train/mean_reward", "Train/mean_episode_length"]
TITLES = {
  "Train/mean_reward": "Mean reward (total)",
  "Train/mean_episode_length": "Mean episode length [steps]",
  "Policy/mean_std": "Policy action std (exploration)",
}
RUN_NAME_RE = re.compile(
  r"bounce(?P<b>[-\d.]+)_arate(?P<a>[-\d.]+)_mount(?P<m>[-\d.]+)(?:_hvel(?P<h>[-\d.]+))?"
)


def load_scalars(run_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
  ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})  # 0 = keep all
  ea.Reload()
  out = {}
  for tag in ea.Tags()["scalars"]:
    events = ea.Scalars(tag)
    out[tag] = ([e.step for e in events], [e.value for e in events])
  return out


def ema(values: list[float], alpha: float) -> list[float]:
  if alpha <= 0.0 or not values:
    return list(values)
  out, s = [], values[0]
  for v in values:
    s = alpha * s + (1.0 - alpha) * v
    out.append(s)
  return out


def style_axes(ax, title: str) -> None:
  ax.set_facecolor(SURFACE)
  ax.set_title(title, color=TEXT, fontsize=10, loc="left")
  ax.grid(True, color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
  ax.tick_params(colors=TEXT_2, labelsize=8)
  ax.set_xlabel("iteration", color=TEXT_2, fontsize=8)


def label_line_ends(ax, ends: list[tuple[float, float, str]], min_gap: float = 0.06) -> None:
  """Write each label right of its line end, pushed apart vertically so that labels
  are at least ``min_gap`` (fraction of the axes height) apart."""
  if not ends:
    return
  lo, hi = ax.get_ylim()
  span = (hi - lo) or 1.0
  order = sorted(range(len(ends)), key=lambda k: ends[k][1])
  pos = [(ends[k][1] - lo) / span for k in order]
  for n in range(1, len(pos)):
    pos[n] = max(pos[n], pos[n - 1] + min_gap)
  for k, p in zip(order, pos):
    x, _, text = ends[k]
    ax.annotate(text, (x, lo + p * span), xytext=(4, 0), textcoords="offset points",
                color=TEXT_2, fontsize=8, va="center", annotation_clip=False)


def plot_run(run_dir: Path, out: Path, smooth: float) -> Path:
  data = load_scalars(run_dir)
  terms = sorted(t for t in data if t.startswith("Episode_Reward/"))
  tags = [t for t in MAIN_TAGS + ["Policy/mean_std"] if t in data] + terms
  if not tags:
    raise SystemExit(f"No training scalars in {run_dir} (has training started?)")
  ncols = 4
  nrows = math.ceil(len(tags) / ncols)
  fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 2.8 * nrows), squeeze=False)
  fig.patch.set_facecolor(SURFACE)
  for ax, tag in zip(axes.flat, tags):
    steps, values = data[tag]
    if smooth > 0.0:
      ax.plot(steps, values, color=SERIES[0], linewidth=1.0, alpha=0.2)
    ax.plot(steps, ema(values, smooth), color=SERIES[0], linewidth=2.0)
    style_axes(ax, TITLES.get(tag, tag.replace("Episode_Reward/", "reward: ")))
  for ax in list(axes.flat)[len(tags):]:
    ax.set_visible(False)
  last = data[tags[0]][0][-1]
  fig.suptitle(f"{run_dir.name}  (up to iteration {last})", color=TEXT, fontsize=12, x=0.01, ha="left")
  fig.tight_layout()
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=110, facecolor=SURFACE)
  plt.close(fig)
  return out


def plot_grid(exp_dir: Path, match: str, out_dir: Path, smooth: float) -> list[Path]:
  runs = {}
  for d in sorted(p for p in exp_dir.iterdir() if p.is_dir() and match in p.name):
    m = RUN_NAME_RE.search(d.name)
    if m is None or not any(d.glob("events.out.tfevents.*")):
      continue
    h = float(m["h"]) if m["h"] is not None else None  # None: run without hvel in its name
    runs[(float(m["a"]), float(m["m"]), h, float(m["b"]))] = d
  if not runs:
    raise SystemExit(f"No grid runs matching '{match}' with logs in {exp_dir}")
  arates = sorted({k[0] for k in runs}, reverse=True)  # -0.01 (weak) first
  # Columns: (mount tilt, hvel weight); hvel 0 (weak) first, runs without hvel before.
  cols = sorted({(k[1], k[2]) for k in runs},
                key=lambda c: (c[0], c[1] is not None, -(c[1] or 0.0)))
  bounces = sorted({k[3] for k in runs})
  if len(bounces) > len(SERIES):
    raise SystemExit(f"At most {len(SERIES)} bounce values per panel, got {bounces}")
  data = {k: load_scalars(d) for k, d in runs.items()}
  outs = []
  for tag in MAIN_TAGS + ["Episode_Reward/bounce_contact", "Episode_Reward/action_rate_l2",
                          "Episode_Reward/post_hit_hvel", "Policy/mean_std"]:
    fig, axes = plt.subplots(
      len(arates), len(cols), figsize=(5.0 * len(cols), 3.4 * len(arates)),
      squeeze=False, sharex=True, sharey=True,
    )
    fig.patch.set_facecolor(SURFACE)
    for i, a in enumerate(arates):
      for j, (mt, h) in enumerate(cols):
        ax = axes[i][j]
        title = f"action_rate_l2 {a:g}, mount tilt {mt:g} deg"
        style_axes(ax, title if h is None else f"{title}, hvel {h:g}")
        ends = []  # (x, y, label) of each line end, labeled after all lines are drawn
        for s, b in enumerate(bounces):
          d = data.get((a, mt, h, b))
          if d is None or tag not in d:
            continue
          steps, values = d[tag]
          y = ema(values, smooth)
          ax.plot(steps, y, color=SERIES[s], linestyle=LINESTYLES[s], linewidth=2.0,
                  label=f"bounce std {b:g} deg")
          ends.append((steps[-1], y[-1], f"{b:g}"))
        label_line_ends(ax, ends)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if not handles:
      plt.close(fig)
      continue
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle(f"{TITLES.get(tag, tag)}  [{match}]", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = out_dir / f"grid_{tag.replace('/', '_')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    outs.append(out)
  return outs


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="mode", required=True)
  r = sub.add_parser("run", help="plot one run")
  r.add_argument("run_dir", type=Path)
  r.add_argument("--out", type=Path, default=None, help="default: <run_dir>/reward_curves.png")
  g = sub.add_parser("grid", help="compare grid search runs")
  g.add_argument("exp_dir", type=Path, help="logs/rsl_rl/<experiment name>")
  g.add_argument("--match", default="", help="only runs whose folder name contains this")
  g.add_argument("--out-dir", type=Path, required=True)
  for p in (r, g):
    p.add_argument("--smooth", type=float, default=0.9, help="EMA factor in [0, 1); 0 = raw")
  args = ap.parse_args()
  if args.mode == "run":
    out = plot_run(args.run_dir, args.out or args.run_dir / "reward_curves.png", args.smooth)
    print(f"saved {out}")
  else:
    for out in plot_grid(args.exp_dir, args.match, args.out_dir, args.smooth):
      print(f"saved {out}")


if __name__ == "__main__":
  main()
