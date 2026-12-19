#!/usr/bin/env python3
"""Print markdown tables (rows = policies, columns = conditions) from eval_policy_robustness.py JSONs.

  uv run python scripts/survival_table.py a.json [b.json ...] [--metric timeout hits jerk_rms qret]
      [--label 'substring=name' ...] [--conds play dr2 occ90 dr2_b20 occ90_b20]
The last result of each (checkpoint, condition) is used. timeout is shown in %.
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--metric", nargs="+", default=["timeout", "hits", "jerk_rms", "qret"])
ap.add_argument("--conds", nargs="+", default=["play", "dr2", "occ90", "dr2_b20", "occ90_b20"])
ap.add_argument("--label", nargs="*", default=[])
a = ap.parse_args()
res = {}
order = []
for f in a.files:
  for r in json.load(open(f)):
    ck = r["checkpoint"]
    if ck not in order:
      order.append(ck)
    res[(ck, r["condition"])] = r
labels = dict(x.split("=", 1) for x in a.label)
def name(ck):
  for k, v in labels.items():
    if k in ck:
      return v
  return ck.split("/")[-2][-40:] + "/" + ck.split("/")[-1]
conds = [c for c in a.conds if any((ck, c) in res for ck in order)]
fmt = {"timeout": lambda v: f"{v*100:.0f}", "hits": lambda v: f"{v:.1f}", "jerk_rms": lambda v: f"{v:.0f}",
       "tgt_acc_rms": lambda v: f"{v:.0f}", "qret": lambda v: f"{v:.3f}", "len_s": lambda v: f"{v:.1f}"}
for m in a.metric:
  print(f"\n{m}\n")
  print("| 方策 | " + " | ".join(conds) + " |")
  print("|---|" + "---|" * len(conds))
  for ck in order:
    row = [fmt.get(m, lambda v: f"{v:.3g}")(res[(ck, c)][m]) if (ck, c) in res and m in res[(ck, c)] else "-" for c in conds]
    print(f"| {name(ck)} | " + " | ".join(row) + " |")
