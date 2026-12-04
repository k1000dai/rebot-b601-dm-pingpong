"""Measure the policy inference time on CPU / GPU (perception_architecture.md §10.5 D-1).

  uv run python scripts/benchmark_policy.py --checkpoint logs/rsl_rl/.../model_3000.pt

Reports the median and 99th percentile of one call (observation in, action out as
numpy), i.e. what the real-robot loop pays per frame, including the copy to / from
the GPU and its synchronization.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from rebot_pingpong_real.policy.loader import TrainedPolicy


def bench(policy: TrainedPolicy, n: int, warmup: int) -> np.ndarray:
  rng = np.random.default_rng(0)
  obs = rng.normal(size=(n + warmup, policy.obs_dim)).astype(np.float32)
  times = np.zeros(n)
  for i in range(n + warmup):
    t0 = time.perf_counter()
    policy(obs[i])  # .cpu().numpy() inside waits for the GPU to finish.
    dt = time.perf_counter() - t0
    if i >= warmup:
      times[i - warmup] = dt
  return times * 1e3


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", required=True, type=Path)
  ap.add_argument("-n", type=int, default=5000)
  ap.add_argument("--warmup", type=int, default=200)
  args = ap.parse_args()

  default_threads = torch.get_num_threads()
  setups: list[tuple[str, str, int]] = [
    ("cpu", "cpu, 1 thread", 1),
    ("cpu", f"cpu, {default_threads} threads (torch default)", default_threads),
  ]
  if torch.cuda.is_available():
    setups.append(("cuda", f"cuda ({torch.cuda.get_device_name(0)})", default_threads))
  else:
    print("CUDA not available: GPU skipped.")

  print(f"{'setup':40s} {'median [ms]':>12s} {'p99 [ms]':>10s} {'max [ms]':>10s}")
  for device, label, threads in setups:
    torch.set_num_threads(threads)
    policy = TrainedPolicy(args.checkpoint, device=device, num_threads=None)
    t = bench(policy, args.n, args.warmup)
    print(f"{label:40s} {np.median(t):12.4f} {np.percentile(t, 99):10.4f} {t.max():10.4f}")


if __name__ == "__main__":
  main()
