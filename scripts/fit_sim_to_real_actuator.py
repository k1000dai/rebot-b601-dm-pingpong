"""Learn a compact sim-to-real actuator correction from recorded real-robot logs.

The learned model captures response speed, effective target gain, and static
friction/deadband. It writes a versioned JSON correction model plus a validation
plot next to the supplied logs. It never opens a motor bus or camera.

Example:

  uv run python scripts/fit_sim_to_real_actuator.py \
    logs/step_test/real_*.npz logs/step_test/real_vibration_*.npz
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Trace:
  path: Path
  t: torch.Tensor
  q: torch.Tensor
  target: torch.Tensor


class StictionActuator(torch.nn.Module):
  """Differentiable first-order actuator with a smooth position deadband."""

  def __init__(self) -> None:
    super().__init__()
    self.log_tau = torch.nn.Parameter(torch.tensor(np.log(0.05), dtype=torch.float32))
    self.log_gain = torch.nn.Parameter(torch.tensor(np.log(18.0), dtype=torch.float32))
    self.log_deadband = torch.nn.Parameter(torch.tensor(np.log(0.004), dtype=torch.float32))

  def physical_parameters(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
      F.softplus(self.log_tau) + 1e-3,
      F.softplus(self.log_gain),
      F.softplus(self.log_deadband),
    )

  def step(
    self, q: torch.Tensor, dq: torch.Tensor, target: torch.Tensor, dt: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    tau, gain, deadband = self.physical_parameters()
    error = target - q
    width = 2e-4
    drive = torch.tanh(error / width) * F.softplus((error.abs() - deadband) / width) * width
    decay = torch.exp(-dt / tau)
    dq_next = decay * dq + (1.0 - decay) * gain * drive
    return q + dt * dq_next, dq_next

  def rollout(self, trace: Trace) -> torch.Tensor:
    q = trace.q[0]
    dq = torch.zeros_like(q)
    predicted = [q]
    for k in range(1, len(trace.t)):
      dt = (trace.t[k] - trace.t[k - 1]).clamp(1e-4, 0.05)
      q, dq = self.step(q, dq, trace.target[k], dt)
      predicted.append(q)
    return torch.stack(predicted)


def load_trace(path: Path, requested_joint: int | None) -> tuple[Trace, int]:
  raw = np.load(path)
  required = {"t", "q", "target", "joint"}
  missing = required - set(raw.files)
  if missing:
    raise ValueError(f"{path}: missing {sorted(missing)}")
  joint = int(raw["joint"])
  if requested_joint is not None and joint != requested_joint:
    raise ValueError(f"{path}: records joint {joint + 1}, requested joint {requested_joint + 1}")
  t = np.asarray(raw["t"], dtype=np.float32)
  q = np.asarray(raw["q"], dtype=np.float32)[:, joint]
  target = np.asarray(raw["target"], dtype=np.float32)[:, joint]
  good = np.isfinite(t) & np.isfinite(q) & np.isfinite(target)
  t, q, target = t[good], q[good], target[good]
  if len(t) < 10 or np.any(np.diff(t) <= 0):
    raise ValueError(f"{path}: need at least 10 strictly increasing samples")
  return Trace(path, torch.from_numpy(t), torch.from_numpy(q), torch.from_numpy(target)), joint


def transition_tensors(traces: list[Trace]) -> tuple[torch.Tensor, ...]:
  """Vectorized one-step samples; use measured velocity to keep fitting fast."""
  q_all, dq_all, target_all, dt_all, q_next_all = [], [], [], [], []
  for trace in traces:
    dt = trace.t[1:] - trace.t[:-1]
    # State at k has a backward-difference velocity; predict state k+1.
    q_all.append(trace.q[1:-1])
    dq_all.append((trace.q[1:-1] - trace.q[:-2]) / dt[:-1].clamp(1e-4, 0.05))
    target_all.append(trace.target[2:])
    dt_all.append(dt[1:].clamp(1e-4, 0.05))
    q_next_all.append(trace.q[2:])
  return tuple(torch.cat(x) for x in (q_all, dq_all, target_all, dt_all, q_next_all))


def fit(traces: list[Trace], epochs: int) -> StictionActuator:
  model = StictionActuator()
  optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
  q, dq, target, dt, q_next = transition_tensors(traces)
  for epoch in range(epochs):
    optimizer.zero_grad()
    predicted, _ = model.step(q, dq, target, dt)
    loss = F.smooth_l1_loss(predicted, q_next, beta=0.01)
    loss.backward()
    optimizer.step()
    if epoch % 500 == 0 or epoch == epochs - 1:
      tau, gain, db = model.physical_parameters()
      print(
        f"epoch={epoch:4d} loss={loss.item() * 1e6:8.2f} urad2 "
        f"tau={tau.item():.4f}s gain={gain.item():.3f}/s deadband={db.item():.5f}rad"
      )
  return model


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("logs", type=Path, nargs="+", help="real step or vibration npz logs")
  ap.add_argument("--joint", type=int, choices=range(1, 7), default=None, help="1-based; inferred when omitted")
  ap.add_argument("--epochs", type=int, default=3000)
  ap.add_argument("--out-dir", type=Path, default=None)
  args = ap.parse_args()

  requested = args.joint - 1 if args.joint is not None else None
  traces: list[Trace] = []
  joint: int | None = requested
  for path in args.logs:
    trace, found = load_trace(path, joint)
    joint = found if joint is None else joint
    traces.append(trace)
  assert joint is not None
  out = args.out_dir or Path("logs/system_id") / f"joint{joint + 1}_{time.strftime('%Y%m%d_%H%M%S')}"
  out.mkdir(parents=True, exist_ok=True)

  model = fit(traces, args.epochs)
  with torch.no_grad():
    tau, gain, deadband = model.physical_parameters()
    summaries = []
    all_sq_error, all_n = 0.0, 0
    for trace in traces:
      pred = model.rollout(trace)
      error = pred - trace.q
      rmse = float(torch.sqrt(torch.mean(error.square())))
      all_sq_error += float(error.square().sum())
      all_n += len(error)
      summaries.append({
        "path": str(trace.path), "samples": len(trace.t),
        "rmse_rad": rmse, "rmse_deg": float(np.degrees(rmse)),
      })
    total_rmse = float(np.sqrt(all_sq_error / all_n))
    report = {
      "joint": joint + 1,
      "model": "first_order_stiction_actuator_v1",
      "tau_s": float(tau),
      "gain_per_s": float(gain),
      "deadband_rad": float(deadband),
      "aggregate_rmse_rad": total_rmse,
      "aggregate_rmse_deg": float(np.degrees(total_rmse)),
      "traces": summaries,
      "note": "Fit from real logs only; collect more amplitudes and frequencies before applying to PPO training.",
    }
  (out / "actuator_correction.json").write_text(json.dumps(report, indent=2) + "\n")

  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(len(traces), 1, figsize=(9, 2.8 * len(traces)), squeeze=False)
  for ax, trace, item in zip(axes[:, 0], traces, report["traces"]):
    with torch.no_grad():
      pred = model.rollout(trace).numpy()
    ax.plot(trace.t.numpy(), np.degrees(trace.target.numpy()), "--", label="target", alpha=0.65)
    ax.plot(trace.t.numpy(), np.degrees(trace.q.numpy()), label="real encoder")
    ax.plot(trace.t.numpy(), np.degrees(pred), label="learned correction")
    ax.set_ylabel("joint angle [deg]")
    ax.set_title(f"{trace.path.name} — RMSE {item['rmse_deg']:.3f} deg")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
  axes[-1, 0].set_xlabel("time [s]")
  fig.tight_layout()
  fig.savefig(out / "fit.png", dpi=150)
  print(f"saved: {out / 'actuator_correction.json'}")
  print(f"saved: {out / 'fit.png'}")
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
