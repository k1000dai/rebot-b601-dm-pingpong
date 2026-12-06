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
  q_full: torch.Tensor


class StictionActuator(torch.nn.Module):
  """First-order actuator, optionally with pose-dependent payload/cable load.

  The extra terms are velocity contributions.  They make the compact model able
  to reproduce static gravity error from a distal payload and asymmetric cable
  drag without claiming to identify the motor's internal torque controller.
  """

  def __init__(
    self, pose_aware: bool = False, payload_phase_joint_ids: tuple[int, ...] = (),
    include_cable: bool = True,
  ) -> None:
    super().__init__()
    self.pose_aware = pose_aware
    self.payload_phase_joint_ids = payload_phase_joint_ids
    self.include_cable = include_cable
    self.log_tau = torch.nn.Parameter(torch.tensor(np.log(0.05), dtype=torch.float32))
    self.log_gain = torch.nn.Parameter(torch.tensor(np.log(18.0), dtype=torch.float32))
    self.log_deadband = torch.nn.Parameter(torch.tensor(np.log(0.004), dtype=torch.float32))
    self.gravity_sin = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    self.gravity_cos = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    self.cable_bias = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    self.cable_coulomb = torch.nn.Parameter(torch.tensor(-5.0, dtype=torch.float32))
    self.cable_viscous = torch.nn.Parameter(torch.tensor(-5.0, dtype=torch.float32))
    self.payload_sin = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    self.payload_cos = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    if not pose_aware:
      for parameter in (
        self.gravity_sin, self.gravity_cos, self.cable_bias,
        self.cable_coulomb, self.cable_viscous, self.payload_sin, self.payload_cos,
      ):
        parameter.requires_grad_(False)
    elif not include_cable:
      for parameter in (self.cable_bias, self.cable_coulomb, self.cable_viscous):
        parameter.requires_grad_(False)

  def physical_parameters(self) -> tuple[torch.Tensor, ...]:
    cable_coulomb = F.softplus(self.cable_coulomb) if self.include_cable else self.cable_coulomb * 0.0
    cable_viscous = F.softplus(self.cable_viscous) if self.include_cable else self.cable_viscous * 0.0
    return (
      F.softplus(self.log_tau) + 1e-3,
      F.softplus(self.log_gain),
      F.softplus(self.log_deadband),
      self.gravity_sin,
      self.gravity_cos,
      self.cable_bias,
      cable_coulomb,
      cable_viscous,
      self.payload_sin,
      self.payload_cos,
    )

  def step(
    self, q: torch.Tensor, dq: torch.Tensor, target: torch.Tensor, dt: torch.Tensor,
    phase: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    tau, gain, deadband, gravity_sin, gravity_cos, cable_bias, cable_coulomb, cable_viscous, payload_sin, payload_cos = self.physical_parameters()
    error = target - q
    width = 2e-4
    drive = torch.tanh(error / width) * F.softplus((error.abs() - deadband) / width) * width
    decay = torch.exp(-dt / tau)
    pose_load = torch.zeros_like(q)
    if self.pose_aware:
      pose_load = (
        gravity_sin * torch.sin(q) + gravity_cos * torch.cos(q) + cable_bias
        - cable_coulomb * torch.tanh(dq / 0.02) - cable_viscous * dq
      )
      if phase is not None and self.payload_phase_joint_ids:
        pose_load = pose_load + payload_sin * torch.sin(phase) + payload_cos * torch.cos(phase)
    dq_next = decay * dq + (1.0 - decay) * (gain * drive + pose_load)
    return q + dt * dq_next, dq_next

  def rollout(self, trace: Trace) -> torch.Tensor:
    q = trace.q[0]
    dq = torch.zeros_like(q)
    predicted = [q]
    for k in range(1, len(trace.t)):
      dt = (trace.t[k] - trace.t[k - 1]).clamp(1e-4, 0.05)
      phase = trace.q_full[k, list(self.payload_phase_joint_ids)].sum() if self.payload_phase_joint_ids else None
      q, dq = self.step(q, dq, trace.target[k], dt, phase)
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
  q_full = np.asarray(raw["q"], dtype=np.float32)
  target_full = np.asarray(raw["target"], dtype=np.float32)
  q = q_full[:, joint]
  target = target_full[:, joint]
  good = np.isfinite(t) & np.isfinite(q) & np.isfinite(target)
  t, q, target, q_full = t[good], q[good], target[good], q_full[good]
  if len(t) < 10 or np.any(np.diff(t) <= 0):
    raise ValueError(f"{path}: need at least 10 strictly increasing samples")
  return Trace(path, torch.from_numpy(t), torch.from_numpy(q), torch.from_numpy(target), torch.from_numpy(q_full)), joint


def transition_tensors(traces: list[Trace], payload_phase_joint_ids: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
  """Vectorized one-step samples; use measured velocity to keep fitting fast."""
  q_all, dq_all, target_all, dt_all, q_next_all, phase_all = [], [], [], [], [], []
  for trace in traces:
    dt = trace.t[1:] - trace.t[:-1]
    # State at k has a backward-difference velocity; predict state k+1.
    q_all.append(trace.q[1:-1])
    dq_all.append((trace.q[1:-1] - trace.q[:-2]) / dt[:-1].clamp(1e-4, 0.05))
    target_all.append(trace.target[2:])
    dt_all.append(dt[1:].clamp(1e-4, 0.05))
    q_next_all.append(trace.q[2:])
    if payload_phase_joint_ids:
      phase_all.append(trace.q_full[1:-1, list(payload_phase_joint_ids)].sum(dim=1))
    else:
      phase_all.append(torch.zeros_like(trace.q[1:-1]))
  return tuple(torch.cat(x) for x in (q_all, dq_all, target_all, dt_all, q_next_all, phase_all))


def fit(
  traces: list[Trace], epochs: int, pose_aware: bool, payload_phase_joint_ids: tuple[int, ...],
  include_cable: bool,
) -> StictionActuator:
  model = StictionActuator(
    pose_aware=pose_aware, payload_phase_joint_ids=payload_phase_joint_ids, include_cable=include_cable,
  )
  optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
  q, dq, target, dt, q_next, phase = transition_tensors(traces, payload_phase_joint_ids)
  for epoch in range(epochs):
    optimizer.zero_grad()
    predicted, _ = model.step(q, dq, target, dt, phase)
    loss = F.smooth_l1_loss(predicted, q_next, beta=0.01)
    if pose_aware:
      # Prefer the simplest load model compatible with the measurements.
      loss = loss + 1e-5 * sum(parameter.square().mean() for parameter in (
        model.gravity_sin, model.gravity_cos, model.cable_bias,
        model.cable_coulomb, model.cable_viscous, model.payload_sin, model.payload_cos,
      ))
    loss.backward()
    optimizer.step()
    if epoch % 500 == 0 or epoch == epochs - 1:
      tau, gain, db, gs, gc, cb, cc, cv, ps, pc = model.physical_parameters()
      print(
        f"epoch={epoch:4d} loss={loss.item() * 1e6:8.2f} urad2 "
        f"tau={tau.item():.4f}s gain={gain.item():.3f}/s deadband={db.item():.5f}rad "
        f"load=[sin:{gs.item():.3f}, cos:{gc.item():.3f}, bias:{cb.item():.3f}, "
        f"coulomb:{cc.item():.3f}, viscous:{cv.item():.3f}, payload:{ps.item():.3f}/{pc.item():.3f}]"
      )
  return model


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("logs", type=Path, nargs="+", help="real step or vibration npz logs")
  ap.add_argument("--joint", type=int, choices=range(1, 7), default=None, help="1-based; inferred when omitted")
  ap.add_argument("--epochs", type=int, default=3000)
  ap.add_argument("--pose-aware", action="store_true",
                  help="Fit gravity/payload and cable-resistance terms from multi-pose traces.")
  ap.add_argument("--payload-phase-joints", type=int, nargs="+", choices=range(1, 7), default=[],
                  help="Joints whose summed angle determines distal payload gravity (1-based).")
  ap.add_argument("--payload-only", action="store_true",
                  help="Fit payload gravity only; hold all cable-bias/drag terms at zero.")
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

  phase_ids = tuple(joint_id - 1 for joint_id in args.payload_phase_joints)
  if phase_ids and not args.pose_aware:
    raise SystemExit("--payload-phase-joints needs --pose-aware")
  model = fit(traces, args.epochs, args.pose_aware, phase_ids, include_cable=not args.payload_only)
  with torch.no_grad():
    tau, gain, deadband, gs, gc, cb, cc, cv, ps, pc = model.physical_parameters()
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
      "model": ("first_order_payload_actuator_v3" if args.payload_only else
                "first_order_stiction_actuator_v2" if args.pose_aware else "first_order_stiction_actuator_v1"),
      "pose_aware": args.pose_aware,
      "include_cable": not args.payload_only,
      "tau_s": float(tau),
      "gain_per_s": float(gain),
      "deadband_rad": float(deadband),
      "gravity_sin_per_s": float(gs),
      "gravity_cos_per_s": float(gc),
      "cable_bias_per_s": float(cb),
      "cable_coulomb_per_s": float(cc),
      "cable_viscous_per_s": float(cv),
      "payload_phase_joint_ids": [joint_id + 1 for joint_id in phase_ids],
      "payload_sin_per_s": float(ps),
      "payload_cos_per_s": float(pc),
      "aggregate_rmse_rad": total_rmse,
      "aggregate_rmse_deg": float(np.degrees(total_rmse)),
      "traces": summaries,
      "note": ("Pose-aware fit includes payload gravity and cable resistance terms."
               if args.pose_aware else "Fit from real logs only; collect more amplitudes and frequencies before applying to PPO training."),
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
