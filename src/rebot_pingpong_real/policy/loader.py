"""Load a trained policy checkpoint (.pt) for the real robot.

A training run directory looks like this (mjlab + rsl_rl):

  logs/rsl_rl/rebot_b601_dm_pingpong/<run>/
    model_1500.pt          <- checkpoint: actor/critic weights + optimizer
    params/env.yaml        <- environment config used for training
    params/agent.yaml      <- PPO / network config used for training

From the checkpoint only the actor is used:
  observation (33) -> normalizer (mean/std saved in the .pt) -> MLP -> action (6)
The actor is rebuilt with rsl_rl's own class (MLPModel, or RNNModel for a recurrent
actor) from agent.yaml, so the forward pass is exactly the one used in training. A
recurrent actor keeps its hidden state between calls: one call = one policy step, and
``reset()`` must be called when an episode starts. The action is the mean of the
Gaussian (no exploration noise on the robot).

From env.yaml we read what the real robot must reproduce: the order of the actor
observation terms, the action scale, the HOME pose, the PD gains and the actuator /
physics settings (used by the simulated motors of ``--no-robot``). Reading them
from the run (instead of the current code) keeps an old checkpoint consistent even
after the simulation config was edited.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from rebot_pingpong_real.config import JOINT_NAMES

# ---------------------------------------------------------------------- YAML


class _PlainLoader(yaml.SafeLoader):
  """Reads mjlab's dumped configs as plain dicts/lists.

  The files carry tags like ``!!python/object:mjlab...``. yaml.unsafe_load would
  import and instantiate those classes; here every python tag is ignored and the
  node is read as plain data (``!!python/name:f`` becomes the string "f").
  """


def _construct_python(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> Any:
  if suffix.startswith("name:"):
    return suffix[len("name:") :]
  if isinstance(node, yaml.MappingNode):
    return loader.construct_mapping(node, deep=True)
  if isinstance(node, yaml.SequenceNode):
    return loader.construct_sequence(node, deep=True)
  return loader.construct_scalar(node)


_PlainLoader.add_multi_constructor("tag:yaml.org,2002:python/", _construct_python)


def load_plain_yaml(path: str | Path) -> Any:
  with open(path, encoding="utf-8") as f:
    return yaml.load(f, Loader=_PlainLoader)


def _resolve_per_joint(mapping: dict[str, float], default: float | None = None) -> np.ndarray:
  """{'joint1': 0.35, '.*': 0.5} -> per-joint array (regex keys, first match wins)."""
  out = []
  for j in JOINT_NAMES:
    for pattern, value in mapping.items():
      if re.fullmatch(pattern, j):
        out.append(float(value))
        break
    else:
      if default is None:
        raise KeyError(f"No value for {j} in {mapping}")
      out.append(default)
  return np.array(out)


def _find_actuators(node: Any) -> list[dict]:
  """All dicts that look like an actuator config (target_names_expr + stiffness)."""
  found = []
  if isinstance(node, dict):
    if "target_names_expr" in node and "stiffness" in node:
      found.append(node)
    for v in node.values():
      found += _find_actuators(v)
  elif isinstance(node, list):
    for v in node:
      found += _find_actuators(v)
  return found


# ---------------------------------------------------------------------- training spec


@dataclass
class ObsTermSpec:
  name: str
  scale: Any
  clip: Any


@dataclass
class TrainingSpec:
  """What the real robot must reproduce from the training environment."""

  obs_terms: list[ObsTermSpec]
  default_joint_pos: np.ndarray
  action_scale: np.ndarray
  action_clip: Any
  max_target_speed: np.ndarray | None
  """Per joint target speed cap used in training [rad/s] (inf = none), or None."""
  clip_actions: float | None
  stiffness: np.ndarray
  damping: np.ndarray
  gravity_compensation: bool
  """Trained with the arm's weight compensated by the motors (feed-forward g(q))."""
  effort_limit: np.ndarray
  """Per joint actuator torque limit [Nm] (inf = none)."""
  armature: np.ndarray
  """Per joint reflected rotor inertia [kg m^2] (nan = the MJCF value)."""
  frictionloss: np.ndarray
  """Per joint dry friction [Nm] (nan = the MJCF value)."""
  viscous_damping: np.ndarray
  """Per joint passive damping [Nm s/rad] (nan = the MJCF value)."""
  sim_timestep: float
  """Physics timestep of the training env [s]."""
  sim_integrator: str
  actuator_correction_json: str | None
  """Sim-to-real actuator correction used in training (not reproduced by the
  simulated motors)."""
  policy_dt: float
  lost_ball_extrapolate_frames: int
  """Lost-ball rule of the training env (-1: hold the target on every frame without a
  valid ball, the rule of every run before 2026-12-19; >= 0: run the policy on the
  extrapolated ball for that many lost frames in a row). See policy/lost_ball.py."""
  lost_ball_min_height_m: float
  lost_ball_hold_target: bool
  ball_age_cap_frames: int
  """Normalization of the ball_obs_age observation (frames)."""
  actor_cfg: dict[str, Any]
  obs_groups: dict[str, list[str]]
  source: str

  @staticmethod
  def from_dicts(env: dict, agent: dict, source: str) -> TrainingSpec:
    actor_group = env["observations"]["actor"]
    terms = []
    for name, term in actor_group["terms"].items():
      if term.get("history_length", 0):
        raise NotImplementedError(f"Observation history is not supported (term '{name}').")
      if term.get("delay_max_lag", 0) or term.get("delay_min_lag", 0):
        raise NotImplementedError(
          f"mjlab observation delay is used by term '{name}'; the real robot does not "
          "reproduce it (the camera latency is real, see ball_state_camera)."
        )
      terms.append(ObsTermSpec(name, term.get("scale"), term.get("clip")))

    robot = env["scene"]["entities"]["robot"]
    default_q = _resolve_per_joint(robot["init_state"]["joint_pos"], default=0.0)

    act = env["actions"]["joint_pos"]
    scale = act["scale"]
    scale = _resolve_per_joint(scale) if isinstance(scale, dict) else np.full(6, float(scale))
    if not act.get("use_default_offset", False):
      raise NotImplementedError("Only use_default_offset=True is supported.")

    kp, kd = np.full(6, np.nan), np.full(6, np.nan)
    effort = np.full(6, np.inf)
    armature, friction, viscous = (np.full(6, np.nan) for _ in range(3))

    def _opt(v: Any, default: float) -> float:
      return default if v is None else float(v)

    for a in _find_actuators(robot):
      for i, j in enumerate(JOINT_NAMES):
        if any(re.fullmatch(p, j) for p in a["target_names_expr"]):
          kp[i], kd[i] = float(a["stiffness"]), float(a["damping"])
          effort[i] = _opt(a.get("effort_limit"), np.inf)
          armature[i] = _opt(a.get("armature"), np.nan)
          friction[i] = _opt(a.get("frictionloss"), np.nan)
          viscous[i] = _opt(a.get("viscous_damping"), np.nan)
    if np.isnan(kp).any():
      raise KeyError("Could not find the PD gains of every joint in env.yaml")

    dt = float(env["sim"]["mujoco"]["timestep"]) * int(env["decimation"])
    obs_groups = {k: list(v) for k, v in agent["obs_groups"].items()}
    return TrainingSpec(
      obs_terms=terms,
      default_joint_pos=default_q,
      action_scale=scale,
      action_clip=act.get("clip"),
      max_target_speed=(
        _resolve_per_joint(act["max_target_speed_rad_s"], default=np.inf)
        if act.get("max_target_speed_rad_s") else None
      ),
      clip_actions=agent.get("clip_actions"),
      stiffness=kp,
      damping=kd,
      # Absent in runs trained before gravity compensation existed -> False.
      gravity_compensation=bool(act.get("gravity_compensation", False)),
      effort_limit=effort,
      armature=armature,
      frictionloss=friction,
      viscous_damping=viscous,
      sim_timestep=float(env["sim"]["mujoco"]["timestep"]),
      sim_integrator=str(env["sim"]["mujoco"].get("integrator", "implicitfast")),
      actuator_correction_json=act.get("actuator_correction_json"),
      policy_dt=dt,
      lost_ball_extrapolate_frames=int(act.get("lost_ball_extrapolate_frames", -1)),
      lost_ball_min_height_m=float(act.get("lost_ball_min_height_m", 0.02)),
      lost_ball_hold_target=bool(act.get("lost_ball_hold_target", True)),
      ball_age_cap_frames=int(
        (actor_group["terms"].get("ball_obs_age") or {}).get("params", {}).get("age_cap_frames", 10)
      ),
      actor_cfg=dict(agent["actor"]),
      obs_groups=obs_groups,
      source=source,
    )

  @staticmethod
  def from_run_dir(run_dir: Path) -> TrainingSpec:
    env_p, agent_p = run_dir / "params" / "env.yaml", run_dir / "params" / "agent.yaml"
    if env_p.exists() and agent_p.exists():
      return TrainingSpec.from_dicts(load_plain_yaml(env_p), load_plain_yaml(agent_p), str(run_dir / "params"))
    print(
      f"[policy] WARNING: {run_dir / 'params'} not found. Using the CURRENT code config "
      "(rebot_pingpong). It must match the config the checkpoint was trained with."
    )
    return TrainingSpec.from_current_code()

  @staticmethod
  def from_current_code() -> TrainingSpec:
    # Slow (imports mjlab). Dump with mjlab's own writer, then read like a run dir.
    from mjlab.utils.os import dump_yaml

    from rebot_pingpong.tasks.pingpong_env_cfg import rebot_b601_dm_pingpong_env_cfg
    from rebot_pingpong.tasks.rl_cfg import rebot_b601_dm_pingpong_ppo_runner_cfg

    with tempfile.TemporaryDirectory() as d:
      dump_yaml(Path(d) / "env.yaml", rebot_b601_dm_pingpong_env_cfg(play=True))
      dump_yaml(Path(d) / "agent.yaml", rebot_b601_dm_pingpong_ppo_runner_cfg())
      return TrainingSpec.from_dicts(
        load_plain_yaml(Path(d) / "env.yaml"), load_plain_yaml(Path(d) / "agent.yaml"), "current code"
      )

  def summary(self) -> str:
    return (
      f"source: {self.source}\n"
      f"  actor obs terms : {[t.name for t in self.obs_terms]}\n"
      f"  policy rate     : {1.0 / self.policy_dt:.1f} Hz\n"
      f"  HOME pose       : {np.round(self.default_joint_pos, 3).tolist()}\n"
      f"  action scale    : {self.action_scale.tolist()}\n"
      f"  target speed cap: {'none' if self.max_target_speed is None else self.max_target_speed.tolist()}\n"
      f"  sim PD kp       : {np.round(self.stiffness, 2).tolist()}\n"
      f"  sim PD kd       : {np.round(self.damping, 3).tolist()}\n"
      f"  gravity comp.   : {'ON' if self.gravity_compensation else 'OFF'}\n"
      f"  effort limit    : {self.effort_limit.tolist()}\n"
      f"  armature        : {self.armature.tolist()}\n"
      f"  physics         : dt {self.sim_timestep * 1e3:.3f} ms, {self.sim_integrator}\n"
      f"  lost ball rule  : "
      + (
        "hold the target (trained before 2026-12-19)"
        if self.lost_ball_extrapolate_frames < 0
        else f"extrapolate {self.lost_ball_extrapolate_frames} frame(s) (ball > paddle + "
        f"{self.lost_ball_min_height_m * 100:.0f} cm), then "
        + ("hold the target" if self.lost_ball_hold_target else "run on the frozen ball")
      )
    )


# ---------------------------------------------------------------------- policy


class TrainedPolicy:
  """``policy(obs) -> raw action`` (numpy in, numpy out)."""

  def __init__(self, checkpoint: str | Path, device: str = "cpu", num_threads: int | None = 1):
    from rsl_rl.utils import resolve_callable
    from tensordict import TensorDict

    self._TensorDict = TensorDict
    self.checkpoint = Path(checkpoint)
    if self.checkpoint.suffix != ".pt":
      raise ValueError(f"Expected a .pt checkpoint, got {self.checkpoint}")
    if device == "cpu" and num_threads is not None:
      torch.set_num_threads(num_threads)
    self.device = torch.device(device)
    self.spec = TrainingSpec.from_run_dir(self.checkpoint.parent)

    ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["actor_state_dict"]
    self.iteration = ckpt.get("iter")
    if "obs_normalizer._mean" in sd:
      self.obs_dim = int(sd["obs_normalizer._mean"].shape[-1])
    elif "rnn.rnn.weight_ih_l0" in sd:  # recurrent actor: the GRU/LSTM takes the obs
      self.obs_dim = int(sd["rnn.rnn.weight_ih_l0"].shape[1])
    else:
      self.obs_dim = int(sd["mlp.0.weight"].shape[1])
    self.num_actions = len(self.spec.action_scale)

    actor_cfg = dict(self.spec.actor_cfg)
    cls = resolve_callable(actor_cfg.pop("class_name", "MLPModel"))
    for k in ("cnn_cfg", "distribution_cfg"):
      if actor_cfg.get(k) is None:
        actor_cfg.pop(k, None)
    if actor_cfg.get("rnn_type") is None:
      for k in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        actor_cfg.pop(k, None)
    if "distribution_cfg" in actor_cfg:
      actor_cfg["distribution_cfg"] = dict(actor_cfg["distribution_cfg"])
    if "hidden_dims" in actor_cfg:
      actor_cfg["hidden_dims"] = tuple(actor_cfg["hidden_dims"])

    dummy = TensorDict({"actor": torch.zeros(1, self.obs_dim)}, batch_size=[1])
    self.model = cls(dummy, self.spec.obs_groups, "actor", self.num_actions, **actor_cfg)
    self.model.load_state_dict(sd, strict=True)
    self.model.to(self.device).eval()
    self.is_recurrent = bool(getattr(self.model, "is_recurrent", False))
    """Recurrent (GRU / LSTM) actor: the hidden state is kept inside the model and
    advanced by every call. Call reset() when an episode starts (the policy takes
    over from HOME), as training starts every episode from a zero state."""
    self._obs = torch.zeros(1, self.obs_dim, device=self.device)
    self.warmup()

  def reset(self) -> None:
    """Start a new episode: zero the recurrent hidden state (no-op for an MLP)."""
    self.model.reset()

  def warmup(self, n: int = 50) -> None:
    """The first calls are slow (~200 ms: torch / CUDA lazy initialization). Run them
    before the robot depends on the policy, or the motor watchdog trips.
    The hidden state of a recurrent actor is zeroed afterwards."""
    x = np.zeros(self.obs_dim, np.float32)
    for _ in range(n):
      self(x)
    self.reset()

  @torch.inference_mode()
  def __call__(self, obs: np.ndarray) -> np.ndarray:
    self._obs.copy_(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1))
    td = self._TensorDict({"actor": self._obs}, batch_size=[1])
    action = self.model(td)[0].float().cpu().numpy()
    if self.spec.clip_actions is not None:
      action = np.clip(action, -self.spec.clip_actions, self.spec.clip_actions)
    return action

  def action_to_target(self, action: np.ndarray) -> np.ndarray:
    """Raw action -> joint position target [rad] (JointPositionAction, default offset)."""
    target = self.spec.default_joint_pos + action * self.spec.action_scale
    clip = self.spec.action_clip
    if clip is not None:
      # Joints without a clip entry are not clipped (e.g. the wrist-only task clips
      # only joint4-6).
      lo = _resolve_per_joint({k: v[0] for k, v in clip.items()}, default=-np.inf)
      hi = _resolve_per_joint({k: v[1] for k, v in clip.items()}, default=np.inf)
      target = np.clip(target, lo, hi)
    return target
