#!/usr/bin/env python3
"""Verify reBot B601-DM + table tennis paddle + ping-pong ball physics in MuJoCo.

Tests:
  1. Standalone asset compilation (paddle, ball, combined robot+paddle).
  2. Static drop restitution test (measures e = sqrt(h1 / h0) at the RL timestep,
     SIM_TIMESTEP = 1/360 s): checks that RESTITUTION_CALIBRATION (damping -> e) still
     matches the simulation, including the domain-randomization range ends.
     e depends not only on solref and dt but also on the arm holding the paddle (its
     soft PD gains absorb energy). So this test runs in the real mjlab training env
     (MuJoCo Warp), one drop per parallel env. The CPU MuJoCo value (same gains via
     ARM_ACTUATORS) is printed for reference and should agree within ~0.01.
  3. Pass-through check (MuJoCo Warp): the highest impact speed at which the paddle
     still stops the ball.
  4. 4-second closed-loop Jacobian-IK 'tonton' bouncing rollout with Damiao PD control.
  5. Optional offscreen 2x2 preview render to inspect geometry, alignment, and colors.

Usage:
  uv run python scripts/verify_assets.py              # run all checks
  uv run python scripts/verify_assets.py --calibrate  # re-measure the damping -> e
      table; paste the printed table into RESTITUTION_CALIBRATION in
      src/rebot_pingpong/robots/rebot_b601_dm_constants.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from rebot_pingpong.robots.rebot_b601_dm_constants import (
  ARM_ACTUATORS,
  BALL_CONTACT_STIFFNESS,
  NOMINAL_RESTITUTION,
  RESTITUTION_CALIBRATION,
  RESTITUTION_RANGE,
  SIM_TIMESTEP,
  ball_contact_solref,
  get_rebot_b601_dm_paddle_spec,
  restitution_to_damping,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = PROJECT_ROOT / "assets" / "rebot_b601_dm_paddle" / "rebot_b601_dm_paddle.xml"
PADDLE_XML = PROJECT_ROOT / "assets" / "ping_pong_paddle" / "model.xml"
BALL_XML = PROJECT_ROOT / "assets" / "ping_pong_ball" / "model.xml"

HOME_Q = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0], dtype=np.float64)
BALL_RADIUS = 0.020
CALIB_DROP_H = 0.25  # [m] -> impact ~2.2 m/s, similar to bouncing ~0.22 m high.
CONTACT_GEOMS = ("ball/ping_pong_ball_collision", "robot/paddle_blade_collision")
# Same PD gains, torque limits and armature as the mjlab training env (ARM_ACTUATORS),
# so the arm gives way to the ball exactly like in training.
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
_ACT = {a.target_names_expr[0]: a for a in ARM_ACTUATORS}
KP = np.array([_ACT[j].stiffness for j in JOINT_NAMES])
KV = np.array([_ACT[j].damping for j in JOINT_NAMES])
EFFORT_LIMITS = np.array([_ACT[j].effort_limit for j in JOINT_NAMES])
ARMATURES = np.array([_ACT[j].armature for j in JOINT_NAMES])


def build_test_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
  """Compose a test scene (plane + reBot B601-DM with paddle + ping-pong ball) via MjSpec."""
  scene = mujoco.MjSpec()
  scene.option.timestep = SIM_TIMESTEP
  scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  scene.option.impratio = 10.0

  # Ground plane & lighting
  tex = scene.add_texture(
    name="floor_checker",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=[0.24, 0.28, 0.32],
    rgb2=[0.18, 0.21, 0.25],
    width=512,
    height=512,
  )
  mat = scene.add_material(name="floor_mat", texuniform=True, texrepeat=[6, 6], reflectance=0.1)
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = tex.name

  scene.worldbody.add_light(pos=[0.8, -0.8, 1.8], dir=[-0.4, 0.4, -1.0], diffuse=[0.85, 0.85, 0.85])
  scene.worldbody.add_light(pos=[-0.6, 0.8, 1.4], dir=[0.4, -0.5, -1.0], diffuse=[0.45, 0.45, 0.50])
  scene.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[2.0, 2.0, 0.05],
    material="floor_mat",
    contype=1,
    conaffinity=1,
  )

  # Attach robot + paddle
  # Same arm spec as the mjlab env (incl. gravity compensation when enabled).
  robot_spec = get_rebot_b601_dm_paddle_spec()
  for idx, jname in enumerate(JOINT_NAMES):
    jnt = robot_spec.joint(jname)
    jnt.armature = float(ARMATURES[idx])
    kp, kv = float(KP[idx]), float(KV[idx])
    act = robot_spec.add_actuator(
      name=f"{jname}_pos",
      target=jname,
      trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    act.set_to_position(kp=kp, kv=kv)
    # Like mjlab: the motor torque limit clamps the joint's total actuator torque
    # (PD + gravity compensation), not the PD term alone.
    jnt.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
    jnt.actfrcrange = [-float(EFFORT_LIMITS[idx]), float(EFFORT_LIMITS[idx])]

  robot_frame = scene.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
  scene.attach(robot_spec, frame=robot_frame, prefix="robot/")

  # Attach ping-pong ball with freejoint
  ball_spec = mujoco.MjSpec.from_file(str(BALL_XML))
  ball_spec.worldbody.first_body().add_freejoint(name="ball_freejoint")
  ball_frame = scene.worldbody.add_frame(pos=[0.447, 0.0, 0.82])
  scene.attach(ball_spec, frame=ball_frame, prefix="ball/")

  model = scene.compile()
  # Same nominal ball/blade contact as the mjlab env (BALL_COLLISION / PADDLE_COLLISION).
  set_contact_solref(model, ball_contact_solref(NOMINAL_RESTITUTION))
  data = mujoco.MjData(model)
  return model, data


def set_contact_solref(model: mujoco.MjModel, solref: tuple[float, float]) -> None:
  """Write the same solref to the ball and the paddle blade (MuJoCo mixes both)."""
  for name in CONTACT_GEOMS:
    model.geom_solref[model.geom(name).id] = solref


def measure_restitution(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  damping: float,
  drop_h: float = CALIB_DROP_H,
) -> tuple[float, bool]:
  """Drop the ball onto the paddle held at HOME_Q and measure e = sqrt(h1 / h0).

  Returns (e, passed_through). ``passed_through`` is True when the ball went through
  the paddle instead of bouncing (contact too soft for this impact speed).
  The test scene has no air, so all energy loss comes from the contact.
  """
  set_contact_solref(model, (-BALL_CONTACT_STIFFNESS, -damping))
  mujoco.mj_resetData(model, data)
  data.qpos[:6] = HOME_Q
  data.ctrl[:6] = HOME_Q
  mujoco.mj_forward(model, data)

  site_id = model.site("robot/paddle_center").id
  ball_qpos_adr = model.joint("ball/ball_freejoint").qposadr[0]
  ball_dof_adr = model.joint("ball/ball_freejoint").dofadr[0]
  # Let the PD controller settle the paddle at HOME first (as the MuJoCo Warp test
  # does): with the soft joint1-3 gains the arm sags under gravity. Park the ball
  # far away meanwhile so it does not land on the paddle.
  for _ in range(int(1.0 / model.opt.timestep)):
    data.qpos[ball_qpos_adr : ball_qpos_adr + 3] = [2.0, 0.0, 3.0]
    data.qvel[ball_dof_adr : ball_dof_adr + 6] = 0.0
    mujoco.mj_step(model, data)
  paddle_pos = data.site_xpos[site_id].copy()
  data.qvel[ball_dof_adr : ball_dof_adr + 6] = 0.0
  data.qpos[ball_qpos_adr : ball_qpos_adr + 3] = [
    paddle_pos[0],
    paddle_pos[1],
    paddle_pos[2] + BALL_RADIUS + drop_h,
  ]
  data.qpos[ball_qpos_adr + 3 : ball_qpos_adr + 7] = [1, 0, 0, 0]
  mujoco.mj_forward(model, data)

  # Phases: falling -> touched paddle -> rising -> apex (stop when vz turns negative).
  touched = rising = False
  max_rebound_h = 0.0
  min_rel_h = math.inf
  for _ in range(int(2.0 / model.opt.timestep)):
    data.ctrl[:6] = HOME_Q
    mujoco.mj_step(model, data)
    rel_h = float(data.qpos[ball_qpos_adr + 2] - data.site_xpos[site_id, 2]) - BALL_RADIUS
    vz = float(data.qvel[ball_dof_adr + 2])
    min_rel_h = min(min_rel_h, rel_h)
    if not touched:
      touched = rel_h < 0.0
      continue
    if vz > 0.0:
      rising = True
    if rising:
      max_rebound_h = max(max_rebound_h, rel_h)
      if vz < 0.0:
        break

  # Ball center went below the blade (blade is 10 mm thick): it went through.
  passed_through = min_rel_h < -(BALL_RADIUS + 0.005)
  e = 0.0 if passed_through else math.sqrt(max(max_rebound_h, 0.0) / drop_h)
  return e, passed_through


def measure_restitution_mjwarp(
  dampings: np.ndarray, drop_hs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Same drop test as ``measure_restitution`` but in the mjlab training env.

  Env i uses contact damping ``dampings[i]`` and drop height ``drop_hs[i]``; all envs
  run in parallel. Returns (e, passed_through) arrays.
  """
  import warp as wp

  from mjlab.envs import ManagerBasedRlEnv

  from rebot_pingpong.tasks import rebot_b601_dm_pingpong_env_cfg

  n = len(dampings)
  cfg = rebot_b601_dm_pingpong_env_cfg(play=True)
  cfg.scene.num_envs = n
  # The ball must not trigger a reset, and the arm must start exactly at HOME.
  for name in ("ball_dropped", "ball_out_of_bounds"):
    cfg.terminations.pop(name)
  cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    env.reset()
    # No air: all energy loss comes from the contact (density is per env after the
    # air-density event ran at reset).
    wp.to_torch(env.sim.wp_model.opt.density)[:] = 0.0
    ball, robot = env.scene["ball"], env.scene["robot"]
    geom_ids = (
      int(ball.indexing.geom_ids[ball.find_geoms("ping_pong_ball_collision")[0][0]]),
      int(robot.indexing.geom_ids[robot.find_geoms("paddle_blade_collision")[0][0]]),
    )
    damping_t = torch.as_tensor(dampings, dtype=torch.float32, device=device)
    for gid in geom_ids:  # Overwrite what the restitution DR event sampled.
      env.sim.model.geom_solref[:, gid, 0] = -BALL_CONTACT_STIFFNESS
      env.sim.model.geom_solref[:, gid, 1] = -damping_t

    # Let the PD controller settle the paddle at HOME (action 0 = default joint pos).
    action = torch.zeros(n, env.action_manager.total_action_dim, device=device)
    for _ in range(90):
      env.step(action)

    site = robot.find_sites("paddle_center")[0]
    paddle_pos = robot.data.site_pos_w[:, site].squeeze(1).clone()
    drop_h = torch.as_tensor(drop_hs, dtype=torch.float32, device=device)
    ball_pos = paddle_pos.clone()
    ball_pos[:, 2] += BALL_RADIUS + drop_h
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(n, 4)
    ball.write_root_link_pose_to_sim(torch.cat([ball_pos, quat], dim=-1))
    ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device))
    env.sim.forward()

    touched = torch.zeros(n, dtype=torch.bool, device=device)
    rising, done = touched.clone(), touched.clone()
    max_rebound_h = torch.zeros(n, device=device)
    min_rel_h = torch.full((n,), math.inf, device=device)
    for _ in range(int(2.0 / env.physics_dt)):
      env.sim.step()
      vz = ball.data.root_link_lin_vel_w[:, 2]
      pad_z = robot.data.site_pos_w[:, site].squeeze(1)[:, 2]
      rel_h = ball.data.root_link_pos_w[:, 2] - pad_z - BALL_RADIUS
      # Envs that already reached the rebound apex keep simulating (the ball bounces
      # on and may roll off the paddle), so stop recording them.
      min_rel_h = torch.where(done, min_rel_h, torch.minimum(min_rel_h, rel_h))
      touched |= rel_h < 0.0
      rising |= touched & (vz > 0.0)
      active = rising & ~done
      max_rebound_h = torch.where(active, torch.maximum(max_rebound_h, rel_h), max_rebound_h)
      done |= rising & (vz < 0.0)
      if bool(done.all()):
        break

    passed_through = min_rel_h < -(BALL_RADIUS + 0.005)
    e = torch.sqrt(max_rebound_h.clamp(min=0.0) / drop_h)
    e = torch.where(passed_through, torch.zeros_like(e), e)
    return e.cpu().numpy(), passed_through.cpu().numpy()
  finally:
    env.close()


# Covers e ~= 1.0 down to ~0.26, including the whole RESTITUTION_RANGE.
CALIB_DAMPINGS = np.concatenate((np.array([0.0, 2.5]), np.arange(5.0, 150.0, 5.0)))


def run_calibration() -> None:
  """Sweep the contact damping (one per env) and print a (damping, e) table."""
  e, through = measure_restitution_mjwarp(
    CALIB_DAMPINGS, np.full(len(CALIB_DAMPINGS), CALIB_DROP_H)
  )
  print(
    f"[Calibrate] MuJoCo Warp, dt={SIM_TIMESTEP:.6f}s, "
    f"stiffness={BALL_CONTACT_STIFFNESS:.0f}, drop_h={CALIB_DROP_H}m"
  )
  print("RESTITUTION_CALIBRATION: tuple[tuple[float, float], ...] = (")
  for damping, e_i, t_i in zip(CALIB_DAMPINGS, e, through):
    note = "  # passed through!" if t_i else ""
    print(f"  ({damping:.1f}, {e_i:.3f}),{note}")
  print(")")


def run_restitution_test(model: mujoco.MjModel, data: mujoco.MjData) -> None:
  """Check that the stored calibration table still matches the training simulation."""
  targets = (RESTITUTION_RANGE[0], NOMINAL_RESTITUTION, RESTITUTION_RANGE[1])
  table_d = np.array([d for d, _ in RESTITUTION_CALIBRATION])
  table_e = np.array([e for _, e in RESTITUTION_CALIBRATION])
  target_d = np.array([restitution_to_damping(t) for t in targets])
  dampings = np.concatenate([table_d, target_d])
  e, _ = measure_restitution_mjwarp(dampings, np.full(len(dampings), CALIB_DROP_H))
  e_table, e_target = e[: len(table_d)], e[len(table_d) :]

  print(f"[Restitution Test] MuJoCo Warp, dt={SIM_TIMESTEP:.6f}s, drop_h={CALIB_DROP_H}m")
  for d, et, em in zip(table_d, table_e, e_table):
    print(f"  damping={d:5.1f}: table e={et:.3f}, measured e={em:.3f}")
  worst = float(np.max(np.abs(e_table - table_e)))
  assert worst <= 0.01, (
    f"Calibration table is stale (max error {worst:.3f}). "
    "Run with --calibrate and update RESTITUTION_CALIBRATION."
  )

  # The values the domain randomization actually uses (interpolated) must be right too.
  for t, d, em in zip(targets, target_d, e_target):
    e_cpu, _ = measure_restitution(model, data, float(d))
    print(
      f"  target e={t:.3f} -> damping={d:5.1f} -> measured e={em:.3f} "
      f"(CPU MuJoCo, reference only: {e_cpu:.3f})"
    )
    assert abs(em - t) <= 0.02, f"target e={t} but measured e={em:.3f}"


def run_pass_through_test() -> None:
  """Report the impact speed at which the ball starts to go through the paddle.

  The contact is a spring: a faster ball sinks deeper into the paddle. Once its center
  passes the middle of the 10 mm blade, MuJoCo pushes it out the *other* side.
  """
  targets = (RESTITUTION_RANGE[0], NOMINAL_RESTITUTION, RESTITUTION_RANGE[1])
  heights = np.arange(0.10, 1.51, 0.05)
  dampings = np.repeat([restitution_to_damping(t) for t in targets], len(heights))
  drop_hs = np.tile(heights, len(targets))
  _, through = measure_restitution_mjwarp(dampings, drop_hs)
  through = through.reshape(len(targets), len(heights))

  print("[Pass-through Test] MuJoCo Warp, paddle held still, increasing drop height")
  for t, row in zip(targets, through):
    ok = heights[: int(np.argmax(row))] if row.any() else heights
    v = math.sqrt(2.0 * 9.81 * ok[-1]) if len(ok) else 0.0
    print(f"  e={t:.2f}: bounces correctly up to impact speed ~{v:.1f} m/s")


def run_tonton_demo(model: mujoco.MjModel, data: mujoco.MjData, duration_s: float = 4.0) -> int:
  """Simple Jacobian-IK vertical tap controller to demonstrate multi-bounce 'tonton' physics."""
  mujoco.mj_resetData(model, data)
  data.qpos[:6] = HOME_Q
  data.ctrl[:6] = HOME_Q
  mujoco.mj_forward(model, data)

  site_id = model.site("robot/paddle_center").id
  home_pos = data.site_xpos[site_id].copy()
  ball_qpos_adr = model.joint("ball/ball_freejoint").qposadr[0]
  ball_dof_adr = model.joint("ball/ball_freejoint").dofadr[0]
  ball_geom_id = model.geom("ball/ping_pong_ball_collision").id
  blade_geom_id = model.geom("robot/paddle_blade_collision").id

  data.qpos[ball_qpos_adr : ball_qpos_adr + 3] = [home_pos[0] + 0.015, -0.01, home_pos[2] + 0.24]
  data.qpos[ball_qpos_adr + 3 : ball_qpos_adr + 7] = [1, 0, 0, 0]
  mujoco.mj_forward(model, data)

  q_des = HOME_Q.copy()
  bounces = 0
  in_contact_prev = False
  max_heights = []
  cur_max_h = 0.0

  jacp = np.zeros((3, model.nv))
  jacr = np.zeros((3, model.nv))
  steps = int(duration_s / model.opt.timestep)

  for _ in range(steps):
    ball_pos = data.qpos[ball_qpos_adr : ball_qpos_adr + 3]
    ball_vel = data.qvel[ball_dof_adr : ball_dof_adr + 3]
    pad_pos = data.site_xpos[site_id]
    pad_xmat = data.site_xmat[site_id].reshape(3, 3)

    # Track ball XY gently and tap upward as ball approaches paddle
    rel_z = ball_pos[2] - pad_pos[2]
    z_offset = 0.0
    if ball_vel[2] < 0.0 and rel_z < 0.14:
      # Upward tap stroke
      z_offset = 0.055 * (1.0 - np.clip(rel_z / 0.14, 0.0, 1.0))

    target_pos = np.array([
      np.clip(ball_pos[0], home_pos[0] - 0.12, home_pos[0] + 0.12),
      np.clip(ball_pos[1], home_pos[1] - 0.12, home_pos[1] + 0.12),
      home_pos[2] + z_offset,
    ])

    # Damped least-squares IK for position + keep paddle horizontal (+Z normal = world +Z)
    pos_err = target_pos - pad_pos
    normal_err = np.cross(pad_xmat[:, 2], np.array([0.0, 0.0, 1.0]))
    err6 = np.concatenate([pos_err, 0.4 * normal_err])

    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    J = np.vstack([jacp[:, :6], jacr[:, :6]])
    lam = 0.05
    dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(6), err6)
    q_des = np.clip(
      data.qpos[:6] + 0.45 * dq + 0.02 * (HOME_Q - data.qpos[:6]),
      model.jnt_range[:6, 0] + 0.05,
      model.jnt_range[:6, 1] - 0.05,
    )
    # The actuators already add the gravity torque when the arm spec has gravity
    # compensation (as in training); otherwise feed it forward through the target.
    if model.jnt_actgravcomp[:6].all():
      data.ctrl[:6] = q_des
    else:
      data.ctrl[:6] = q_des + data.qfrc_bias[:6] / KP
    mujoco.mj_step(model, data)

    # Detect paddle-ball contact
    in_contact = False
    for c in range(data.ncon):
      g1, g2 = data.contact[c].geom1, data.contact[c].geom2
      if {g1, g2} == {ball_geom_id, blade_geom_id}:
        in_contact = True
        break

    if in_contact and not in_contact_prev:
      bounces += 1
      if cur_max_h > 0:
        max_heights.append(round(cur_max_h, 3))
      cur_max_h = 0.0
    in_contact_prev = in_contact
    cur_max_h = max(cur_max_h, float(ball_pos[2] - home_pos[2]))

  print(f"[Tonton Demo {duration_s:.1f}s] bounces={bounces}, apex_heights_m={max_heights[:8]}")
  return bounces


def render_preview(model: mujoco.MjModel, data: mujoco.MjData, out_path: Path) -> None:
  """Render a 2-view PNG preview of the reBot B601-DM + paddle + ping-pong ball."""
  from PIL import Image

  mujoco.mj_resetData(model, data)
  data.qpos[:6] = HOME_Q
  ball_qpos_adr = model.joint("ball/ball_freejoint").qposadr[0]
  data.qpos[ball_qpos_adr : ball_qpos_adr + 3] = [0.447, 0.0, 0.78]
  data.qpos[ball_qpos_adr + 3 : ball_qpos_adr + 7] = [1, 0, 0, 0]
  mujoco.mj_forward(model, data)

  renderer = mujoco.Renderer(model, height=480, width=640)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [0.28, 0.0, 0.45]
  cam.distance = 1.25

  views = []
  for azim, elev in [(135.0, -18.0), (50.0, -12.0)]:
    cam.azimuth = azim
    cam.elevation = elev
    renderer.update_scene(data, camera=cam)
    views.append(renderer.render())
  renderer.close()

  combined = np.concatenate(views, axis=1)
  Image.fromarray(combined).save(out_path)
  print(f"[Preview] Saved {out_path}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--render", type=Path, default=None, help="Optional PNG output path.")
  parser.add_argument(
    "--calibrate",
    action="store_true",
    help="Measure the damping -> restitution table and print it, then exit.",
  )
  args = parser.parse_args()

  if args.calibrate:
    run_calibration()
    return

  # 1. Standalone asset compilation check
  for path in (PADDLE_XML, BALL_XML, ROBOT_XML):
    m = mujoco.MjModel.from_xml_path(str(path))
    print(f"[Compile OK] {path.relative_to(PROJECT_ROOT)} (bodies={m.nbody}, mass={m.body_mass.sum():.4f} kg)")

  # 2. Scene physics & bounce restitution test
  model, data = build_test_scene()
  run_restitution_test(model, data)

  # 3. How fast can the ball hit the paddle before the contact fails?
  run_pass_through_test()

  # 4. Closed-loop multi-bounce 'tonton' demo (nominal restitution)
  set_contact_solref(model, ball_contact_solref(NOMINAL_RESTITUTION))
  bounces = run_tonton_demo(model, data, duration_s=4.0)
  assert bounces >= 4, f"Expected >= 4 bounces in 4s demo, got {bounces}"

  # 5. Optional preview image
  if args.render is not None:
    render_preview(model, data, args.render)


if __name__ == "__main__":
  main()
