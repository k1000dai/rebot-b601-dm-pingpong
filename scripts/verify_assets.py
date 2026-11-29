#!/usr/bin/env python3
"""Verify reBot B601-DM + table tennis paddle + ping-pong ball physics in MuJoCo.

Tests:
  1. Standalone asset compilation (paddle, ball, combined robot+paddle).
  2. Static drop restitution test (measures e = sqrt(h1 / h0) at dt=0.0025s).
  3. 4-second closed-loop Jacobian-IK 'tonton' bouncing rollout with Damiao PD control.
  4. Optional offscreen 2x2 preview render to inspect geometry, alignment, and colors.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = PROJECT_ROOT / "assets" / "rebot_b601_dm_paddle" / "rebot_b601_dm_paddle.xml"
PADDLE_XML = PROJECT_ROOT / "assets" / "ping_pong_paddle" / "model.xml"
BALL_XML = PROJECT_ROOT / "assets" / "ping_pong_ball" / "model.xml"

HOME_Q = np.array([0.0, -1.2, -1.8, 0.6, 0.0, -1.5708], dtype=np.float64)
EFFECTIVE_INERTIAS = np.array([0.14148, 0.65426, 0.31247, 0.06536, 0.03205, 0.01077])
EFFORT_LIMITS = np.array([28.0, 28.0, 28.0, 10.0, 10.0, 10.0])
ARMATURES = np.array([0.032, 0.032, 0.032, 0.0018, 0.0018, 0.0018])


def build_test_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
  """Compose a test scene (plane + reBot B601-DM with paddle + ping-pong ball) via MjSpec."""
  scene = mujoco.MjSpec()
  scene.option.timestep = 0.0025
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
  robot_spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
  nat_freq = 4.0 * 2.0 * math.pi
  for idx, jname in enumerate(["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]):
    jnt = robot_spec.joint(jname)
    jnt.armature = float(ARMATURES[idx])
    kp = float(EFFECTIVE_INERTIAS[idx] * nat_freq**2)
    kv = float(2.0 * 1.0 * EFFECTIVE_INERTIAS[idx] * nat_freq)
    act = robot_spec.add_actuator(
      name=f"{jname}_pos",
      target=jname,
      trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    act.set_to_position(kp=kp, kv=kv)
    act.forcelimited = True
    act.forcerange = [-float(EFFORT_LIMITS[idx]), float(EFFORT_LIMITS[idx])]

  robot_frame = scene.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
  scene.attach(robot_spec, frame=robot_frame, prefix="robot/")

  # Attach ping-pong ball with freejoint
  ball_spec = mujoco.MjSpec.from_file(str(BALL_XML))
  ball_spec.worldbody.first_body().add_freejoint(name="ball_freejoint")
  ball_frame = scene.worldbody.add_frame(pos=[0.447, 0.0, 0.82])
  scene.attach(ball_spec, frame=ball_frame, prefix="ball/")

  model = scene.compile()
  data = mujoco.MjData(model)
  return model, data


def run_restitution_test(model: mujoco.MjModel, data: mujoco.MjData) -> float:
  """Drop ball onto stationary paddle held at HOME_Q and measure bounce restitution."""
  mujoco.mj_resetData(model, data)
  data.qpos[:6] = HOME_Q
  data.ctrl[:6] = HOME_Q
  mujoco.mj_forward(model, data)

  site_id = model.site("robot/paddle_center").id
  paddle_pos = data.site_xpos[site_id].copy()
  drop_h = 0.25
  ball_radius = 0.020

  # Place ball directly above paddle_center
  ball_qpos_adr = model.joint("ball/ball_freejoint").qposadr[0]
  data.qpos[ball_qpos_adr : ball_qpos_adr + 3] = [
    paddle_pos[0],
    paddle_pos[1],
    paddle_pos[2] + ball_radius + drop_h,
  ]
  data.qpos[ball_qpos_adr + 3 : ball_qpos_adr + 7] = [1, 0, 0, 0]
  mujoco.mj_forward(model, data)

  hit = False
  max_rebound_h = 0.0
  for _ in range(int(1.2 / model.opt.timestep)):
    data.ctrl[:6] = HOME_Q
    mujoco.mj_step(model, data)
    ball_z = float(data.qpos[ball_qpos_adr + 2])
    pad_z = float(data.site_xpos[site_id, 2])
    rel_h = ball_z - (pad_z + ball_radius)
    if not hit and rel_h < 0.01:
      hit = True
    elif hit:
      max_rebound_h = max(max_rebound_h, rel_h)
      if data.qvel[model.joint("ball/ball_freejoint").dofadr[0] + 2] < -0.05 and max_rebound_h > 0.05:
        break

  restitution = math.sqrt(max(max_rebound_h, 0.0) / drop_h)
  print(f"[Restitution Test] drop_h={drop_h:.3f}m -> rebound_h={max_rebound_h:.3f}m -> e={restitution:.3f}")
  return restitution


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
    # Gravity feedforward so the PD controller holds the paddle dead-level
    kp = EFFECTIVE_INERTIAS * (4.0 * 2.0 * math.pi) ** 2
    data.ctrl[:6] = q_des + data.qfrc_bias[:6] / kp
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
  args = parser.parse_args()

  # 1. Standalone asset compilation check
  for path in (PADDLE_XML, BALL_XML, ROBOT_XML):
    m = mujoco.MjModel.from_xml_path(str(path))
    print(f"[Compile OK] {path.relative_to(PROJECT_ROOT)} (bodies={m.nbody}, mass={m.body_mass.sum():.4f} kg)")

  # 2. Scene physics & bounce restitution test
  model, data = build_test_scene()
  e = run_restitution_test(model, data)
  assert 0.65 <= e <= 0.92, f"Unexpected restitution e={e:.3f}"

  # 3. Closed-loop multi-bounce 'tonton' demo
  bounces = run_tonton_demo(model, data, duration_s=4.0)
  assert bounces >= 4, f"Expected >= 4 bounces in 4s demo, got {bounces}"

  # 4. Optional preview image
  if args.render is not None:
    render_preview(model, data, args.render)


if __name__ == "__main__":
  main()
