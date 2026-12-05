#!/usr/bin/env python3
"""Render a 60 fps MP4 video of reBot B601-DM continuously bouncing ('tonton') a ping-pong ball."""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from rebot_pingpong.robots.rebot_b601_dm_constants import (
  ARM_ACTUATORS,
  get_rebot_b601_dm_paddle_spec,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BALL_XML = PROJECT_ROOT / "assets" / "ping_pong_ball" / "model.xml"

HOME_Q = np.array([0.0, -1.2, -1.8, 0.6, 0.0, 0.0], dtype=np.float64)
# Same PD gains, torque limits and armature as the mjlab training env (ARM_ACTUATORS),
# so the arm gives way to the ball exactly like in training.
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
_ACT = {a.target_names_expr[0]: a for a in ARM_ACTUATORS}
KP = np.array([_ACT[j].stiffness for j in JOINT_NAMES])
KV = np.array([_ACT[j].damping for j in JOINT_NAMES])
EFFORT_LIMITS = np.array([_ACT[j].effort_limit for j in JOINT_NAMES])
ARMATURES = np.array([_ACT[j].armature for j in JOINT_NAMES])


def build_render_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
  scene = mujoco.MjSpec()
  scene.option.timestep = 0.0025
  scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  scene.option.impratio = 10.0
  scene.visual.global_.offwidth = 1280
  scene.visual.global_.offheight = 960
  scene.visual.headlight.diffuse = [0.65, 0.65, 0.65]
  scene.visual.headlight.ambient = [0.30, 0.30, 0.30]

  # Skybox + clean studio floor
  scene.add_texture(
    name="skybox",
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=[0.18, 0.22, 0.28],
    rgb2=[0.08, 0.10, 0.14],
    width=256,
    height=256,
  )
  tex = scene.add_texture(
    name="floor_checker",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=[0.26, 0.30, 0.35],
    rgb2=[0.20, 0.23, 0.27],
    width=512,
    height=512,
  )
  mat = scene.add_material(name="floor_mat", texuniform=True, texrepeat=[6, 6], reflectance=0.15)
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = tex.name

  scene.worldbody.add_light(
    pos=[0.9, -0.9, 2.0], dir=[-0.4, 0.4, -1.0], diffuse=[0.85, 0.85, 0.85], castshadow=True
  )
  scene.worldbody.add_light(
    pos=[-0.6, 1.0, 1.6], dir=[0.4, -0.5, -1.0], diffuse=[0.40, 0.42, 0.48], castshadow=False
  )
  scene.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[3.0, 3.0, 0.05],
    material="floor_mat",
    contype=1,
    conaffinity=1,
  )

  # Robot + paddle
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

  # Ping-pong ball
  ball_spec = mujoco.MjSpec.from_file(str(BALL_XML))
  ball_spec.worldbody.first_body().add_freejoint(name="ball_freejoint")
  ball_frame = scene.worldbody.add_frame(pos=[0.447, 0.0, 0.82])
  scene.attach(ball_spec, frame=ball_frame, prefix="ball/")

  model = scene.compile()
  data = mujoco.MjData(model)
  return model, data


def render_video(
  out_path: Path,
  duration_s: float = 6.0,
  fps: int = 60,
  width: int = 960,
  height: int = 720,
) -> None:
  model, data = build_render_scene()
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

  # Start ball slightly off-center above paddle to demonstrate active centering + bouncing
  data.qpos[ball_qpos_adr : ball_qpos_adr + 3] = [home_pos[0] + 0.015, -0.015, home_pos[2] + 0.25]
  data.qpos[ball_qpos_adr + 3 : ball_qpos_adr + 7] = [1, 0, 0, 0]
  mujoco.mj_forward(model, data)

  jacp = np.zeros((3, model.nv))
  jacr = np.zeros((3, model.nv))

  renderer = mujoco.Renderer(model, height=height, width=width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [0.28, 0.0, 0.50]
  cam.distance = 1.25
  cam.elevation = -14.0

  # Start ffmpeg pipe for crisp H.264 MP4 (yuv420p for QuickTime / browser playback)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  ffmpeg_cmd = [
    "ffmpeg",
    "-y",
    "-f", "rawvideo",
    "-vcodec", "rawvideo",
    "-s", f"{width}x{height}",
    "-pix_fmt", "rgb24",
    "-r", str(fps),
    "-i", "-",
    "-an",
    "-vcodec", "libx264",
    "-pix_fmt", "yuv420p",
    "-crf", "18",
    "-preset", "fast",
    str(out_path),
  ]
  proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
  assert proc.stdin is not None

  total_frames = int(duration_s * fps)
  dt = model.opt.timestep
  bounces = 0
  in_contact_prev = False

  try:
    for frame_idx in range(total_frames):
      target_t = (frame_idx + 1) / fps
      while data.time < target_t - 1e-9:
        ball_pos = data.qpos[ball_qpos_adr : ball_qpos_adr + 3]
        ball_vel = data.qvel[ball_dof_adr : ball_dof_adr + 3]
        pad_pos = data.site_xpos[site_id]
        pad_xmat = data.site_xmat[site_id].reshape(3, 3)

        # Upward tap stroke when ball approaches paddle
        rel_z = ball_pos[2] - pad_pos[2]
        z_offset = 0.0
        if ball_vel[2] < 0.0 and rel_z < 0.10:
          z_offset = 0.028 * (1.0 - np.clip(rel_z / 0.10, 0.0, 1.0))

        # Track ball XY directly under the ball
        target_pos = np.array([
          np.clip(ball_pos[0], home_pos[0] - 0.15, home_pos[0] + 0.15),
          np.clip(ball_pos[1], home_pos[1] - 0.15, home_pos[1] + 0.15),
          home_pos[2] + z_offset,
        ])

        # Velocity-damping + centering tilt so ball stabilizes over home_pos
        desired_normal = np.array([
          np.clip(-0.18 * ball_vel[0] - 0.28 * (ball_pos[0] - home_pos[0]) - 0.010, -0.08, 0.08),
          np.clip(-0.18 * ball_vel[1] - 0.28 * (ball_pos[1] - home_pos[1]), -0.08, 0.08),
          1.0,
        ])
        desired_normal /= np.linalg.norm(desired_normal)

        pos_err = target_pos - pad_pos
        normal_err = np.cross(pad_xmat[:, 2], desired_normal)
        err6 = np.concatenate([pos_err, 3.0 * normal_err])

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J = np.vstack([jacp[:, :6], jacr[:, :6]])
        lam = 0.02
        dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(6), err6)
        q_des = np.clip(
          data.qpos[:6] + 0.8 * dq,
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

        # Count bounces
        in_contact = False
        for c in range(data.ncon):
          g1, g2 = data.contact[c].geom1, data.contact[c].geom2
          if {g1, g2} == {ball_geom_id, blade_geom_id}:
            in_contact = True
            break
        if in_contact and not in_contact_prev:
          bounces += 1
        in_contact_prev = in_contact

      # Gentle camera orbit for cinematic depth
      cam.azimuth = 128.0 + 18.0 * math.sin(2.0 * math.pi * frame_idx / total_frames)
      renderer.update_scene(data, camera=cam)
      rgb = renderer.render()
      proc.stdin.write(rgb.tobytes())
  finally:
    renderer.close()
    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
      raise RuntimeError(f"ffmpeg failed (code {ret}): {stderr}")

  print(f"Saved {out_path} ({total_frames} frames @ {fps} fps, {bounces} bounces)")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--output",
    type=Path,
    default=PROJECT_ROOT / "tonton_demo.mp4",
    help="Output MP4 path.",
  )
  parser.add_argument("--duration", type=float, default=6.0)
  parser.add_argument("--fps", type=int, default=60)
  args = parser.parse_args()
  render_video(args.output, duration_s=args.duration, fps=args.fps)


if __name__ == "__main__":
  main()
