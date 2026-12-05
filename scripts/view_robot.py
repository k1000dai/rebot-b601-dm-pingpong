#!/usr/bin/env python3
"""reBot B601-DM (+ 卓球ラケット) を MuJoCo の中に置いて、ビューアで眺めるだけのスクリプト。

やっていること:
  1. 空のシーン (MjSpec) を作り、床とライトを置く
  2. ロボットの MJCF (assets/rebot_b601_dm_paddle/rebot_b601_dm_paddle.xml) を学習環境と
     同じ関数 (get_rebot_b601_dm_paddle_spec) で読み込む
  3. 各関節に「位置制御 (PD) モーター」を付ける
     -> ロボットの XML にはモーターが無いので、付けないと重力でアームが垂れ下がる。
        ゲイン (kp, kd) やトルク上限は強化学習の環境 (ARM_ACTUATORS) と同じ値。
     さらに学習環境と同じく「重力補償」を有効にする (GRAVITY_COMPENSATION)。
     -> モーターがアーム自身の重さ分のトルクを上乗せするので、目標角度どおりの
        姿勢で止まる (無効だと PD が柔らかいため約 18cm 垂れ、ラケットが約 20° 傾く)。
  4. ホーム姿勢 [0, -1.2, -1.8, 0.6, 0, 0] を "home" キーフレームとして登録し、その姿勢から開始
  5. MuJoCo 標準のインタラクティブビューアを開く

使い方:
  uv run python scripts/view_robot.py

ビューアの操作:
  - 左ドラッグ: 視点回転 / 右ドラッグ: 平行移動 / ホイール: ズーム
  - スペース: 一時停止・再開
  - 右側パネル "Control": スライダーで各関節の目標角度 [rad] を変えるとアームが動く
  - 左側パネル "Simulation" > "Key": "home" を選んで Load key で初期姿勢に戻る
  - ダブルクリックで物体を選択 -> Ctrl + 右ドラッグで力を加えて押せる
"""

from __future__ import annotations

import mujoco
import mujoco.viewer

from rebot_pingpong.robots.rebot_b601_dm_constants import (
  ARM_ACTUATORS,
  SIM_TIMESTEP,
  get_rebot_b601_dm_paddle_spec,
)

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
HOME_Q = [0.0, -1.2, -1.8, 0.6, 0.0, 0.0]  # ラケット面が水平上向きになる姿勢 [rad]


def build_scene() -> mujoco.MjModel:
  scene = mujoco.MjSpec()
  scene.option.timestep = SIM_TIMESTEP  # 学習環境と同じ 1/360 秒
  scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

  # --- 床とライト -------------------------------------------------------------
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
  )

  # --- ロボット本体 + 関節ごとの PD モーター ----------------------------------
  # 学習環境と同じ読み込み関数 (重力補償の設定もここで入る)
  robot = get_rebot_b601_dm_paddle_spec()
  act_cfg = {a.target_names_expr[0]: a for a in ARM_ACTUATORS}
  for jname in JOINT_NAMES:
    cfg = act_cfg[jname]
    robot.joint(jname).armature = float(cfg.armature)  # モーター回転子の慣性
    act = robot.add_actuator(name=jname, target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=float(cfg.stiffness), kv=float(cfg.damping))
    # 目標角度スライダーの範囲を関節の可動範囲に合わせる
    act.ctrlrange = robot.joint(jname).range
    # 実機モーターの最大トルクで頭打ちにする (PD + 重力補償の合計に対して。mjlab と同じ)
    robot.joint(jname).actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
    robot.joint(jname).actfrcrange = [-float(cfg.effort_limit), float(cfg.effort_limit)]

  # ロボットの土台を原点に置く
  scene.attach(robot, frame=scene.worldbody.add_frame(pos=[0.0, 0.0, 0.0]), prefix="")

  # --- ホーム姿勢をキーフレームとして登録 --------------------------------------
  # qpos = 関節角度, ctrl = モーターの目標角度。同じ値にしておけば最初から静止する。
  scene.add_key(name="home", qpos=HOME_Q, ctrl=HOME_Q)

  return scene.compile()


def main() -> None:
  model = build_scene()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  print(f"関節数: {model.njnt}, モーター数: {model.nu}, タイムステップ: {model.opt.timestep:.5f} s")
  print("ビューアを閉じると終了します。")
  mujoco.viewer.launch(model, data)


if __name__ == "__main__":
  main()
