# reBot B601-DM Table Tennis Ball Bouncing (`mjlab`)

Seeed Studio **reBot B601-DM** (6-DOF Damiao motor arm) に卓球ラケットを装着し、卓球の球をトントン（連続バウンド）させるための MuJoCo アセットおよび **`mjlab`** (MuJoCo-Warp ベース強化学習フレームワーク) シミュレーションパッケージです。

## ディレクトリ構成

```text
rebot_b601_dm_pingpong/
├── pyproject.toml                         # mjlab.tasks エントリポイント付き独立パッケージ
├── assets/
│   ├── ping_pong_paddle/                  # 卓球ラケット単体 MuJoCo アセット (全長 240 mm / 幅 110 mm)
│   │   ├── model.xml
│   │   └── meshes/                        # ブレード・赤/黒ラバー・フレアグリップ・フランジアダプタ (.obj)
│   ├── ping_pong_ball/                    # 卓球ボール単体アセット (40mm / 2.7g / 反発係数 e ≈ 0.63、実測値)
│   │   └── model.xml
│   └── rebot_b601_dm_paddle/              # reBot B601-DM + 卓球ラケット統合 MJCF
│       ├── rebot_b601_dm_paddle.xml
│       └── meshes/                        # B601-DM 公式 STL + ラケット OBJ
├── src/rebot_pingpong/
│   ├── __init__.py                        # Mjlab-PingPong-Bounce-Rebot-B601-DM タスク登録
│   ├── robots/rebot_b601_dm_constants.py  # EntityCfg / DM-J4340P & DM-J4310 PD ゲイン / HOME 姿勢
│   └── tasks/
│       ├── pingpong_env_cfg.py            # ManagerBasedRlEnvCfg (観測・報酬・終了条件・センサ)
│       ├── rl_cfg.py                      # RSL-RL PPO ハイパーパラメータ
│       └── mdp/                           # observations.py / rewards.py / terminations.py / events.py
└── scripts/
    ├── build_paddle_meshes.py             # ラケット 3D メッシュ生成スクリプト
    ├── verify_assets.py                   # MuJoCo 単体検証 (コンパイル・反発係数・4秒トントンデモ)
    └── render_tonton_video.py             # 60 fps MP4 デモ動画レンダリングスクリプト
```

## 物理・設計のポイント

- **専用フィンガー A/B + 平行グリッパ把持構成**: B601-DM 公式平行グリッパにカスタム 3D プリントフィンガー（`reBot_TT_finger_A.step` / `reBot_TT_finger_B.step`）を装着し、ラケットのグリップを挟み込んで剛結しています。ホーム姿勢 `q = [0.0, -1.2, -1.8, 0.6, 0.0, 0.0]` でグリッパレールが水平・赤いラバー面が完全に水平上向き（`normal = [0, 0, +1]`, 中心 `(0.471, 0.0, 0.570) m`）になります。
- **クリーンな衝突形状と反発設定**: 打球面コリジョンにフラットな `box` (`119 x 110 x 10 mm`、ラバー面と同寸) を採用し、メッシュ分割による法線ブレを防止。`solref` (`priority="1"`) で反発係数を設定し、実測値 $e \approx 0.63$ を中心に学習中は 0.54〜0.72 でランダムに変えています (`RESTITUTION_RANGE`)。
- **Damiao モータキャリブレーション**: `DM-J4340P-2EC` (`J1–J3`, 28 Nm) と `DM-J4310-2EC` (`J4–J6`, 10 Nm) のロータ反射慣性およびホーム姿勢での実効慣性 $M_{ii}$ から PD ゲイン ($\omega_n = 4\text{ Hz}, \zeta = 1.0$) を算出しています。

## クイックスタート

### 1. 単体 MuJoCo 物理検証 & トントンデモ動画 (CPU / macOS でも即動作)

```bash
uv run --with mujoco --with numpy --with Pillow python scripts/verify_assets.py --render preview.png
uv run --with mujoco --with numpy python scripts/render_tonton_video.py --output media/tonton_demo.mp4
```

生成済みデモ動画は [`media/tonton_demo.mp4`](media/tonton_demo.mp4) に収録しています。

### 2. `mjlab` での強化学習 (GPU / CUDA 推奨)

`mjlab` 環境に本パッケージを editable インストールすると、`mjlab.tasks` エントリポイントからタスクが自動登録されます。

```bash
uv pip install -e .
```

タスク登録の確認:

```bash
uv run list-envs | grep PingPong
# -> Mjlab-PingPong-Bounce-Rebot-B601-DM
```

PPO 学習の開始:

```bash
uv run train Mjlab-PingPong-Bounce-Rebot-B601-DM --env.scene.num-envs 2048
```

学習済みポリシーの再生 (Viser ビューア):

```bash
uv run play Mjlab-PingPong-Bounce-Rebot-B601-DM --checkpoint-file logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_latest.pt
```

### 3. 実機で動かす（D435 の知覚 ＋ 学習済み方策）

実機用のコードは `src/rebot_pingpong_real/` にあります（`uv sync --extra real` で依存を入れる）。

- 手順書：[docs/real_robot_guide.md](docs/real_robot_guide.md)（関節チェック → ボール検出のテスト → キャリブレーション → 実行 → 計測）
- カメラの外部パラメータ（ChArUco）：[docs/calibration_guide.md](docs/calibration_guide.md)
- HOME 姿勢でラケットが水平にならないとき（重さの違いの補正トルク）：[README_real_calib.md](README_real_calib.md)
- 知覚の設計：[perception_architecture.md](perception_architecture.md)

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml
```
