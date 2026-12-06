# これからの To Do リストとコマンド集

2026-12-05 時点。

---

## 1. 現在地

シミュレーション環境と実機用コードはそろっています。次の大きな一歩は「今のゲイン設定で方策を学習すること」です。

| 項目 | 状態 | 根拠 |
|---|---|---|
| MuJoCo アセット（アーム＋ラケット＋ボール） | 完了 | [assets/](../assets/)、ラケット寸法は実測値に更新済み |
| mjlab の学習タスク | 完了 | `Mjlab-PingPong-Bounce-Rebot-B601-DM`（カメラ遅延・空気抵抗の再現込み） |
| 実機用コード（知覚・方策・モータ） | 実装済み・実機では未確認 | [src/rebot_pingpong_real/](../src/rebot_pingpong_real/)、[scripts/](../scripts/) |
| 学習済みチェックポイント | まだない | この PC に `logs/` フォルダがない |
| 実機の計測（遅延・関節応答・反発係数） | 反発係数のみ完了 | 反発係数は e ≈ 0.63（DR 0.54〜0.72）。遅延・関節応答はまだ暫定値 |

注意点です。

- **ゲインを変えたので学習し直しが必要です。** joint1〜3 の kd を実機モータの上限 5 以下にしました。以前のゲインで学習したチェックポイントは実機で使えません。
- **この PC は WSL2 です。** 学習とシミュレーションはここで進められますが、カメラとモータをつなぐ実機の作業はネイティブの Linux PC で行います。
- `README_mujoco.md` は git の管理外（手元メモ）です。

---

## 2. 全体の流れ

フェーズ0〜2で準備し、3で安全を確かめてから、4〜6と1を何周か回して実機の性能を上げていきます。

```
0 学習用PCの準備
  ↓
1 シミュレーションで学習   ← 次にやること
  ↓ チェックポイント
3 アームを動かす前の確認   ← 2 実機用PCの準備 もここに合流
  ↓
4 ずれを測る
  ↓
5 実機で動かす
  ↓
6 測った値を反映
  ↓
1 に戻って学習し直す（4 → 5 → 6 → 1 をくり返す）
```

フェーズ1（学習）とフェーズ2（実機用PCの準備）は別の PC なので、同時に進められます。

---

## 3. フェーズごとの To Do とコマンド

コマンドはすべてリポジトリのルート（`rebot-b601-dm-pingpong/`）で実行します。`<run>` は学習で作られたフォルダ名（日時）に置き換えてください。

### フェーズ0：学習用PCの準備（この WSL2）

- [ ] 依存ライブラリを入れ、タスクが登録されているか確かめる
- [ ] MuJoCo 単体で物理（反発・トントン）が動くか確かめる

```bash
uv sync
uv pip install -e .
uv run list-envs | grep PingPong
# -> Mjlab-PingPong-Bounce-Rebot-B601-DM と出れば OK

uv run --with mujoco --with numpy --with Pillow python scripts/verify_assets.py --render preview.png
```

### フェーズ1：シミュレーションで学習する

- [ ] 今のゲイン（joint1〜3 は kp 45・kd 5）で PPO を学習する（3000 イテレーション、100 ごとに保存）
- [ ] 学習した方策をビューアで再生し、ボールを続けて弾ませているか目で確かめる
- [ ] 良さそうなチェックポイント（`model_XXXX.pt`）を、同じ run フォルダの `params/` ごと実機用PCへコピーする

```bash
# 学習（GPU 推奨）
uv run train Mjlab-PingPong-Bounce-Rebot-B601-DM --env.scene.num-envs 2048

# 再生（Viser ビューア）
uv run play Mjlab-PingPong-Bounce-Rebot-B601-DM \
    --checkpoint-file logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt
```

実機側は、チェックポイントの横にある `params/env.yaml` から観測の並び・HOME 姿勢・ゲインを読みます。`.pt` だけをコピーすると動きません。

### フェーズ2：実機用PCの準備（ネイティブ Linux）

- [ ] 実機用の依存ライブラリを入れる
- [ ] RealSense の udev ルールを入れ、D435 を USB3 ポートにつなぐ
- [ ] USB2CAN をつなぎ、`/dev/ttyACM0` を読み書きできるようにする
- [ ] Seeed の手順（reBotArm_control_py の `2_zero_and_read.py` など）でモータのゼロ点を設定する

```bash
uv sync --extra real
sudo chmod 666 /dev/ttyACM0   # 毎回が面倒なら udev ルールか dialout グループで
```

### フェーズ3：アームを動かす前の確認（[real_robot_guide.md](real_robot_guide.md) の①〜④）

この段階ではアームにトルクを出させません。順番を飛ばさないでください。

- [ ] ① 関節の向き・ゼロ点：脱力したアームを手で1関節ずつ動かし、MuJoCo ビューアのモデルと同じ向きに動くか確かめる。逆なら [configs/real_robot.yaml](../configs/real_robot.yaml) の `direction` を `-1` に、ずれていれば `offset_rad` を直す
- [ ] ② ボール検出：最初の約1秒はボールを視野に入れずに録画し、落とす・投げ上げる動きを撮る。解析結果の `missed_while_tracking_rate` が数％以下か見る
- [ ] ③ カメラの外部パラメータ：ChArUco ボードを 100% で印刷し、寸法を定規で測り、硬い板に貼る。置いた位置を [configs/charuco.yaml](../configs/charuco.yaml) の `placement` に書いてから撮影する（詳細は [calibration_guide.md](calibration_guide.md)）
- [ ] ②をもう一度：外部パラメータを付けて解析し、速度と `valid` が正しく出るか確かめる
- [ ] ④ アームなしの通し運転：偽物の関節で、カメラ→知覚→方策→指令の流れが止まらず回るか確かめる

```bash
# ① 関節チェック（モータは脱力したまま）
uv run python scripts/check_joints.py

# ② 録画 → 解析（最初は外部パラメータなしでよい）
uv run python scripts/record_realsense.py --out recordings/drop_01.db3 --seconds 10
uv run python scripts/test_ball_detection.py --bag recordings/drop_01.db3

# ③ ChArUco ボードの作成 → 撮影 → 確認
uv run python scripts/calibrate_extrinsics.py board --out docs/charuco_a3
uv run python scripts/calibrate_extrinsics.py capture --out configs/extrinsics.yaml
uv run python scripts/calibrate_extrinsics.py check --extrinsics configs/extrinsics.yaml

# ② を外部パラメータ付きで再解析
uv run python scripts/test_ball_detection.py --bag recordings/drop_01.db3 \
    --extrinsics configs/extrinsics.yaml

# ④ アームなしで通し運転
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml --no-robot --show
```

### フェーズ4：シミュレーションとのずれを測る（[perception_architecture.md](../perception_architecture.md) §10）

シミュレーションに入っている値の多くは暫定値です。効く順に測ります。

| 優先 | 項目 | 測り方 | 反映先 |
|---|---|---|---|
| 1 | B-1 遅延 | フェーズ5のログを `analyze_run_log.py` で解析 | `pingpong_env_cfg.py` の `latency_range`（今は 10〜30ms の暫定値） |
| 2 | C-1 関節の追従の速さ | 各関節に約 0.1rad のステップ目標を送り、実機とシミュレーションの応答を重ねる | `rebot_b601_dm_constants.py` のゲイン・慣性・摩擦 |
| 3 | A-1 反発係数 | HOME 姿勢のラケットに 0.1〜0.6m から各10回落とし、240fps のスロー動画で跳ね返りの高さを測る | `rebot_b601_dm_constants.py` の `RESTITUTION_RANGE`（**済**：高さの比 0.4 → e ≈ 0.63、DR 0.54〜0.72 に設定） |
| 4 | B-2・B-3 フレーム間隔・フレーム落ち | B-1 と同じログ | `max_trigger_delay_substeps`、`frame_drop_prob`（今は 1%） |
| 4 | B-4 位置・速度のノイズ | 落下・投げ上げを数十本録画し、`*_frames.csv` の残差を見る | `ball_state_camera` の観測ノイズ |
| 4 | A-3 ラケットの質量 | ブレードを量る | MJCF の `paddle_blade_collision` の `mass`（今は 0.125kg の仮の値） |
| 4 | D-1 推論時間 | `benchmark_policy.py` | [configs/real_robot.yaml](../configs/real_robot.yaml) の `policy.device` |

- [ ] A-3 ラケットを量る（すぐできる）
- [x] A-1 反発係数を測る（高さの比 0.4 → e ≈ 0.63）
- [ ] B-4 落下・投げ上げを数十本録画して解析する
- [ ] D-1 実機用PCで推論時間を測る
- [ ] C-1 ステップ応答の実験をする（**専用のスクリプトはまだありません**。作り方を相談して決める）

```bash
# B-4：録画を何本も撮って解析
uv run python scripts/record_realsense.py --out recordings/toss_01.db3 --seconds 10
uv run python scripts/test_ball_detection.py --bag recordings/toss_01.db3 \
    --extrinsics configs/extrinsics.yaml

# D-1：推論時間（CPU と GPU を比べる）
uv run python scripts/benchmark_policy.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt
```

### フェーズ5：実機で動かす（⑥）

- [ ] 事前確認：フェーズ3が全部済み、C-1 で応答が大きくずれていない、可動範囲に人や物がない、いつでもアームの電源を切れる
- [ ] [configs/real_robot.yaml](../configs/real_robot.yaml) の `rest_pose` を「脱力しても落ちない姿勢」にする
- [ ] **関節速度の制限を入れる**（方策が動き出した瞬間に大きく振った事例への対策。方策の開始・停止条件は実装済み）
  - 考え方：制限値は「sim での正常動作の上限より少しだけ上」に置く。正常な打球では効かず（sim とのずれを生まない）、暴走だけを止める
  - 今の `max_target_step_rad: 0.5` は実機だけの制限で、1指令 0.5rad（90Hz で 45rad/s 相当）なので実質効いていない
  - (a) 学習済みチェックポイントを sim で回し、関節ごとに「目標角の変化速度・加速度」「実測の関節速度」「追従誤差 `|目標 − 現在角|`」の最大値と 99.9 パーセンタイルを集計するスクリプトを作る。エピソード開始直後（〜0.1s）とそれ以降を分けて見る（開始直後だけ飛んでいるなら、開始時に目標を滑らかにつなぐ別の対策が要る）
  - (b) モータプロセス（[motor_process.py](../src/rebot_pingpong_real/robot/motor_process.py) の `_safe`、500Hz）で、目標角の変化速度（と加速度）を関節ごとに制限する。上限は (a) の 99.9 パーセンタイル × 1.2 程度
  - (c) 実測の関節速度・追従誤差が上限を超えたら、ダンピング停止（kp=0、kd だけ残す）する非常停止を入れる
  - (d) 初回テスト用に、上限全体を下げるスロー運転モード（例：`--speed-scale 0.3`）を用意する
  - 上限を sim の正常範囲より下げて常用する場合は、同じ制限を [actions.py](../src/rebot_pingpong/tasks/mdp/actions.py) にも入れて学習し直す
- [ ] 実機で動かし、ログを残す（`--record` でカメラ映像も残す）
- [ ] ログを解析して B-1〜B-3、C-3、D-2 を読む

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml --record
# 止めるときは Ctrl+C（HOME → rest_pose へ戻ってから脱力する）

uv run python scripts/analyze_run_log.py logs/real/<日時>
```

### フェーズ6：測った値を反映して学習し直す

- [ ] `analyze_run_log.py` の `suggested latency_range` を `pingpong_env_cfg.py` の `latency_range` に書く
- [ ] `frame_drop_prob`、観測ノイズ、反発係数、質量、ゲイン・摩擦を測った値に置き換える
- [ ] フェーズ1に戻って学習し直し、フェーズ5で実機と比べる

このループ（学習 → 実機 → 計測 → 反映）を、ボールが続けて弾むまで回します。

---

## 4. 困ったときの早見表

| 症状 | まず試すこと | 詳しい説明 |
|---|---|---|
| `list-envs` にタスクが出ない | `uv pip install -e .` をやり直す | [README_beginner.md](../README_beginner.md) §4-6 |
| `run_real.py` がゲインのエラーで止まる | 古いゲインで学習したチェックポイント。今の設定で学習し直す | [real_robot_guide.md](real_robot_guide.md) §7 |
| `run_real.py` が「可動範囲外」で止まる | `check_joints.py` で向き・ゼロ点を確かめる | [real_robot_guide.md](real_robot_guide.md) §4 |
| ボールが検出されない | `test_ball_detection.py --threshold 90` でしきい値を下げて試す。露光・照明を見直す | [real_robot_guide.md](real_robot_guide.md) §5.4 |
| 深度が抜ける | ボールに油性ペンで模様を描く | [real_robot_guide.md](real_robot_guide.md) §5.4 |
| ChArUco ボードが見つからない | ボードに近づける、照明の反射を避ける | [calibration_guide.md](calibration_guide.md) §6 |
| カメラや三脚を動かした | 外部パラメータの `capture` をやり直し、`check` で確かめる | [calibration_guide.md](calibration_guide.md) §7 |
| 照明やアームの位置を変えた | `run_real.py` を起動し直して背景を撮り直す | [real_robot_guide.md](real_robot_guide.md) §10 |

**非常時はアームの電源を切ってください。** PC が固まったり USB が抜けたりすると、ソフトウェアの安全装置は働きません。

用語メモ：

- **チェックポイント**：学習途中の方策の重みを保存したファイル（`model_XXXX.pt`）
- **方策（ポリシー）**：33個の観測を受け取り、6個の関節目標を返すニューラルネット
- **外部パラメータ**：カメラがロボットのベースから見てどこに、どの向きで置かれているか（`configs/extrinsics.yaml`）
- **DR（ドメインランダム化）**：学習中に反発係数や遅延をばらつかせ、実機とのずれに強くする工夫。範囲に実機の値が入っていることが大事
