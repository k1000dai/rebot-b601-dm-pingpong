# 実機で動かす手順書（知覚 ＋ 学習済み方策 ＋ reBot B601-DM）

## 目次

- [1. 全体像](#1-全体像)
  - [1.1 方策から見ると](#11-方策から見ると)
  - [1.2 2つのプロセス](#12-2つのプロセス)
  - [1.3 ファイルの地図](#13-ファイルの地図)
- [2. 準備（実機用の PC：ネイティブの Linux）](#2-準備実機用の-pcネイティブの-linux)
- [3. 進める順番](#3-進める順番)
  - [3.1 最小の sim-to-real テスト（⑤）](#31-最小の-sim-to-real-テスト⑤)
- [4. ① 関節の向き・ゼロ点を確かめる](#4-①-関節の向きゼロ点を確かめる)
- [5. ② 動いているボールが取れるかのテスト](#5-②-動いているボールが取れるかのテスト)
  - [5.1 録画する](#51-録画する)
    - [アームを HOME 姿勢で止めたまま録画する](#アームを-home-姿勢で止めたまま録画する)
  - [5.2 解析して、結果を重ねた動画を作る](#52-解析して結果を重ねた動画を作る)
  - [5.3 動画の見方](#53-動画の見方)
  - [5.4 集計の見方と、うまくいかないときの調整](#54-集計の見方とうまくいかないときの調整)
- [6. ④〜⑥ 動かす](#6-④⑥-動かす)
  - [6.1 アームなしで通しで確かめる（④）](#61-アームなしで通しで確かめる④)
  - [6.2 実機で動かす（⑥）](#62-実機で動かす⑥)
  - [6.3 ボールの状態が無効なフレームの扱い（決定事項）](#63-ボールの状態が無効なフレームの扱い決定事項)
  - [6.4 ログ](#64-ログ)
    - [CSV にする（実機で実際に使われた値）](#csv-にする実機で実際に使われた値)
    - [動画を残す（`--record`）](#動画を残す--record)
- [7. ゲイン（⑤：実機の前にシミュレーションとの一致を確かめる）](#7-ゲイン⑤実機の前にシミュレーションとの一致を確かめる)
- [8. ⑦ 計測とシミュレーションへの反映（§10）](#8-⑦-計測とシミュレーションへの反映10)
  - [8.1 ログの解析（B-1〜B-3、D-1、D-2）](#81-ログの解析b-1b-3d-1d-2)
  - [8.2 推論時間の比較（D-1）](#82-推論時間の比較d-1)
- [9. 安全装置のまとめ](#9-安全装置のまとめ)
- [10. まだ確かめていないこと（実機で確認する）](#10-まだ確かめていないこと実機で確認する)

学習したチェックポイント（`model_XXXX.pt`）を、D435 の知覚と組み合わせて実機で動かすための手順書です。
設計の考え方は [perception_architecture.md](../perception_architecture.md)、カメラのキャリブレーションは [calibration_guide.md](calibration_guide.md) を見てください。

---

## 1. 全体像

### 1.1 方策から見ると
学習した方策は「**33個の数を受け取り、6個の数を返す関数**」です。実機で動かすとは、**シミュレーションと同じ意味・同じ順番の33個の数を実機の値から作り、返ってきた6個の数を関節の目標角度に直してモータに送ること**です。

| 観測（順番どおり） | 次元 | 実機での作り方 |
|---|---|---|
| `joint_pos` | 6 | エンコーダの角度 − HOME 姿勢 |
| `joint_vel` | 6 | エンコーダの角速度 |
| `ball_state_camera` | 6 | 知覚が出したボールの位置 − **今の**ラケット中心、ボールの速度（どちらも撮影時刻の値） |
| `paddle_pos` / `paddle_normal` / `paddle_lin_vel` | 3+3+3 | 関節角度から順運動学（MuJoCo のモデルを CPU で使う） |
| `actions` | 6 | 前回、実際に使った行動（スケールをかける前の値） |

行動（6個）は **関節の目標角度**です：`目標角度 = HOME 姿勢 + 行動 × スケール`（スケールは今の設定では全関節 0.50。実際の値は学習した run の `params/env.yaml` から読む）。

観測の順番・HOME 姿勢・スケール・PD ゲインは、**チェックポイントと同じ run フォルダの `params/env.yaml` から読みます**。学習したあとでシミュレーションの設定を変えても、古いチェックポイントは学習したときの設定のまま動きます。

### 1.2 2つのプロセス

```
┌─ プロセス1：カメラ＋知覚＋方策（scripts/run_real.py）─────────────────────┐
│  D435 のフレームが届くたび（90Hz）に、次の一本道を1回まわす               │
│   フレーム → M1 検出 → M2 3D化 → M3 世界座標 → M4 放物線フィット・ヒット検出 │
│     → 観測を作る → 方策 → 目標角度                                         │
│   （ボールの状態が無効なフレームでは方策を動かさず、前の目標角度を保つ）  │
└──────────────┬───────────────────────────────▲────────────────┘
               │ 目標角度（共有メモリ）          │ 関節の角度・角速度・時刻（共有メモリ）
               ▼                                 │
┌─ プロセス2：モータ通信（自動で起動される）────────────────────────────┐
│  motorbridge で Damiao モータと通信（USB2CAN、/dev/ttyACM0）               │
│  新しい目標が来たらすぐ送る／そうでなくても 500Hz で状態を読む              │
│  安全装置：ウォッチドッグ、関節の可動範囲、目標の変化の上限、終了時の姿勢   │
└──────────────────────────────────────────────────────────────┘
```

なぜこう分けたか：
- フレームごとの処理は「前の段の結果がないと次に進めない一本道」なので、分けても速くならない。1つのプロセスにまとめて、受け渡しの遅れをなくした
- モータ通信だけは別のプロセスにした。知覚側の Python の処理（GIL）の影響を受けないことと、**知覚側が固まったり落ちたりしても、モータ側がそれを検知してアームを止められる**ことが理由

### 1.3 ファイルの地図

| 場所 | 中身 |
|---|---|
| [src/rebot_pingpong_real/perception/](../src/rebot_pingpong_real/perception/) | カメラ（`camera.py`）、M1 検出（`detector.py`）、M2・M3（`localizer.py`）、M4（`estimator.py`）、それらをつなぐ `pipeline.py`、可視化（`visualize.py`） |
| [src/rebot_pingpong_real/calibration/](../src/rebot_pingpong_real/calibration/) | ChArUco（`charuco.py`）、外部パラメータの保存・読み込み（`extrinsics.py`） |
| [src/rebot_pingpong_real/policy/](../src/rebot_pingpong_real/policy/) | チェックポイントの読み込み（`loader.py`）、観測の組み立て（`observation.py`） |
| [src/rebot_pingpong_real/robot/](../src/rebot_pingpong_real/robot/) | 順運動学（`kinematics.py`）、共有メモリ（`shared_state.py`）、モータとの通信（`motor_bus.py`）、モータ通信プロセス（`motor_process.py`） |
| [src/rebot_pingpong_real/runner.py](../src/rebot_pingpong_real/runner.py) | プロセス1の本体 |
| [configs/real_robot.yaml](../configs/real_robot.yaml) | 実機の設定（カメラ・検出・推定・モータ・ゲインなど）。値はすべてここで変える |
| [scripts/](../scripts/) | 下の手順で使うスクリプト |

実機のコードは、学習用の `rebot_pingpong` とは別のパッケージ `rebot_pingpong_real` にしてあります。`rebot_pingpong` を import すると、学習用の mjlab の読み込みに数十秒かかるためです。

---

## 2. 準備（実機用の PC：ネイティブの Linux）

```bash
uv sync --extra real     # pyrealsense2・opencv-contrib-python・motorbridge・pyyaml が入る
```

- **RealSense**：librealsense の udev ルールを入れる（入れないと root でしか開けない）。USB3 のポートにつなぐ（USB2 だと 90fps が出ない）
- **撮影時刻**：フレームのメタデータ（露光の中心の時刻）を使うには、Linux のカーネルにパッチを当てた librealsense か、RSUSB バックエンドの pyrealsense2 が必要。使えないときは起動時に警告が出て、フレームの時刻をそのまま使う（数ms ずれる）
- **モータ**：USB2CAN をつなぎ、`sudo chmod 666 /dev/ttyACM0`（毎回が面倒なら udev ルールか dialout グループ）。モータ ID は Seeed の Wiki どおり（J1〜J6 = 0x01〜0x06、フィードバック ID = 0x11〜0x16）を前提にしている
- モータのゼロ点の設定は、Seeed の手順（reBotArm_control_py の `2_zero_and_read.py` など）で済ませておく

---

## 3. 進める順番

| 順 | やること | 使うもの | アームの電源 |
|---|---|---|---|
| ① | 関節の向き・ゼロ点を確かめる | `check_joints.py` | ON（脱力したまま） |
| ② | カメラの設定を決め、動くボールが取れるか確かめる | `record_realsense.py` → `test_ball_detection.py` | 不要 |
| ③ | 外部パラメータを求める | `calibrate_extrinsics.py`（[calibration_guide.md](calibration_guide.md)） | HOME 確認に使う |
| ④ | アームなしで通しで動かす | `run_real.py --no-robot` | 不要 |
| ⑤ | **関節の動きがシミュレーションと合うか確かめる**（§7） | C-1 の実験 | ON |
| ⑥ | 実機で動かす | `run_real.py` | ON |
| ⑦ | ログから遅延などを測り、シミュレーションに反映して学習し直す | `analyze_run_log.py`、`benchmark_policy.py` | — |

### 3.1 最小の sim-to-real テスト（⑤）

学習済みの卓球方策を使う前に、1 関節だけを 0.05 rad 動かして、MuJoCo の応答と実機のエンコーダ応答を比べます。これは「方策がシミュレータで出した関節指令を実機が同じ向き・同じ時間スケールで行えるか」の最小テストです。ボールとカメラは不要です。

まずモデル側だけを動かします（実機には一切接続しません）。

```bash
PYTHONPATH=src uv run --no-project --with mujoco --with numpy --with pyyaml \
  python scripts/sim_real_step_test.py simulate --joint 6 --amplitude 0.05
```

`check_joints.py` で符号とゼロ点を確認してから、周囲を片付け、非常停止できる状態で実機のテストを 1 関節ずつ行います。`--i-understand-this-moves-the-arm` がない限り、モータを有効にしません。

```bash
uv run --extra real python scripts/sim_real_step_test.py real \
  --joint 6 --amplitude 0.05 --i-understand-this-moves-the-arm
```

ログは `logs/step_test/` に保存されます。実機ログを指定して位置誤差（RMSE）を確認します。

```bash
PYTHONPATH=src uv run --no-project --with mujoco --with numpy --with pyyaml \
  python scripts/sim_real_step_test.py compare logs/step_test/real_<日時>.npz
```

最初は手首の `joint6`、振幅 0.05 rad（約 3 度）のままにします。実機の向きが違う・急な振動・予期しない動きがあれば直ちに中止し、`check_joints.py` の設定を見直してください。

既存の実機ログから、各関節の追従速度・有効ゲイン・静止摩擦（デッドバンド）を自動同定するには、次を実行します。これはログを読むだけで、モータやカメラを開きません。

~~~bash
uv run python scripts/fit_sim_to_real_actuator.py \
  logs/step_test/real_*.npz logs/step_test/real_vibration_*.npz
~~~

`logs/system_id/joint<N>_<日時>/actuator_correction.json` と `fit.png` に補正モデルと実測・予測の比較が保存されます。関節ごとに複数の振幅・周波数を記録してから、その補正値をPPO学習のモデルへ反映してください。

振動実験・補正モデル同定・補正済みシミュレータでの短いPPO確認を繰り返すには、次の自動サイクルを使えます。各ラウンドは「実機同定 → モデル補正 → 補正済みPPO学習」となり、その学習完了後に次の実機同定を行います。各実機試験は開始姿勢へ戻してから段階的に脱力します。

~~~bash
uv run python scripts/run_sim_to_real_cycle.py --joint 6 --rounds 2 \
  --train-iterations 5 --i-understand-this-moves-the-arm
~~~

進行状況は `logs/sim_to_real_cycles/joint6_<日時>/status.json` に、最新のモデルは同じディレクトリの `actuator_corrections.json` に保存されます。ジョブが `complete` なら追加の見守りは不要です。`failed` の場合も、実機試験部分は `finally` 節で開始姿勢への復帰と段階的脱力を行います。

この自動サイクルも実機を動かすため、周囲の安全確認と非常停止の準備が済んだときだけ実行してください。

joint1〜5 を直列に同定する場合は、以下を使います。USBモータバスの競合を避けるため、関節を並列には動かしません。途中で失敗した場合、後続関節は動かずに停止します。完了後の `all_joint_actuator_corrections.json` は、全関節の補正を同時に学習環境へ渡せます。

~~~bash
uv run python scripts/run_all_joint_sim_to_real_cycles.py --joints 1 2 3 4 5 \
  --rounds 2 --train-iterations 100 --final-train-iterations 100 \
  --i-understand-this-moves-the-arm
~~~

ある関節だけを再同定する場合、既定では過去ログを混ぜず、新しく記録した一貫した振動軌道だけで補正します。旧ログも含める必要があるときだけ `--include-existing-logs` を指定します。

---

## 4. ① 関節の向き・ゼロ点を確かめる

**ポリシーを動かす前に必ず行います。** 関節の向き（符号）やゼロ点がシミュレーションと違っていると、方策は正しい指令を出しているつもりでも、アームはまったく違う動きをします。

```bash
uv run python scripts/check_joints.py
```

- モータは**脱力したまま**（トルクを出さない）です。アームを**手で**ゆっくり動かします
- 画面に関節角度（度）とラケット中心の位置が出て、MuJoCo のビューアに、その角度でのモデルが表示されます
- **実物とビューアのアームが同じように動くか**を、関節を1つずつ動かして確かめます

| 症状 | 直し方（[configs/real_robot.yaml](../configs/real_robot.yaml) の `motors.joints`） |
|---|---|
| 逆向きに動く | その関節の `direction` を `-1` にする |
| 一定の角度ずれている | `offset_rad` を設定する（`モータの角度 = direction × 関節の角度 + offset_rad`）。またはゼロ点の設定をやり直す |
| OUTSIDE LIMIT と出る | ゼロ点か向きが違う可能性が高い |

`run_real.py` も起動時に関節の角度を確かめ、可動範囲から大きく外れていたら**モータを有効にせずに止まります**。

---

## 5. ② 動いているボールが取れるかのテスト

モノクロセンサ（左イメージャ）と深度で、**動いている卓球ボールを検出できているか**を、実際のカメラの映像で確かめます。録画と、録画の解析の2段階です。

### 5.1 録画する

```bash
uv run python scripts/record_realsense.py --out recordings/drop_01.db3 --seconds 10
```

- **最初の約1秒は、ボールを視野に入れない**でください。この部分を「背景」として使います（アームは HOME 姿勢で止めておく）
- そのあと、ボールを落とす・投げ上げる・ラケットの上で弾ませるなど、本番に近い動きを撮ります
- カメラの設定（848×480・90fps・IR プロジェクタ OFF・露光 1ms）は [configs/real_robot.yaml](../configs/real_robot.yaml) の `camera` の値です。録画のときだけ変えるなら `--exposure-us 2000`、`--gain 64`、`--emitter`（プロジェクタ ON）が使えます
- `.db3` は 1秒で約 100MB になります。`recordings/` は git に入れないようにしてあります

#### アームを HOME 姿勢で止めたまま録画する

`record_realsense.py` はアームを動かしません。ラケットを HOME 姿勢に置いたまま撮りたいときは、`run_real.py` に `--hold-home` と `--record` を付けます。`--hold-home` を付けると**方策は一度も動かず**、アームは HOME で保持されたままになります。起動時の関節チェック、ゆっくり HOME へ移動、ウォッチドッグ、終了時に `rest_pose` へ戻って脱力、といった安全装置は普段どおり働きます。

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/<実験名>/<run>/model_<番号>.pt \
    --extrinsics configs/extrinsics.yaml --hold-home --record
```

1. アームがゆっくり HOME へ移動する。録画はこのあと、カメラが起動したところから始まる
2. 「ボールを視野の外に出して Enter」→ 背景を撮る。**このときボールを視野に入れない**（録画の最初の部分が、`test_ball_detection.py` の背景にもなる）
3. もう一度 Enter を押してから、ボールを落とす
4. Ctrl+C で終了する。アームは `rest_pose` へ戻ってから脱力する

- `--checkpoint` は、HOME 姿勢・PD ゲイン・重力補償を学習した run の `params/env.yaml` から読むために必要です（方策そのものは使いません）
- 出力は `logs/real/<日時>/` の `camera.db3`（録画）と `frame_log.npz`（毎フレームの知覚の結果・関節角度）です。`frame_log` の `gate` は全フレーム `hold_home`、`active` は全フレーム false になります
- 解析は §5.2 と同じです。`--run-log` を付けると、関節角度も動画の下に描かれます

### 5.2 解析して、結果を重ねた動画を作る

```bash
uv run python scripts/test_ball_detection.py --bag recordings/drop_01.db3 \
    --extrinsics configs/extrinsics.yaml \
    --run-log logs/real/<日時>
```

本番と**同じコード**（M1〜M4）で録画を処理し、次のファイルを作ります。

| ファイル | 中身 |
|---|---|
| `recordings/drop_01.mp4` | 全フレームに検出結果を重ねた動画（既定で 30fps＝3倍のスロー。`--video-fps 90` で実時間） |
| `recordings/drop_01_frames.csv` | 1フレーム1行：検出した位置、見かけの直径、深度、3D位置、フィットの位置・速度、処理時間 |
| `recordings/drop_01_summary.json` | 集計（下の表） |

外部パラメータがまだなければ `--extrinsics` なしでも動きます。その場合、検出と 3D 化（カメラ座標）までは正しく出ますが、放物線フィットは重力の向きが分からないので、`valid` や速度は参考になりません。

### 5.3 動画の見方

```
┌──────────────────────────────┬─────────────┐
│  モノクロ画像 ＋ 検出結果       │ マスク       │  赤＝明るい画素、緑＝前景（深度）、白＝最終的な候補
│                               ├─────────────┤
│                               │ 深度画像     │  黒＝深度なし
└──────────────────────────────┴─────────────┘
```

| 表示 | 意味 |
|---|---|
| 緑の円 | ボールを検出し、状態推定も有効（方策が動けるフレーム） |
| 黄色の円 | 検出したが、まだ有効でない（点が足りない、外れ値として保留中など） |
| オレンジの円 | 候補は見つかったが、深度と見かけの大きさが合わないので捨てた |
| 灰色の輪郭／暗い赤の輪郭 | ほかの候補／ふるいで落ちた塊 |
| 青い × | フィットから予測した位置 |
| 点の列 | 最近のボールの位置（色は軌道の区間ごと） |
| 赤い枠と「HIT」 | ヒットを確定した |

左上の文字は、見かけの直径 `d`、円形度 `circ`、深度から出した距離 `Zdepth`、大きさから出した距離 `Zsize`、世界座標の位置、フィットの位置・速度、状態（`valid`、区間の番号、点の数）、処理時間です。

### 5.4 集計の見方と、うまくいかないときの調整

| 項目 | 意味 | 目安と対策 |
|---|---|---|
| `missed_while_tracking_rate` | ボールが見えているはずの間に、検出できなかったフレームの割合 | 数％以下。多ければ下の「取れない」へ |
| `depth_missing_rate_of_detections` | 検出したボールのうち、深度が抜けていた割合 | 多ければ、IR プロジェクタ OFF では深度が取りにくい（§3.3）。**ボールに油性ペンで模様を描く**のを試す |
| `rejected_in_3d` | 深度と大きさが合わずに捨てた数 | 多ければ、ふちの深度（フライングピクセル）を拾っている。`depth_edge_erode_px` を増やす |
| `diameter_ratio_measured_over_expected` | 見かけの直径 ÷ 深度から期待される直径 | 1.0 前後。ずれていれば、明るさのしきい値でボールが太る／やせている |
| `frames_lost_in_recording` | 録画中に落ちたフレーム | 0 が理想。多ければ USB3 か、PC の負荷を確認 |
| `timing_ms.total` | 1フレームの知覚の処理時間 | 中央値が数ms、99パーセンタイルが 11ms より十分小さいこと |
| `fit_residual_rms_m` | 観測とフィットのずれ（標準偏差） | 数mm。B-4 のノイズモデルの材料になる |

**取れない・誤検出が多いとき**（設定は `detector` の項目）：

| 症状（動画で見えるもの） | 調整 |
|---|---|
| マスクでボールが赤くならない（暗い） | `brightness_threshold` を下げる（`--threshold 90` で試せる）、露光を長く、照明を明るく |
| ボール以外の白いもの（壁、紙、金属）が候補になる | 視野から外す・覆う。しきい値を上げる |
| ボールが緑（前景）にならない | 背景との距離が近すぎる（`bg_margin_m` を小さく）か、深度が抜けている（深度画像で黒い） |
| 速いときだけ取れない（楕円に伸びる） | 露光を短く（ぶれを減らす）。`min_circularity` を下げる |
| アームやラケットが候補になる | ラバー・アームが明るく写っている。反射の弱い色にする、覆う |

---

## 6. ④〜⑥ 動かす

### 6.1 アームなしで通しで確かめる（④）

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml --no-robot --show
```

`--no-robot` では、モータの代わりに「仮想モーター」を使います。カメラ・知覚・方策・プロセス間の受け渡しを、アームを危険にさらさずに確かめられます。

仮想モーター（`motors.backend: sim`、[sim_bus.py](../src/rebot_pingpong_real/robot/sim_bus.py)）は、モータプロセスの中で MuJoCo のアームを実時間で動かします。モデルは checkpoint の `params/env.yaml` から、学習環境と同じものを組み立てます（同じ MJCF、PD ゲイン、トルク上限、電機子慣性、重力補償、時間刻み 1/360 秒）。そのため、大きな目標を出しても腕は重さに応じて少しずつ加速し、学習時と同じように動きます。ただし次のものは再現しません：本物のボールとの接触（打球）、sim-to-real のアクチュエータ補正、ドメインランダム化。

`--no-robot-backend fake` を付けると、旧方式（目標に 0.05 秒の一次遅れで付いていくだけ）になります。旧方式の関節は重さもトルク上限もなく、実機やシミュレーションよりずっと速く動くので、方策の動きが自然かどうかの確認には使えません。`--show` で知覚の重ね合わせ画面が出ます（3フレームに1回描画。処理が重くなるので、本番では付けない方がよい）。

### 6.2 実機で動かす（⑥）

**事前に**：①の関節チェック、③のキャリブレーション、⑤の関節の応答の確認が済んでいること。アームの可動範囲に人や物がないこと。いつでも電源を切れること。

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml
```

起動してからの流れ：

1. 学習時の設定（観測の並び、HOME 姿勢、スケール、PD ゲイン）が表示される。**ゲインがモータの上限を超えていると、ここでエラーで止まる**（§7）
2. モータ通信のプロセスが起動し、関節の角度を確かめてからモータを有効にし、**ゆっくり HOME 姿勢へ移動**する（`homing_speed_rad_s`）
3. 「ボールを視野の外に出して Enter」→ 背景を撮る（アームは HOME で止まっている）
4. 方策・検出の空回し（ウォームアップ）。最初の1回は数百 ms かかるので、ボールを待つ前に済ませておく
5. 「Enter で開始」→ **ボールの状態が有効になった瞬間に方策が動き始める**。ラケットの上にボールを落とす
6. ボールが `stop_after_lost_s`（1秒）見えなくなると、方策を止めて HOME に戻り、次のボールを待つ（シミュレーションのエピソードのリセットに当たる）
7. **Ctrl+C** で終了。モータ側がアームを `rest_pose`（既定は HOME）へゆっくり戻し、MIT の保持ゲインを `soft_disable_duration_s`（既定2秒）かけて下げてから脱力させる

`rest_pose` は、**脱力してもアームが落ちて危なくない姿勢**にしておいてください（HOME のままだと、脱力したときにアームが下がります）。`soft_disable_min_gain_scale` は0より大きく保つことで、最後に急にトルクが切れるのを避けます。

### 6.3 ボールの状態が無効なフレームの扱い（決定事項）
見えない・ヒット直後で点が足りない、などで状態が無効なフレームでは、**方策を動かさず、前の目標角度を保ちます**（フレーム落ちと同じ扱い、§10.7）。ヒットのたびに約3フレーム（33ms）続きます。このとき、方策の観測の「前回の行動」も更新しません。

### 6.4 ログ
**オプションを付けなくても**、`logs/real/<日時>/` に自動で保存されます（保存先は `--log-dir` で変えられます。`logs/` は git に入りません）。`frame_log.npz` は `motors.log_flush_s` ごとに途中保存もされるので、途中で止まってもそこまでの記録は残ります。

| ファイル | 中身 |
|---|---|
| `frame_log.npz` | プロセス1の1フレーム1行：撮影・受信・知覚終了・指令の時刻、ボールの状態、関節角度、行動、目標角度、処理時間 |
| `motor_log.npz` | モータ側のループごと：関節の角度・角速度・トルク、目標、フィードバックの古さ。指令ごとの「モータへ送った時刻」 |
| `config.json`、`training_spec.txt` | 使った設定 |
| `camera.db3` | `--record` を付けたときだけ。カメラの生データ（下の「動画を残す」） |
| `frame_log.csv` | `export_run_log_csv.py` を実行したときだけ（下の「CSV にする」） |

#### CSV にする（実機で実際に使われた値）
```bash
uv run python scripts/export_run_log_csv.py logs/real/<日時>
# -> logs/real/<日時>/frame_log.csv
```

`frame_log.npz` を、1フレーム1行の CSV に変換します。**方策が実際に受け取ったボールの状態**や、関節角度・目標角度がそのまま入っています。主な列は次のとおりです。

| 列 | 中身 |
|---|---|
| `t_s` | 最初のフレームからの経過時間 [s] |
| `latency_ms` | 撮影 → モータへ指令を書くまでの時間 [ms] |
| `frame_number` | カメラのフレーム番号。`camera.db3` から作った動画・CSV と突き合わせるのに使う |
| `detected`、`valid` | ボールが検出できたか、状態（位置・速度）が有効か（1/0） |
| `active`、`ran_policy` | 方策が ON か、このフレームで方策を動かしたか |
| `gate` | 方策を開始・停止しなかった理由（空なら特になし） |
| `ball_pos_x/y/z`、`ball_vel_x/y/z` | 推定したボールの位置 [m]・速度 [m/s]（ワールド座標）。無効なフレームは空欄 |
| `paddle_pos_x/y/z` | ラケットの位置 [m] |
| `q_joint1〜6`、`dq_joint1〜6` | 関節の角度 [rad]・角速度 [rad/s] |
| `action_joint1〜6`、`target_joint1〜6` | 方策の出力、モータへの目標角度 [rad] |
| `t_detect_ms` など | 各処理の時間 [ms] |

#### 動画を残す（`--record`）
`--record` を付けて実行すると `camera.db3` が保存されるので、§5.2 と同じように解析すると、検出結果を重ねた動画と CSV ができます。

```bash
uv run python scripts/test_ball_detection.py --bag logs/real/<日時>/camera.db3 \
    --extrinsics configs/extrinsics.yaml
# -> camera.mp4、camera_frames.csv、camera_summary.json
```

- `camera_frames.csv` は**オフラインで計算し直した値**です。実機で方策が使った値は `frame_log.csv` の方です。両者は `frame_number` で突き合わせられます
- 録画はカメラを起動した瞬間から始まり、`test_ball_detection.py` は最初の数十フレームを背景に使います。**起動する前から、ボールを視野の外に出しておいてください**
- 録画は圧縮しないので CPU 負荷は小さいですが、ディスクへ**毎秒約 100MB** 書き込みます（1分で約 6GB）。保存先は速いディスクにしてください（WSL なら `/mnt/c` などの Windows 側は避ける）。影響が気になるときは、`--no-robot` で録画あり・なしを実行して、§8.1 の B-1〜B-3 を比べます

---

## 7. ゲイン（⑤：実機の前にシミュレーションとの一致を確かめる）

シミュレーションのモータは「`トルク = kp × (目標角度 − 角度) − kd × 角速度`」の PD 制御です。Damiao のモータにも同じ式の **MIT モード**がありますが、**kd は 0〜5 までしか設定できません**（kp は 0〜500）。これは CAN の指令フレームで kd に 12bit しか割り当てられていないためで、5 を超える値は警告なしに 5 に切り詰められます。

そこで、シミュレーションのゲインを **MIT モードでそのまま送れる値**にしてあります（[rebot_b601_dm_constants.py](../src/rebot_pingpong/robots/rebot_b601_dm_constants.py)）。

| 関節 | kp | kd | 決め方 |
|---|---|---|---|
| joint1〜3 | 45 | 5 | LeRobot の reBot B601-DM フォロワーの既定値（`lerobot-teleoperate` で実機での動作を確認済み。LeRobot は kd = 12 を送るが、実際には 5 に切り詰められている） |
| joint4〜6 | 41.3 / 20.2 / 6.8 | 3.29 / 1.61 / 0.54 | 「固有振動数 4Hz・臨界減衰」から計算（HOME 姿勢の慣性で） |

kp を下げたぶん、joint1〜3 の action scale を 0.35 → 0.5 rad に上げています（同じトルクを出すには、目標角度をより先回りさせる必要があるため）。

**以前のゲイン（joint1〜3 の kd = 7.1 / 32.9 / 15.7）で学習したチェックポイントは実機で使えません。** `run_real.py` は、ゲインが上限を超えていたら黙って切り詰めずに、エラーで止まります。

⑤では、C-1 の実験（[perception_architecture.md](../perception_architecture.md) §10.4）で、各関節に小さなステップ状の目標角度を送り、実機とシミュレーションの応答を重ねて比べます。大きくずれる場合（例：実機の方が揺れにくい＝減速機の摩擦が大きい）は、シミュレーションの摩擦・慣性を合わせて学習し直します。

MIT モードで合わない場合の代わりの案（[configs/real_robot.yaml](../configs/real_robot.yaml) の `motors` で切り替えられる）：

| 案 | 設定 | 必要なこと |
|---|---|---|
| B. POS_VEL モード（モータの中の位置・速度制御） | `mode: pos_vel`、`pos_vel_vlim` | C-1 の実験で実機のステップ応答を測り、シミュレーションの PD を合わせてから学習し直す |
| C. MIT モード＋PC 側で減衰を足す | （未実装） | PC とモータの通信周期しだいで不安定になりうる |

いずれにしても、**実機と同じ制御の仕方で学習したチェックポイントを使う**必要があります。

---

## 8. ⑦ 計測とシミュレーションへの反映（§10）

### 8.1 ログの解析（B-1〜B-3、D-1、D-2）

```bash
uv run python scripts/analyze_run_log.py logs/real/<日時>
```

（1フレームずつの値を表計算ソフトなどで見たいときは、§6.4 の `export_run_log_csv.py` で CSV にします。）

| 出力 | 何が分かるか | 反映先 |
|---|---|---|
| B-1 latency | 撮影（露光の中心）→ モータへ指令を送るまでの時間と、その内訳 | `suggested latency_range` を `pingpong_env_cfg.py` の `latency_range` へ |
| B-2 frame interval | フレームが届く間隔のばらつき | ±1/360 秒に収まらなければ `max_trigger_delay_substeps = 2` |
| B-3 frame drops | フレーム落ちの割合。方策が動いていた間の有効なフレームの割合 | `frame_drop_prob` |
| D-1 / D-2 | 推論・知覚の処理時間 | フレームの周期（11.1ms）に収まるか |

### 8.2 推論時間の比較（D-1）

```bash
uv run python scripts/benchmark_policy.py --checkpoint logs/rsl_rl/.../model_3000.pt
```

CPU（1スレッド・既定のスレッド数）と GPU で、1回の推論の中央値と99パーセンタイルを出します。速くて揺れの小さい方を `policy.device` に設定します。

---

## 9. 安全装置のまとめ

| 装置 | 場所 | 動作 |
|---|---|---|
| 起動時の関節チェック | モータ側 | 関節の角度が可動範囲から大きく外れていたら、モータを有効にせずに止まる |
| ゆっくり HOME へ | モータ側 | 起動時・終了時は滑らかな軌道（min-jerk）で動く |
| ウォッチドッグ | モータ側 | 方策が動き始めたあと、指令が `watchdog_timeout_s`（50ms）途切れたら、**その場で止めて（HOLD）**、実行を終える |
| 可動範囲 | モータ側 | 目標角度を MJCF の可動範囲より `joint_limit_margin_rad` 内側に収める |
| 目標の変化の上限 | モータ側 | 1回の指令で目標が `max_target_step_rad` 以上動かないようにする（切り詰めた回数を終了時に表示） |
| 関節速度の上限 | モータ側 | 実測の関節速度が `max_joint_speed_rad_s` を超えた関節は、目標を今の角度に置き換えて押すのをやめる（kd の減速と重力補償だけ）。下回ればすぐ方策の目標に戻る。各関節の最高速度とブレーキがかかった時間を終了時に表示し、`motor_log.npz` の `braked` に記録 |
| モータの異常 | モータ側 | フィードバックが古い・故障コードが出たら ERROR にし、最後の目標を保って終了を待つ |
| プロセス1が落ちた | モータ側 | 親プロセスがいなくなったら、rest_pose へ戻して脱力する |
| ゲインの上限 | プロセス1 | MIT モードでゲインがモータの上限を超えていたら、起動しない |
| 方策の開始条件 | プロセス1 | ボールが HOME 姿勢のラケット中心から水平 `start_max_xy_m`（10cm）以内・`start_height_range_m` の高さ・落下中・水平速度 `start_max_speed_xy_m_s` 以下で、かつ腕が HOME 付近で止まっている時だけ方策を始める（sim の出だしに近い状況だけ）。待っている理由はコンソールに表示 |
| 方策の停止条件 | プロセス1 | 方策の実行中に、ボールが HOME 姿勢のラケット中心から水平 `stop_xy_m`（30cm）以上離れたら、方策を止めて HOME へ戻す（学習で見ていない状況での暴走を防ぐ） |

**ソフトウェアの安全装置には限界があります。** PC が丸ごと固まる、USB が抜けるなどでは、モータは最後の指令を保ったままになります（Damiao のモータ側のタイムアウト設定は、今は使っていません）。**非常時はアームの電源を切れるようにしておいてください。**

---

## 10. まだ確かめていないこと（実機で確認する）

| 項目 | 内容 |
|---|---|
| motorbridge で 6軸を 90Hz 以上で回せるか | 公式の例は 50Hz。`analyze_run_log.py` の motor loop / feedback age で確認 |
| 脱力中にフィードバックが読めるか | `check_joints.py` は `request_feedback()` で読む前提。読めなければ別の方法を考える |
| フィードバックが自動で更新されるか | 更新されなければ `poll_feedback: true` を試す |
| Damiao の状態コード | 8 以上を故障とみなしている |
| 関節の向き・ゼロ点 | 既定値は「すべて direction = +1、offset = 0」。①で必ず確認 |
| 撮影時刻の基準 | librealsense の global time は PC のシステム時計（`time.time()` と同じ）に合わせる前提。B-1 の値が不自然（負、数百 ms など）なら疑う |
| 背景の作り直し | 照明やアームの位置が変わったら、`run_real.py` を起動し直して背景を撮り直す |
