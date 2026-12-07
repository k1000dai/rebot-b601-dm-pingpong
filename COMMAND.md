# よく使うコマンド集（実機まわり）

コピペ用のまとめです。くわしい説明は各ガイドにあります。

- キャリブレーション：[docs/calibration_guide.md](docs/calibration_guide.md)
- ボール検出テスト・実機の実行：[docs/real_robot_guide.md](docs/real_robot_guide.md)
- 2台カメラ：[docs/stereo_realsense_guide.md](docs/stereo_realsense_guide.md)

コマンドはすべて**リポジトリのルートで実行**します。最初に1回だけ、実機用の依存関係を入れておきます。

```bash
uv sync --extra real
```

> **注意**：検出に使っている画像（コード上の `frame.ir`）は「赤外線だけの画像」ではありません。D435 の左右イメージャには IR カットフィルタがないので、**可視光と近赤外の両方を見るモノクロ画像**です。IR プロジェクタは OFF なので、明るさはほぼ**部屋の照明**で決まります。

---

## 0. つながっているカメラを確認する

```bash
uv run python -c 'from rebot_pingpong_real.perception.stereo import list_realsense_devices; print(list_realsense_devices())'
```

カメラを2台つないでいるときは、ここで出たシリアル番号を `--serial` / `--aux-serial` に使います。

---

## 1. カメラのキャリブレーション（外部パラメータ）

「カメラから見たボールの位置」を「ロボットから見た位置」に直すための変換行列（`T_world_cam`）を求めます。
**カメラかロボットのベースを動かしたら、やり直し**です。

### 1-1. ボードを印刷する（最初の1回だけ）

```bash
uv run python scripts/calibrate_extrinsics.py board --out docs/charuco_a3
```

- `docs/charuco_a3.pdf` を **A3・実際のサイズ（100%）**で印刷して、硬い板に貼る
- 定規でマスの大きさを測り、[configs/charuco.yaml](configs/charuco.yaml) の `square_length_m` に書く
- ボードを置いた位置・向きを測って、同じファイルの置き場所（`origin_xyz_m`、`x_axis_yaw_deg`）に書く（**ここの精度が結果の精度を決めます**）

### 1-2. 撮影して計算する（capture）

```bash
uv run python scripts/calibrate_extrinsics.py capture --out configs/extrinsics.yaml
```

- 画面にボードの座標軸が出たら、**赤＝+x、緑＝+y の矢印方向**を向いているか確認
- カメラとボードを止めて **スペース** → 30フレーム集めて計算（`q` で中止）
- 出力：`configs/extrinsics.yaml`（行列）、`configs/extrinsics.png`（確認用画像）

結果で見るところ：

| 項目 | 目安 |
|---|---|
| `reprojection RMS` | 0.5 px 以下 |
| `pose scatter` | 1 mm・0.1° 以下（大きければ何かが揺れている） |
| `depth / PnP distance` | 0.98〜1.02（外れたらマスの寸法の設定ミス） |
| `camera position` | 巻尺で測ったカメラの位置と数 cm 以内 |

よく使うオプション：

| オプション | 使いどき |
|---|---|
| `--serial <番号>` | カメラが複数台つながっているとき（必須） |
| `--manual-exposure` | 自動露出をやめて、設定ファイルの露光を使う |
| `--no-visual-preset` | USB2 接続などでプリセット設定がエラーになるとき |
| `--auto` | スペースを押さずにすぐ集め始める |

### 1-3. 確かめる（check）

```bash
uv run python scripts/calibrate_extrinsics.py check --extrinsics configs/extrinsics.yaml
```

- 本番と同じ 848×480 の映像に、ロボットの原点（base）と HOME 姿勢のラケット（黄色の四角）が重なって出る
- **画面をクリック**すると、その点のロボット座標が出る。定規で測った位置と **1 cm 以内**なら合格
- `s`：スクリーンショット保存、`q`：終了

### 1-4. 2台目のカメラも使うとき

1台ずつ、シリアルを指定して別のファイルに保存します（ボードはそれぞれのカメラから見える位置に置く）。

```bash
uv run python scripts/calibrate_extrinsics.py capture --serial <1台目のシリアル> --out configs/extrinsics.yaml
uv run python scripts/calibrate_extrinsics.py capture --serial <2台目のシリアル> --out configs/extrinsics_aux.yaml
uv run python scripts/calibrate_extrinsics.py check --serial <2台目のシリアル> --extrinsics configs/extrinsics_aux.yaml
```

---

## 2. カメラでボールが取れているかの単体テスト

ロボットは使いません（アームの電源は不要）。**撮影**と**解析**の2段階です。

### 2-1. 撮影する

```bash
uv run python scripts/record_realsense.py --out recordings/drop_01.db3 --seconds 10
```

- **最初の約1秒はボールを視野に入れない**（ここが「背景」になります。アームは HOME で止めておく）
- そのあと、ボールを落とす・ラケットの上で弾ませるなど、本番に近い動きを撮る
- `q`（プレビュー画面）か Ctrl+C で途中終了
- `.db3` は **1秒で約 100MB**。`recordings/` は git に入りません

| オプション | 意味 |
|---|---|
| `--seconds 10` | 撮影時間 [秒] |
| `--exposure-us 2000` | 露光時間 [µs] を変える（既定は設定ファイルの 1000）。長いと明るいがブレる |
| `--gain 64` | ゲインを変える（16〜248）。上げると明るいがノイズが増える |
| `--emitter` | IR プロジェクタを ON にする（実験用。基本は OFF） |
| `--no-preview` | プレビュー画面を出さない |

カメラの基本設定（848×480・90fps など）は [configs/real_robot.yaml](configs/real_robot.yaml) の `camera` です。

### 2-2. 解析する

```bash
uv run python scripts/test_ball_detection.py --bag recordings/drop_01.db3 \
    --extrinsics configs/extrinsics.yaml
```

本番と**同じ知覚のコード**で録画を処理して、次の3つを作ります（`.db3` と同じフォルダ）。

| ファイル | 中身 |
|---|---|
| `drop_01.mp4` | 検出結果を重ねた動画 |
| `drop_01_frames.csv` | 1フレーム1行の結果（位置、直径、深度、3D位置、速度…） |
| `drop_01_summary.json` | 集計（検出率など。画面にも出る） |

`--extrinsics` がなくても動きますが、その場合 3D はカメラ座標のままで、放物線フィット（`valid` や速度）は参考になりません。

| オプション | 意味 |
|---|---|
| `--threshold <0〜255>` | **明るさのしきい値**を一時的に変える（下で説明） |
| `--video-fps 30` | 動画の再生速度。既定 30 ＝ 3倍スロー、`90` ＝ 実時間 |
| `--bg-frames 90` | 背景に使う最初のフレーム数（既定は設定ファイルの 90 ＝ 1秒） |
| `--depth-max 2.0` | 深度画像の色の範囲の上限 [m] |
| `--out <パス>` | 出力ファイルの場所と名前（既定は `.db3` の隣） |

### 2-3. 明るさのしきい値を変える

モノクロ画像で、画素の明るさ（0〜255）が `brightness_threshold` **以上**なら「明るい＝ボールかもしれない」とみなします。今の既定値は **30** です（[configs/real_robot.yaml](configs/real_robot.yaml) の `detector.brightness_threshold`）。

- **下げる**（例 20）：暗く写ったボールも拾える。ただし壁や机などボール以外も候補に入りやすい
- **上げる**（例 50）：白いもの以外を拾いにくくなる。ただし暗いところのボールを見落としやすい

同じ録画でしきい値だけ変えて比べると分かりやすいです（`--out` で名前を変えると上書きされません）。

```bash
uv run python scripts/test_ball_detection.py --bag recordings/drop_01.db3 \
    --extrinsics configs/extrinsics.yaml --threshold 20 --out recordings/drop_01_th20
uv run python scripts/test_ball_detection.py --bag recordings/drop_01.db3 \
    --extrinsics configs/extrinsics.yaml --threshold 50 --out recordings/drop_01_th50
```

`--threshold` はそのときの解析だけの変更です。良い値が見つかったら、**[configs/real_robot.yaml](configs/real_robot.yaml) の `brightness_threshold` を書き換え**てください（実機の実行にも反映されます）。

しきい値で直らないときは、撮影し直して明るさ自体を変えます：照明を明るくする、`--exposure-us` を長くする、`--gain` を上げる。

### 2-4. 出力される動画の見方

```
┌──────────────────────────────┬──────────────────┐
│                              │ マスク（右上）    │ 赤＝明るい画素
│  モノクロ画像 ＋ 検出結果      │                  │ 緑＝前景（深度で背景より手前）
│                              ├──────────────────┤ 白＝最終的な候補（赤かつ緑など）
│                              │ 深度画像（右下）  │ 近い＝赤、遠い＝青、黒＝深度なし
└──────────────────────────────┴──────────────────┘
```

**左の画像に描かれるもの：**

| 表示 | 意味 |
|---|---|
| 緑の円 | ボールを検出し、状態推定も有効（方策が使えるフレーム） |
| 黄色の円 | 検出したが、まだ有効でない（点が足りない、外れ値として保留中など） |
| オレンジの円 | 候補は見つかったが、深度と見かけの大きさが合わないので捨てた |
| 灰色の輪郭 | ほかの候補 |
| 暗い赤の輪郭 | ふるい（大きさ・円形度など）で落ちた塊 |
| 青い × | 放物線フィットから予測した位置 |
| 点の列 | 最近のボールの位置（色は軌道の区間ごと。打つたびに色が変わる） |
| 赤い枠と「HIT」 | ラケットでのヒットを確定した |

**左上の文字：**

| 文字 | 意味 |
|---|---|
| `frame` / `skipped` | フレーム番号 / 直前に飛ばしたフレーム数 |
| `no ball` | このフレームではボールが見つからなかった |
| `d=` / `circ=` | 見かけの直径 [px] / 円形度（1 に近いほど丸い） |
| `Zdepth=` / `Zsize=` | 深度センサから出した距離 / 見かけの大きさから出した距離 [m]。2つが大きく違うとオレンジ（捨てる） |
| `cand=` | 候補の数 |
| `obs (depth/size) = [x y z]` | 観測したボールの位置（ロボット座標 [m]）。`size` は深度が抜けて大きさから距離を出したもの |
| `fit pos` / `fit vel` | 放物線フィットの位置 [m] / 速度 [m/s] |
| `valid= seg= n=` | 状態が有効か / 軌道の区間番号 / フィットに使った点の数 |
| `… ms` | 1フレームの処理時間 |

**動画でのチェックの仕方：**

| 動画で見えるもの | 考えられる原因と対策 |
|---|---|
| ボールがあるのにマスクで赤くならない | 暗い。しきい値を下げる、照明・露光・ゲインを上げる |
| ボール以外の白いもの（壁・紙・金属）が赤くなり候補になる | しきい値を上げる、視野から外す・覆う |
| ボールが赤いのに緑（前景）にならない | 深度が抜けている（右下で黒い）か、背景に近すぎる |
| 速いときだけ取れない（ボールが楕円に伸びる） | ブレ。露光を短くする |
| オレンジの円ばかり | 深度と大きさが合わない。ボールのふちの深度を拾っている可能性 |
| 緑の円がほぼ続いている | 良好 |

集計（`_summary.json`）の目安：

| 項目 | 目安 |
|---|---|
| `missed_while_tracking_rate` | 数％以下（見えているはずなのに取れなかった割合） |
| `depth_missing_rate_of_detections` | 小さいほど良い（深度が抜けた割合） |
| `diameter_ratio_measured_over_expected` | `median` が 1.0 前後 |
| `frames_lost_in_recording` | 0 が理想（多ければ USB3 か PC の負荷を確認） |
| `timing_ms.total` | 中央値が数 ms、`p99` が 11 ms より十分小さい |

---

## 3. 実機でロボットを動かす

### 3-0. 事前チェック

関節の向き・ゼロ点がシミュレーションと合っているか確かめます（モータは脱力したまま、手で動かす）。

```bash
sudo chmod 666 /dev/ttyACM0   # USB2CAN の権限（毎回必要。udev ルールを入れていれば不要）
uv run python scripts/check_joints.py
```

### 3-1. 基本のコマンド

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml
```

起動後の流れ：HOME へゆっくり移動 →「ボールを視野の外に出して Enter」（背景を撮る）→「Enter で開始」→ ボールを落とす → **Ctrl+C で終了**（`rest_pose` に戻ってから脱力）。

### 3-2. オプション一覧

| オプション | 意味 |
|---|---|
| `--checkpoint <.pt>` | 学習したモデル（**必須**） |
| `--extrinsics <.yaml>` | キャリブレーション結果（**必須**） |
| `--no-robot` | アームを使わない（偽物の関節で動作確認） |
| `--show` | 知覚の重ね合わせ画面を表示（3フレームに1回。CPU 負荷が増える） |
| `--record` | カメラの生データを `camera.db3` として保存（あとで動画にできる） |
| `--log-dir <フォルダ>` | ログの保存先（既定 `logs/real/<日時>/`） |
| `--aux-serial <番号>` | 2台目のカメラのシリアル（`--aux-extrinsics` とセットで使う） |
| `--aux-extrinsics <.yaml>` | 2台目のカメラのキャリブレーション結果 |
| `--config <.yaml>` | 設定ファイル（既定 `configs/real_robot.yaml`） |

### 3-3. よく使う組み合わせ

**① アームなしで通しの確認（最初はこれ）**

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml --no-robot --show
```

**② 実機で動かして、動画用の録画も残す**

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml --record
```

- 録画はカメラ起動の瞬間から始まります。**起動前からボールを視野の外に**出しておく（最初が背景になるため）
- ディスクへ**毎秒約 100MB**（1分で約 6GB）書き込みます。WSL なら `/mnt/c` などの Windows 側は避ける
- 本番では `--show` を付けない方が処理が安定します

**③ 2台のカメラを使う**

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml \
    --aux-serial <2台目のシリアル> --aux-extrinsics configs/extrinsics_aux.yaml --record
```

`--record` を付けると、2台目の録画も `camera_aux.db3` に保存されます。

### 3-4. 実行後：ログ・動画・CSV

`logs/real/<日時>/` に、オプションなしでも次が保存されます。

| ファイル | 中身 |
|---|---|
| `frame_log.npz` | 1フレームごとのボールの状態、関節角度、方策の出力、時刻など |
| `motor_log.npz` | モータ側のループごとの角度・速度・トルクなど |
| `config.json`、`training_spec.txt` | 使った設定 |
| `camera.db3`（`camera_aux.db3`） | `--record` を付けたときだけ |

**動画にする**（`--record` を付けたとき）：2-2 と同じ解析スクリプトを使います。見方も 2-4 と同じです。

```bash
uv run python scripts/test_ball_detection.py --bag logs/real/<日時>/camera.db3 \
    --extrinsics configs/extrinsics.yaml
# -> camera.mp4、camera_frames.csv、camera_summary.json

# 2台目の録画（2台目のキャリブレーション結果を使う）
uv run python scripts/test_ball_detection.py --bag logs/real/<日時>/camera_aux.db3 \
    --extrinsics configs/extrinsics_aux.yaml
```

**CSV にする**（実機で方策が実際に使った値）：

```bash
uv run python scripts/export_run_log_csv.py logs/real/<日時>
# -> logs/real/<日時>/frame_log.csv
```

`camera_frames.csv` はオフラインで計算し直した値、`frame_log.csv` は実機で実際に使われた値です。`frame_number` の列で突き合わせられます。

**遅延などを解析する**：

```bash
uv run python scripts/analyze_run_log.py logs/real/<日時>
```
