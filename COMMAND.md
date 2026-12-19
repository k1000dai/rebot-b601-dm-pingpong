# よく使うコマンド集（実機まわり）
メモ
- joint3あたりで定常誤差が大きい
- ラケット面がどうしてもずれる
- 打ったあとに毎回戻ろうとしてて本質的ではない。（動きもガタついてる）
## 目次

- [0. つながっているカメラを確認する](#0-つながっているカメラを確認する)
- [1. カメラのキャリブレーション（外部パラメータ）](#1-カメラのキャリブレーション外部パラメータ)
  - [1-1. ボードを印刷する（最初の1回だけ）](#1-1-ボードを印刷する最初の1回だけ)
  - [1-2. 撮影して計算する（capture）](#1-2-撮影して計算するcapture)
  - [1-3. 確かめる（check）](#1-3-確かめるcheck)
  - [1-4. 2台目のカメラも使うとき](#1-4-2台目のカメラも使うとき)
- [2. カメラでボールが取れているかの単体テスト](#2-カメラでボールが取れているかの単体テスト)
  - [2-1. 撮影する](#2-1-撮影する)
  - [2-2. 解析する](#2-2-解析する)この手首方策では HOME のまま動きません。そのため目標角の範囲を 0.1 に絞っています。
  - [2-3. 明るさのしきい値を変える](#2-3-明るさのしきい値を変える)
  - [2-4. 出力される動画の見方](#2-4-出力される動画の見方)
- [3. 実機でロボットを動かす](#3-実機でロボットを動かす)
  - [3-0. 事前チェック](#3-0-事前チェック)
  - [3-1. 基本のコマンド](#3-1-基本のコマンド)
  - [3-2. オプション一覧](#3-2-オプション一覧)
  - [3-3. よく使う組み合わせ](#3-3-よく使う組み合わせ)
  - [3-4. 実行後：ログ・動画・CSV](#3-4-実行後ログ動画csv)
- [4. MuJoCo の中でロボットを眺める（シミュレーション）](#4-mujoco-の中でロボットを眺めるシミュレーション)
- [5. 方策を学習する（シミュレーション）](#5-方策を学習するシミュレーション)
  - [5-1. 基本のコマンド](#5-1-基本のコマンド)
  - [5-2. ランダム化と罰則の強さをコマンドラインで変える](#5-2-ランダム化と罰則の強さをコマンドラインで変える)
  - [5-3. 学習済みの方策から追加学習する](#5-3-学習済みの方策から追加学習する)
  - [5-4. 使った値を確かめる](#5-4-使った値を確かめる)
  - [5-5. 学習の長さ（iteration 数）を変える](#5-5-学習の長さiteration-数を変える)
  - [5-6. 報酬の推移をグラフ（画像）にする](#5-6-報酬の推移をグラフ画像にする)
  - [5-7. グリッドサーチを連続実行する](#5-7-グリッドサーチを連続実行する)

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

**実機のアームも HOME 姿勢にして確かめる**（`--move-home`）：

```bash
sudo chmod 666 /dev/ttyACM0   # USB2CAN の権限（必要なら）
uv run python scripts/calibrate_extrinsics.py check --extrinsics configs/extrinsics.yaml \
    --move-home --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt
```

- 起動するとアームが **HOME へゆっくり動き**、`q` で終了するまで HOME を保持します。**アームが動くので周りを空けてから実行**
- `q`（または Ctrl+C）で `rest_pose` に戻り、脱力してから終了します
- 黄色の四角と実際のラケットが重なるかを目で確かめられます
- `--checkpoint` は PD ゲインの取得用。省略すると現在のコードから読むので起動が遅くなります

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

同じ見た目の動画は、`test_ball_detection.py` の出力（`.mp4`）と、実機の `--show` のウィンドウの両方で出ます（描画は [visualize.py](src/rebot_pingpong_real/perception/visualize.py)）。

#### 画面の配置

```
┌──────────────────────────────┬──────────────────┐
│  左上：文字（数値の情報）      │ マスク（右上）    │
│                              │                  │
│  モノクロ画像 ＋ 検出結果      ├──────────────────┤
│                              │ 深度画像（右下）  │
└──────────────────────────────┴──────────────────┘
```

左の画像は D435 の左イメージャのモノクロ画像です（可視光と近赤外の両方が写ります。「赤外線だけの画像」ではありません）。右の 2 枚は半分の大きさに縮めてあります。

#### 処理の流れと、画面のどこに出るか

1 フレームごとに次の順で処理しています。どの段階で落ちたかが、表示の色で分かるようになっています。

| 段階 | やること | 落ちたときの表示 |
|---|---|---|
| ① 画素を選ぶ | 「明るい」かつ「背景より手前」の画素を集める | マスクで白くならない |
| ② 塊（ブロブ）を作り、ふるいにかける | 面積・円形度・深度に対する大きさを調べる | 暗い赤の輪郭 |
| ③ 候補から 1 つ選ぶ | 予測位置（青い ×）に一番近い候補を選ぶ | 選ばれなかった候補は灰色の輪郭のまま |
| ④ 3D 位置にする | 深度と見かけの大きさが合っているか確認し、ロボット座標に変換する | オレンジの円 |
| ⑤ 放物線フィット | 外れ値かどうか判定し、位置と速度を推定する | 黄色の円（無効）／緑の円（有効） |

#### 右上：マスク

| 色 | 意味 |
|---|---|
| 赤 | **明るい**画素（モノクロ画像の値が `brightness_threshold` 以上） |
| 緑 | **前景**の画素（深度が、ボールを置かずに撮った背景より `bg_margin_m` 以上手前） |
| 黄 | 赤と緑が重なった画素（明るくて、しかも手前）。ボールはふつうここに入る |
| 白 | 最終マスク。黄色の画素に加えて、「深度は抜けているが、背景画像よりはっきり明るい」画素も含み、ノイズ除去（モルフォロジー処理）をかけたもの。ここから塊を探す |

左上に `R:bright G:foreground W:mask` と凡例が出ます。

#### 右下：深度画像

| 表示 | 意味 |
|---|---|
| 赤 → 青 | 近い → 遠い |
| 黒 | 深度なし（ステレオで距離が計算できなかった画素） |
| 左上の `depth 0.2-2.0 m (black=none)` | 色を付けている距離の範囲。テストでは `--depth-max` で変えられる |

ボールが黒く抜けていたら、深度が取れていません。大きさから距離を出す経路（`obs (size)`）に頼ることになります。

#### 左の画像に描かれるもの

| 表示 | 意味 |
|---|---|
| **緑の円**（中心に小さな ×） | 選んだボール。3D 位置も受け入れられ、状態推定も**有効**（`valid=1`、方策が使えるフレーム）。円の大きさは見かけの直径 |
| **黄色の円** | 選んだボール。3D 位置は受け入れたが、状態推定はまだ**無効**（`valid=0`）。理由は status を見る（下の表） |
| **オレンジの円** | 選んだボール候補を、④の 3D の段階で捨てた。理由は status の先頭に出る（`depth_size_mismatch` など） |
| 灰色の輪郭 | ②のふるいを通った候補。選ばれた 1 つには円が重ねて描かれる |
| 暗い赤の輪郭 | ②のふるいで落ちた塊（小さすぎる、丸くない、深度に対して大きさがおかしい） |
| 青い ×（大きめ） | 放物線フィットから予測した**このフレームでの**ボールの位置。候補が複数あるときは、これに一番近いものを選ぶ（選ぶのに使うだけで、遠い候補を捨てはしない） |
| 色の付いた点の列 | 直近 45 フレームで 3D 位置を受け入れたボールの位置。色は区間（`seg`）ごとで、ヒットなどで区間が変わると色が変わる。外れ値として保留中の点も描かれる |
| 赤い太枠と `HIT` | ラケットでのヒットを確定した（8 フレームの間表示） |

#### 左上の文字（上から順に）

例：

```
frame 1234  skipped 0  t=12.345
d=14.2px circ=0.86 Zdepth=0.742 Zsize=0.751 cand=1
obs (depth) = [+0.412 -0.031 +0.655] m
fit pos = [+0.410 -0.030 +0.656] m
fit vel = [-1.52 +0.08 -0.95] m/s
gate d=1.37sig  r=[+0.8 -1.2 +2.9] mm |r|=3.2mm
valid=1 seg=3 n=12 ok d=1.37
1.85 ms (detect 1.20)
```

| 行 | 項目 | 意味 |
|---|---|---|
| 1 | `frame` | カメラのフレーム番号 |
| | `skipped` | 処理が追いつかず、直前に読み飛ばしたフレーム数。録画の解析ではふつう 0 |
| | `t=` | 撮影時刻 [s]（PC の時計。露光の中央に補正してある） |
| 2 | `no ball` | ①〜③で候補が 1 つも残らなかった（このときは 2〜3 行目が出ない） |
| | `d=` | 見かけの直径 [px]。ブレて楕円になったときは短い方の径 |
| | `circ=` | 円形度。1 なら真円で、`min_circularity` 未満の塊はふるいで落ちる |
| | `Zdepth=` | 深度センサから出したボール**表面**までの距離 [m]。塊の内側の画素の中央値。`none` は深度が取れなかった |
| | `Zsize=` | 見かけの直径から出したボール**中心**までの距離 [m]。④で捨てたときは `-` |
| | `cand=` | ふるいを通った候補の数。2 以上が多いときは、ボール以外のものが候補になっている |
| 3 | `obs (depth)` / `obs (size)` | 受け入れた観測位置（ロボット座標 [m]、z が上）。`depth` は深度から、`size` は深度が抜けたので見かけの大きさから距離を出したもの（`size` のほうが誤差は大きい） |
| 4 | `fit pos` | 放物線フィットの位置 [m]。**最後に受け入れた観測の時刻**での値（このフレームの時刻とは限らない） |
| 5 | `fit vel` | 同じく速度 [m/s]。z がマイナスなら落ちている |
| 6 | `gate d=…sig` | 今回の観測を、フィットの予測と比べた**マハラノビス距離**（何σずれたか）。`outlier_mahalanobis` を超えると外れ値になる |
| | `r=[x y z] mm` | 残差＝観測 − 予測（ロボット座標、mm）。どの方向にずれたかが分かる |
| | `\|r\|` | 残差の大きさ [mm] |
| | `gate (no fit yet) speed=` | フィットがまだないとき（区間の最初の 1〜2 点）は、直前の点からの速さ [m/s] で判定する。`max_speed_m_s` を超えると外れ値 |
| 7 | `valid=` | 1 なら状態推定が有効（緑の円） |
| | `seg=` | 軌道の区間番号。ヒット・異常・見失いのたびに 1 増える |
| | `n=` | 今の区間に入っている点の数（フィットに使う点。最大 `n_max`） |
| | 最後の文字列（status） | 有効・無効の理由（下の表） |
| 8 | `… ms (detect …)` | 1 フレームの処理時間 [ms]。全体と、そのうち検出（①〜③）にかかった時間。描画の時間は含まない。90 fps なら 11 ms に収まる必要がある |

4〜5 行目はフィットがあるときだけ、6 行目は外れ値判定をしたフレームだけ出ます。

#### status の読み方

status は「(④で捨てた理由; ) 推定器の状態 (判定の値)」の形です。例：`ok d=1.37`、`outlier_pending d=5.20`、`depth_size_mismatch; no_detection`。

**推定器の状態：**

| status | 円の色 | 意味 |
|---|---|---|
| `ok` | 緑 | 有効 |
| `few_points(n/3)` | 黄 | 区間の点が `n_min` 未満でフィットできない。動画の最初、見失った後（`max_gap_s` 以上途切れた）、ヒット・異常の直後に出る |
| `outlier_pending` | 黄 | 予測から外れた点が来たので保留中。`hit_confirm_count` 回続けば新しい区間になる（ヒットか異常）。1 回で戻れば元の区間を続ける |
| `after_anomaly` | 黄 | ラケットの近く以外で外れ値が続いた（縁に当たった、手、誤検出など）ので、`post_anomaly_invalid_s` の間は無効にしている |
| `no_detection` | オレンジ or 円なし | このフレームでは観測がなかった（候補なし、または④で捨てた） |

**末尾の値：**

| 値 | 意味 |
|---|---|
| `d=1.37` | 外れ値判定のマハラノビス距離（6 行目の `gate d` と同じ） |
| `v=3.1m/s` | フィットがまだないときの、直前の点からの速さ |

**先頭に付く「④で捨てた理由」（オレンジの円のとき）：**

| 理由 | 意味 | 関係する設定 |
|---|---|---|
| `depth_size_mismatch` | 深度から出した距離と、見かけの大きさから出した距離が合わない。ボールのふちの深度を拾った、2 つの物が重なった、など | `diameter_sigma_px`、`depth_size_max_sigma`、`depth_size_abs_tol_m` |
| `no_depth` | 深度が取れず、大きさだけで距離を出すことも許可していない | `allow_size_only` |
| `outside_workspace` | 3D 位置が、決めておいた作業範囲の箱の外 | `workspace_box_m` |

設定はすべて [configs/real_robot.yaml](configs/real_robot.yaml) にあります。外れ値判定（`gate d`）の数式は [README_parabola.md](README_parabola.md) §4 を見てください。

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
    --extrinsics configs/extrinsics.yaml \
    --record
```

起動後の流れ：HOME へゆっくり移動 →「ボールを視野の外に出して Enter」（背景を撮る）→「Enter で開始」→ ボールを落とす → **Ctrl+C で終了**（`rest_pose` に戻ってから脱力）。

### 3-2. オプション一覧

| オプション | 意味 |
|---|---|
| `--checkpoint <.pt>` | 学習したモデル（**必須**） |
| `--extrinsics <.yaml>` | キャリブレーション結果（**必須**） |
| `--no-robot` | アームを使わない。代わりに、学習時と同じ MuJoCo のアーム（PD 制御・トルク上限・重さ・重力補償）を実時間で動かす「仮想モーター」を使う |
| `--no-robot-backend fake` | `--no-robot` の仮想モーターを旧方式（目標に 0.05 秒の一次遅れで付いていくだけ。実機よりずっと速く動く）にする。既定は `sim` |
| `--show` | 知覚の重ね合わせ画面を表示（3フレームに1回。CPU 負荷が増える） |
| `--record` | カメラの生データを `camera.db3` として保存（あとで動画にできる） |
| `--log-dir <フォルダ>` | ログの保存先（既定 `logs/real/<日時>/`） |
| `--aux-serial <番号>` | 2台目のカメラのシリアル（`--aux-extrinsics` とセットで使う） |
| `--aux-extrinsics <.yaml>` | 2台目のカメラのキャリブレーション結果 |
| `--hold-home` | 方策を一度も動かさず、アームを HOME に保持する（知覚・ログは通常どおり動く） |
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

**④ ロボットに HOME 姿勢を取らせるだけ（方策は動かさない）**

```bash
uv run python scripts/run_real.py \
    --checkpoint logs/rsl_rl/rebot_b601_dm_pingpong/<run>/model_3000.pt \
    --extrinsics configs/extrinsics.yaml --hold-home
```

- 起動 → HOME へゆっくり移動 → 背景撮影の Enter →「HOLD-HOME」の Enter を押すと、HOME のまま保持されます
- **Ctrl+C で終了**（`rest_pose` に戻ってから脱力）
- ラケットを HOME に置いたまま録画したいときは `--record` を足す。水準器でラケット面の傾きを見るときにも使えます
- `--checkpoint` と `--extrinsics` は必須です（HOME だけを取る専用スクリプトはありません）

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

**関節角度と方策の出力も重ねる**：`--run-log` にその実行のログフォルダを渡すと、動画の下に帯が増えて、そのフレームで実機が使った値が表示されます（`frame_log.npz` から読みます）。

```bash
uv run python scripts/test_ball_detection.py --bag logs/real/<日時>/camera.db3 \
    --extrinsics configs/extrinsics.yaml --run-log logs/real/<日時>
```

| 表示 | 意味 |
|---|---|
| `POLICY ON` / `POLICY OFF` | 方策が動いていたか（緑＝ON） |
| `ran_policy=` | このフレームで方策を実行したか。0 のときは前の指令を保持している |
| `predicted=` | ボールを見失ったので、フィットの予測位置で方策を動かした |
| `gate:` | 方策を始めない理由、または止めた理由（`-` は理由なし） |
| `log row: frame … (exact)` | 対応するログの行。`exact` はフレーム番号が完全に一致。`-1 fr` は、実機で読み飛ばしたフレームなので 1 つ前の行を出している |
| `live valid= seg=` | **実機で**使ったボール状態が有効だったか、区間番号。動画上の円の色は解析で計算し直した結果なので、違っていれば実行中と解析で推定がずれている |
| `infer` | 方策の推論時間 [ms]（実行しなかったフレームは `-`） |
| `q` | 実測の関節角度 [deg]（そのフレームを処理したときの最新値） |
| `tgt` | モータに送った目標角度 [deg] |
| `err` | `tgt − q` [deg]。アームが目標からどれだけ遅れているか |
| `act` | 方策の生の出力（`目標 = 初期姿勢 + act × action_scale`）。灰色の `(held)` は、このフレームでは方策を実行せず、前の値のまま |
| `dq` | 実測の関節速度 [deg/s] |

- フレームとログ行は `frame_number` で完全に一致させます。背景撮影中など、ログが始まる前のフレームには `no row yet` と出ます。
- 2台目の録画（ファイル名に `aux` を含む）は、フレーム番号が別なので撮影時刻で合わせます（直前の行。`-5 ms` のようにずれが出ます）。`--sync frame` / `--sync time` で切り替えもできます。
- 最後に `run log matched by …: exact …` と、何フレームが完全に一致したかを表示します。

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

---

## 4. MuJoCo の中でロボットを眺める（シミュレーション）

HOME 姿勢（`[0, -1.2, -1.8, 0.6, 0, 0]` rad、ラケット面が水平で上向き）の reBot を、MuJoCo のビューアで表示します。実機とカメラは使いません。

```bash
uv run python scripts/view_robot.py
```

- ロボットのモデル、モータのゲイン、重力補償は学習環境と同じ設定です
- ビューアを閉じると終了します

| 操作 | 内容 |
|---|---|
| 左ドラッグ／右ドラッグ／ホイール | 視点の回転／平行移動／ズーム |
| スペース | 一時停止・再開 |
| 右パネル `Control` のスライダー | 各関節の目標角度 [rad] を変える（アームが動く） |
| 左パネル `Simulation` → `Key` で `home` → `Load key` | HOME 姿勢に戻す |
| ダブルクリックで選択 → Ctrl＋右ドラッグ | 物体に力を加えて押す |

---

## 5. 方策を学習する（シミュレーション）

くわしい流れは [README_beginner.md](README_beginner.md) の「6. `uv run train ...` を打つと何が起こるか」にあります。ここではコマンドだけまとめます。

### 5-1. 基本のコマンド

```bash
uv run train <タスク名> --env.scene.num-envs 2048
```

| タスク名 | 内容 |
|---|---|
| `Mjlab-PingPong-Bounce-Rebot-B601-DM` | 6 関節すべてを動かす |
| `Mjlab-PingPong-Bounce-Wrist-Rebot-B601-DM` | 手首（joint4〜6）だけ動かす |
| `Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM` | joint3〜6 を動かす。フレーム落ち・打った直後の見失い・跳ね返り方向のばらつきなど、実機の乱れを強めに入れる |
| `Mjlab-PingPong-Bounce-Wrist-Slow-Rebot-B601-DM` | DR 版の手首の動きを遅く制限したもの |

ログは `logs/rsl_rl/<実験名>/<日時>_<run名>/` に保存されます。実験名はタスクごとに違います（例：DR 版は `rebot_b601_dm_pingpong_wrist_dr`）。

学習した方策をシミュレーションで再生するときは、次のようにします。

```bash
uv run play <タスク名> --checkpoint-file logs/rsl_rl/<実験名>/<run>/model_<番号>.pt
```

```bash
uv run play <タスク名> --checkpoint-file logs/rsl_rl/<実験名>/<run>/model_<番号>.pt \
    --video True --video-length 1350
```

```bash
uv run hard Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM --checkpoint-file logs/rsl_rl/<実験名>/<run>/model_<番号>.pt
```

#### チェックポイントごとの play のタスク名

`uv run play` には、そのチェックポイントを学習したときと同じ「動かす関節」と「方策の形（MLP / GRU）」のタスクを指定します。合わないタスクを指定すると、行動の次元やネットワークの形が違うので読み込みに失敗するか、正しく動きません。

| チェックポイントの場所（`logs/rsl_rl/` の下） | 中身 | play のタスク名 | 学習時の乱れを入れたまま見るとき（TrainView） |
|---|---|---|---|
| `rebot_b601_dm_pingpong_wrist_dr_curriculum/` | 従来の Wrist-DR、MLP（joint3〜6） | `Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM` | `Mjlab-PingPong-Bounce-Wrist-DR-TrainView-Rebot-B601-DM` |
| `rebot_b601_dm_pingpong_wrist_dr_curriculum_recurrent/` | 従来の Wrist-DR、GRU（joint3〜6） | `Mjlab-PingPong-Bounce-Wrist-DR-Recurrent-Rebot-B601-DM` | なし |
| `rebot_b601_dm_pingpong_wrist_dr2/` | DR2、手首のみ（joint3〜6）、MLP。`dr2ft-bounce20` のファインチューニング版も同じ | `Mjlab-PingPong-Bounce-Wrist-DR2-Rebot-B601-DM` | `Mjlab-PingPong-Bounce-Wrist-DR2-TrainView-Rebot-B601-DM` |
| `rebot_b601_dm_pingpong_all_joints_dr2/` | DR2、全関節（joint1〜6）、MLP。`dr2ft-bounce20` のファインチューニング版も同じ | `Mjlab-PingPong-Bounce-AllJoints-DR2-Rebot-B601-DM` | `Mjlab-PingPong-Bounce-AllJoints-DR2-TrainView-Rebot-B601-DM` |

例（DR2・全関節・0.22 m）：

```bash
uv run play Mjlab-PingPong-Bounce-AllJoints-DR2-Rebot-B601-DM \
    --checkpoint-file logs/rsl_rl/rebot_b601_dm_pingpong_all_joints_dr2/2026-12-18_10-33-45_20261218-dr2-all_all_height0.22/model_4999.pt
```

- **play ではランダム化がすべて切れます。** 学習時の条件で見たいときは TrainView のタスクを使います（[docs/env_conditions_20261218.md](docs/env_conditions_20261218.md) の §4）。条件は環境変数 `VIEW_*` で変えられます。
- **目標の高さは play の見た目に影響しません。** 目標の高さ（0.22 / 0.40 m）は報酬にしか使わないので、どちらの run も同じタスク名で再生できます。
- **GRU はファイル名から判断できません。** GRU かどうかは、run の `params/agent.yaml` に `class_name: RNNModel` があるかで確かめられます。

### 5-2. ランダム化と罰則の強さをコマンドラインで変える

学習スクリプトは、環境の設定をそのままコマンドライン引数として受け付けます。そのため、コードを書き換えなくても次の値を変えられます。

| 引数 | 内容 | 既定値 |
|---|---|---|
| `--env.actions.joint-pos.bounce-dir-std-deg <度>` | 跳ね返り方向のばらつき。打った直後のボールの速度の向きを \|N(0, 値)\| 度だけランダムな方向へ傾ける（速さは変えない）。0 でなし | DR 版・Slow 版：5.0、ほか：0.0 |
| `--env.rewards.action-rate-l2.weight <重み>` | action_rate_l2（アクションが前のステップから変わった量の 2 乗）の重み。**罰則なのでマイナスの値**で指定する。絶対値が大きいほど、指令をカクカク変えるのを嫌う | −0.01（全タスク） |
| `--env.events.paddle-mount.params.tilt-std-deg <度>` | ラケットがグリッパの中で傾くずれ。エピソードごとに、柄の端を中心にラケットの面が傾く 2 軸を、それぞれ N(0, 値) 度で傾ける。0 でなし | 5.0（全タスク） |
| `--env.rewards.post-hit-hvel.weight <重み>` | post_hit_hvel（打った直後のボールの水平速度の 2 乗 [m²/s²]）の重み。**罰則なのでマイナスの値**。ボールを横に飛ばすのを嫌うようになる。跳ね返り方向のランダムな曲げを入れる**前**の速度（＝ラケットの傾きで決まる分）だけを見る。中央へ戻す打球にも水平速度が要るので、小さめに | 0.0（なし、全タスク） |

- **3 つとも学習時だけの設定です。** play モードでは跳ね返り方向のばらつきもラケットのずれも入りません。
- **ラケットがずれても、方策はそれを知りません。** 方策の観測（ラケットの位置・向き・速度と、ラケットから見たボールの位置）は、設計どおりの位置（`nominal_paddle_center` site）から計算しています。実機ランナーも関節角度から設計どおりの位置を計算するので、それと同じ条件です。報酬・接触・critic の観測には、本物のラケット（`paddle_center` site）を使います。
- `--agent.run-name <名前>` を付けると、ログのフォルダ名の末尾にその名前が付きます。値を変えて何回も試すときは、区別しやすいように付けておくと便利です。

使い方の例：

```bash
# action_rate_l2 を 5 倍に強める
uv run train Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM --env.scene.num-envs 2048 \
    --env.rewards.action-rate-l2.weight -0.05 --agent.run-name arate0.05

# 跳ね返り方向のばらつきを 3° に弱める
uv run train Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM --env.scene.num-envs 2048 \
    --env.actions.joint-pos.bounce-dir-std-deg 3.0 --agent.run-name bounce3

# 組み合わせる（ラケットのずれもなくす）
uv run train Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM --env.scene.num-envs 2048 \
    --env.rewards.action-rate-l2.weight -0.1 \
    --env.actions.joint-pos.bounce-dir-std-deg 3.0 \
    --env.events.paddle-mount.params.tilt-std-deg 0.0 \
    --agent.run-name arate0.1_bounce3_nomount
```

ほかにどんな引数があるかは `--help` で一覧できます（とても長いので `grep` で絞るのがおすすめです）。

```bash
uv run train Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM --help | grep -E "bounce|action-rate|paddle-mount"
```

### 5-3. 学習済みの方策から追加学習する

DR 版は、ゼロから学習すると学習が進みにくいので、手首だけのタスクで学習した方策から追加学習します（Slow 版は DR 版から）。mjlab は**今のタスクの実験フォルダの中からしかチェックポイントを探さない**ので、元になる run のフォルダを先にコピーしておきます。

```bash
# 1. 元の run（例：Wrist タスクの run）を DR 版の実験フォルダにコピー
mkdir -p logs/rsl_rl/rebot_b601_dm_pingpong_wrist_dr
cp -r logs/rsl_rl/rebot_b601_dm_pingpong_wrist/<run> logs/rsl_rl/rebot_b601_dm_pingpong_wrist_dr/

# 2. そのチェックポイントから学習を続ける（5-2 の引数も一緒に付けられる）
uv run train Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM --env.scene.num-envs 2048 \
    --agent.resume True --agent.load-run <run> --agent.load-checkpoint model_<番号>.pt \
    --env.rewards.action-rate-l2.weight -0.05 --agent.run-name ft_arate0.05
```

- `--agent.load-run` と `--agent.load-checkpoint` は正規表現として扱われます。複数当てはまると、名前順で一番後ろのものが選ばれます。迷わないように、名前をそのまま書くのが安全です。
- 観測とアクションの形（数）は Wrist・DR・Slow で同じなので、そのまま読み込めます。ただし DR 版と Slow 版では joint3 も動くようになっています。元の Wrist の方策では joint3 の出力が無視されていたので、追加学習の始めはエピソードが短くなることがあります。

### 5-4. 使った値を確かめる

学習を始めると、実際に使った設定が `logs/rsl_rl/<実験名>/<run>/params/env.yaml` に保存されます。コマンドラインで指定した値が反映されているかは、ここで確認できます。

```bash
grep -n -E "bounce_dir_std_deg|tilt_std_deg" logs/rsl_rl/<実験名>/<run>/params/env.yaml
grep -n -A3 "action_rate_l2:" logs/rsl_rl/<実験名>/<run>/params/env.yaml
```

実機ランナーも、この `env.yaml` からアクションのスケールやクリップを読みます。

### 5-5. 学習の長さ（iteration 数）を変える

学習の長さは「**iteration（イテレーション）数**」で決まります。エピソード数ではありません。

- **1 iteration**：全環境で 32 ステップずつ動かしてデータを集め（`num_steps_per_env=32`）、そのデータで方策を 1 回更新するまで。2048 環境なら、1 iteration で 2048 × 32 = 65,536 ステップ分の経験を使う
- **1 エピソード**：1 つの環境でボールを置いてから、落とすか 15 秒たつまで。いろいろな環境で同時に、ばらばらのタイミングで始まって終わる

既定値は 3000 iteration（[rl_cfg.py](src/rebot_pingpong/tasks/rl_cfg.py) の `max_iterations`）です。`--agent.max-iterations` で変えられます。

```bash
uv run train Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM --env.scene.num-envs 2048 \
    --agent.max-iterations 5000
```

チェックポイント（`model_<番号>.pt`）は 100 iteration ごとに保存されます（`--agent.save-interval` で変更可）。

### 5-6. 報酬の推移をグラフ（画像）にする

学習の記録（TensorBoard のログ）から、報酬の推移を PNG 画像にします。学習中でも、終わった後でも使えます。

```bash
# 1 つの run -> <run>/reward_curves.png
uv run python scripts/plot_training_rewards.py run logs/rsl_rl/<実験名>/<run>
```

平均報酬、平均エピソード長、報酬の各項目（`alive`、`bounce_contact`、`action_rate_l2` など）を 1 枚に並べます。濃い線が平滑化した値（指数移動平均）、薄い線が生の値です。平滑化の強さは `--smooth 0.9` で変えられます（0 で平滑化なし）。

ブラウザで見たいときは TensorBoard も使えます。

```bash
uv run tensorboard --logdir logs/rsl_rl/<実験名>
```

### 5-7. グリッドサーチを連続実行する

[scripts/grid_search_wrist_dr.sh](scripts/grid_search_wrist_dr.sh) は、DR 版（`Mjlab-PingPong-Bounce-Wrist-DR-Rebot-B601-DM`）を次の組み合わせで**ゼロから**学習し、1 つずつ順番に実行します。

| 値 | 振る値 |
|---|---|
| 跳ね返り方向の標準偏差 [度] | 5.0、8.0、12.0 |
| action_rate_l2 の重み | −0.01、−0.05 |
| ラケットのずれ [度] | 5.0、10.0 |

3 × 2 × 2 = **12 run** です。

```bash
# GPU マシンで、リポジトリのルートで実行（5000 iteration、2048 環境、GPU 0）
bash scripts/grid_search_wrist_dr.sh

# ターミナルを閉じても続けたいとき（ログは grid.out に出る）
nohup bash scripts/grid_search_wrist_dr.sh > grid.out 2>&1 &
tail -f grid.out
```

設定は環境変数で変えられます。

| 環境変数 | 内容 | 既定値 |
|---|---|---|
| `MAX_ITER` | 1 run の iteration 数 | 5000 |
| `NUM_ENVS` | 並列に動かす環境の数 | 2048 |
| `GPU_IDS` | 使う GPU の番号（`--gpu-ids` に渡す） | 0 |
| `EXPERIMENT` | 実験名（ログのフォルダ名） | `rebot_b601_dm_pingpong_wrist_dr_grid` |
| `GRID_ID` | このグリッドサーチの名前。各 run の名前の先頭に付く | 開始日時（例：`20261208-093000`） |
| `PLOT_INTERVAL` | 学習中に報酬グラフを描き直す間隔 [秒] | 600 |

```bash
# 例：3000 iteration・4096 環境・GPU 1 で
MAX_ITER=3000 NUM_ENVS=4096 GPU_IDS=1 bash scripts/grid_search_wrist_dr.sh
```

**出力されるもの：**

| 場所 | 中身 |
|---|---|
| `logs/rsl_rl/<EXPERIMENT>/<日時>_<GRID_ID>_bounce<B>_arate<A>_mount<M>/` | 各 run のログ・チェックポイント・`params/env.yaml`・`reward_curves.png`（学習中も `PLOT_INTERVAL` ごとに更新） |
| `logs/grid/<GRID_ID>/<run名>.log` | 各 run のコンソール出力（エラーが出たらここを見る） |
| `logs/grid/<GRID_ID>/summary.tsv` | 各 run の終了コード・かかった時間・ログの場所 |
| `logs/grid/<GRID_ID>/grid_*.png` | 12 run の比較グラフ。平均報酬・平均エピソード長・`bounce_contact`・`action_rate_l2` の 4 枚。action_rate_l2 × ラケットのずれ の 4 マスに分け、各マスに跳ね返り方向の 3 条件を重ねる。1 run 終わるごとに更新 |

**途中で止まったとき・止めたとき：**

- 1 つの run が失敗しても、次の run に進みます。失敗した run は `summary.tsv` の終了コードが 0 以外になります
- Ctrl+C で止めると、実行中の run も止まります。終わった run は残ります
- 同じ `GRID_ID` を指定して実行し直すと、**終わった run は飛ばして**続きから学習します（途中まで進んでいた run は最初からやり直し）

```bash
GRID_ID=20261208-093000 bash scripts/grid_search_wrist_dr.sh
```

比較グラフだけ作り直したいときは、次のようにします。

```bash
uv run python scripts/plot_training_rewards.py grid logs/rsl_rl/rebot_b601_dm_pingpong_wrist_dr_grid \
    --match <GRID_ID> --out-dir logs/grid/<GRID_ID>
```

#### 打った直後の水平速度の罰を振るグリッドサーチ

[scripts/grid_search_wrist_dr_hvel.sh](scripts/grid_search_wrist_dr_hvel.sh) は、前のグリッドの run `20261208-001537_bounce12.0_arate-0.05_mount10.0` の最後のチェックポイントから**追加学習**します（`grid_search_wrist_dr_bounce_wide.sh` と同じ元の run）。

| 値 | 振る値 |
|---|---|
| 跳ね返り方向の標準偏差 [度] | 10.0、15.0、20.0 |
| post_hit_hvel の重み | −1.0、−3.0、−10.0 |
| action_rate_l2 の重み | −0.05（固定） |
| ラケットのずれ [度] | 10.0（固定） |

3 × 3 = **9 run** です。1 run あたり `ITER`（既定 2000）iteration 追加で学習します。環境変数・出力・再開のしかたは上と同じです（元の run は `BASE_RUN`、`BASE_CKPT` で変えられます）。run 名の末尾に `_hvel<重み>` が付き、比較グラフは重みごとに 3 マス（各マスに跳ね返り方向の 3 条件）になります。

```bash
bash scripts/grid_search_wrist_dr_hvel.sh
```
