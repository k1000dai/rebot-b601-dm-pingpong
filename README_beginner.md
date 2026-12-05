# README_beginner.md — このリポジトリの全体像（強化学習・シミュレーション初心者向け）

このメモでは「**シミュレーション環境はどこで作っているのか**」「**強化学習はどこで実装されているのか**」を、ファイル単位で説明します。
後半で PPO についても復習します。

---

## 0. 最初に結論

| やっていること | 主な場所 | 書き方 |
|---|---|---|
| ① ロボット・ラケット・ボールの **形と物理** | [assets/](assets/) の `*.xml` (MJCF) | XML |
| ② それを **強化学習用の部品として読み込む設定**（モータのゲイン、初期姿勢など） | [src/rebot_pingpong/robots/rebot_b601_dm_constants.py](src/rebot_pingpong/robots/rebot_b601_dm_constants.py) | Python |
| ③ **強化学習の「問題設定」**（観測・行動・報酬・終了条件・リセット） | [src/rebot_pingpong/tasks/pingpong_env_cfg.py](src/rebot_pingpong/tasks/pingpong_env_cfg.py) と [src/rebot_pingpong/tasks/mdp/](src/rebot_pingpong/tasks/mdp/) | Python |
| ④ **学習アルゴリズム (PPO) の設定値** | [src/rebot_pingpong/tasks/rl_cfg.py](src/rebot_pingpong/tasks/rl_cfg.py) | Python |
| ⑤ タスクを **名前で登録** | [src/rebot_pingpong/\_\_init\_\_.py](src/rebot_pingpong/__init__.py) | Python |
| おまけ：RL を使わない **物理の検証・デモ動画** | [scripts/](scripts/) | Python |

> **重要：PPO のアルゴリズム本体はこのリポジトリには書かれていません。**
> PPO の中身は外部ライブラリ **rsl_rl**（`.venv/lib/python3.12/site-packages/rsl_rl/algorithms/ppo.py`）にあり、
> シミュレーションを並列で回す仕組みは **mjlab** にあります。
> このリポジトリが書いているのは「**何を学習させたいか（問題設定）**」と「**PPO のハイパーパラメータ**」だけです。

---

## 1. 登場人物（ライブラリ）の関係

```text
┌──────────────────────────────────────────────────────────────┐
│ このリポジトリ (rebot_pingpong)                              │
│   assets/*.xml          … 物体の設計図                       │
│   robots/…constants.py  … ロボットの設定                     │
│   tasks/…env_cfg.py     … 観測・行動・報酬・終了の定義       │
│   tasks/mdp/*.py        … 報酬などの計算関数                 │
│   tasks/rl_cfg.py       … PPO の設定値                       │
└───────────────┬──────────────────────────────────────────────┘
                │ 「この設定で環境を作って」「この設定で学習して」
┌───────────────▼───────────────┐   ┌─────────────────────────┐
│ mjlab                         │   │ rsl_rl                  │
│  環境を組み立てて動かす枠組み │◀─▶│  PPO の実装             │
│  `train` / `play` コマンド    │   │  (ニューラルネットの更新)│
└───────────────┬───────────────┘   └─────────────────────────┘
                │
┌───────────────▼───────────────┐
│ MuJoCo / MuJoCo-Warp          │
│  物理演算エンジン本体         │
│  (Warp 版は GPU で数千環境を  │
│   同時に計算できる)           │
└───────────────────────────────┘
```

- **MuJoCo**：物理エンジン。「この状態でモータにこの力をかけたら 2.5 ms 後にどうなるか」を計算するだけ。強化学習のことは知らない。
- **MuJoCo-Warp**：MuJoCo を GPU で動かす版。2048 個の環境を同時に計算できるので、学習が速い。
- **mjlab**：MuJoCo の上に「強化学習の環境」を組み立てる枠組み（NVIDIA の Isaac Lab と同じ設計）。観測や報酬を**設定ファイル（Cfg）として書く**だけで環境ができる。
- **rsl_rl**：ETH チューリッヒ（ANYbotics の脚ロボットで有名）の PPO 実装。

---

## 2. シミュレーション環境の構築はどこか

### 2-1. 物体の設計図：[assets/](assets/)（MJCF = MuJoCo の XML）

| ファイル | 中身 |
|---|---|
| [assets/rebot_b601_dm_paddle/rebot_b601_dm_paddle.xml](assets/rebot_b601_dm_paddle/rebot_b601_dm_paddle.xml) | **学習で使う本命**。6 軸アーム + グリッパ + ラケットを 1 つにまとめたもの |
| [assets/ping_pong_ball/model.xml](assets/ping_pong_ball/model.xml) | ボール単体（直径 40 mm、2.7 g、反発係数 ≈ 0.63。学習中は 0.54〜0.72 でランダム） |
| [assets/ping_pong_paddle/model.xml](assets/ping_pong_paddle/model.xml) | ラケット単体（確認用） |
| `assets/*/meshes/` | 見た目用・当たり判定用の 3D 形状 (.stl / .obj) |

ロボットの XML は、`practice_mujoco.py` で触った XML と同じ仕組みです。違いは `<body>` が入れ子になっていて、各 `<body>` に `<joint>`（関節）がある点です。

```text
base_link            … 土台（地面に固定）
 └ link1  (joint1)   … 根元の回転
    └ link2  (joint2) … 肩
       └ link3  (joint3) … 肘
          └ link4 (joint4) … 手首
             └ link5 (joint5)
                └ link6 (joint6)
                   └ end_link … グリッパ
                      └ paddle_link … ラケット
                          ├ paddle_blade_collision (box) … ボールが当たる面
                          └ paddle_center (site)          … 「ラケットの中心」という目印
```

- **`site`** は質量も当たり判定もない「目印の点」です。報酬や観測で「ラケットの中心の位置・向き」を取り出すのに使います。
- この XML には `<actuator>`（モータ）が**書かれていません**。モータは次の Python 側で追加します。

### 2-2. ロボットの設定：[robots/rebot_b601_dm_constants.py](src/rebot_pingpong/robots/rebot_b601_dm_constants.py)

XML を読み込み、mjlab で使える **Entity**（シーンに置ける部品）にします。

| 定義 | 意味 |
|---|---|
| `get_rebot_b601_dm_paddle_spec()` | ロボット XML を読み込む |
| `get_ping_pong_ball_spec()` | ボール XML を読み込み、`freejoint` を付けて**自由に飛べるように**する（`practice_mujoco.py` でも、freejoint がないと物体が落ちない話をしました） |
| `ARM_ACTUATORS` | 各関節に **位置制御モータ（PD 制御）** を付ける。`stiffness`（バネの強さ = P ゲイン）と `damping`（ダンパ = D ゲイン）。joint1〜3 は実機の MIT モードで送れる LeRobot の既定値（kp = 45、kd = 5。`MIT_SAFE_GAINS`）、joint4〜6 は関節の慣性から「固有振動数 4Hz・臨界減衰」になるように計算している |
| `HOME_KEYFRAME` | 初期姿勢 `[0, -1.2, -1.8, 0.6, 0, 0]` rad。ラケット面が水平・上向きになる |
| `PADDLE_COLLISION` | ラケット面の摩擦・反発の設定（ボールがよく跳ねるように硬めにしてある） |
| `REBOT_B601_DM_ACTION_SCALE` | ニューラルネットの出力 1.0 を何 rad に換算するか |

### 2-3. シーンの組み立て：[tasks/pingpong_env_cfg.py](src/rebot_pingpong/tasks/pingpong_env_cfg.py) の最後のほう

`ManagerBasedRlEnvCfg(scene=SceneCfg(...), sim=SimulationCfg(...))` の部分です。

```python
scene=SceneCfg(
  terrain=TerrainEntityCfg(terrain_type="plane"),   # 床
  entities={"robot": ..., "ball": ...},             # ロボットとボールを置く
  num_envs=1,                                       # 学習時は --env.scene.num-envs 2048 で上書き
  env_spacing=1.5,                                  # 並列環境どうしの間隔 [m]
  sensors=(ball_paddle_contact_cfg, ...),           # 接触センサ
),
sim=SimulationCfg(mujoco=MujocoCfg(timestep=SIM_TIMESTEP, ...)),  # 物理は 360 Hz（1/360 秒）
decimation=DECIMATION,                                             # 方策は 4 ステップに 1 回 = 90 Hz
episode_length_s=15.0,                                      # 1 エピソード最長 15 秒
```

- **並列環境**：GPU 上に「ロボット + ボール」のセットを 2048 個並べ、同時に動かします。経験（データ）が 2048 倍の速さで集まります。
- **decimation**：物理は細かく（約 2.8 ms 刻み）計算しないと不安定です。一方でニューラルネットの判断はそこまで頻繁でなくてよいので、物理 4 ステップごとに 1 回行動を決めます。
- **接触センサ**：「ボールがラケット面に当たったか」「アームが床にぶつかったか」を検出します。報酬と終了判定に使います。

### 2-4. RL を使わない物理の確認：[scripts/](scripts/)

mjlab も GPU も使わず、素の MuJoCo だけで動きます。**物理モデルがおかしくないかを確かめる場所**です。

| スクリプト | 役割 |
|---|---|
| [scripts/verify_assets.py](scripts/verify_assets.py) | XML が読み込めるか、反発係数が狙いどおりの値になるか、手書きの制御（逆運動学）でトントンできるかを試す |
| [scripts/render_tonton_video.py](scripts/render_tonton_video.py) | 手書き制御のトントン動画を書き出す（[media/tonton_demo.mp4](media/tonton_demo.mp4)）。**学習済み方策の動画ではありません** |
| [scripts/build_paddle_meshes.py](scripts/build_paddle_meshes.py) | ラケットの 3D 形状 (.obj) を生成する |

---

## 3. 観測 (observation) と報酬 (reward) の作られ方

[pingpong_env_cfg.py](src/rebot_pingpong/tasks/pingpong_env_cfg.py) を読むと、`rewards` は「名前 → 設定」の辞書がそのまま並んでいるのに、観測は `actor_terms` → `critic_terms` → `observations` と 3 段階で組み立てていて、書き方が違うように見えます。この章では、その理由と中身を順に見ていきます。

### 3-1. 先に答え：出力の「形」が違うから

| | 1 ステップで出すもの | 誰が使うか | 設定の形 |
|---|---|---|---|
| **報酬** | 環境ごとに **数 1 個**（スカラー） | PPO だけ | `dict[項目名, RewardTermCfg]`（1 段） |
| **観測** | 環境ごとに **数の並び（ベクトル）** | **Actor と Critic の 2 つのネット**がそれぞれ受け取る | `dict[グループ名, ObservationGroupCfg]` の中に `dict[項目名, ObservationTermCfg]`（2 段） |

- 報酬は「全項目を足して 1 個の数にする」だけなので、項目を並べた辞書 1 つで足ります。
- 観測は「**誰に渡すか**（Actor 用か Critic 用か）」ごとに別のベクトルを作る必要があります。そのため「グループ」という段が 1 つ増えています。

報酬も観測も、1 項目（term）の中身は同じで **「計算する関数 `func` + その引数 `params`」** です。違うのは、計算結果をまとめる方法（足すか、並べるか）と、グループの段があるかどうかだけです。

```text
報酬                                   観測
rewards = {                            observations = {
  "alive":  RewardTermCfg(...),          "actor":  ObservationGroupCfg(
  "ball_xy_center": RewardTermCfg(...),              terms = {"joint_pos": ObservationTermCfg(...), ...}),
  ...                                    "critic": ObservationGroupCfg(
}                                                    terms = {"joint_pos": ObservationTermCfg(...), ...}),
   │                                   }
   ▼ 全部「足す」                          │
 1 個の数 (num_envs,)                      ▼ グループごとに「横に並べる」
                                       {"actor": (num_envs, 33), "critic": (num_envs, 33)}
```

### 3-2. 用語：`ObservationTermCfg` / `ObservationGroupCfg` / `actor_terms` / `critic_terms`

| 名前 | 正体 | 一言でいうと |
|---|---|---|
| `ObservationTermCfg` | mjlab のクラス（[observation_manager.py](.venv/lib/python3.12/site-packages/mjlab/managers/observation_manager.py)） | **観測 1 項目**の設定。「どの関数で計算するか」「ノイズをどれくらい足すか」など |
| `ObservationGroupCfg` | mjlab のクラス（同上） | **観測項目をまとめた 1 グループ**の設定。「項目をつなげて 1 本のベクトルにするか」「ノイズを有効にするか」など |
| `actor_terms` | このリポジトリで書いた**ただの Python の変数** | Actor 用の項目を集めた辞書 `{名前: ObservationTermCfg}` |
| `critic_terms` | 同上 | Critic 用の項目を集めた辞書。今は `{**actor_terms}`（Actor と同じ項目のコピー） |

`actor_terms` と `critic_terms` は mjlab の決まった名前ではありません。`ObservationGroupCfg(...)` に渡す前に、辞書を一度変数に入れておいただけです。名前を `foo` にしても動きます。

**大事なのは `observations` 辞書のキー `"actor"` と `"critic"` のほうです。** mjlab の PPO 設定（`RslRlOnPolicyRunnerCfg`）は、何も指定しなければ次の対応になっています（[mjlab/rl/config.py](.venv/lib/python3.12/site-packages/mjlab/rl/config.py) の `obs_groups`）。

```python
obs_groups = {"actor": ("actor",), "critic": ("critic",)}
#              ↑ Actor ネットには       ↑ 観測グループ "actor" を入れる
```

つまり「`"actor"` という名前のグループが Actor ネットの入力になり、`"critic"` グループが Critic ネットの入力になる」という約束で、名前でつながっています。

#### `ObservationTermCfg` の主な引数

```python
"ball_pos_rel_paddle": ObservationTermCfg(
  func=pingpong_mdp.ball_pos_rel_paddle,                    # 計算する関数
  params={"ball_name": "ball", "asset_cfg": paddle_site_cfg}, # 関数に渡す引数
  noise=Unoise(n_min=-0.005, n_max=0.005),                  # ±5 mm の一様ノイズを足す
),
```

ほかにも `clip`（値の範囲を切る）、`scale`（倍率）、`delay_*`（センサの遅れを再現する）、`history_length`（過去何ステップ分を並べるか）を指定できますが、このリポジトリでは使っていません。

#### `ObservationGroupCfg` の主な引数

```python
"actor":  ObservationGroupCfg(actor_terms,  enable_corruption=not play),
"critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
```

| 引数 | 既定値 | 意味 |
|---|---|---|
| `terms` | （必須） | 項目の辞書。ここに `actor_terms` を渡している |
| `enable_corruption` | `False` | `True` のときだけ各項目の `noise` が効く。**False にすると、項目に `noise=` が書いてあっても無視される** |
| `concatenate_terms` | `True` | 全項目を横につなげて 1 本のベクトルにする |
| `history_length` | `None` | グループ全体で過去の観測を何ステップ分持つか |

ここがポイントです。`critic_terms` は `actor_terms` のコピーなので `noise=` の設定もそのまま入っていますが、`"critic"` グループは `enable_corruption=False` なので**ノイズは足されません**。学習時の Actor は `enable_corruption=not play` = `True` なのでノイズあり、`play`（再生）時はノイズなしになります。

> 補足：`{**actor_terms}` は「辞書の浅いコピー」で、中の `ObservationTermCfg` は Actor と同じものを指しています。それでも Critic 側のノイズを消すと Actor 側まで消える、ということは起きません。mjlab が項目ごとに `deepcopy`（完全なコピー）を作ってから処理するからです（[observation_manager.py](.venv/lib/python3.12/site-packages/mjlab/managers/observation_manager.py) の `_prepare_terms`）。

### 3-3. 観測ベクトルができるまで

mjlab の `ObservationManager.compute_group()` が、グループごとに次の処理をします。

```text
"actor" グループの場合（2048 環境を同時に計算）

for 項目 in actor_terms（辞書に書いた順番）:
    obs = func(env, **params)       ← 例: ball_pos_rel_paddle → 形 (2048, 3)
    obs = obs + ノイズ               ← enable_corruption=True のときだけ
    (clip → scale → delay → history  ← 指定があれば。今は未使用)
最後に全項目を torch.cat で横につなげる → 形 (2048, 33)
```

「33」の内訳（辞書に書いた順番に並びます）：

| 順番 | 項目 | 要素数 | 計算する関数 |
|---|---|---|---|
| 0–5 | `joint_pos` | 6 | mjlab `joint_pos_rel`（現在の角度 − 初期姿勢の角度） |
| 6–11 | `joint_vel` | 6 | mjlab `joint_vel_rel` |
| 12–14 | `ball_pos_rel_paddle` | 3 | [observations.py](src/rebot_pingpong/tasks/mdp/observations.py) |
| 15–17 | `ball_lin_vel` | 3 | 同上 |
| 18–20 | `paddle_pos` | 3 | 同上 |
| 21–23 | `paddle_normal` | 3 | 同上 |
| 24–26 | `paddle_lin_vel` | 3 | 同上 |
| 27–32 | `actions` | 6 | mjlab `last_action`（1 つ前の行動） |

ネットは「何番目の数が何か」を知りません。**辞書の順番を入れ替えると、ベクトルの中身の並びも変わる**ので、学習済みモデルとは互換性がなくなります。

自作の観測関数（[observations.py](src/rebot_pingpong/tasks/mdp/observations.py)）は、どれも同じパターンで書かれています。

```python
def ball_pos_rel_paddle(env, ball_name="ball", asset_cfg=...):
  robot = env.scene[asset_cfg.name]                    # シーンからロボットを取り出す
  ball  = env.scene[ball_name]                         # ボールを取り出す
  paddle_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)  # ラケット中心（ワールド座標）
  rel_w = ball.data.root_link_pos_w - paddle_pos_w     # ラケット → ボールのベクトル
  return quat_apply(quat_inv(robot.data.root_link_quat_w), rel_w)  # ロボットの土台から見た向きに直す
```

- 引数 `env` は必ず最初に来ます。2 番目以降は `params={...}` で渡したものです。
- 戻り値は `(環境の数, 要素数)` の形の Tensor です。2048 環境分を for 文を使わず一度に計算します。
- 名前の `_w` は「ワールド座標」、`_base` は「ロボットの土台から見た座標」という意味です。座標の向きをロボット基準にそろえると、ロボットをどこに置いても同じ方策が使えます。

> 確かめ方：`uv run train ...` の起動時のログに、mjlab が `Active Observation Terms in Group: 'actor' (shape: (33,))` という表を出します。項目名と形を一覧で見られます。

### 3-4. 報酬の作られ方

`rewards` 辞書の各項目は `RewardTermCfg(func=..., weight=..., params=...)` です。mjlab の `RewardManager.compute()`（[reward_manager.py](.venv/lib/python3.12/site-packages/mjlab/managers/reward_manager.py)）が毎ステップ次の計算をします。

```text
reward = 0
for 項目 in rewards:
    if weight == 0: とばす
    value = func(env, **params)          ← 形 (2048,)：環境ごとに数 1 個
    value = value × weight × dt          ← dt = 0.01 秒（制御 1 ステップの長さ）
    NaN / inf があれば 0 にする           ← 物理が壊れても学習を止めないため
    reward += value
    エピソードの合計を項目ごとに記録       ← ログの Episode_Reward/xxx になる
return reward                            ← 形 (2048,)
```

- **`dt` を掛けている**のがポイントです（`scale_rewards_by_dt=True` が既定）。`dt = 1/360 秒 × decimation 4 = 1/90 秒 ≈ 0.0111 秒` です。制御の周期を変えても、1 秒あたりにもらえる報酬の量が変わらないようにするためです。そのため、4-4 の表の weight は「1 秒間ずっと満たしたときにもらえる量」と読むとわかりやすいです。
- 観測と違って項目の順番は結果に影響しません（足し算なので）。
- 報酬関数は「良いと 1 に近く、悪いと 0 に近い」形で書き、良い・悪いは `weight` の符号で決めるのが定番です。減点したい項目は `weight` をマイナスにします（`action_rate_l2` など）。

自作の報酬関数（[rewards.py](src/rebot_pingpong/tasks/mdp/rewards.py)）でよく使われている書き方：

| 書き方 | 例 | 意味 |
|---|---|---|
| `torch.exp(-誤差² / std²)` | `ball_xy_centering_reward`, `paddle_home_anchor_reward` | **ガウス型**。誤差 0 で 1、誤差が `std` くらいで約 0.37、遠いとほぼ 0。「目標に近いほど高い」を滑らかに表す |
| `(条件).float()` | `bounce_contact_bonus` | 条件を満たした瞬間だけ 1、それ以外は 0（イベント報酬） |
| `clamp(x, 0, 1) ** 4` | `paddle_upright_reward` | 面が真上（x=1）に近いときだけ高くなるよう、4 乗で鋭くする |
| 掛け算で「ゲート」 | `ball_bounce_height_reward` | `高さが目標に近い × ボールが動いている` のように掛けて、両方を満たしたときだけ報酬を出す（ラケットに乗せて止めるズルを防ぐ） |
| `torch.ones(...)` | `alive_bonus` | 毎ステップ 1。生きているだけでもらえる |

`velocity_mdp.action_rate_l2` などの減点項目は mjlab の既製品です（`.venv/lib/python3.12/site-packages/mjlab/envs/mdp/rewards.py`）。

### 3-5. 1 ステップの中での順番

mjlab の `ManagerBasedRlEnv.step()`（[manager_based_rl_env.py](.venv/lib/python3.12/site-packages/mjlab/envs/manager_based_rl_env.py)）では、次の順番で計算されます。

```text
1. 行動を受け取る
2. 物理を 4 回進める（decimation=4）
3. 終了判定（termination_manager）
4. 報酬を計算（reward_manager）        ← リセットの「前」の状態で計算
5. 終了した環境をリセット（event_manager の reset）
6. 観測を計算（observation_manager）    ← リセットの「後」の状態で計算
```

報酬は「今のステップの結果」の評価なのでリセット前に計算します。観測は「次の行動を決めるための材料」なので、リセット後（新しいエピソードの最初の状態）で計算します。

### 3-6. 自分で項目を足すには

- **観測を足す**：[observations.py](src/rebot_pingpong/tasks/mdp/observations.py) に `(env, ...) -> (num_envs, N)` の関数を書き、`actor_terms` に `"名前": ObservationTermCfg(func=...)` を 1 行足します。Critic にだけ見せたい情報（例：シミュレーションでしか分からない正確な値）は、`critic_terms = {**actor_terms, "名前": ...}` のように Critic 側だけに足します。観測の次元が変わるので、**学習は最初からやり直し**です。
- **報酬を足す**：[rewards.py](src/rebot_pingpong/tasks/mdp/rewards.py) に `(env, ...) -> (num_envs,)` の関数を書き、`rewards` に `"名前": RewardTermCfg(func=..., weight=...)` を足します。ネットの入出力は変わらないので、既存のモデルから学習を続けることもできます。

---

## 4. 強化学習の実装はどこか

### 4-1. 強化学習の言葉とファイルの対応

強化学習の基本ループは次のとおりです。

```text
      観測 o_t                          行動 a_t
環境 ─────────▶ 方策 π(ニューラルネット) ─────────▶ 環境
 ▲                                                   │
 └──────── 報酬 r_t, 終了したか ◀────────────────────┘
```

このリポジトリでは、それぞれ次の場所で定義しています。

| RL の言葉 | 定義している場所（`pingpong_env_cfg.py` 内の変数） | 計算する関数 |
|---|---|---|
| **観測** (observation) | `actor_terms`, `critic_terms` | [mdp/observations.py](src/rebot_pingpong/tasks/mdp/observations.py) + mjlab 既製品 |
| **行動** (action) | `actions` | mjlab 既製品 `JointPositionActionCfg` |
| **報酬** (reward) | `rewards` | [mdp/rewards.py](src/rebot_pingpong/tasks/mdp/rewards.py) + mjlab 既製品 |
| **終了条件** (termination) | `terminations` | [mdp/terminations.py](src/rebot_pingpong/tasks/mdp/terminations.py) + mjlab 既製品 |
| **リセット** (エピソード開始時の初期化) | `events` | [mdp/events.py](src/rebot_pingpong/tasks/mdp/events.py) + mjlab 既製品 |
| **方策・価値関数のネット構造と PPO の設定** | — | [rl_cfg.py](src/rebot_pingpong/tasks/rl_cfg.py) |

`mdp` というフォルダ名は **Markov Decision Process（マルコフ決定過程）** の略で、「強化学習の問題設定」という意味です。

`velocity_mdp.xxx` や `manipulation_mdp.xxx` と書いてあるものは、mjlab に最初から入っている関数（関節角度の取得など）です。`pingpong_mdp.xxx` と書いてあるものが、このリポジトリで自作した関数です。

### 4-2. 観測：方策は何を見ているか

観測ベクトルの組み立て方（`ObservationGroupCfg` など）は [3 章](#3-観測-observation-と報酬-reward-の作られ方) を見てください。

| 項目 | 意味 |
|---|---|
| `joint_pos`, `joint_vel` | 6 関節の角度（初期姿勢からのずれ）と角速度 |
| `ball_pos_rel_paddle` | ラケット中心から見たボールの位置 |
| `ball_lin_vel` | ボールの速度 |
| `paddle_pos`, `paddle_normal`, `paddle_lin_vel` | ラケットの位置・面の向き・速度 |
| `actions` | 自分が 1 つ前に出した行動 |

`noise=Unoise(...)` は観測にわざと小さなノイズを足す設定です。実機のセンサはノイズを含むので、ノイズに強い方策にしておくためです。

### 4-3. 行動：方策は何を出力しているか

```python
JointPositionActionCfg(scale=REBOT_B601_DM_ACTION_SCALE, use_default_offset=True)
```

方策は 6 個の数を出力します。それを

```text
関節の目標角度 = 初期姿勢の角度 + 出力 × scale(全関節 0.5 rad)
```

に変換し、2-2 の PD モータがその角度に向かって関節を動かします。つまり**方策はトルクではなく「目標角度」を決めている**ので、学習が安定しやすくなります。

### 4-4. 報酬：何をすると褒められるか

`rewards` の各項目の合計（`weight` × 関数の値 × dt）が 1 ステップの報酬になります（詳しくは 3-4）。

| 項目 | weight | 意味 |
|---|---|---|
| `alive` | +0.5 | ボールが落ちていない間、毎ステップもらえる |
| `ball_xy_center` | +2.0 | ボールがラケットの真上にあるほど大きい |
| `ball_bounce_height` | +1.5 | ボールがラケットの約 22 cm 上を**動いている**ほど大きい（ラケットに乗せて止めるズルを防ぐ） |
| `bounce_contact` | +3.0 | ラケット中央でボールを**上向きに打てた瞬間**にもらえる |
| `paddle_upright` | +1.0 | ラケット面が上を向いているほど大きい |
| `paddle_home_anchor` | +0.5 | ラケットが初期位置から離れすぎないように |
| `action_rate_l2` | −0.01 | 行動がガタガタ変わると減点（滑らかな動きにする） |
| `joint_pos_limits` | −5.0 | 関節の可動域ギリギリまで動かすと減点 |
| `joint_vel_l2` | −0.002 | 関節を速く動かしすぎると減点 |

報酬の設計（どの項目にどの重みを付けるか）が、強化学習でいちばん試行錯誤する部分です。

### 4-5. 終了条件とリセット

**終了条件**（どれか 1 つでも満たすとエピソード終了）：

- `time_out`：15 秒経過（これは「失敗」ではなく時間切れ扱い）
- `ball_dropped`：ボールの高さが 20 cm 未満になった
- `ball_out_of_bounds`：ボールが遠くへ飛んだ、または高く上がりすぎた
- `arm_ground_collision`：アームが床にぶつかった

**リセット**（エピソード開始時）：関節角度に ±0.05 rad のランダムなずれを加え、ボールをラケットの約 23 cm 上に少しランダムな位置・速度で置きます。毎回少しずつ条件を変えて、いろいろな状況に対応できるようにするためです。

### 4-6. タスクの登録：[src/rebot_pingpong/\_\_init\_\_.py](src/rebot_pingpong/__init__.py)

```python
register_mjlab_task(
  task_id="Mjlab-PingPong-Bounce-Rebot-B601-DM",
  env_cfg=...(play=False),      # 学習用（ノイズあり）
  play_env_cfg=...(play=True),  # 再生用（ノイズなし、時間無制限）
  rl_cfg=...,                   # PPO 設定
  runner_cls=ManipulationOnPolicyRunner,
)
```

[pyproject.toml](pyproject.toml) の `[project.entry-points."mjlab.tasks"]` により、mjlab は起動時にこのパッケージを自動で読み込みます。そのため、`uv run train Mjlab-PingPong-Bounce-Rebot-B601-DM` と**名前を指定するだけ**で、このタスクが見つかります。

---

## 5. PPO の復習

### 5-1. まず方策勾配

方策 π_θ（パラメータ θ のニューラルネット）を、**「結果的に良かった行動は出やすく、悪かった行動は出にくく」**更新するのが方策勾配法です。

「結果的に良かったか」は **アドバンテージ** A で測ります。

```text
A(s, a) = その行動を取った後に実際にもらえた報酬の合計 − その状態での「普段の期待値」
```

- A > 0：普段より良かった → この行動の確率を上げる
- A < 0：普段より悪かった → この行動の確率を下げる

「普段の期待値」= **価値関数 V(s)** も、別のニューラルネットで学習します。

- 行動を決めるネット = **Actor**（方策）
- V(s) を予測するネット = **Critic**（価値関数）

[rl_cfg.py](src/rebot_pingpong/tasks/rl_cfg.py) の `actor=...` と `critic=...` がこの 2 つで、どちらも隠れ層 256-256-128 の全結合ネットです。

### 5-2. PPO の工夫：「一度に変えすぎない」

素朴な方策勾配は、1 回の更新で方策が大きく変わりすぎて学習が壊れることがあります。
**PPO (Proximal Policy Optimization)** は、更新前の方策との確率の比

```text
ratio = π_new(a|s) / π_old(a|s)
```

が **1 ± 0.2 の範囲を超えて得をしないように切り取る（clip する）** ことで、更新幅を抑えます。

```text
目的関数 = min( ratio × A,  clip(ratio, 1-0.2, 1+0.2) × A )
```

これにより、**集めたデータを何回か使い回して（複数エポック）安全に学習できる**のが PPO の強みです。

### 5-3. 1 回の学習イテレーションの流れ

```text
1. データ収集 (rollout)
   2048 環境 × 32 ステップ = 65,536 個の (観測, 行動, 報酬) を集める
   └ num_steps_per_env=32

2. アドバンテージの計算 (GAE)
   └ gamma=0.99 (将来の報酬をどれだけ重視するか)
     lam=0.95   (GAE のバランス係数)

3. ネットの更新
   データを 4 つのミニバッチに分け、5 周する
   └ num_mini_batches=4, num_learning_epochs=5
   Actor : PPO の clip 付き目的関数 (clip_param=0.2)
   Critic: V(s) と実際の報酬合計の差を小さくする (value_loss_coef=1.0)

4. 1 に戻る（max_iterations=3000 回）
```

### 5-4. [rl_cfg.py](src/rebot_pingpong/tasks/rl_cfg.py) の各パラメータ

| パラメータ | 値 | 意味 |
|---|---|---|
| `hidden_dims` | (256, 256, 128) | ネットの隠れ層の大きさ |
| `activation` | elu | 活性化関数 |
| `obs_normalization` | True | 観測を平均 0・分散 1 に正規化してからネットに入れる |
| `GaussianDistribution`, `init_std=0.8` | | 行動を「平均 = ネット出力、標準偏差 = 0.8」の正規分布からサンプルする。これが**探索**になる。学習が進むと標準偏差も学習されて小さくなる |
| `entropy_coef` | 0.004 | 探索を続けるように、ランダムさを少し残すボーナス |
| `clip_param` | 0.2 | PPO の clip 幅 |
| `learning_rate`, `schedule="adaptive"`, `desired_kl=0.01` | | 方策の変化量（KL ダイバージェンス）が 0.01 付近になるよう、学習率を自動調整する |
| `gamma`, `lam` | 0.99, 0.95 | 割引率と GAE のパラメータ |
| `max_grad_norm` | 1.0 | 勾配が大きすぎるときに切り詰める（学習の暴走防止） |
| `save_interval` | 100 | 100 イテレーションごとにモデルを保存 |

### 5-5. Actor と Critic の観測が分かれている理由

[pingpong_env_cfg.py](src/rebot_pingpong/tasks/pingpong_env_cfg.py) では、観測を `"actor"` と `"critic"` に分けています。

- Actor は実機でも使うので、**ノイズあり**（実機で得られる情報だけ）
- Critic は学習中しか使わないので、**ノイズなし**（シミュレーションでしか分からない正確な情報を入れてもよい）

この構成を **非対称 Actor-Critic** と呼びます。今のコードでは `critic_terms = {**actor_terms}` なので中身は同じで、ノイズの有無だけが違います。

---

## 6. `uv run train ...` を打つと何が起こるか

```text
uv run train Mjlab-PingPong-Bounce-Rebot-B601-DM --env.scene.num-envs 2048
 │
 ├─ mjlab がエントリポイントから rebot_pingpong を import
 │    └ __init__.py の register_mjlab_task() でタスクが登録される
 │
 ├─ env_cfg から環境を組み立てる
 │    ├ assets/*.xml を読み込む（robots/…constants.py 経由）
 │    ├ 床・ロボット・ボールを 2048 個並べ、GPU (MuJoCo-Warp) に載せる
 │    └ 観測・行動・報酬・終了・リセットの「マネージャ」を作る
 │
 └─ rl_cfg から rsl_rl の PPO を作り、学習ループを回す
      ├ 毎ステップ: 観測 → Actor → 行動 → 物理 4 ステップ → 報酬・終了判定
      ├ 32 ステップごと: PPO でネットを更新
      └ logs/rsl_rl/rebot_b601_dm_pingpong/<日時>/model_*.pt に保存
```

学習後は `uv run play ... --checkpoint-file <.pt>` で、学習済みの Actor を使ってロボットを動かして見られます。

---

## 7. おすすめの読む順番

1. [assets/ping_pong_ball/model.xml](assets/ping_pong_ball/model.xml)：いちばん短い MJCF。`practice_mujoco.py` で読み込んで眺める
2. [assets/rebot_b601_dm_paddle/rebot_b601_dm_paddle.xml](assets/rebot_b601_dm_paddle/rebot_b601_dm_paddle.xml)：`<body>` と `<joint>` の入れ子を追う
3. [scripts/verify_assets.py](scripts/verify_assets.py)：素の MuJoCo でシーンを組み、ボールを落とす。**RL なしで物理を確かめる**感覚をつかむ
4. [src/rebot_pingpong/robots/rebot_b601_dm_constants.py](src/rebot_pingpong/robots/rebot_b601_dm_constants.py)：XML → mjlab の部品
5. [src/rebot_pingpong/tasks/pingpong_env_cfg.py](src/rebot_pingpong/tasks/pingpong_env_cfg.py)：**この表を見ながら**観測・行動・報酬・終了を読む
6. [src/rebot_pingpong/tasks/mdp/rewards.py](src/rebot_pingpong/tasks/mdp/rewards.py)：報酬の中身
7. [src/rebot_pingpong/tasks/rl_cfg.py](src/rebot_pingpong/tasks/rl_cfg.py)：PPO の設定
8. （余裕があれば）`.venv/lib/python3.12/site-packages/rsl_rl/algorithms/ppo.py`：PPO 本体。5 章の式がどこにあるか探してみる
