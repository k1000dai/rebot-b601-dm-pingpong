# README_parabola.md — 実機でボールの位置・速度ができるまで（放物線フィットの数式解説）

このメモでは、[scripts/run_real.py](scripts/run_real.py) を実行したときに
**カメラ画像からボールの「位置」と「速度」が作られ、方策（ポリシー）に入るまで**の経路を説明します。
中心は M4 の **放物線フィット**（[src/rebot_pingpong_real/perception/estimator.py](src/rebot_pingpong_real/perception/estimator.py)）で、これを数式で説明します。

設計の背景（なぜこうしたか）は [perception_architecture.md](perception_architecture.md) の §4〜§6 にあります。

---

## 0. 最初に結論

- **カメラが測れるのは「位置」だけです。速度は測っていません。**
  速度は、直近 最大15フレーム分の位置に放物線を当てはめ（フィットし）、その傾きから**計算で求めます**。
- 位置も、生の測定値ではなく**フィット結果**を使います（ノイズが平均されて小さくなるため）。
- 出力される位置・速度は「**最新フレームの撮影時刻**」のものです。それより先（現在時刻）へは外挿しません。
- フィットは他に2つの仕事もしています：**外れ値の除去**と、**ラケットに当たった（ヒット）ことの検出**。

| 量 | 生の観測（M2/M3 の出力） | 放物線フィット後（M4 の出力） |
|---|---|---|
| 位置 | 1フレームごとの3D点（誤差 数mm、距離で変わる） | 15点を平均した最新時刻の位置（誤差が約半分に） |
| 速度 | **なし** | 放物線の傾き（誤差 約0.016 m/s） |

---

## 1. 全体の経路

`run_real.py` は設定を読んで [RealRobotRunner](src/rebot_pingpong_real/runner.py) を起動するだけです。
1フレーム（90 Hz）ごとに、次の処理が1本の流れで実行されます。

```text
RealSenseCamera.read()                              perception/camera.py
   │  Frame: モノクロ画像 ir, 深度 depth, 撮影時刻 t_capture
   ▼
PerceptionPipeline.process(frame)                   perception/pipeline.py
   │
   ├─(0) estimator.predict(t_capture) → 画像上の予測位置 (u,v)   ← 前のフィット結果を使う
   │
   ├─[M1] BallDetector.detect(frame, 予測(u,v))      perception/detector.py
   │      明るい＆背景より手前の画素 → 丸い塊 → Detection2D (u, v, 直径px, 深度)
   │
   ├─[M2/M3] BallLocalizer.localize(det, t)          perception/localizer.py
   │      (u, v, 深度) → カメラ座標の3D点 → ロボット座標 p_world と 共分散 Σ
   │      = BallObservation(t, p_world, cov_world)   ← これが「生の観測」
   │
   └─[M4] BallStateEstimator.update(t, obs)          perception/estimator.py
          外れ値判定 → 区間に追加 → 重み付き最小二乗で放物線フィット
          = BallState(pos, vel, valid, segment_id, hit_event, ...)
   ▼
RealRobotRunner.run()                               runner.py
   │  PolicyGate で開始/停止を判断（safety.py）
   ▼
ObservationBuilder.build(...)                       policy/observation.py
      ball_state_camera = [ball.pos − paddle.pos, ball.vel]  → 方策へ
```

ポイントが2つあります。

1. **(0) のフィードバック**：前フレームまでのフィットで「今フレームでボールはこのあたりに写るはず」という画素位置を予測し、
   M1 で候補が複数あるときに一番近いものを選びます（[detector.py `_choose`](src/rebot_pingpong_real/perception/detector.py)）。
   ここでは「選ぶ」だけで「捨てる」ことはしません。ヒット直後は予測から大きく外れるので、捨てると M4 がヒットに気づけなくなるためです。
2. **時刻**：`t_capture` は露光の真ん中の時刻（ホストPCの時計）です。観測にもこの時刻が付きます。
   放物線フィットは時刻つきの点を扱うので、時刻が正確であることが速度の精度に直結します。

---

## 2. 生の観測ができるまで（M2/M3）

フィットの「重み」に使うので、観測の**共分散**がどう作られるかを先に見ておきます。
（[localizer.py](src/rebot_pingpong_real/perception/localizer.py)）

### 2.1 3D位置

画素 $(u, v)$ と距離 $Z$ から、ピンホールカメラモデルでカメラ座標に戻します（逆投影）。

$$
\mathbf p_\text{cam} = \begin{bmatrix} \dfrac{u - c_x}{f_x} Z \\[2mm] \dfrac{v - c_y}{f_y} Z \\[2mm] Z \end{bmatrix}
= Z \begin{bmatrix} a \\ b \\ 1 \end{bmatrix},\qquad a = \frac{u-c_x}{f_x},\ b = \frac{v-c_y}{f_y}
$$

記号の意味（カメラの**内部パラメータ**。D435 から読み出す値で、コードでは [types.py](src/rebot_pingpong_real/perception/types.py) の `Intrinsics`）：

| 記号 | コード上の名前 | 意味 | 単位 |
|---|---|---|---|
| $u, v$ | `det.u`, `det.v` | ボールの中心が写った画素の位置（$u$ = 横、右向き正 / $v$ = 縦、下向き正）。画像の左上が $(0, 0)$ | px |
| $c_x, c_y$ | `ppx`, `ppy` | **主点**（principal point）：レンズの光軸（カメラの真正面の方向）が画像と交わる画素の位置。ほぼ画像の中心（848×480 なら約 (424, 240)）だが、製造誤差で少しずれるのでカメラごとに値が違う | px |
| $f_x, f_y$ | `fx`, `fy` | **焦点距離**をピクセル単位で表したもの。「カメラから 1 m 先で横に 1 m ずれた点は、画像上で $f_x$ px ずれて写る」という換算係数。848×480 で約 425 px | px |
| $Z$ | `z_depth` など | カメラから点までの**奥行き**（光軸方向の距離。斜めの直線距離ではない） | m |

式の意味：ピンホールカメラでは、奥行き $Z$ にある点 $(X, Y, Z)$ は画像上で

$$
u = f_x \frac{X}{Z} + c_x,\qquad v = f_y \frac{Y}{Z} + c_y
$$

に写ります（**投影**。遠いものほど $1/Z$ で小さく、中心寄りに写る）。これを $X, Y$ について解いたのが上の式（**逆投影**）です。
$u - c_x$ は「主点から横に何 px ずれているか」で、それを $f_x$ で割った $a$ は**視線の傾き**（奥行き 1 m あたり横に何 m ずれるか）です。
画素の位置だけでは「どの方向に見えるか」しか分からず、奥行き $Z$ があって初めて 3D の点が決まります。

カメラ座標の向きは、$x$ = 画像の右、$y$ = 画像の下、$z$ = カメラの正面（奥）です。

- 深度カメラが測るのはボールの**表面**なので、視線方向に半径 $D/2$ だけ奥へずらして中心にします。
- 見かけの直径 $d_\text{px}$ からも距離が分かります：$Z_\text{size} = f D / d_\text{px}$。
  深度と $Z_\text{size}$ が食い違いすぎたら、その観測は捨てます（`depth_size_mismatch`）。
  深度が取れないときは $Z_\text{size}$ を使い、誤差を大きく見積もります。

最後に、キャリブレーションで求めた外部パラメータ $(R, \mathbf t)$ でロボット座標（z が上）に変換します。

$$
\mathbf p_\text{world} = R\,\mathbf p_\text{cam} + \mathbf t
$$

### 2.2 共分散（どの方向にどれだけ不確かか）

結論の式を先に書き、そのあと導出します。コードは [localizer.py](src/rebot_pingpong_real/perception/localizer.py) の `localize` と `_covariance` です。

$$
\sigma_Z = \frac{Z^2 \sigma_\delta}{f_x B} + \sigma_\text{floor}
$$

$$
\Sigma_\text{cam} = \sigma_Z^2\, \mathbf j \mathbf j^\top + \operatorname{diag}\!\left(\Big(\tfrac{\sigma_\text{px} Z}{f_x}\Big)^2,\ \Big(\tfrac{\sigma_\text{px} Z}{f_y}\Big)^2,\ 0\right),\quad \mathbf j = \begin{bmatrix} a \\ b \\ 1\end{bmatrix},
\qquad
\Sigma_\text{world} = R\, \Sigma_\text{cam} R^\top
$$

| 記号 | 設定名（`localizer:`） | 値 | 意味 |
|---|---|---|---|
| $B$ | `stereo_baseline_m` | 0.050 m | 基線長：D435 の左右2つのカメラの間隔 |
| $\sigma_\delta$ | `disparity_sigma_px` | 0.08 px | 視差（後述）の測定誤差 |
| $\sigma_\text{floor}$ | `depth_sigma_floor_m` | 0.002 m | 深度誤差の下限（近くても最低これだけは誤差がある、という床） |
| $\sigma_\text{px}$ | `pixel_sigma` | 0.5 px | ボール中心の画素位置 $(u, v)$ の誤差 |

#### 準備：誤差の伝わり方（誤差伝播）

この節の式は、全部次の1つの考え方から出てきます。

ある量 $y$ が測定値 $x$ の関数 $y = g(x)$ で、$x$ に小さな誤差 $\delta x$ が乗ったとします。テイラー展開の1次までで

$$
\delta y \approx g'(x)\,\delta x \quad\Rightarrow\quad \sigma_y = |g'(x)|\,\sigma_x
$$

となります。「$x$ が少しずれたとき $y$ がどれだけずれるか」の比（微分）を、誤差の大きさに掛けるだけです。

入力も出力もベクトルのとき（$\mathbf y = \mathbf g(\mathbf x)$）は、微分がヤコビ行列 $J = \partial \mathbf g / \partial \mathbf x$ になり、$\delta\mathbf y \approx J\,\delta\mathbf x$ です。共分散の定義 $\Sigma = E[\delta\mathbf y\,\delta\mathbf y^\top]$ に代入すると

$$
\Sigma_y = E\big[J\,\delta\mathbf x\,\delta\mathbf x^\top J^\top\big] = J\,\Sigma_x\,J^\top
$$

が得られます。これが**共分散の誤差伝播の公式**です。

#### ① 深度の誤差 $\sigma_Z$ の導出

D435 は**ステレオカメラ**です。左右に $B$ = 5 cm 離れた2つのカメラで同じ点を見ると、写る位置が横に少しずれます。このずれ（画素数）を**視差** $\delta$ と呼びます。相似な三角形から

$$
\delta = \frac{f_x B}{Z} \qquad\Longleftrightarrow\qquad Z = \frac{f_x B}{\delta}
$$

という関係があります（近いものほど大きくずれる。指を目の前に立てて片目ずつ閉じると大きく動き、遠くの景色はほとんど動かないのと同じです）。

カメラは $\delta$ を測って $Z$ を計算しているので、誤差は $\delta$ の測定誤差 $\sigma_\delta$ から来ます。準備の公式を使うと

$$
\frac{\partial Z}{\partial \delta} = -\frac{f_x B}{\delta^2} = -\frac{f_x B}{(f_x B / Z)^2} = -\frac{Z^2}{f_x B}
\qquad\Rightarrow\qquad
\sigma_Z = \frac{Z^2}{f_x B}\,\sigma_\delta
$$

これが**深度の誤差が距離の2乗で増える**理由です。遠いと視差 $\delta$ 自体が小さくなり、同じ 0.08 px の測定誤差でも距離に直すと大きく効きます。

- 例：$Z$ = 0.75 m、$f_x$ ≈ 425 px なら視差は約 28 px で、$\sigma_Z$ ≈ 0.5625 × 0.08 / 21.25 ≈ **2.1 mm**。
- これに $\sigma_\text{floor}$ = 2 mm を足して約 **4.1 mm** です。床は、近距離で式が非現実的に小さな誤差を出さないようにするための値です（キャリブレーション誤差やボール表面の質感など、式に入っていない誤差の分）。
  本来、独立な誤差は $\sqrt{a^2 + b^2}$ で合成しますが、ここでは単純な足し算にしています。足し算の方が大きくなるので、**安全側（誤差を大きめに見積もる側）の簡略化**です。

**深度が取れず、見かけの大きさで距離を出す場合**（`source = "size"`）も考え方は同じです。$Z = fD/d_\text{px}$ を直径 $d_\text{px}$ で微分して

$$
\sigma_Z = \left|\frac{\partial Z}{\partial d_\text{px}}\right|\sigma_{d} = \frac{fD}{d_\text{px}^2}\,\sigma_d = Z\,\frac{\sigma_d}{d_\text{px}}
$$

（$\sigma_d$ = `diameter_sigma_px` = 3 px）。0.75 m（直径 約 23 px）で約 **10 cm** になり、深度の約 25 倍の誤差です。この観測はフィットでの重みがとても小さくなります。

#### ② カメラ座標での共分散 $\Sigma_\text{cam}$ の導出

§2.1 の逆投影を、誤差の入る3つの測定値 $(u, v, Z)$ の関数として書きます。

$$
\mathbf p_\text{cam}(u, v, Z) = \begin{bmatrix} (u - c_x) Z / f_x \\ (v - c_y) Z / f_y \\ Z \end{bmatrix}
$$

各測定値で偏微分して、ヤコビ行列 $J$（3×3）を作ります。

$$
J = \begin{bmatrix} \dfrac{\partial \mathbf p}{\partial u} & \dfrac{\partial \mathbf p}{\partial v} & \dfrac{\partial \mathbf p}{\partial Z} \end{bmatrix}
= \begin{bmatrix} Z/f_x & 0 & a \\ 0 & Z/f_y & b \\ 0 & 0 & 1 \end{bmatrix}
\qquad (a = \tfrac{u-c_x}{f_x},\ b = \tfrac{v-c_y}{f_y})
$$

各列の意味：
- $\partial\mathbf p/\partial u = [Z/f_x,\ 0,\ 0]^\top$：画素が横に 1 px ずれると、点は横（$x$ 方向）に $Z/f_x$ m ずれる。遠いほど 1 px の重みが大きい。
- $\partial\mathbf p/\partial v = [0,\ Z/f_y,\ 0]^\top$：縦も同じ。
- $\partial\mathbf p/\partial Z = [a,\ b,\ 1]^\top = \mathbf j$：奥行きがずれると、点は**視線の方向**に沿ってずれる（$x, y$ も $Z$ に比例しているため）。

3つの測定誤差は互いに独立とみなして、入力の共分散を対角行列にします。

$$
\Sigma_{(u,v,Z)} = \operatorname{diag}(\sigma_\text{px}^2,\ \sigma_\text{px}^2,\ \sigma_Z^2)
$$

誤差伝播の公式 $\Sigma_\text{cam} = J\,\Sigma_{(u,v,Z)}\,J^\top$ に入れます。対角行列を挟んだ積は「各列 × その分散 × その列の転置」の和に分解できるので

$$
\Sigma_\text{cam}
= \sigma_\text{px}^2 \frac{\partial \mathbf p}{\partial u}\frac{\partial \mathbf p}{\partial u}^{\!\top}
+ \sigma_\text{px}^2 \frac{\partial \mathbf p}{\partial v}\frac{\partial \mathbf p}{\partial v}^{\!\top}
+ \sigma_Z^2\, \mathbf j\,\mathbf j^\top
= \operatorname{diag}\!\left(\Big(\tfrac{\sigma_\text{px} Z}{f_x}\Big)^2,\ \Big(\tfrac{\sigma_\text{px} Z}{f_y}\Big)^2,\ 0\right) + \sigma_Z^2\, \mathbf j\,\mathbf j^\top
$$

となり、冒頭の式が出てきます。コードの `sigma_z**2 * np.outer(j, j) + np.diag([s_lat_x**2, s_lat_y**2, 0.0])` はこの式そのままです。

数字で見ると（$Z$ = 0.75 m）：

| 方向 | 標準偏差 |
|---|---|
| 視線方向（奥行き） | $\sigma_Z$ ≈ 4.1 mm |
| 横・縦 | $\sigma_\text{px} Z / f$ ≈ 0.5 × 0.75 / 425 ≈ 0.9 mm |

つまり共分散は「**視線方向に細長い楕円体**」（先端をカメラに向けたラグビーボールのような形）です。カメラから遠いほど全体が大きくなり、特に奥行き方向が $Z^2$ で伸びます。

> 細かい注意：表面から中心へ半径分ずらす処理（§2.1）や、深度を複数画素の中央値で取っていることは、この共分散には入れていません。どちらも影響は小さいか、誤差を減らす方向なので、見積もりとしては大きめ（安全側）になります。

#### ③ ロボット座標への変換 $\Sigma_\text{world}$

$\mathbf p_\text{world} = R\,\mathbf p_\text{cam} + \mathbf t$ は線形なので、誤差は $\delta\mathbf p_\text{world} = R\,\delta\mathbf p_\text{cam}$ です（平行移動 $\mathbf t$ は誤差に関係しない）。ヤコビ行列が $R$ なので、誤差伝播の公式から

$$
\Sigma_\text{world} = R\,\Sigma_\text{cam}\,R^\top
$$

楕円体の形と大きさは変わらず、**向きだけがロボット座標に回転**します。カメラが斜め上から見下ろしていれば、ロボット座標では「斜めに傾いた細長い楕円体」になります。
（外部パラメータ $R, \mathbf t$ 自体のキャリブレーション誤差はここに入っていません。それは全観測に共通の一定のずれになり、シミュレーションでは `pos_bias_std` として別に扱っています。）

この $\Sigma_\text{world}$ が §3 の $\Sigma_i$ で、各観測の信頼度としてフィットに使われます。奥行き方向に不確かな観測は、フィットでもその方向に「緩く」効きます。

> **ここまでが「生の観測」です。** `BallObservation(t, p_world, cov_world)` には速度は入っていません。

---

## 3. 放物線フィット（M4）の数式

### 3.1 モデル：重力だけで飛ぶボール

ラケットに当たってから次に当たるまで（これを**区間 segment** と呼びます）、ボールは重力だけで動くとします。

$$
\mathbf p(t) = \mathbf p_0 + \mathbf v_0\, \tau - \tfrac12 g\, \tau^2\, \mathbf e_z,\qquad \tau = t - t_\text{latest}
$$

- $\mathbf e_z = [0,0,1]^\top$（上向き）、$g = 9.80\ \text{m/s}^2$ は**既知で固定**します。
- 時刻の原点を**最新の観測の時刻** $t_\text{latest}$ にとるのがコツです。過去の観測は $\tau_i \le 0$ になります。
  こうすると、推定した $\mathbf p_0, \mathbf v_0$ が**そのまま「最新の撮影時刻での位置と速度」**になります。
  （窓の中央を原点にすると、窓の半分＝約80 ms 古い値になってしまいます。）

未知数は $\boldsymbol\theta = [\mathbf p_0;\ \mathbf v_0]$ の6個です。

### 3.2 線形の問題に直す

重力の項は既知なので左辺へ移します。観測 $\mathbf y_i$（= `p_world`）について

$$
\underbrace{\mathbf y_i + \tfrac12 g\,\tau_i^2\, \mathbf e_z}_{\tilde{\mathbf y}_i}
= \underbrace{\begin{bmatrix} I_3 & \tau_i I_3 \end{bmatrix}}_{H_i\ (3\times 6)}
\begin{bmatrix} \mathbf p_0 \\ \mathbf v_0 \end{bmatrix} + \boldsymbol\varepsilon_i,
\qquad \boldsymbol\varepsilon_i \sim \mathcal N(0, \Sigma_i)
$$

これで **未知数について1次式（線形）** になりました。z だけ $\tfrac12 g\tau_i^2$ を足しておけば、あとは「直線を当てはめる」問題です。

コードでは：

```python
tau = np.array([o.t for o in obs]) - t0      # τ_i ≤ 0
y = np.stack([o.p_world for o in obs])       # y_i
y[:, 2] += 0.5 * g * tau * tau               # ỹ_i（z だけ重力を戻す）
```

### 3.3 重み付き最小二乗

誤差が小さい観測ほど重く扱いたいので、各観測の共分散の逆行列 $W_i = \Sigma_i^{-1}$ を重みにして、次を最小化します（マハラノビス距離の2乗和）。

$$
J(\boldsymbol\theta) = \sum_{i=1}^{N} (\tilde{\mathbf y}_i - H_i \boldsymbol\theta)^\top W_i\, (\tilde{\mathbf y}_i - H_i \boldsymbol\theta)
$$

$\partial J / \partial \boldsymbol\theta = 0$ とおくと**正規方程式**になります。

$$
\underbrace{\Big(\sum_i H_i^\top W_i H_i\Big)}_{A\ (6\times6)} \hat{\boldsymbol\theta} = \underbrace{\sum_i H_i^\top W_i \tilde{\mathbf y}_i}_{\mathbf b\ (6)}
\quad\Longrightarrow\quad
\hat{\boldsymbol\theta} = A^{-1}\mathbf b
$$

$H_i = [I,\ \tau_i I]$ を代入すると、$A$ と $\mathbf b$ は 3×3 のブロックで書けます。

$$
A = \begin{bmatrix} \sum_i W_i & \sum_i \tau_i W_i \\[1mm] \sum_i \tau_i W_i & \sum_i \tau_i^2 W_i \end{bmatrix},
\qquad
\mathbf b = \begin{bmatrix} \sum_i W_i \tilde{\mathbf y}_i \\[1mm] \sum_i \tau_i W_i \tilde{\mathbf y}_i \end{bmatrix}
$$

これがそのまま [estimator.py `_refit`](src/rebot_pingpong_real/perception/estimator.py) のコードです。

```python
W = np.linalg.inv(np.stack([o.cov_world for o in obs]))   # W_i = Σ_i^{-1}
A = np.block([[W.sum(0), (t1 * W).sum(0)], [(t1 * W).sum(0), (t2 * W).sum(0)]])
b = np.concatenate([Wy.sum(0), (tau[:, None] * Wy).sum(0)])
P = np.linalg.inv(A)          # 推定値の共分散
theta = P @ b                 # [p0, v0]
```

**推定値の共分散**は $P = A^{-1}$ です（重みが本当の誤差の逆数になっているとき）。
`BallState.cov_pos` / `cov_vel` は $P$ の左上・右下の 3×3 ブロックです。

> **参考：一番簡単な場合**
> 全観測の誤差が同じ $\Sigma_i = \sigma^2 I$ なら、3軸がばらばらに解けて、高校で習う回帰直線と同じ式になります。
> $$\hat v = \frac{\sum_i (\tau_i - \bar\tau)(\tilde y_i - \bar y)}{\sum_i (\tau_i - \bar\tau)^2},\qquad \hat p_0 = \bar y - \hat v\,\bar\tau$$
> 実装は、これを「誤差が方向ごと・観測ごとに違う」場合に一般化したものです。

### 3.4 フィットに使う点の数

- 同じ区間の**直近 `n_max` = 15 点**だけを使います（90 Hz で約 0.16 秒分）。古い点は `deque(maxlen=15)` から自動で押し出されます（スライディングウィンドウ）。
- 区間の点が **`n_min` = 3 点未満**ならフィットせず、`valid = False` を出します（区間開始直後の約 11 ms）。重力が既知なので、未知数6個（位置3＋速度3）は2点（3軸×2＝6本の式）で決まります。ただし点が少ないうちは誤差が大きく、N=2 で速度誤差は約 0.38 m/s、N=3 で約 0.19 m/s です（§3.5 の式）。
- 点を増やすほどノイズは減りますが、空気抵抗などモデルのずれが効いてきます（§5）。15 はその折り合いです。

### 3.5 どれくらい精度が良くなるか

間隔 $\Delta t = 1/90$ s で $N$ 点、各点の誤差が $\sigma$（等方）とすると、回帰直線の公式から

$$
\sigma_v = \frac{\sigma}{\sqrt{\sum_i(\tau_i-\bar\tau)^2}} = \frac{\sigma\sqrt{12}}{\Delta t\sqrt{N(N^2-1)}} \approx \frac{\sigma\sqrt{12}}{\Delta t\, N^{1.5}}
$$

$$
\sigma_{p_0} = \sigma\sqrt{\frac1N + \frac{\bar\tau^2}{\sum_i(\tau_i-\bar\tau)^2}} = \sigma\sqrt{\frac{4N-2}{N(N+1)}}
$$

$\sigma = 3$ mm、$N = 15$ を入れると：

| | 2点の差分 $(\mathbf y_N - \mathbf y_{N-1})/\Delta t$ | 放物線フィット（N = 15） |
|---|---|---|
| 速度の誤差 | $\sqrt2\,\sigma/\Delta t \approx$ **0.38 m/s** | **約 0.016 m/s** |
| 位置の誤差 | 3 mm（生の値） | **約 1.5 mm**（$0.49\sigma$） |

差分で速度を出すと、ボールの速さ（数 m/s）に対して 10% 程度の誤差になり使い物になりません。これがフィットをする一番の理由です。

**位置と速度の誤差は相関します。** 同じ点から計算するので、$N=15$ では相関係数 ≈ 0.85、$\sigma_v/\sigma_p \approx 11\ \text{s}^{-1}$ になります。
シミュレーション側の観測ノイズ（[observations.py `ball_state_camera`](src/rebot_pingpong/tasks/mdp/observations.py) の `pos_vel_noise_corr`）はこの関係を真似して作られています。

---

## 4. 外れ値・ヒット・区間の切り替え

フィットは「次の観測はここに来るはず」という予測にも使えます。予測から大きく外れた観測は、
**誤検出**か、**ラケットに当たって軌道が変わった**かのどちらかです。

### 4.1 予測と、その不確かさ

時刻 $t$ での予測（[`_predict`](src/rebot_pingpong_real/perception/estimator.py)）：

$$
\hat{\mathbf p}(t) = \hat{\mathbf p}_0 + \hat{\mathbf v}_0\tau - \tfrac12 g\tau^2\mathbf e_z,\qquad
\hat{\mathbf v}(t) = \hat{\mathbf v}_0 - g\tau\,\mathbf e_z,\qquad
\operatorname{Cov}[\hat{\mathbf p}(t)] = H(\tau)\, P\, H(\tau)^\top
$$

### 4.2 マハラノビス距離による外れ値判定

新しい観測 $\mathbf y$ と予測の差（残差）を $\mathbf r = \mathbf y - \hat{\mathbf p}(t)$ として

$$
S = H P H^\top + \Sigma_\text{obs} + \sigma_\text{model}^2 I,\qquad d^2 = \mathbf r^\top S^{-1}\mathbf r
$$

- $S$ は「予測の不確かさ＋観測の不確かさ＋モデル誤差（空気抵抗分、3 mm）」です。
- $d^2 > 3^2$（`outlier_mahalanobis` = 3）なら外れ値とします。
  ふつうの距離ではなく $S$ で割った距離を使うのは、**奥行き方向のずれは許し、横方向のずれには厳しく**するためです。
- フィットがまだないとき（`n_min` 点未満）は、前の点からの速さが 8 m/s を超えたら外れ値とします。

### 4.3 外れ値をどう扱うか

外れ値はすぐには捨てず「保留（pending）」にし、その間は `valid = False` を出します。

```text
外れ値が来た
 ├─ 連続 2 回（hit_confirm_count）に満たない → 保留のまま（status = outlier_pending）
 └─ 連続 2 回 → 新しい区間を、保留していた点から始める（segment_id + 1）
       ├─ ヒット候補の時間窓の中だった → ヒット確定（hit_event = True）
       └─ 窓の外だった               → 異常（縁に当たった・手・誤検出）
                                        anomaly_event = True、50 ms は valid = False
外れ値でない点が来たら保留は破棄（1回だけの誤検出は無視される）
```

**ヒット候補の時間窓**は、幾何で決めます（[`_check_hit_candidate`](src/rebot_pingpong_real/perception/estimator.py)）。
前フレームから今フレームまでを4分割した各時刻で、予測したボール中心をラケット座標に変換し

$$
\mathbf q = R_\text{racket}^\top (\hat{\mathbf p}(s) - \mathbf c_\text{racket}),\qquad
|q_z| < r_\text{ball} + 2\,\text{cm},\ \ |q_x| < h_x + 1\,\text{cm},\ \ |q_y| < h_y + 1\,\text{cm}
$$

を満たせば、その時刻 $\pm 50$ ms を候補窓にします。ラケットの姿勢は、モータの関節角の履歴を補間して順運動学で求めます（[runner.py `_racket_pose_at`](src/rebot_pingpong_real/runner.py)）。

その他：ボールが 0.1 s（`max_gap_s`）見えなければ区間をリセットします。

---

## 5. モデルの限界：空気抵抗

卓球ボールは軽いので空気抵抗が無視できません（2.4 m/s で重力の約8%）。
ただし 0.16 s の窓の中では、放物線との差は位置で数 mm、速度で 0.05 m/s 以下です。
そこで今は放物線のままにし、外れ値判定に `model_sigma_m` = 3 mm の余裕を足しています。
残差に系統的な偏りが見えたら、$\mathbf a = -g\mathbf e_z - k|\mathbf v|\mathbf v$ のモデルに切り替える計画です（[perception_architecture.md](perception_architecture.md) §5.6）。

---

## 6. 出力が方策に入るまで

`BallState` の主な中身：

| フィールド | 中身 |
|---|---|
| `pos`, `vel` | $\hat{\mathbf p}_0, \hat{\mathbf v}_0$（最新の撮影時刻での値） |
| `cov_pos`, `cov_vel` | $P$ の対角ブロック |
| `stamp_capture` | その撮影時刻 $t_\text{latest}$ |
| `valid` | フィットがあり、異常直後でもない |
| `segment_id`, `hit_event`, `anomaly_event` | 区間の番号、ヒット/異常が起きたフレームか |

[runner.py](src/rebot_pingpong_real/runner.py) では：

1. `valid` でなければ方策は回さず、前の目標関節角を保持します（フレーム落ちと同じ扱い）。
2. [safety.py `PolicyGate`](src/rebot_pingpong_real/safety.py) が、学習で見た状況（ラケット上方から落ちてくるボール等）のときだけ方策を開始します。
3. [policy/observation.py](src/rebot_pingpong_real/policy/observation.py) で `ball_state_camera = [ball.pos − paddle.pos, ball.vel]` を作り、方策に入力します。
   ラケット位置 `paddle.pos` は**今の**関節角から計算しますが、ボールは**撮影時刻**の値です。

この「撮影時刻の値で、未来へは外挿しない」という扱いは、シミュレーション側で
遅延（10〜30 ms）とフィット誤差をまねたノイズとして再現され、方策はそれに慣れるように学習されています
（[pingpong_env_cfg.py](src/rebot_pingpong/tasks/pingpong_env_cfg.py) の `ball_state_camera`）。
つまり**シミュレーションでは放物線フィットそのものは実行しておらず、その「結果の誤差の性質」だけを真似している**、という関係です。

---

## 7. 実際に確かめるには

- `scripts/run_real.py --no-robot --show`：アームなしで、カメラ→知覚→方策まで動かせます。オーバーレイに予測位置や状態（`status`）が出ます。
- ログ `logs/real/<日時>/frame_log.npz` には毎フレームの `ball_pos`, `ball_vel`, `valid`, `segment`, `hit`, `anomaly` が残ります。
  [scripts/analyze_run_log.py](scripts/analyze_run_log.py) や [scripts/export_run_log_csv.py](scripts/export_run_log_csv.py) で確認できます。
- パラメータは [configs/real_robot.yaml](configs/real_robot.yaml) の `estimator:` セクションです。

| パラメータ | 値 | 意味 |
|---|---|---|
| `gravity` | 9.80 | 既知の重力加速度 |
| `n_max` / `n_min` | 15 / 2 | フィットに使う最大点数 / 有効にする最小点数 |
| `outlier_mahalanobis` | 3.0 | 外れ値のしきい値（マハラノビス距離） |
| `model_sigma_m` | 0.003 | モデル誤差の余裕（空気抵抗など） |
| `max_speed_m_s` | 8.0 | フィット前の外れ値判定に使う最大速さ |
| `hit_confirm_count` | 2 | ヒット/異常の確定に必要な連続外れ値の数 |
| `hit_window_s` | 0.05 | ヒット候補の時間窓の半幅 |
| `max_gap_s` | 0.10 | これ以上見えなければ区間をリセット |
| `post_anomaly_invalid_s` | 0.05 | 異常のあと `valid = False` にする時間 |
