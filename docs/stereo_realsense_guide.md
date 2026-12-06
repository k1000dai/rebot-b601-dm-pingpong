# 2台のRealSenseによる三角測量

2台のD4xxをUSB3へ接続し、視野が重なるよう固定します。ソフト同期なので、動くボールでは撮影時刻差がそのまま3D誤差になります。実装は時刻差4ms以下のフレーム組だけを使います。

まず認識済みのシリアルを確認します。

```bash
uv run python -c 'from rebot_pingpong_real.perception.stereo import list_realsense_devices; print(list_realsense_devices())'
```

各カメラを別々のChArUcoでロボット基準座標へ校正する場合は、シリアルを明示して外部パラメータを2つ作ります。モータは使いません。

```bash
uv run python scripts/calibrate_extrinsics.py capture --serial 825312073024 \
  --out configs/extrinsics_left.yaml
uv run python scripts/calibrate_extrinsics.py capture --serial 138422075876 \
  --out configs/extrinsics_right.yaml
uv run python scripts/calibrate_stereo_realsense.py \
  --left-serial 825312073024 --right-serial 138422075876 \
  --left-extrinsics configs/extrinsics_left.yaml \
  --right-extrinsics configs/extrinsics_right.yaml \
  --out configs/stereo_realsense.yaml
```

`baseline` がゼロでなく、`pose_scatter` が小さいことを確認してください。校正後、最初の約1秒はボールを写さずに背景を取得してから、三角測量を確認します。

```bash
uv run python scripts/test_stereo_ball_3d.py \
  --calibration configs/stereo_realsense.yaml
```

表示される `p_left=[x, y, z]` は左カメラ座標[m]です。`skew` が±4msを越える組、または `reproj` が2pxを越える対応は採用しません。2台のカメラ、または固定具を動かした場合は校正からやり直してください。
