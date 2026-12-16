"""Intel RealSense D435: left mono imager (Y8) + depth (Z16) at 848x480, 90 fps.

The same class reads a live camera or plays back a ``.db3`` recording, so the
perception code under test is exactly the code that runs on the robot.

Why the left imager and depth need no alignment: the D435 computes depth in the
left imager's (rectified) pixel grid, so pixel (u, v) of the Y8 image and of the
depth image are the same point, captured in the same exposure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyrealsense2 as rs

from rebot_pingpong_real.config import CameraCfg, now
from rebot_pingpong_real.perception.types import Frame, Intrinsics


class RealSenseCamera:
  """Usage::

    with RealSenseCamera(cfg) as cam:                 # live
      frame = cam.read()
    with RealSenseCamera(cfg, bag_path="x.db3") as cam:  # playback
      while (frame := cam.read()) is not None: ...
  """

  PLAYBACK_STALL_LIMIT_MS = 30_000
  """Playback only: longest wait for a frame while playback is still 'playing'."""

  def __init__(
    self,
    cfg: CameraCfg,
    bag_path: str | Path | None = None,
    record_path: str | Path | None = None,
  ):
    if bag_path is not None and record_path is not None:
      raise ValueError("Cannot play back and record at the same time.")
    self.cfg = cfg
    self.bag_path = Path(bag_path) if bag_path is not None else None
    self.record_path = Path(record_path) if record_path is not None else None
    self._pipeline: rs.pipeline | None = None
    self._playback: rs.playback | None = None
    self.intrinsics: Intrinsics | None = None
    self.depth_scale: float = 0.001
    self.mid_exposure_supported: bool | None = None
    self.timestamp_domain: str = ""
    self.playback_stalls = 0
    """Playback timeouts that were waited out because playback was still running."""

  @property
  def is_playback(self) -> bool:
    return self.bag_path is not None

  # ------------------------------------------------------------------ start / stop

  def start(self) -> None:
    cfg = self.cfg
    config = rs.config()
    if self.is_playback:
      if not self.bag_path.exists():
        raise FileNotFoundError(self.bag_path)
      config.enable_device_from_file(str(self.bag_path), repeat_playback=False)
    else:
      if cfg.serial:
        config.enable_device(cfg.serial)
      config.enable_stream(rs.stream.depth, cfg.width, cfg.height, rs.format.z16, cfg.fps)
      config.enable_stream(
        rs.stream.infrared, 1, cfg.width, cfg.height, rs.format.y8, cfg.fps
      )
      if self.record_path is not None:
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        config.enable_record_to_file(str(self.record_path))

    self._pipeline = rs.pipeline()
    profile = self._pipeline.start(config)
    device = profile.get_device()
    depth_sensor = device.first_depth_sensor()
    self.depth_scale = float(depth_sensor.get_depth_scale())

    if self.is_playback:
      self._playback = device.as_playback()
      self._playback.set_real_time(False)  # Deliver every frame, as fast as we read.
    else:
      self._apply_options(depth_sensor)

    ir_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    i = ir_profile.get_intrinsics()
    self.intrinsics = Intrinsics(
      width=i.width,
      height=i.height,
      fx=i.fx,
      fy=i.fy,
      ppx=i.ppx,
      ppy=i.ppy,
      coeffs=tuple(float(c) for c in i.coeffs),
    )
    if any(abs(c) > 1e-6 for c in self.intrinsics.coeffs):
      print(
        f"[camera] WARNING: non-zero distortion {self.intrinsics.coeffs}; "
        "deprojection assumes a rectified (distortion-free) image."
      )

  def _apply_options(self, sensor: rs.sensor) -> None:
    cfg = self.cfg

    def set_opt(option: rs.option, value: float, name: str) -> None:
      if sensor.supports(option):
        sensor.set_option(option, value)
      else:
        print(f"[camera] WARNING: option '{name}' not supported by this device.")

    # The preset first: it may overwrite exposure / emitter settings.
    if cfg.visual_preset:
      preset = getattr(rs.rs400_visual_preset, cfg.visual_preset)
      set_opt(rs.option.visual_preset, float(int(preset)), "visual_preset")
    set_opt(rs.option.emitter_enabled, 1.0 if cfg.emitter_enabled else 0.0, "emitter")
    set_opt(rs.option.enable_auto_exposure, 1.0 if cfg.auto_exposure else 0.0, "ae")
    if not cfg.auto_exposure:
      set_opt(rs.option.exposure, float(cfg.exposure_us), "exposure")
    if cfg.gain is not None:
      set_opt(rs.option.gain, float(cfg.gain), "gain")
    set_opt(rs.option.global_time_enabled, 1.0 if cfg.global_time else 0.0, "global_time")

  def stop(self) -> None:
    if self._pipeline is not None:
      try:
        self._pipeline.stop()
      finally:
        self._pipeline = None

  def __enter__(self) -> RealSenseCamera:
    self.start()
    return self

  def __exit__(self, *exc) -> None:
    self.stop()

  # ------------------------------------------------------------------ reading

  def read(self) -> Frame | None:
    """Next frame. Returns None at the end of a recording (or on a live timeout)."""
    assert self._pipeline is not None, "call start() first"
    waited_ms = 0
    while True:
      ok, frames = self._pipeline.try_wait_for_frames(self.cfg.frame_timeout_ms)
      if ok:
        break
      waited_ms += self.cfg.frame_timeout_ms
      # Playback (set_real_time(False)) sometimes stalls for over a second in the
      # middle of a recording. A timeout is the end only once playback has stopped;
      # while it is still playing, wait again (up to PLAYBACK_STALL_LIMIT_MS).
      if (
        not self.is_playback
        or self._playback.current_status() == rs.playback_status.stopped
        or waited_ms >= self.PLAYBACK_STALL_LIMIT_MS
      ):
        if self.is_playback and waited_ms >= self.PLAYBACK_STALL_LIMIT_MS:
          print(f"[camera] WARNING: playback still 'playing' but no frame for {waited_ms / 1000:.0f} s; giving up.")
        return None
      self.playback_stalls += 1
    skipped = 0
    if self.cfg.drain_to_latest and not self.is_playback:
      while True:
        newer = self._pipeline.poll_for_frames()
        if not newer:
          break
        frames = newer
        skipped += 1
    t_received = now()

    ir = frames.get_infrared_frame(1)
    depth = frames.get_depth_frame()
    if not ir or not depth:
      return self.read()  # Incomplete set (can happen at the start of playback).

    t_capture, mid = self._capture_time(ir)
    return Frame(
      ir=np.asanyarray(ir.get_data()).copy(),
      depth=np.asanyarray(depth.get_data()).copy(),
      depth_scale=self.depth_scale,
      t_capture=t_capture,
      t_received=t_received,
      frame_number=int(ir.get_frame_number()),
      mid_exposure=mid,
      skipped_before=skipped,
    )

  def _capture_time(self, f: rs.frame) -> tuple[float, bool]:
    """Capture time [s] of a frame, shifted to mid-exposure when possible.

    ``get_timestamp()`` (global time domain = host clock, ms) refers to the hardware
    frame timestamp. The metadata ``sensor_timestamp`` is the middle of the exposure
    on the same hardware clock (us), so the difference moves the time to mid-exposure.
    """
    t_ms = float(f.get_timestamp())
    self.timestamp_domain = str(f.get_frame_timestamp_domain())
    md = rs.frame_metadata_value
    if (
      self.cfg.mid_exposure_timestamp
      and f.supports_frame_metadata(md.sensor_timestamp)
      and f.supports_frame_metadata(md.frame_timestamp)
    ):
      shift_us = f.get_frame_metadata(md.frame_timestamp) - f.get_frame_metadata(
        md.sensor_timestamp
      )
      self.mid_exposure_supported = True
      return (t_ms - shift_us / 1000.0) / 1000.0, True
    if self.mid_exposure_supported is None:
      self.mid_exposure_supported = False
      print(
        "[camera] WARNING: frame metadata (sensor_timestamp) not available; "
        "using the frame timestamp as capture time."
      )
    return t_ms / 1000.0, False

  def read_many(self, n: int) -> list[Frame]:
    frames = []
    while len(frames) < n:
      f = self.read()
      if f is None:
        break
      frames.append(f)
    return frames
