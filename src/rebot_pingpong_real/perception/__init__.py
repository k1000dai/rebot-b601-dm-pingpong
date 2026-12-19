"""D435 perception: M1 detection, M2/M3 localization, M4 state estimation."""

__all__ = ["SoftSyncedRealSensePair", "StereoCalibration", "list_realsense_devices"]


def __getattr__(name: str):
  # Lazy (PEP 562): importing a submodule such as perception.types must not need
  # OpenCV / pyrealsense2 (the simulation-side checks import the policy modules).
  if name in __all__:
    from . import stereo

    return getattr(stereo, name)
  raise AttributeError(name)
