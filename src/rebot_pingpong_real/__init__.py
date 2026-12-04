"""Real-robot side of the reBot B601-DM ping-pong project.

This package is kept separate from ``rebot_pingpong`` on purpose: importing
``rebot_pingpong`` registers the mjlab training task, which imports mjlab and
takes tens of seconds. The real-robot code (camera, perception, motor process,
policy runner) must start quickly and must not depend on the training stack,
except for loading the trained actor network with rsl_rl.

Sub-packages:
  perception   D435 camera, ball detection (M1), 3D localization (M2, M3),
               state estimation with hit detection (M4)
  calibration  ChArUco board and camera extrinsics (T_world_cam)
  robot        forward kinematics, shared memory, motor process (motorbridge)
  policy       checkpoint loading and observation building
  runner       process 1: camera -> perception -> policy -> command
"""
