#!/usr/bin/env python3
"""Generate procedural 3D OBJ visual meshes for the table tennis paddle and B601-DM mount.

Coordinate convention (MuJoCo canonical):
  +X : Forward (from handle butt / flange mount toward blade tip)
  +Y : Left (blade width)
  +Z : Up (normal to the red striking rubber face)

Origin (0, 0, 0) sits at the flange mount base so the paddle attaches cleanly
to the reBot B601-DM link6 wrist flange.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


# ---------------------------------------------------------------------------
# Paddle dimensions [m]  (measured from the top-view sketch)
#
#   s = distance along the paddle axis, measured from the reBot reference line
#       (= carriage front face = handle butt = local x 0.015 m).
#
#   s = 0 .......... reference line (handle butt)
#   s = BLADE_S .... rectangular blade + red rubber start here (sketch: 121 mm)
#   s = TIP_S ...... blade tip                                (sketch: 240 mm)
#
# The blade is a plain RECTANGLE: (TIP_S - BLADE_S) long x BLADE_WIDTH wide.
# These numbers MUST match assets/*/*.xml (box collision geom + capsule + site).
# ---------------------------------------------------------------------------
REF_X = 0.015  # local x of the reference line (handle butt)
TIP_S = 0.240  # reference line -> blade tip             (sketch: 240 mm)
BLADE_S = 0.121  # reference line -> start of blade/rubber (sketch: 121 mm)
BLADE_WIDTH = 0.110  # blade width                            (sketch: 110 mm)
HANDLE_OVERLAP = 0.010  # handle pokes 10 mm into the blade so there is no gap


def _make_blade_2d_outline() -> np.ndarray:
  """Return (4, 2) CCW rectangle (local x, y) covering s in [BLADE_S, TIP_S]."""
  x0, x1 = REF_X + BLADE_S, REF_X + TIP_S
  hw = BLADE_WIDTH / 2.0
  return np.array([[x0, -hw], [x1, -hw], [x1, hw], [x0, hw]])


def _extrude_polygon(
  poly_2d: np.ndarray,
  z_min: float,
  z_max: float,
) -> trimesh.Trimesh:
  """Extrude a 2D CCW polygon along Z from z_min to z_max into a closed mesh."""
  n = len(poly_2d)
  z_mid = 0.5 * (z_min + z_max)
  # Vertices: bottom ring [0..n-1], top ring [n..2n-1], bottom center [2n], top center [2n+1]
  cx, cy = poly_2d.mean(axis=0)
  verts = np.vstack(
    [
      np.column_stack([poly_2d, np.full(n, z_min)]),
      np.column_stack([poly_2d, np.full(n, z_max)]),
      np.array([[cx, cy, z_min], [cx, cy, z_max]]),
    ]
  )
  faces = []
  bot_c = 2 * n
  top_c = 2 * n + 1
  for i in range(n):
    j = (i + 1) % n
    # Bottom cap (normal -Z)
    faces.append([bot_c, j, i])
    # Top cap (normal +Z)
    faces.append([top_c, n + i, n + j])
    # Side quad
    faces.append([i, j, n + j])
    faces.append([i, n + j, n + i])
  mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
  if mesh.volume < 0:
    mesh.invert()
  return mesh


def _make_flared_handle(
  x_start: float = 0.015,
  x_end: float = 0.125,
  n_rings: int = 20,
  n_seg: int = 32,
) -> trimesh.Trimesh:
  """Create an ergonomic flared shakehand handle along +X with oval cross-sections."""
  xs = np.linspace(x_start, x_end, n_rings)
  angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
  verts = []
  for x in xs:
    # t=0 at butt (flared), t=1 at throat (narrower)
    t = (x - x_start) / (x_end - x_start)
    # Flared profile: widest at butt, slight waist in middle, widens slightly at throat
    ry = 0.0170 - 0.0045 * np.sin(np.pi * min(t * 1.1, 1.0)) - 0.0020 * t
    rz = 0.0120 - 0.0012 * t
    # Superellipse (squircle) cross-section for comfortable grip look
    ca = np.cos(angles)
    sa = np.sin(angles)
    p = 0.85
    y = ry * np.sign(ca) * (np.abs(ca) ** p)
    z = rz * np.sign(sa) * (np.abs(sa) ** p)
    ring = np.column_stack([np.full(n_seg, x), y, z])
    verts.append(ring)

  verts_arr = np.vstack(verts)
  butt_c = len(verts_arr)
  throat_c = butt_c + 1
  verts_arr = np.vstack([verts_arr, [[x_start, 0.0, 0.0], [x_end, 0.0, 0.0]]])

  faces = []
  for r in range(n_rings - 1):
    base0 = r * n_seg
    base1 = (r + 1) * n_seg
    for i in range(n_seg):
      j = (i + 1) % n_seg
      faces.append([base0 + i, base1 + i, base1 + j])
      faces.append([base0 + i, base1 + j, base0 + j])

  # Butt cap (-X normal)
  for i in range(n_seg):
    j = (i + 1) % n_seg
    faces.append([butt_c, j, i])

  # Throat cap (+X normal)
  top_base = (n_rings - 1) * n_seg
  for i in range(n_seg):
    j = (i + 1) % n_seg
    faces.append([throat_c, top_base + i, top_base + j])

  mesh = trimesh.Trimesh(vertices=verts_arr, faces=np.array(faces, dtype=np.int64), process=True)
  if mesh.volume < 0:
    mesh.invert()
  return mesh


def _make_flange_mount() -> trimesh.Trimesh:
  """Create a 3D-printed flange adapter collar at x in [0.0, 0.048] for B601-DM link6."""
  # Base flange disk (x in [0.0, 0.012], radius 0.028 m)
  flange = trimesh.creation.cylinder(radius=0.028, height=0.012, sections=48)
  # Rotate cylinder from Z-axis to X-axis and shift to x in [0, 0.012]
  rot_y = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0])
  flange.apply_transform(rot_y)
  flange.apply_translation([0.006, 0.0, 0.0])

  # Handle clamp sleeve (x in [0.010, 0.048], slightly wider oval box with chamfer)
  sleeve = trimesh.creation.cylinder(radius=0.021, height=0.038, sections=48)
  sleeve.apply_transform(rot_y)
  sleeve.apply_translation([0.029, 0.0, 0.0])

  mount = trimesh.util.concatenate([flange, sleeve])
  if mount.volume < 0:
    mount.invert()
  return mount


def build_all_meshes(output_dirs: list[Path]) -> None:
  # Wood blade and both rubber sheets share the same rectangular footprint.
  rect = _make_blade_2d_outline()

  blade_wood = _extrude_polygon(rect, z_min=-0.0030, z_max=0.0030)
  rubber_red = _extrude_polygon(rect, z_min=0.0030, z_max=0.0050)
  rubber_black = _extrude_polygon(rect, z_min=-0.0050, z_max=-0.0030)
  handle = _make_flared_handle(x_start=REF_X, x_end=REF_X + BLADE_S + HANDLE_OVERLAP)
  flange_mount = _make_flange_mount()

  meshes = {
    "paddle_blade_wood.obj": blade_wood,
    "paddle_rubber_red.obj": rubber_red,
    "paddle_rubber_black.obj": rubber_black,
    "paddle_handle.obj": handle,
    "paddle_flange_mount.obj": flange_mount,
  }

  for output_dir in output_dirs:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, mesh in meshes.items():
      out_path = output_dir / filename
      mesh.export(out_path)
      print(
        f"Wrote {out_path} ({len(mesh.vertices)} verts, {len(mesh.faces)} faces, "
        f"watertight={mesh.is_watertight}, bounds={np.round(mesh.bounds, 4).tolist()})"
      )


if __name__ == "__main__":
  project_root = Path(__file__).resolve().parent.parent
  build_all_meshes(
    [
      # Standalone paddle asset
      project_root / "assets" / "ping_pong_paddle" / "meshes",
      # Copy used by the robot + paddle MJCF (meshdir="meshes" + file="paddle/...")
      project_root / "assets" / "rebot_b601_dm_paddle" / "meshes" / "paddle",
    ]
  )
