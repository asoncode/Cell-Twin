"""Headless Blender scene generator (Blender path, validation pending).

Run inside Blender (NOT as a plain Python module — it needs ``bpy``)::

    blender --background --python simulation/blender_generate.py -- \\
        --seed 7 --out-dir artifacts/runs/run-7-blender --label blender

This builds the same run layout as :mod:`simulation.generate` (``public/``
RGB + manifest, ``truth/`` rig/cells) from the same rig/part math
(:mod:`simulation.rig`, :mod:`simulation.parts`), which this script imports.

Conventions handled at this boundary (conventions.md):

* Units: Blender models in meters; every length converts with
  ``m = mm / 1000.0`` when meshes/objects are built, and manifests stay in mm.
* Cameras: ``R_world_from_blender = R_world_from_cv @ diag(1, -1, -1)``
  (:func:`simulation.rig.cv_to_blender_rotation`). Blender world axes match the
  CellTwin world (right-handed, Z up); only the camera frame differs.
* Lighting: the sun direction matches ``LIGHT_DIR_WORLD``; the Blender sun
  shines along its local −Z, so its +Z axis is set to the light vector.
* The belt top sits 0.02 mm below ``z = 0`` so the reference board's printed
  plane (exactly ``z = 0``) never z-fights; the world frame is unchanged.

Blender validation is PENDING (no Blender in this environment): lens/shift
mapping, sun energy, EEVEE determinism notes and the exact look are
best-effort and must be verified once Blender is available. See
``docs/simulation/blender.md``. Differences from the analytic path:

* No truth masks (``masks_written: false``); add a shadeless override pass later.
* Appearance is Blender Principled shading, approximately matched, not pixel
  identical to the analytic renderer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Make `simulation` importable when Blender runs this file directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import bpy  # type: ignore
    from mathutils import Matrix, Vector  # type: ignore
except ImportError as exc:  # pragma: no cover - needs Blender
    raise SystemExit(
        "blender_generate.py must run inside Blender: "
        "blender --background --python simulation/blender_generate.py -- --help"
    ) from exc

import numpy as np

from simulation.manifest import RunManifest
from simulation.parts import plan_cells, run_light_scale, surface_target_q
from simulation.rig import (
    BOARD_INNER_CORNERS,
    BOARD_SQUARE_MM,
    LIGHT_DIR_WORLD,
    build_rig,
    capture_poses,
    cv_to_blender_rotation,
)

MM_TO_M = 1.0 / 1000.0
BELT_DROP_MM = 0.02  # belt 20 um below z=0: no z-fighting with the reference board
SENSOR_WIDTH_MM = 36.0


# ---------------------------------------------------------------- materials

def _principled(name: str, base_color, metallic: float, roughness: float):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


# ------------------------------------------------------------------ meshes

def _mesh_from_pydata(name: str, verts_m, faces, materials=()):
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts_m, [], faces)
    mesh.update()
    for mat in materials:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_belt() -> object:
    """Large belt plane; top face at ``-BELT_DROP_MM`` (meters below)."""
    s = 1.0  # 2 m x 2 m belt
    z = -BELT_DROP_MM * MM_TO_M
    verts = [(-s, -s, z), (s, -s, z), (s, s, z), (-s, s, z)]
    mat = _principled("belt", (0.16, 0.17, 0.19), 0.0, 0.9)
    return _mesh_from_pydata("belt", verts, [(0, 1, 2, 3)], [mat])


def build_board() -> object:
    """Checkerboard in the BOARD frame (meters): 10 x 7 exact squares.

    Inner corners land at ``(i * s, j * s, 0)`` for i in 0..8, j in 0..5
    (conventions §2.5); faces carry black/white materials by square parity.
    """
    nx, ny = BOARD_INNER_CORNERS
    s = BOARD_SQUARE_MM * MM_TO_M
    black = _principled("board_black", (0.02, 0.02, 0.02), 0.0, 0.8)
    white = _principled("board_white", (0.9, 0.9, 0.9), 0.0, 0.8)
    verts = [
        ((ix - 1) * s, (iy - 1) * s, 0.0)
        for iy in range(ny + 2)
        for ix in range(nx + 2)
    ]
    stride = nx + 2
    faces = []
    parity = []
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            v0 = iy * stride + ix
            faces.append((v0, v0 + 1, v0 + 1 + stride, v0 + stride))
            parity.append((ix + iy) % 2)
    obj = _mesh_from_pydata("board", verts, faces, [black, white])
    for poly, p in zip(obj.data.polygons, parity):
        poly.material_index = p
    return obj


def build_cell(name: str, spec, n_theta: int = 256, n_z: int = 48) -> object:
    """Dense cylindrical mesh (board-free, CELL frame, meters).

    Side-wall vertices are displaced by :func:`surface_target_q`, the same
    bulge/dent function the analytic renderer uses, so both generators agree
    on geometry. Caps are triangle fans.
    """
    a, b, h = spec.semi_a_mm, spec.semi_b_mm, spec.height_mm
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(0.0, h, n_z)
    tt, zz = np.meshgrid(thetas, zs)
    q = surface_target_q(tt, zz, spec)
    xs = (a * q * np.cos(tt) * MM_TO_M).ravel().tolist()
    ys = (b * q * np.sin(tt) * MM_TO_M).ravel().tolist()
    zsm = (zz * MM_TO_M).ravel().tolist()
    verts = list(zip(xs, ys, zsm))
    faces = []
    for iz in range(n_z - 1):
        for it in range(n_theta):
            v0 = iz * n_theta + it
            v1 = iz * n_theta + (it + 1) % n_theta
            faces.append((v0, v1, v1 + n_theta, v0 + n_theta))
    # Caps: fan around a center vertex each.
    bottom_c = len(verts)
    verts.append((0.0, 0.0, 0.0))
    for it in range(n_theta):
        faces.append((bottom_c, (it + 1) % n_theta, it))
    top_c = len(verts)
    verts.append((0.0, 0.0, h * MM_TO_M))
    base = (n_z - 1) * n_theta
    for it in range(n_theta):
        faces.append((top_c, base + it, base + (it + 1) % n_theta))
    mat = _principled("cell_body", (0.55, 0.56, 0.58), 0.9, 0.35)
    obj = _mesh_from_pydata(name, verts, faces, [mat])
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


# ------------------------------------------------------------ scene setup

def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for coll in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.materials):
        for x in list(coll):
            if x.users == 0:
                coll.remove(x)


def setup_render(width: int, height: int) -> str:
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    img = scene.render.image_settings
    img.file_format = "PNG"
    img.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    # Best-effort determinism (pending validation, see docs/simulation/blender.md).
    if hasattr(scene, "cycles"):
        scene.cycles.seed = 0
    scene.render.use_persistent_data = False
    # Dark world background.
    world = bpy.data.worlds.new("celltwin_world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.05, 0.06, 1.0)
    scene.world = world
    return scene.render.engine


def setup_cameras(rig) -> dict[str, object]:
    """Create one Blender camera per rig spec (positions in meters).

    Lens/shift mapping from the pinhole K is best-effort pending validation;
    shifts are ~1e-3 (principal point is nearly centered) so sign errors there
    are negligible. See docs/simulation/blender.md.
    """
    objects = {}
    for cam in rig:
        data = bpy.data.cameras.new(cam.camera_id)
        data.sensor_fit = "HORIZONTAL"
        data.sensor_width = SENSOR_WIDTH_MM
        data.lens = float(cam.K[0, 0]) * SENSOR_WIDTH_MM / cam.width_px
        data.shift_x = float(cam.K[0, 2] - cam.width_px / 2.0) / cam.width_px
        data.shift_y = float(cam.height_px / 2.0 - cam.K[1, 2]) / cam.height_px
        obj = bpy.data.objects.new(cam.camera_id, data)
        bpy.context.scene.collection.objects.link(obj)
        R_blender = cv_to_blender_rotation(cam.R_world_from_camera)
        loc = Vector((cam.center_world_mm * MM_TO_M).tolist())
        obj.matrix_world = Matrix.Translation(loc) @ Matrix(R_blender.tolist()).to_4x4()
        objects[cam.camera_id] = obj
    return objects


def setup_sun(light_scale: float) -> object:
    """Sun matching LIGHT_DIR_WORLD (world frame); shines along local −Z."""
    data = bpy.data.lights.new("key_sun", "SUN")
    data.energy = 3.0 * light_scale  # approximate match, pending validation
    obj = bpy.data.objects.new("key_sun", data)
    bpy.context.scene.collection.objects.link(obj)
    z = Vector(LIGHT_DIR_WORLD.tolist()).normalized()
    x = Vector((0.0, 1.0, 0.0)).cross(z).normalized()
    y = z.cross(x).normalized()
    obj.matrix_world = Matrix((x, y, z)).transposed().to_4x4()
    return obj


def set_visible(obj, visible: bool) -> None:
    obj.hide_render = not visible
    obj.hide_viewport = not visible


def render_to(path: Path, camera_obj) -> None:
    scene = bpy.context.scene
    scene.camera = camera_obj
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


# ------------------------------------------------------------------ main

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Blender headless CellTwin run generator.")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--label", default="blender")
    p.add_argument("--image-size", nargs=2, type=int, metavar=("W", "H"), default=[640, 480])
    p.add_argument("--captures", type=int, default=6)
    p.add_argument("--kinds", nargs="*", default=None)
    return p


def main(argv: list[str]) -> Path:
    from simulation import __version__ as sim_version

    args = build_arg_parser().parse_args(argv)
    run_dir = Path(args.out_dir)
    public_dir = run_dir / "public"
    truth_dir = run_dir / "truth"
    public_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)

    seed = int(args.seed)
    width, height = (int(v) for v in args.image_size)
    run_id = f"run-{seed}-{args.label}"
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    light_scale = run_light_scale(seed)
    rig = build_rig(image_size_px=(width, height))
    plans = plan_cells(seed, args.kinds)

    clear_scene()
    engine = setup_render(width, height)
    build_belt()
    board = build_board()
    cameras = setup_cameras(rig)
    setup_sun(light_scale)
    cell_objs = {p.cell_id: build_cell(p.cell_id, p.spec) for p in plans}

    render_ms: dict[str, float] = {}
    t0 = time.perf_counter()
    for obj in cell_objs.values():
        set_visible(obj, False)
    set_visible(board, False)
    backgrounds = {}
    for cam in rig:
        rel = f"background/{cam.camera_id}.png"
        render_to(public_dir / rel, cameras[cam.camera_id])
        backgrounds[cam.camera_id] = rel
    render_ms["backgrounds_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    set_visible(board, True)
    calibration_captures = []
    for i, (R_wb, t_wb) in enumerate(capture_poses(args.captures)):
        capture_id = f"cap-{i + 1:06d}"
        loc = Vector((np.asarray(t_wb, float) * MM_TO_M).tolist())
        board.matrix_world = Matrix.Translation(loc) @ Matrix(np.asarray(R_wb, float).tolist()).to_4x4()
        images = {}
        for cam in rig:
            rel = f"calibration/{capture_id}/{cam.camera_id}.png"
            render_to(public_dir / rel, cameras[cam.camera_id])
            images[cam.camera_id] = rel
        entry: dict = {"capture_id": capture_id, "images": images}
        if i == 0:
            entry["T_world_from_board"] = {"R": np.asarray(R_wb).tolist(), "t_mm": np.asarray(t_wb).tolist()}
        calibration_captures.append(entry)
    render_ms["calibration_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    set_visible(board, False)
    cells = []
    for i, plan in enumerate(plans):
        for cid, obj in cell_objs.items():
            set_visible(obj, cid == plan.cell_id)
        R_wc, t_wc = plan.T_world_from_cell()
        obj = cell_objs[plan.cell_id]
        loc = Vector((t_wc * MM_TO_M).tolist())
        obj.matrix_world = Matrix.Translation(loc) @ Matrix(R_wc.tolist()).to_4x4()
        frames = {}
        for cam in rig:
            rel = f"cells/{plan.cell_id}/{cam.camera_id}.png"
            render_to(public_dir / rel, cameras[cam.camera_id])
            frames[cam.camera_id] = {"path": rel, "exposure_offset_ns": 0}
        cells.append({"cell_id": plan.cell_id, "t_offset_ns": i * 500_000_000, "frames": frames})
    render_ms["cells_ms"] = (time.perf_counter() - t0) * 1000.0
    render_ms["total_ms"] = sum(render_ms.values())

    manifest = RunManifest(
        run_id=run_id,
        seed=seed,
        cameras=tuple(
            {"camera_id": c.camera_id, "image_size_px": [c.width_px, c.height_px]} for c in rig
        ),
        board={"type": "checkerboard", "inner_corners": [9, 6], "square_size_mm": 10.0},
        calibration_captures=tuple(calibration_captures),
        backgrounds=backgrounds,
        cells=tuple(cells),
        created_utc=created_utc,
        generator={"name": "blender", "version": sim_version},
    )
    (public_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    )
    (truth_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run_id": run_id,
                "seed": seed,
                "created_utc": created_utc,
                "generator": {"name": "blender", "version": sim_version},
                "appearance": {"light_scale": light_scale},
                "render_ms": render_ms,
                "render_engine": engine,
                "masks_written": False,
                "defect_plan": [
                    {"cell_id": p.cell_id, "kind": p.kind, "defects": p.spec.defects_truth()}
                    for p in plans
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (truth_dir / "rig.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run_id": run_id,
                "cameras": {
                    c.camera_id: {
                        "image_size_px": [c.width_px, c.height_px],
                        "K": c.K.tolist(),
                        "dist": list(c.dist),
                        "T_camera_from_world": {
                            "R": c.R_camera_from_world.tolist(),
                            "t_mm": c.t_camera_from_world_mm.tolist(),
                        },
                    }
                    for c in rig
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    for plan in plans:
        R_wc, t_wc = plan.T_world_from_cell()
        (truth_dir / "cells").mkdir(exist_ok=True)
        (truth_dir / "cells" / f"{plan.cell_id}.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "run_id": run_id,
                    "cell_id": plan.cell_id,
                    "seed": seed,
                    "T_world_from_cell": {"R": R_wc.tolist(), "t_mm": t_wc.tolist()},
                    "diameter_mm": plan.spec.diameter_mm,
                    "height_mm": plan.spec.height_mm,
                    "ovality_mm": plan.spec.ovality_mm,
                    "defects": plan.spec.defects_truth(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(f"run_id: {run_id}\nrun_dir: {run_dir}")
    return run_dir


if __name__ == "__main__":  # Blender: args follow `--`
    _argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--help" in _argv or "-h" in _argv:
        build_arg_parser().print_help()
    else:
        main(_argv)
