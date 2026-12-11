"""Deterministic run generation: ``public/`` observations + ``truth/``.

Contract: ``generate_run(seed, out_dir, config) -> Path``
(python_interfaces.md §1). ``out_dir`` is the run directory itself; the run id
``run-<seed>-<label>`` is authoritative inside the manifests even if the
directory name differs (the CLI names the directory after the run id).

Layout (data_layout.md §1)::

    <run_dir>/
    ├── public/
    │   ├── manifest.json
    │   ├── background/<camera_id>.png
    │   ├── calibration/<capture_id>/<camera_id>.png
    │   └── cells/<cell_id>/<camera_id>.png
    └── truth/
        ├── manifest.json
        ├── rig.json
        ├── cells/<cell_id>.json
        └── masks/<cell_id>/<camera_id>.png   (optional silhouettes)

Headless command::

    python -m simulation.generate --seed 7 --out-dir artifacts/runs/run-7-demo
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from simulation import __version__ as _SIM_VERSION
from .manifest import RunManifest
from .parts import NOMINAL_DIAMETER_MM, NOMINAL_HEIGHT_MM, CellPlan, plan_cells, run_light_scale
from .renderer import Appearance, render_background, render_board_image, render_cell_image
from .rig import (
    BOARD_INNER_CORNERS,
    BOARD_SQUARE_MM,
    CAPTURE_POSES,
    CameraSpec,
    build_rig,
    capture_poses,
)

GENERATOR_NAME = "analytic"

CONFIG_DEFAULTS: dict[str, Any] = {
    "label": "demo",
    "image_size_px": [320, 240],
    "focal_px": None,  # None -> 2.2 * width (rig.build_rig default)
    "n_calibration_captures": 6,
    "calibration_style": "v1",
    "kinds": None,  # None -> all 6 kinds in seeded-shuffled order; or explicit positional list
    "cell_spacing_ns": 500_000_000,
    "include_faults": False,
    "fault_skew_ns": 5_000_000,  # > sync_tolerance_ns (1 ms): a real SYNC fault
    "material": "standard",
    "with_masks": True,
    "created_utc": None,  # None -> now; tests pin this for byte determinism
}


def validate_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge user config over defaults; unknown keys or bad values fail fast."""
    merged = dict(CONFIG_DEFAULTS)
    if config:
        unknown = sorted(set(config) - set(CONFIG_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown simulation config keys: {unknown}")
        merged.update(config)
    label = merged["label"]
    if not isinstance(label, str) or not label.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"bad label (alphanumeric, dash, underscore): {label!r}")
    size = merged["image_size_px"]
    if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(isinstance(v, int) and v >= 32 for v in size)):
        raise ValueError(f"bad image_size_px (two ints >= 32): {size!r}")
    focal = merged["focal_px"]
    if focal is not None and not (isinstance(focal, (int, float)) and focal > 0):
        raise ValueError(f"bad focal_px: {focal!r}")
    ncap = merged["n_calibration_captures"]
    if not isinstance(ncap, int) or not 1 <= ncap <= 1 + len(CAPTURE_POSES):
        raise ValueError(f"bad n_calibration_captures (1..{1 + len(CAPTURE_POSES)}): {ncap!r}")
    if merged["calibration_style"] not in ("v1", "v2"):
        raise ValueError("bad calibration_style ('v1' or 'v2')")
    kinds = merged["kinds"]
    if kinds is not None:
        if not isinstance(kinds, list) or not kinds or any(not isinstance(k, str) for k in kinds):
            raise ValueError(f"bad kinds (non-empty list of str): {kinds!r}")
    spacing = merged["cell_spacing_ns"]
    if not isinstance(spacing, int) or spacing <= 0:
        raise ValueError(f"bad cell_spacing_ns: {spacing!r}")
    if not isinstance(merged["include_faults"], bool):
        raise ValueError("include_faults must be bool")
    skew = merged["fault_skew_ns"]
    if not isinstance(skew, int) or skew <= 0:
        raise ValueError(f"bad fault_skew_ns: {skew!r}")
    if merged["material"] not in ("standard", "light", "dark"):
        raise ValueError(f"bad material: {merged['material']!r}")
    if not isinstance(merged["with_masks"], bool):
        raise ValueError("with_masks must be bool")
    return merged


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _save_png(path: Path, array: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(array)).save(path)


def generate_run(seed: int, out_dir: str | Path, config: dict[str, Any] | None = None) -> Path:
    """Generate one deterministic run directory. Returns the run dir path.

    Args:
        seed: integer seed driving geometry, poses and appearance.
        out_dir: run directory to create (holds ``public/`` and ``truth/``).
        config: optional overrides, see :func:`validate_config`.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    cfg = validate_config(config)
    run_dir = Path(out_dir)
    public_dir = run_dir / "public"
    truth_dir = run_dir / "truth"
    public_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"run-{seed}-{cfg['label']}"
    created_utc = cfg["created_utc"] or _utc_now()
    appearance = Appearance(material=cfg["material"], light_scale=run_light_scale(seed))
    rig = build_rig(
        image_size_px=cfg["image_size_px"],
        focal_px=cfg["focal_px"],
    )
    plans: list[CellPlan] = plan_cells(seed, cfg["kinds"])

    render_ms: dict[str, float] = {}
    t0 = time.perf_counter()

    # --- backgrounds: empty scene per camera (public, no masks/depth) ---
    backgrounds: dict[str, str] = {}
    for cam in rig:
        img = render_background(cam, appearance)
        rel = f"background/{cam.camera_id}.png"
        _save_png(public_dir / rel, img)
        backgrounds[cam.camera_id] = rel
    render_ms["backgrounds_ms"] = (time.perf_counter() - t0) * 1000.0

    # --- calibration captures; exactly one carries T_world_from_board ---
    t0 = time.perf_counter()
    calibration_captures: list[dict[str, Any]] = []
    for i, (R_wb, t_wb) in enumerate(capture_poses(cfg["n_calibration_captures"],
                                                     cfg["calibration_style"])):
        capture_id = f"cap-{i + 1:06d}"
        images: dict[str, str] = {}
        for cam in rig:
            img, _mask = render_board_image(cam, R_wb, t_wb, appearance)
            rel = f"calibration/{capture_id}/{cam.camera_id}.png"
            _save_png(public_dir / rel, img)
            images[cam.camera_id] = rel
        entry: dict[str, Any] = {"capture_id": capture_id, "images": images}
        if i == 0:  # the surveyed fixture pose: the only public pose
            entry["T_world_from_board"] = {"R": R_wb.tolist(), "t_mm": t_wb.tolist()}
        calibration_captures.append(entry)
    render_ms["calibration_ms"] = (time.perf_counter() - t0) * 1000.0

    # --- cells, with optional unflagged fault injection ---
    t0 = time.perf_counter()
    cells: list[dict[str, Any]] = []
    masks: dict[str, dict[str, np.ndarray]] = {}
    for i, plan in enumerate(plans):
        frames: dict[str, dict[str, Any]] = {}
        masks[plan.cell_id] = {}
        drop_cam = cfg["include_faults"] and i == len(plans) - 1
        skew_cam = cfg["include_faults"] and len(plans) > 1 and i == len(plans) - 2
        for cam in rig:
            if drop_cam and cam.camera_id == rig[-1].camera_id:
                continue  # missing view: the pipeline must detect it itself
            img, mask = render_cell_image(cam, plan, appearance)
            rel = f"cells/{plan.cell_id}/{cam.camera_id}.png"
            _save_png(public_dir / rel, img)
            exposure = cfg["fault_skew_ns"] if (skew_cam and cam.camera_id == "cam1") else 0
            frames[cam.camera_id] = {"path": rel, "exposure_offset_ns": exposure}
            masks[plan.cell_id][cam.camera_id] = mask
        cells.append(
            {"cell_id": plan.cell_id, "t_offset_ns": i * cfg["cell_spacing_ns"], "frames": frames}
        )
    render_ms["cells_ms"] = (time.perf_counter() - t0) * 1000.0
    render_ms["total_ms"] = sum(render_ms.values())

    # --- public manifest (must not reference truth/) ---
    manifest = RunManifest(
        run_id=run_id,
        seed=seed,
        cameras=tuple(
            {"camera_id": c.camera_id, "image_size_px": [c.width_px, c.height_px]} for c in rig
        ),
        board={
            "type": "checkerboard",
            "inner_corners": list(BOARD_INNER_CORNERS),
            "square_size_mm": BOARD_SQUARE_MM,
        },
        calibration_captures=tuple(calibration_captures),
        backgrounds=backgrounds,
        cells=tuple(cells),
        created_utc=created_utc,
        generator={"name": GENERATOR_NAME, "version": _SIM_VERSION},
    )
    (public_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    )

    # --- truth (evaluation only) ---
    truth_manifest = {
        "schema_version": "1.0",
        "run_id": run_id,
        "seed": seed,
        "created_utc": created_utc,
        "generator": {"name": GENERATOR_NAME, "version": _SIM_VERSION},
        "config": cfg,
        "appearance": {"material": appearance.material, "light_scale": appearance.light_scale},
        "render_ms": render_ms,  # rendering time, measured separately (contracts §3.3)
        "defect_plan": [
            {"cell_id": p.cell_id, "kind": p.kind, "defects": p.spec.defects_truth()}
            for p in plans
        ],
    }
    (truth_dir / "manifest.json").write_text(
        json.dumps(truth_manifest, indent=2, sort_keys=True) + "\n"
    )
    rig_truth = {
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
    }
    (truth_dir / "rig.json").write_text(json.dumps(rig_truth, indent=2, sort_keys=True) + "\n")
    for plan in plans:
        R_wcell, t_wcell = plan.T_world_from_cell()
        cell_truth = {
            "schema_version": "1.0",
            "run_id": run_id,
            "cell_id": plan.cell_id,
            "seed": seed,
            "T_world_from_cell": {"R": R_wcell.tolist(), "t_mm": t_wcell.tolist()},
            "diameter_mm": plan.spec.diameter_mm,
            "height_mm": plan.spec.height_mm,
            "ovality_mm": plan.spec.ovality_mm,
            "defects": plan.spec.defects_truth(),
        }
        (truth_dir / "cells").mkdir(exist_ok=True)
        (truth_dir / "cells" / f"{plan.cell_id}.json").write_text(
            json.dumps(cell_truth, indent=2, sort_keys=True) + "\n"
        )
        if cfg["with_masks"]:
            for cam in rig:
                if cam.camera_id in masks[plan.cell_id]:
                    _save_png(
                        truth_dir / "masks" / plan.cell_id / f"{cam.camera_id}.png",
                        (masks[plan.cell_id][cam.camera_id].astype(np.uint8) * 255),
                    )
    return run_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate a deterministic CellTwin synthetic run (analytic renderer)."
    )
    p.add_argument("--seed", type=int, default=7, help="integer run seed")
    p.add_argument("--out-dir", type=Path, required=True, help="run directory to create")
    p.add_argument("--label", default="demo", help="run label: run-<seed>-<label>")
    p.add_argument("--image-size", nargs=2, type=int, metavar=("W", "H"), default=[320, 240])
    p.add_argument("--captures", type=int, default=6, help="calibration captures (1..7)")
    p.add_argument("--kinds", nargs="*", default=None,
                   help="defect kinds subset of: nominal diameter height ovality bulge dent")
    p.add_argument("--faults", action="store_true", help="inject unflagged faults (MISSING_VIEW, SYNC)")
    p.add_argument("--material", default="standard", choices=["standard", "light", "dark"])
    p.add_argument("--no-masks", action="store_true", help="skip truth masks")
    p.add_argument("--created-utc", default=None, help="pin creation timestamp (determinism)")
    return p


def main(argv: list[str] | None = None) -> Path:
    args = build_arg_parser().parse_args(argv)
    run_dir = generate_run(
        args.seed,
        args.out_dir,
        {
            "label": args.label,
            "image_size_px": [args.image_size[0], args.image_size[1]],
            "n_calibration_captures": args.captures,
            "kinds": args.kinds,
            "include_faults": args.faults,
            "material": args.material,
            "with_masks": not args.no_masks,
            "created_utc": args.created_utc,
        },
    )
    manifest = json.loads((run_dir / "public" / "manifest.json").read_text())
    n_images = (
        len(manifest["backgrounds"])
        + sum(len(c["images"]) for c in manifest["calibration_captures"])
        + sum(len(c["frames"]) for c in manifest["cells"])
    )
    print(f"run_id: {manifest['run_id']}")
    print(f"run_dir: {run_dir}")
    print(f"public images: {n_images}")
    return run_dir


if __name__ == "__main__":  # pragma: no cover - CLI entry
    main()
