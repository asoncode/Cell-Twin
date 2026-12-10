"""Reproducible failure injection for CellTwin QA (simulation-only tooling).

Every injector is pure: it deep-copies its input and applies exactly one
documented fault, so scenarios compose and replay deterministically. This
module is QA tooling, not inference code: it may name ``truth/`` (to prove
the inference path ignores it), which the static isolation gate forbids
only in ``vision/``, ``celltwin/pipeline/``, ``celltwin/metrology.py`` and
``celltwin/controls.py`` (see ``docs/contracts/data_layout.md`` §2).

Lengths are millimeters, timestamps integer nanoseconds, frames right-handed
world (X conveyor travel, Z up) unless noted. No randomness: callers that
need sampling pass an explicit ``random.Random`` seed.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from celltwin.controls import Controller
from celltwin.pipeline import (
    InspectionPipeline,
    PipelineConfig,
    ResultStore,
    VirtualClock,
)
from vision.calibration import CalibrationSet, CameraCalibration
from vision.metrology import Feature, MeasurementResult
from vision.reconstruction import Reconstruction

# Reason-code vocabulary from docs/contracts/states_and_deadlines.md §2.
# Calibration detail codes (TARGET_NOT_DETECTED, ...) live only in
# derived/calibration.json and are tracked separately as QA-004.
CONTRACT_REASON_CODES = frozenset({
    "MISSING_VIEW", "SYNC_VIOLATION", "INVALID_IMAGE",
    "CALIBRATION_INVALID", "SEGMENTATION_FAILED",
    "RECONSTRUCTION_FAILED", "FIT_FAILED", "LOW_COVERAGE",
    "NON_FINITE", "UNCERTAIN", "NOT_OBSERVABLE", "SCHEMA_INVALID",
    "QUEUE_OVERFLOW", "DEADLINE_EXCEEDED", "DUPLICATE_ID",
    "UNKNOWN_ID", "ID_MISMATCH", "INTERNAL_ERROR",
})


# --- manifest-cell injectors (pure: input cells are never mutated) ---

def _cell(cells: tuple[dict, ...] | list[dict], index: int) -> tuple[list[dict], dict]:
    """Deep-copy ``cells`` and return (copies, copies[index])."""
    copies = copy.deepcopy(list(cells))
    return copies, copies[index]


def inject_missing_view(cells, cell_index: int, camera_id: str):
    """Drop one camera frame from one cell (unflagged, like the real line)."""
    copies, cell = _cell(cells, cell_index)
    del cell["frames"][camera_id]
    return copies


def inject_sync_skew(cells, cell_index: int, camera_id: str, skew_ns: int):
    """Shift one frame's exposure offset so the set is unsynchronized."""
    if type(skew_ns) is not int:
        raise ValueError("skew_ns must be integer ns")
    copies, cell = _cell(cells, cell_index)
    cell["frames"][camera_id]["exposure_offset_ns"] += skew_ns
    return copies


def inject_corrupt_path(cells, cell_index: int, camera_id: str,
                        path: str = "absent.png"):
    """Point one frame at a file that does not exist in ``public/``."""
    copies, cell = _cell(cells, cell_index)
    cell["frames"][camera_id]["path"] = path
    return copies


def inject_duplicate_cell_id(cells, source_index: int, target_index: int):
    """Copy one cell's ID onto another (replay must reject before running)."""
    copies, _ = _cell(cells, source_index)
    copies[target_index]["cell_id"] = copies[source_index]["cell_id"]
    return copies


def inject_bad_cell_id(cells, index: int, bad_id: str):
    """Replace one cell's ID with a malformed value (rejected pre-run)."""
    copies, cell = _cell(cells, index)
    cell["cell_id"] = bad_id
    return copies


def renumber_cells(template_cell: dict, count: int, spacing_ns: int = 500_000_000):
    """Build ``count`` cells from one template with deterministic IDs/times."""
    if type(count) is not int or count < 0 or type(spacing_ns) is not int:
        raise ValueError("count and spacing_ns must be integers")
    return [dict(copy.deepcopy(template_cell), cell_id=f"cell-{i + 1:06d}",
                 t_offset_ns=i * spacing_ns) for i in range(count)]


def inject_calibration_drift(calibration: CalibrationSet,
                             translation_mm: tuple[float, float, float] = (0., 0., 0.),
                             focal_scale: float = 1.) -> CalibrationSet:
    """Shift every camera center by ``translation_mm`` (world mm).

    The result stays structurally valid (rotations untouched, RMS untouched):
    drift is semantically wrong but well-formed, which is exactly what makes
    it adversarial. ``focal_scale`` multiplies fx/fy. Returns a validated
    ``CalibrationSet``; raises on non-finite or non-positive inputs.
    """
    delta = np.asarray(translation_mm, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("translation_mm must be three finite mm values")
    if (isinstance(focal_scale, bool) or not isinstance(focal_scale, (int, float))
            or not np.isfinite(focal_scale) or focal_scale <= 0):
        raise ValueError("focal_scale must be a positive finite number")
    cameras = {}
    for cid, cam in calibration.cameras.items():
        rot = np.asarray(cam.T_camera_from_world["R"], float)
        center = -rot.T @ np.asarray(cam.T_camera_from_world["t_mm"], float)
        moved = (-rot @ (center + delta)).tolist()
        knew = [row[:] for row in cam.K]
        knew[0][0] *= focal_scale
        knew[1][1] *= focal_scale
        cameras[cid] = replace(cam, K=knew, T_camera_from_world={
            "R": cam.T_camera_from_world["R"], "t_mm": moved})
    drifted = replace(calibration, cameras=cameras)
    return CalibrationSet.from_dict(drifted.to_dict())


def corrupt_truth(run_dir: str | Path) -> None:
    """Overwrite every file under ``truth/`` with garbage bytes.

    The inference path must not notice: results before and after are
    identical. Only QA/evaluation tooling may touch ``truth/``.
    """
    truth = Path(run_dir) / "truth"
    for path in sorted(truth.rglob("*")):
        if path.is_file() and not path.is_symlink():
            path.write_bytes(b"QA-CORRUPTED: inference must not read this\n")


# --- labeled stage fixtures (NOT vision: deterministic stand-ins) ---

def fake_reconstruction_ok(frames, cal, backgrounds, config) -> Reconstruction:
    """Minimal ``ok`` hull honoring the trigger's IDs (mock, skips checks).

    WARNING: mocks bypass every observation check (sync, segmentation,
    calibration quality). Sync/shape tests must use the real
    :func:`vision.reconstruction.reconstruct`.
    """
    return Reconstruction(
        frames.run_id, frames.trigger_id, frames.cell_id, "ok", [],
        list(frames.camera_ids),
        np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        config.voxel_size_mm, {}, coverage=1.)


def _measurement(rec, diameter, height, ovality, uncertainties, coverage,
                 reasons=None, status="ok") -> MeasurementResult:
    """Validated fixture; scalar U is the per-quantity max (contract §6)."""
    per = dict(zip(("diameter_mm", "height_mm", "ovality_mm"), uncertainties))
    present = [u for u in per.values() if u is not None]
    candidate = MeasurementResult(
        rec.run_id, rec.trigger_id, rec.cell_id, status, list(reasons or []),
        {"R": np.eye(3).tolist(), "t_mm": [0., 0., 0.]},
        diameter, height, ovality, (max(present) if present else None), per,
        coverage,
        [Feature("dent_depth_mm", None, False, ["NOT_OBSERVABLE"]),
         Feature("bulge_max_mm", 0., True, [], 0.01)])
    return MeasurementResult.from_dict(candidate.to_dict())


#: Measurement variants keyed by name; see docs/qa/failure_injection.md.
MEASUREMENT_VARIANTS = ("pass", "fail", "uncertain", "low_coverage", "nan",
                        "failed_fit", "ovality_none")


def measurement_variant(rec, variant: str) -> MeasurementResult:
    """Return a validated fixture measurement for one decision outcome."""
    if variant == "pass":
        return _measurement(rec, 46., 80., .01, (.01, .01, .01), 1.)
    if variant == "fail":
        return _measurement(rec, 46.40, 80., .01, (.01, .01, .01), 1.)
    if variant == "uncertain":
        return _measurement(rec, 46.10, 80., .01, (.10, .10, .01), 1.)
    if variant == "low_coverage":
        return _measurement(rec, 46., 80., .01, (.01, .01, .01), .3)
    if variant == "nan":
        # Constructed directly (from_dict would reject NaN): the pipeline
        # must convert it to INTERNAL_ERROR, never crash or persist NaN.
        good = _measurement(rec, 46., 80., .01, (.01, .01, .01), 1.)
        return replace(good, diameter_mm=float("nan"))
    if variant == "failed_fit":
        return MeasurementResult.from_dict(MeasurementResult(
            rec.run_id, rec.trigger_id, rec.cell_id, "failed", ["FIT_FAILED"],
            {"R": np.eye(3).tolist(), "t_mm": [0., 0., 0.]},
            None, None, None, None,
            {"diameter_mm": None, "height_mm": None, "ovality_mm": None}, .5,
            [Feature("dent_depth_mm", None, False, ["NOT_OBSERVABLE"]),
             Feature("bulge_max_mm", None, False, ["FIT_FAILED"])]).to_dict())
    if variant == "ovality_none":
        return _measurement(rec, 46., 80., None, (.01, .01, None), 1.,
                            reasons=["NOT_OBSERVABLE"])
    raise ValueError(f"unknown measurement variant: {variant!r}")


def dispatching_measure(variant_by_cell: dict[str, str]):
    """Build a ``measure`` mock serving one variant per cell ID."""

    def measure(rec, cal):
        return measurement_variant(rec, variant_by_cell.get(rec.cell_id, "pass"))

    return measure


# --- shared pipeline harness (tests and scripts/qa/run_matrix.py) ---

def run_qa_cells(public_run, cells, calibration: CalibrationSet, out_dir: str | Path,
                 config: PipelineConfig | None = None,
                 measure=None, real_reconstruct: bool = False,
                 real_measure: bool = False,
                 patch_hooks: dict | None = None) -> dict[str, Any]:
    """Run one pipeline replay over in-memory ``cells``; return DB evidence.

    Uses a fresh ``VirtualClock``/``Controller``/``ResultStore`` per call.
    ``measure`` defaults to the ``pass`` variant. With
    ``real_reconstruct=False`` the reconstruction stage is mocked (fast,
    deterministic decisions); with ``True`` the real
    :func:`vision.reconstruction.reconstruct` runs so observation checks
    (sync, views, segmentation) execute. With ``real_measure=False``
    (default) the metrology stage serves the ``measure`` mock; with ``True``
    the real :func:`vision.metrology.measure` runs, so passing an explicit
    ``measure`` mock alongside is a ``ValueError``. ``patch_hooks`` maps
    ``celltwin.pipeline.pipeline`` attribute names to extra mocks applied
    alongside the stage mocks (call-through counting wrappers belong here).

    Returns ``{"summary", "records", "actions", "transitions", "rejected",
    "meta", "db_path"}`` read back from the database file.
    """
    from simulation.manifest import PublicRun

    if real_measure and measure is not None:
        raise ValueError("real_measure=True conflicts with an explicit measure mock")
    run = replace(public_run, manifest=replace(public_run.manifest, cells=cells))
    clock = VirtualClock()
    out_dir = Path(out_dir)
    store = ResultStore(out_dir / "results/celltwin.sqlite")
    pipeline = InspectionPipeline(run, calibration, Controller(clock=clock),
                                  store, clock, config or PipelineConfig())
    patches = {}
    if not real_reconstruct:
        patches["reconstruct"] = fake_reconstruction_ok
    if not real_measure:
        patches["measure"] = measure or dispatching_measure({})
    patches.update(patch_hooks or {})
    handles = [patch(f"celltwin.pipeline.pipeline.{name}", mock)
               for name, mock in patches.items()]
    for handle in handles:
        handle.start()
    try:
        summary = pipeline.run()
    finally:
        for handle in handles:
            handle.stop()
    connection = sqlite3.connect(store.path)
    connection.row_factory = sqlite3.Row
    try:
        def rows(table, order="rowid"):
            return [dict(r) for r in connection.execute(
                f"SELECT * FROM {table} ORDER BY {order}")]
        evidence = {
            "summary": summary,
            "records": [json.loads(r["record_json"])
                        for r in rows("inspection_results", "decided_ns, result_id")],
            "triggers": rows("triggers", "trigger_id"),
            "actions": rows("controller_actions", "trigger_id"),
            "transitions": rows("state_transitions", "id"),
            "rejected": rows("rejected_messages", "id"),
            "meta": {r["key"]: r["value"] for r in rows("meta", "key")},
            "db_path": store.path,
        }
    finally:
        connection.close()
    return evidence


# --- self-contained real-vision run (no generator, no truth dependency) ---

#: Geometry of the synthetic cylinder QA renders for real-vision isolation
#: runs: 12 mm diameter, 14 mm tall, centered at z=7 mm. Mirrors the
#: in-memory ``analytic_fixture`` geometry in tests/test_qa.py so the
#: on-disk run reconstructs with the real vision stages.
REAL_VISION_DIAMETER_MM = 12.0
REAL_VISION_HEIGHT_MM = 14.0
REAL_VISION_SIZE_PX = 81
REAL_VISION_FOCAL_PX = 200.0


def _save_rgb_png(array: np.ndarray, path: Path) -> None:
    """Write a ``(H, W, 3)`` uint8 RGB array as a lossless PNG."""
    try:
        from PIL import Image
    except ImportError:
        Image = None  # type: ignore
    if Image is not None:
        Image.fromarray(array).save(path)
        return
    try:
        import cv2  # type: ignore
    except ImportError:
        raise unittest.SkipTest("need Pillow or opencv-python to write PNG images")
    if not cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write {path}")


def build_real_vision_run(run_dir: str | Path,
                          run_id: str = "run-qa-real-vision",
                          seed: int = 7) -> tuple[Any, CalibrationSet]:
    """Write a minimal run whose images match their calibration exactly.

    Renders four 81×81 ring-camera views of the 12×14 mm cylinder from
    :data:`REAL_VISION_DIAMETER_MM` (same math as the in-memory analytic
    fixture), plus backgrounds, a dummy calibration capture and a
    ``truth/`` decoy directory, all under ``run_dir``. Returns the opened
    :class:`~simulation.manifest.PublicRun` and its matching validated
    ``CalibrationSet``. Nothing is read from ``truth/``: the decoy exists
    only so remove/corrupt-truth tests have something to remove.

    The run carries a single cell, so replay timestamps are deterministic
    (QA-001 cannot bite). The real pipeline reports inconclusive+UNCERTAIN
    on it: geometry reconstructs and measures honestly, and the small
    cylinder straddles the QA criteria rather than passing cleanly.
    """
    from simulation.manifest import PublicRun

    size, focal = REAL_VISION_SIZE_PX, REAL_VISION_FOCAL_PX
    diameter, height = REAL_VISION_DIAMETER_MM, REAL_VISION_HEIGHT_MM
    run_dir, public_dir = Path(run_dir), Path(run_dir) / "public"
    (public_dir / "background").mkdir(parents=True)
    (public_dir / "cells" / "cell-000001").mkdir(parents=True)
    (public_dir / "calibration" / "cap-000001").mkdir(parents=True)
    (Path(run_dir) / "truth").mkdir(parents=True)
    center_px = (size - 1) / 2
    grid = np.indices((size, size))
    rays = np.stack(((grid[1] - center_px) / focal, (grid[0] - center_px) / focal,
                     np.ones((size, size))), axis=-1)
    cameras: dict[str, CameraCalibration] = {}
    for i, angle in enumerate((np.arange(4) + .25) * 2 * np.pi / 4):
        center = np.array([60 * np.cos(angle), 60 * np.sin(angle), 7.])
        forward = (np.array([0., 0., 7.]) - center) / 60
        right = np.cross([0., 0., 1.], forward)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rot = np.stack((right, down, forward))
        cid = f"cam{i}"
        cameras[cid] = CameraCalibration(
            "ok", [size, size],
            [[focal, 0., center_px], [0., focal, center_px], [0., 0., 1.]],
            [0.] * 5, {"R": rot.tolist(), "t_mm": (-rot @ center).tolist()},
            0., 6)
        direction = rays @ rot
        quad_a = np.sum(direction[..., :2] ** 2, axis=-1)
        quad_b = 2 * np.sum(direction[..., :2] * center[:2], axis=-1)
        disc = quad_b ** 2 - 4 * quad_a * (np.sum(center[:2] ** 2)
                                           - (diameter / 2) ** 2)
        arrival = (-quad_b - np.sqrt(np.maximum(disc, 0))) / (2 * quad_a)
        z = center[2] + arrival * direction[..., 2]
        mask = (disc >= 0) & (arrival > 0) & (z >= 0) & (z <= height)
        _save_rgb_png(np.zeros((size, size, 3), np.uint8),
                      public_dir / "background" / f"{cid}.png")
        _save_rgb_png(np.repeat((mask * 140).astype(np.uint8)[..., None], 3, axis=2),
                      public_dir / "cells" / "cell-000001" / f"{cid}.png")
        _save_rgb_png(np.zeros((size, size, 3), np.uint8),
                      public_dir / "calibration" / "cap-000001" / f"{cid}.png")
    calibration = CalibrationSet.from_dict(CalibrationSet(
        run_id, "ok", cameras).to_dict())
    manifest = {
        "schema_version": "1.0", "run_id": run_id, "seed": seed,
        "units": {"length": "mm", "time": "ns"},
        "nominal": {"diameter_mm": diameter, "height_mm": height},
        "cameras": [{"camera_id": cid, "image_size_px": [size, size]}
                    for cid in cameras],
        "board": {},
        "calibration_captures": [{
            "capture_id": "cap-000001",
            "images": {cid: f"calibration/cap-000001/{cid}.png" for cid in cameras},
            "T_world_from_board": {"R": np.eye(3).tolist(),
                                   "t_mm": [0., 0., 0.]}}],
        "backgrounds": {cid: f"background/{cid}.png" for cid in cameras},
        "cells": [{"cell_id": "cell-000001", "t_offset_ns": 0, "frames": {
            cid: {"exposure_offset_ns": 0,
                  "path": f"cells/cell-000001/{cid}.png"} for cid in cameras}}],
        "created_utc": "2026-01-01T00:00:00Z",
        "generator": {"name": "qa-real-vision", "version": "1.0"},
    }
    (public_dir / "manifest.json").write_text(json.dumps(manifest))
    (Path(run_dir) / "truth" / "decoy.json").write_text(json.dumps(
        {"note": "QA decoy: inference must never read this", "diameter_mm": 999.}))
    (Path(run_dir) / "truth" / "cells.json").write_text(json.dumps(
        {"cell-000001": {"diameter_mm": 999.}}))
    return PublicRun.open(public_dir), calibration
