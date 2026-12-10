#!/usr/bin/env python3
"""Run the QA adversarial scenario matrix and print a verdict table.

Each scenario replays one deterministic single-cell run (fresh VirtualClock,
generous 10 s budget) through the real pipeline with the fault applied, and
compares the stored decision/reason codes/action against the contract
expectation. Prints one row per scenario plus a final verdict; exits 0 only
when every scenario matches. Uses a temporary directory; nothing is written
to the repository.

Usage:
    python scripts/qa/run_matrix.py [--seed 7]
"""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from celltwin.pipeline import PipelineConfig  # noqa: E402
from simulation.generate import generate_run  # noqa: E402
from simulation.manifest import PublicRun  # noqa: E402
from vision.calibration import CalibrationSet, CameraCalibration  # noqa: E402

import fault_injection as fi  # noqa: E402

CONFIG = PipelineConfig(inspection_budget_ns=10_000_000_000)

# name, fault kind, expected (decision, codes subset, action), real reconstruct?
MATRIX = [
    ("healthy", "pass", ("pass", [], "continue"), False),
    ("missing-view", "missing", ("inconclusive", ["MISSING_VIEW"], "hold"), False),
    ("corrupt-path", "corrupt", ("inconclusive", ["INVALID_IMAGE"], "hold"), False),
    ("sync-skew", "skew", ("inconclusive", ["SYNC_VIOLATION"], "hold"), True),
    ("fail-measurement", "fail", ("fail", [], "reject"), False),
    ("uncertain", "uncertain", ("inconclusive", ["UNCERTAIN"], "hold"), False),
    ("low-coverage", "low_coverage", ("inconclusive", ["LOW_COVERAGE"], "hold"), False),
    ("nan-measurement", "nan", ("inconclusive", ["INTERNAL_ERROR"], "hold"), False),
    ("failed-fit", "failed_fit", ("inconclusive", ["FIT_FAILED"], "hold"), False),
]


def hand_calibration(public: PublicRun) -> CalibrationSet:
    """Well-formed calibration matching the generated image sizes (a QA stand-in).

    Geometry is the identity rig, not an estimate: observation-shape checks
    pass, so acquisition faults surface with their own codes. Sync tests use
    the real reconstruct, which rejects skew before touching calibration
    quality.
    """
    camera = CameraCalibration(
        "ok", [320, 240],
        [[500., 0., 160.], [0., 500., 120.], [0., 0., 1.]], [0.] * 5,
        {"R": np.eye(3).tolist(), "t_mm": [0., 0., 300.]}, .2, 6)
    return CalibrationSet(public.manifest.run_id, "ok",
                          {f"cam{i}": camera for i in range(4)})


def apply_fault(kind: str, template: dict) -> tuple[list[dict], dict[str, str], bool]:
    """Return (cells, variant_by_cell, real_reconstruct) for one scenario."""
    cells = fi.renumber_cells(template, 1)
    if kind == "missing":
        cells = fi.inject_missing_view(cells, 0, "cam0")
    elif kind == "corrupt":
        cells = fi.inject_corrupt_path(cells, 0, "cam0")
    elif kind == "skew":
        cells = fi.inject_sync_skew(cells, 0, "cam1", 5_000_000)
    variant = {"pass": "pass", "missing": "pass", "corrupt": "pass",
               "skew": "pass"}.get(kind, kind)
    return cells, {"cell-000001": variant}, kind == "skew"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the QA scenario matrix.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    work = tempfile.TemporaryDirectory(prefix="celltwin_qa_matrix_")
    root = generate_run(args.seed, Path(work.name) / "source",
                        {"kinds": ["nominal"], "image_size_px": [320, 240],
                         "with_masks": False, "created_utc": "2026-01-01T00:00:00Z"})
    public = PublicRun.open(root / "public")
    calibration = hand_calibration(public)
    template = copy.deepcopy(public.manifest.cells[0])
    failures = 0
    print(f"{'scenario':<16}{'decision':<13}{'codes':<34}{'action':<9}verdict")
    for name, kind, (decision, codes, action), _ in MATRIX:
        cells, variants, real = apply_fault(kind, template)
        evidence = fi.run_qa_cells(public, cells, calibration,
                                   Path(work.name) / name, config=CONFIG,
                                   measure=fi.dispatching_measure(variants),
                                   real_reconstruct=real)
        record = evidence["records"][0]
        got_action = evidence["actions"][0]["action"]
        ok = (record["decision"] == decision
              and all(c in record["reason_codes"] for c in codes)
              and got_action == action)
        failures += not ok
        print(f"{name:<16}{record['decision']:<13}"
              f"{','.join(record['reason_codes']) or '-':<34}"
              f"{got_action:<9}{'OK' if ok else 'MISMATCH'}")
    print(f"VERDICT: {'ALL SCENARIOS MATCH' if not failures else f'{failures} MISMATCHES'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
