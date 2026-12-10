#!/usr/bin/env python3
"""Reproducer for QA-001: VirtualClock multi-cell race (NOT a gate).

Replays a small multi-cell run ``--trials`` times with mocked vision stages
and reports how many distinct decision vectors and timing vectors appear.
The producer thread advances the shared VirtualClock to the next scheduled
trigger while the worker thread stamps stage times, so both the recorded
timestamps and — near a deadline boundary — the pass/hold outcome depend on
thread scheduling.

This script always exits 0: the race is scheduling-dependent, so a single
clean run proves nothing and must never gate. See docs/qa/defects.md QA-001.

Usage:
    python scripts/qa/repro_virtual_clock_race.py [--trials 30]
"""

from __future__ import annotations

import argparse
import copy
import json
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce the VirtualClock race (QA-001).")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--cells", type=int, default=3)
    parser.add_argument("--spacing-ns", type=int, default=500_000_000)
    parser.add_argument("--budget-ns", type=int, default=750_000_000,
                        help="tight budget: cell 1 expires iff the clock jumps early")
    args = parser.parse_args(argv)
    work = tempfile.TemporaryDirectory(prefix="celltwin_qa_race_")
    root = generate_run(args.seed, Path(work.name) / "source",
                        {"kinds": ["nominal"], "image_size_px": [320, 240],
                         "with_masks": False, "created_utc": "2026-01-01T00:00:00Z"})
    public = PublicRun.open(root / "public")
    camera = CameraCalibration(
        "ok", [320, 240],
        [[500., 0., 160.], [0., 500., 120.], [0., 0., 1.]], [0.] * 5,
        {"R": np.eye(3).tolist(), "t_mm": [0., 0., 300.]}, .2, 6)
    calibration = CalibrationSet(public.manifest.run_id, "ok",
                                 {f"cam{i}": camera for i in range(4)})
    template = copy.deepcopy(public.manifest.cells[0])
    cells = fi.renumber_cells(template, args.cells, args.spacing_ns)
    config = PipelineConfig(inspection_budget_ns=args.budget_ns)
    decisions: dict[str, int] = {}
    timings: dict[str, int] = {}
    for trial in range(args.trials):
        evidence = fi.run_qa_cells(public, cells, calibration,
                                   Path(work.name) / f"trial-{trial}", config=config)
        records = sorted(evidence["records"], key=lambda r: r["cell_id"])
        dkey = json.dumps([(r["cell_id"], r["decision"], r["reason_codes"])
                           for r in records], sort_keys=True)
        tkey = json.dumps([(r["cell_id"], r["timing_ns"]) for r in records],
                          sort_keys=True)
        decisions[dkey] = decisions.get(dkey, 0) + 1
        timings[tkey] = timings.get(tkey, 0) + 1
    print(f"trials: {args.trials}, cells: {args.cells}, "
          f"budget_ns: {args.budget_ns}, spacing_ns: {args.spacing_ns}")
    print(f"distinct decision outcomes: {len(decisions)}")
    for outcome, count in sorted(decisions.items(), key=lambda kv: -kv[1]):
        print(f"  x{count}: {outcome}")
    print(f"distinct timing outcomes: {len(timings)}")
    if len(decisions) > 1 or len(timings) > 1:
        print("VERDICT: RACE REPRODUCED (see docs/qa/defects.md QA-001)")
    else:
        print("VERDICT: not observed in these trials (scheduling-dependent)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
