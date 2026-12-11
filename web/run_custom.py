#!/usr/bin/env python3
"""Parameterized demo runs for the CellTwin website (additive helper).

Mirrors ``celltwin.pipeline.run --demo`` but exposes the backend's real
configuration knobs: scene seed, positional cell-kind plan, reconstruction
voxel size, and material. Every option maps directly onto
``simulation.generate.generate_run`` or ``PipelineConfig``; nothing here
changes pipeline semantics. Refuses to reuse an existing directory.

Usage:
    python web/run_custom.py --data-root artifacts/runs/web-x --seed 7 \\
        --kinds nominal,bulge,dent --voxel-size 1.0 --material standard \\
        --estimator v2
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celltwin.controls import Controller  # noqa: E402
from celltwin.metrology import BULGE_CRITERION, DEFAULT_CRITERIA, OVALITY_CRITERION  # noqa: E402
from celltwin.pipeline import InspectionPipeline, MonotonicClock, PipelineConfig, ResultStore  # noqa: E402
from simulation.generate import generate_run  # noqa: E402
from simulation.manifest import PublicRun  # noqa: E402
from simulation.parts import _DEFAULT_KINDS  # noqa: E402
from vision.calibration import calibrate  # noqa: E402
from vision.calibration_v2 import calibrate2  # noqa: E402

KINDS = list(_DEFAULT_KINDS)
VOXEL_SIZES = (0.5, 1.0, 2.0)
MATERIALS = ("standard", "light", "dark")
ESTIMATORS = ("v1", "v2")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--kinds", default="nominal,bulge,dent",
                        help="comma-separated subset of: " + ",".join(KINDS))
    parser.add_argument("--voxel-size", type=float, default=1.0)
    parser.add_argument("--material", default="standard")
    parser.add_argument("--estimator", default="v2",
                        help="vision estimators: v1 (320px baseline) or v2 (640px, default)")
    args = parser.parse_args(argv)
    if not 1 <= args.seed <= 999999:
        parser.error("seed must be in [1, 999999]")
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    if not kinds or len(kinds) > 6 or any(k not in KINDS for k in kinds):
        parser.error(f"kinds must be 1..6 of: {','.join(KINDS)}")
    args.kinds = kinds
    if args.voxel_size not in VOXEL_SIZES:
        parser.error(f"voxel-size must be one of {VOXEL_SIZES}")
    if args.material not in MATERIALS:
        parser.error(f"material must be one of {MATERIALS}")
    if args.estimator not in ESTIMATORS:
        parser.error(f"estimator must be one of {ESTIMATORS}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = args.data_root if args.data_root.is_absolute() else REPO_ROOT / args.data_root
    if data_root.exists():
        print(f"refusing to reuse existing directory: {data_root}", file=sys.stderr)
        return 2
    if args.estimator == "v2":
        generate_run(args.seed, data_root, {
            "label": "web", "image_size_px": [640, 480],
            "calibration_style": "v2",
            "kinds": args.kinds, "with_masks": False,
            "cell_spacing_ns": 2_000_000_000, "material": args.material,
        })
        run = PublicRun.open(data_root / "public")
        config = PipelineConfig(
            estimator="v2", inspection_budget_ns=10_000_000_000,
            voxel_size_mm=args.voxel_size, criteria={
                **{k: v for k, v in DEFAULT_CRITERIA.items()},
                **{k: v for k, v in OVALITY_CRITERION.items()},
                **{k: v for k, v in BULGE_CRITERION.items()}})
        calibration = calibrate2(run)
    else:
        generate_run(args.seed, data_root, {
            "label": "web", "image_size_px": [320, 240],
            "kinds": args.kinds, "with_masks": False,
            "cell_spacing_ns": 2_000_000_000, "material": args.material,
        })
        run = PublicRun.open(data_root / "public")
        config = PipelineConfig(inspection_budget_ns=10_000_000_000,
                                voxel_size_mm=args.voxel_size)
        calibration = calibrate(run, max_reprojection_rms_px=config.max_reprojection_rms_px)
    clock = MonotonicClock()
    store = ResultStore(data_root / "results" / "celltwin.sqlite")
    pipeline = InspectionPipeline(run, calibration, Controller(clock=clock), store, clock, config)
    summary = pipeline.run()
    print(json.dumps({"summary": asdict(summary), "database": str(store.path),
                      "seed": args.seed, "kinds": args.kinds,
                      "voxel_size_mm": args.voxel_size,
                      "material": args.material,
                      "estimator": args.estimator}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
