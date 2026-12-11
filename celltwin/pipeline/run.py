"""CLI: python -m celltwin.pipeline.run --demo --data-root artifacts/runs/demo."""
import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path

from celltwin.controls import Controller
from celltwin.metrology import BULGE_CRITERION, DEFAULT_CRITERIA, OVALITY_CRITERION
from simulation.manifest import PublicRun
from vision.calibration import calibrate, load_calibration
from vision.calibration_v2 import calibrate2
from . import InspectionPipeline, MonotonicClock, PipelineConfig, ResultStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Simulation-only Python inspection replay')
    parser.add_argument('--public', type=Path, help='existing run/public directory')
    parser.add_argument('--calibration', type=Path, help='existing estimated calibration JSON')
    parser.add_argument('--config', type=Path, help='strict JSON runtime configuration')
    parser.add_argument('--demo', action='store_true', help='generate seed-7 analytic observations')
    parser.add_argument('--data-root', type=Path, default=Path('artifacts/runs/platform-demo'))
    parser.add_argument('--max-cells', type=int, default=None)
    parser.add_argument('--estimator', choices=('v1', 'v2'), default='v1',
                        help='vision estimators (v2 needs 640px v2-style runs)')
    args = parser.parse_args(argv)
    if args.demo == (args.public is not None):
        parser.error('choose exactly one of --demo or --public')
    logging.basicConfig(level=logging.INFO)
    if args.config:
        config = PipelineConfig.from_dict(json.loads(args.config.read_text()))
        if config.estimator != args.estimator:
            parser.error('config estimator disagrees with --estimator')
    elif args.estimator == 'v2':
        # v2 does subpixel rim/edge fitting (~2.5 s/cell vs v1 ~0.5 s);
        # the budget is the station line rate, raised to match (STUDY2).
        config = PipelineConfig(estimator='v2', voxel_size_mm=1.0,
            inspection_budget_ns=10_000_000_000, criteria={
            **{k: v for k, v in DEFAULT_CRITERIA.items()},
            **{k: v for k, v in OVALITY_CRITERION.items()},
            **{k: v for k, v in BULGE_CRITERION.items()}})
    else:
        config = PipelineConfig()
    if args.demo:
        if args.data_root.exists():
            parser.error('demo output directory already exists; choose a fresh --data-root')
        # Generation is separate from inference. Only PublicRun crosses the boundary.
        from simulation.generate import generate_run
        if args.estimator == 'v2':
            # Same seed/kinds as v1 (identical cells, 640px v2 imaging).
            generate_run(7, args.data_root, {'image_size_px': [640, 480],
                'calibration_style': 'v2',
                'kinds': ['nominal', 'bulge', 'dent'], 'with_masks': False,
                'cell_spacing_ns': 2_000_000_000})
        else:
            generate_run(7, args.data_root, {'image_size_px': [320, 240],
                'kinds': ['nominal', 'bulge', 'dent'], 'with_masks': False,
                'cell_spacing_ns': 2_000_000_000})
        public = args.data_root / 'public'
    else:
        public = args.public
    run = PublicRun.open(public)
    if args.calibration:
        calibration = load_calibration(args.calibration)
    elif args.estimator == 'v2':
        calibration = calibrate2(run)
    else:
        calibration = calibrate(run, max_reprojection_rms_px=config.max_reprojection_rms_px)
    clock = MonotonicClock()
    store = ResultStore(run.root.parent / 'results/celltwin.sqlite')
    pipeline = InspectionPipeline(run, calibration, Controller(clock=clock), store, clock, config)
    summary = pipeline.run(args.max_cells)
    print(json.dumps({'summary': asdict(summary), 'database': str(store.path)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
