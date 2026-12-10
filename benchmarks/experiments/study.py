"""Held-out analytic RGB study. Truth is opened only after inference finishes.

Run from the repository root: python -m benchmarks.experiments.study --out PATH
All generated images live in a temporary directory; only the report is retained.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import importlib
import json
from pathlib import Path
import platform
import tempfile
from threading import Event
from unittest.mock import patch

import numpy as np

from simulation.generate import generate_run
from simulation.manifest import PublicRun
from vision.calibration import calibrate
from vision.metrology import measure
from vision.reconstruction import ReconstructionConfig, reconstruct
from celltwin.metrology import inspect_detailed
from celltwin.pipeline.clock import VirtualClock
from celltwin.pipeline.replay import ReplaySource

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text())
QUANTITIES = tuple(PROTOCOL['quantities_mm'])


def infer_run(run: PublicRun, arms: dict[str, float]) -> list[dict]:
    """Receive only public observations; no truth path or evaluator input."""
    cal = calibrate(run)
    backgrounds = {cid: run.load_rgb(path) for cid, path in run.manifest.backgrounds.items()}
    records = []
    for acquisition in ReplaySource(run, VirtualClock(), 10_000_000_000).records(Event()):
        for arm, voxel in arms.items():
            frames = acquisition.frames
            if arm == 'missing_view':
                dropped = frames.camera_ids[-1]
                frames = replace(frames,
                    camera_ids=[c for c in frames.camera_ids if c != dropped],
                    images={c: v for c, v in frames.images.items() if c != dropped},
                    image_refs={c: v for c, v in frames.image_refs.items() if c != dropped},
                    exposure_mid_ns={c: v for c, v in frames.exposure_mid_ns.items() if c != dropped},
                    missing=[dropped])
            rec = reconstruct(frames, cal, backgrounds, ReconstructionConfig(voxel_size_mm=voxel))
            result = measure(rec, cal)
            decision, codes = inspect_detailed(result)
            # Explicitly naive world-axis bounding box, not a fitted diameter.
            hull = dict.fromkeys(QUANTITIES)
            if rec.status == 'ok':
                span = np.ptp(rec.points_mm, axis=0)
                hull.update(diameter_mm=float(np.mean(span[:2])), height_mm=float(span[2]))
            records.append({'cell_id': frames.cell_id, 'arm': arm,
                'calibration_status': cal.status, 'reconstruction_status': rec.status,
                'measurement_status': result.status, 'decision': str(decision.value),
                'reason_codes': codes, 'coverage': rec.coverage,
                'predictions': {
                    'nominal_prior': dict(zip(QUANTITIES, (46., 80., 0.))),
                    'hull_aabb': hull,
                    'ray_metrology': {q: getattr(result, q) for q in QUANTITIES}},
                'uncertainty_mm': result.per_quantity_uncertainty_mm})
    return records


def load_truth(run_dir: Path, cell_id: str) -> dict:
    """Evaluation-only read; never passed to calibration/reconstruction/measurement."""
    return json.loads((run_dir / 'truth' / 'cells' / f'{cell_id}.json').read_text())


def evaluate(records: list[dict], run_dir: Path) -> list[dict]:
    """Join by cell ID after inference; preserve missing estimates explicitly."""
    evaluated = []
    for record in records:
        truth = load_truth(run_dir, record['cell_id'])
        defects = truth['defects']
        kind = defects[0]['type'] if defects else 'nominal'
        magnitude = 0. if not defects else next(
            abs(float(defects[0][key])) for key in
            ('offset_mm', 'ovality_mm', 'amp_mm', 'depth_mm') if key in defects[0])
        translation = truth['T_world_from_cell']['t_mm']
        pose_radius = float(np.linalg.norm(translation[:2]))
        errors = {}
        for method, prediction in record['predictions'].items():
            errors[method] = {}
            for q in QUANTITIES:
                value = prediction[q]
                if value is not None and not np.isfinite(value):
                    raise ValueError('non-finite prediction')
                error = None if value is None else float(value - truth[q])
                uncertainty = record['uncertainty_mm'].get(q) if method == 'ray_metrology' else None
                if uncertainty is not None and (not np.isfinite(uncertainty) or uncertainty < 0):
                    raise ValueError('invalid uncertainty')
                errors[method][q] = {'error_mm': error,
                    'covered': None if error is None or uncertainty is None else abs(error) <= uncertainty}
        evaluated.append({**record, 'defect': kind, 'defect_size_mm': magnitude,
            'pose_radius_mm': pose_radius,
            'pose_bin': 'near' if pose_radius < PROTOCOL['pose_translation_boundary_mm'] else 'far',
            'errors': errors})
    return evaluated


def summarize(rows: list[dict]) -> dict:
    """Conditional errors alongside attempted/missing counts, never impute failures."""
    summary = {'attempted': len(rows), 'decisions': dict(Counter(r['decision'] for r in rows)),
               'methods': {}}
    for method in ('nominal_prior', 'hull_aabb', 'ray_metrology'):
        summary['methods'][method] = {}
        for q in QUANTITIES:
            entries = [r['errors'][method][q] for r in rows]
            values = [e['error_mm'] for e in entries if e['error_mm'] is not None]
            covered = [e['covered'] for e in entries if e['covered'] is not None]
            summary['methods'][method][q] = {
                'available': len(values), 'missing': len(rows) - len(values),
                'bias_mm': float(np.mean(values)) if values else None,
                'mae_mm': float(np.mean(np.abs(values))) if values else None,
                'max_abs_mm': float(np.max(np.abs(values))) if values else None,
                'interval_count': len(covered),
                'interval_coverage': sum(covered) / len(covered) if covered else None}
    return summary


def run_study(work: Path, *, seeds=None, lights=None, kinds=None) -> dict:
    """Fixed CLI protocol; keyword subsets exist for small integration fixtures."""
    import cv2
    seeds = PROTOCOL['held_out_seeds'] if seeds is None else seeds
    lights = PROTOCOL['light_scales'] if lights is None else lights
    pending = []
    generator = importlib.import_module('simulation.generate')
    # Complete all inference before opening any geometry truth.
    for seed in seeds:
        for light in lights:
            run_dir = work / f'seed-{seed}-light-{light}'
            with patch.object(generator, 'run_light_scale', return_value=light):
                generate_run(seed, run_dir, {'image_size_px': PROTOCOL['image_size_px'],
                    'with_masks': False, 'created_utc': '2026-12-10T00:00:00Z', 'kinds': kinds})
            arms = {k: v for k, v in PROTOCOL['arms'].items()
                    if k != 'missing_view' or light == 1.0}
            predictions = infer_run(PublicRun.open(run_dir / 'public'), arms)
            pending.append((run_dir, seed, light, predictions))
    rows = []
    for run_dir, seed, light, predictions in pending:
        rows.extend(dict(row, seed=seed, light_scale=light)
                    for row in evaluate(predictions, run_dir))
    strata = {}
    for factor in ('arm', 'light_scale', 'defect', 'defect_size_mm', 'pose_bin'):
        # Condition strata use only the reference arm to avoid pooling voxel
        # treatments or the missing-view arm (which runs only at light=1).
        selected = rows if factor == 'arm' else [r for r in rows if r['arm'] == 'reference']
        strata[factor] = {str(value): summarize([r for r in selected if r[factor] == value])
                          for value in sorted({r[factor] for r in selected})}
    return {'protocol': PROTOCOL, 'executed_seeds': seeds, 'executed_lights': lights,
            'fixture_kinds': kinds, 'evidence': 'analytic synthetic RGB only',
            'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                            'opencv': cv2.__version__, 'platform': platform.platform()},
            'summary': summarize(rows), 'strata': strata, 'records': rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='celltwin-experiments-') as directory:
        report = run_study(Path(directory))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'report': str(args.out), 'attempted': report['summary']['attempted']}))


if __name__ == '__main__':
    main()
