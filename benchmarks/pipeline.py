"""Measure the real replay pipeline; generated inputs remain in a temporary directory."""
import argparse
import cProfile
import json
import os
from pathlib import Path
import platform
import pstats
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np


def distribution(samples: list[int]) -> dict:
    """Nanosecond samples, linear empirical quantiles; empty stages stay missing."""
    if not samples:
        return {'count': 0, 'p50_ms': None, 'p95_ms': None, 'p99_ms': None}
    return dict(count=len(samples), **dict(zip(('p50_ms', 'p95_ms', 'p99_ms'),
                (np.percentile(samples, [50, 95, 99]) / 1e6).tolist())))


def metadata() -> dict:
    import cv2
    import scipy
    cpu_model = None
    physical_memory_bytes = None
    if sys.platform == 'darwin':
        for key in ('machdep.cpu.brand_string', 'hw.memsize'):
            result = subprocess.run(['sysctl', '-n', key], capture_output=True, text=True)
            if result.returncode == 0:
                if key == 'hw.memsize':
                    physical_memory_bytes = int(result.stdout)
                else:
                    cpu_model = result.stdout.strip()
    return {'python': sys.version, 'numpy': np.__version__, 'opencv': cv2.__version__,
            'scipy': scipy.__version__, 'sqlite': sqlite3.sqlite_version,
            'cpu_model': cpu_model, 'physical_memory_bytes': physical_memory_bytes,
            'platform': platform.platform(), 'machine': platform.machine(),
            'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
            'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'thread_environment': {k: os.environ.get(k) for k in
                ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
            'opencv_threads': cv2.getNumThreads()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    from simulation.generate import generate_run
    from simulation.manifest import PublicRun
    from vision.calibration import calibrate
    from celltwin.pipeline import InspectionPipeline, MonotonicClock, PipelineConfig, ResultStore
    from celltwin.controls import Controller

    config = PipelineConfig(voxel_size_mm=1., inspection_budget_ns=10_000_000_000)
    generation_config = {'image_size_px': [320, 240], 'kinds': ['nominal', 'bulge', 'dent'],
                         'with_masks': False, 'cell_spacing_ns': 2_000_000_000}
    stages = {name: [] for name in ('acquisition', 'reconstruction', 'measurement',
                                   'decision', 'action', 'trigger_to_action')}
    rows, walls = [], []
    with tempfile.TemporaryDirectory(prefix='celltwin-benchmark-') as temp:
        root = Path(temp)
        # Generation profile records rendering calls separately from total generation/I/O.
        profile = cProfile.Profile()
        start = time.perf_counter_ns()
        render_samples = {name: [] for name in
                          ('render_cell_image', 'render_board_image', 'render_background')}

        def timed_render(function, samples):
            def call(*a, **kw):
                before = time.perf_counter_ns()
                result = function(*a, **kw)
                samples.append(time.perf_counter_ns() - before)
                return result
            return call

        import importlib
        generator = importlib.import_module('simulation.generate')
        with ExitStack() as stack:
            for name, samples in render_samples.items():
                stack.enter_context(patch.object(generator, name,
                    timed_render(getattr(generator, name), samples)))
            profile.runcall(generate_run, 7, root / 'input', generation_config)
        generation_ns = time.perf_counter_ns() - start
        render_stats = pstats.Stats(profile)
        rendering = {name: {'calls': stat[1], 'cumulative_s': stat[3]} for
                     (file, line, name), stat in render_stats.stats.items()
                     if name in ('render_cell_image', 'render_board_image', 'render_background')}
        run = PublicRun.open(root / 'input/public')
        start = time.perf_counter_ns()
        calibration = calibrate(run)
        calibration_ns = time.perf_counter_ns() - start
        if calibration.status != 'ok':
            raise RuntimeError('calibration failed; no inspection benchmark produced')
        # Profile vision synchronously: no scheduler/thread waits in CPU attribution.
        from threading import Event
        from celltwin.pipeline.clock import VirtualClock
        from celltwin.pipeline.replay import ReplaySource
        from vision.reconstruction import reconstruct
        from vision.metrology import measure
        backgrounds = {cid: run.load_rgb(path) for cid, path in run.manifest.backgrounds.items()}
        worker_profile = cProfile.Profile()
        for acquisition in ReplaySource(run, VirtualClock(), config.inspection_budget_ns).records(Event()):
            rec = worker_profile.runcall(reconstruct, acquisition.frames, calibration,
                                        backgrounds, config.reconstruction_config())
            if rec.status == 'ok':
                worker_profile.runcall(measure, rec, calibration)
        for repeat in range(1, args.repeats + 1):
            clock = MonotonicClock()
            store = ResultStore(root / f'output-{repeat}/results/celltwin.sqlite')
            pipeline = InspectionPipeline(run, calibration, Controller(clock=clock), store, clock, config)
            start = time.perf_counter_ns()
            summary = pipeline.run()
            elapsed = time.perf_counter_ns() - start
            with sqlite3.connect(store.path) as connection:
                records = [json.loads(r[0]) for r in connection.execute(
                    'SELECT record_json FROM inspection_results ORDER BY cell_id')]
            if len(records) != len(run.manifest.cells) or summary.overflowed:
                raise RuntimeError('incomplete replay or overflow; benchmark rejected')
            walls.append(elapsed)
            for record in records:
                stamps = record['timing_ns']
                for name, lo, hi in (
                    ('acquisition', 'trigger_ns', 'acquired_ns'),
                    ('reconstruction', 'acquired_ns', 'reconstructed_ns'),
                    ('measurement', 'reconstructed_ns', 'measured_ns'),
                    ('decision', 'measured_ns', 'decided_ns'),
                    ('action', 'decided_ns', 'actioned_ns'),
                    ('trigger_to_action', 'trigger_ns', 'actioned_ns')):
                    if stamps[lo] is not None and stamps[hi] is not None:
                        if stamps[hi] < stamps[lo]:
                            raise RuntimeError('invalid stage timing')
                        stages[name].append(stamps[hi] - stamps[lo])
                rows.append({'repeat': repeat, 'cell_id': record['cell_id'],
                             'decision': record['decision'], 'reason_codes': record['reason_codes'],
                             'timing_ns': stamps})
        stats = pstats.Stats(worker_profile)
        hottest = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)[:25]
        report = {'metadata': metadata(), 'seed': 7, 'simulation_config': generation_config,
            'pipeline_config': config.to_dict(), 'profile_vision_calls_excluded': True,
            'generation_total_ns': generation_ns, 'rendering_profile': rendering,
            'render_raw_ns': render_samples,
            'render_distributions': {k: distribution(v) for k, v in render_samples.items()},
            'calibration_ns': calibration_ns, 'replay_wall_ns': walls,
            'stage_distributions': {k: distribution(v) for k, v in stages.items()},
            'missing_stage_samples': {k: len(rows)-len(v) for k, v in stages.items()},
            'throughput_cells_per_s': len(rows) / (sum(walls)/1e9),
            'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                (1 if sys.platform == 'darwin' else 1024),
            'worker_profile': [{'function': f'{Path(key[0]).name}:{key[1]}:{key[2]}',
                'calls': value[1], 'self_s': value[2], 'cumulative_s': value[3]}
                for key, value in hottest], 'records': rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'report': str(args.out), 'cells': len(rows)}))


if __name__ == '__main__':
    main()
