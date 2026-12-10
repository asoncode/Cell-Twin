"""Standalone pinhole leaf comparison on public RGB-derived silhouettes, not truth."""
import argparse
import json
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np

from benchmarks.pipeline import distribution, metadata
from native import reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--build-metadata', type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    from simulation.generate import generate_run
    from simulation.manifest import PublicRun
    from vision.calibration import calibrate
    from vision.reconstruction import ReconstructionConfig, segment_silhouette

    with tempfile.TemporaryDirectory(prefix='celltwin-leaf-') as temp:
        generate_run(7, Path(temp)/'input', {'image_size_px': [320, 240],
                     'kinds': ['nominal'], 'with_masks': False})
        run = PublicRun.open(Path(temp)/'input/public')
        cal = calibrate(run)
        if cal.status != 'ok':
            raise RuntimeError('calibration failed')
        matrices, masks = [], []
        for cid, camera in sorted(cal.cameras.items()):
            if np.any(camera.dist):
                raise RuntimeError('pinhole experiment requires zero estimated distortion')
            transform = camera.T_camera_from_world
            matrices.append(np.asarray(camera.K) @ np.column_stack(
                (transform['R'], transform['t_mm'])))
            rgb = run.load_rgb(run.manifest.cells[0]['frames'][cid]['path'])
            mask = segment_silhouette(rgb, run.load_rgb(run.manifest.backgrounds[cid]),
                                      ReconstructionConfig())
            if mask is None:
                raise RuntimeError('segmentation failed')
            masks.append(mask)
        # Same public volume and 1 mm voxel centers as baseline, full grid.
        points = np.ascontiguousarray(np.indices((80, 80, 90)).reshape(3, -1).T,
                                      dtype=np.float64)
        points += [-39.5, -39.5, .5]
        matrices, masks = np.ascontiguousarray(matrices), np.ascontiguousarray(masks)
        expected = reference.carve_reference(points, matrices, masks)
        timings = {'python': [], 'native': []}
        available = reference._native_carve is not None
        if available:
            np.testing.assert_array_equal(expected, reference.carve(
                points, matrices, masks, use_native=True))
        # Alternating order limits systematic first/second call bias.
        for repeat in range(args.repeats):
            for name in (('python', 'native') if repeat % 2 == 0 else ('native', 'python')):
                if name == 'native' and not available:
                    continue
                start = time.perf_counter_ns()
                result = reference.carve(points, matrices, masks, use_native=(name == 'native'))
                timings[name].append(time.perf_counter_ns() - start)
                np.testing.assert_array_equal(result, expected)
        report = {'metadata': metadata(), 'seed': 7, 'points': len(points),
            'views': len(masks), 'image_size_px': [320, 240], 'voxel_size_mm': 1.,
            'occupied': int(expected.sum()), 'native_available': available,
            'raw_ns': timings, 'latency': {k: distribution(v) for k, v in timings.items()},
            'points_per_s': {k: len(points)*len(v)/(sum(v)/1e9) if v else None
                             for k, v in timings.items()},
            'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                (1 if sys.platform == 'darwin' else 1024),
            'build_metadata': json.loads(args.build_metadata.read_text()) if args.build_metadata else None,
            'missing': [] if available else ['native extension not importable; no native measurements']}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'report': str(args.out), 'native_available': available}))


if __name__ == '__main__':
    main()
