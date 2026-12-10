"""Analytic observation fixtures; truth is used only for test evaluation."""
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vision.calibration import CalibrationSet, CameraCalibration, HAVE_CV2, calibrate
from vision.reconstruction import (Reconstruction, ReconstructionConfig, reconstruct,
                                   segment_silhouette, project_points, _inside,
                                   save_reconstruction, load_reconstruction)


def fixture(n=12, kind='cylinder'):
    cameras, images, backgrounds = {}, {}, {}
    size, focal = 161, 400.
    grid = np.indices((size, size))
    rays = np.stack(((grid[1]-80)/focal, (grid[0]-80)/focal,
                     np.ones((size, size))), axis=-1)
    for i, angle in enumerate((np.arange(n)+.25)*2*np.pi/n):
        center = np.array([60*np.cos(angle), 60*np.sin(angle), 7.])
        forward = (np.array([0., 0., 7.])-center)/60
        right = np.cross([0., 0., 1.], forward)
        down = np.cross(forward, right)
        r = np.stack((right, down, forward))
        c = CameraCalibration('ok', [size, size],
            [[focal, 0., 80.], [0., focal, 80.], [0., 0., 1.]], [0.]*5,
            {'R': r.tolist(), 't_mm': (-r@center).tolist()}, 0., 6)
        direction = rays @ r
        if kind == 'cylinder':
            a = np.sum(direction[..., :2]**2, axis=-1)
            b = 2*np.sum(direction[..., :2]*center[:2], axis=-1)
            d = b*b-4*a*(np.sum(center[:2]**2)-36.)
            t = (-b-np.sqrt(np.maximum(d, 0)))/(2*a)
            z = center[2]+t*direction[..., 2]
            mask = (d >= 0) & (t > 0) & (z >= 0) & (z <= 14)
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                lo = (np.array([-6., -6., 0.])-center)/direction
                hi = (np.array([6., 6., 14.])-center)/direction
            near = np.max(np.minimum(lo, hi), axis=-1)
            far = np.min(np.maximum(lo, hi), axis=-1)
            mask = (near <= far) & (far > 0)
        cid = f'cam{i}'
        cameras[cid] = c
        backgrounds[cid] = np.zeros((size, size, 3), np.uint8)
        images[cid] = np.repeat((mask*140).astype(np.uint8)[..., None], 3, axis=2)
    frames = SimpleNamespace(run_id='run-test', trigger_id='trg-000001', cell_id='cell-000001',
        camera_ids=list(cameras), images=images, image_refs={},
        exposure_mid_ns={c: 0 for c in cameras}, acquired_ns=0, missing=[])
    config = ReconstructionConfig(voxel_size_mm=.5, bounds_mm=((-10., 10.), (-10., 10.), (-3., 19.)))
    return frames, CalibrationSet('run-test', 'ok', cameras), backgrounds, config


class ReconstructionTests(unittest.TestCase):
    def test_analytic_cylinder_error_and_coverage(self):
        frames, cal, bg, config = fixture()
        rec = reconstruct(frames, cal, bg, config)
        self.assertEqual(rec.status, 'ok')
        self.assertGreater(rec.coverage, .8)
        self.assertEqual(rec.camera_ids_used, [f'cam{i}' for i in range(12)])
        p = rec.points_mm
        lateral = p[(p[:, 2] > 2) & (p[:, 2] < 12)]
        radial_error = np.abs(np.linalg.norm(lateral[:, :2], axis=1)-6.)
        self.assertLess(float(radial_error.max()), .8)
        self.assertLess(float(np.abs(np.ptp(p[:, 2])-14)), .8)
        self.assertEqual(p.dtype, np.float64)
        self.assertIn('concavities_not_recoverable', rec.limitations)
        print(f'analytic cylinder: max lateral error={radial_error.max():.6f} mm, '
              f'height span error={abs(np.ptp(p[:, 2])-14):.6f} mm, coverage={rec.coverage:.6f}')

    def test_analytic_box_geometry(self):
        frames, cal, bg, config = fixture(16, 'box')
        rec = reconstruct(frames, cal, bg, config)
        self.assertEqual(rec.status, 'ok')
        np.testing.assert_allclose(np.ptp(rec.points_mm, axis=0), [12, 12, 14], atol=1.)
        # True surface distance via exact axis-aligned box signed-distance function.
        q = np.abs(rec.points_mm-[0, 0, 7])-[6, 6, 7]
        distance = np.linalg.norm(np.maximum(q, 0), axis=1)+np.minimum(q.max(axis=1), 0)
        self.assertLess(float(np.abs(distance).max()), 1.)
        print(f'analytic box: max surface error={abs(distance).max():.6f} mm, coverage={rec.coverage:.6f}')

    def test_round_trip_and_chunk_determinism(self):
        f, c, b, cfg = fixture(4)
        rec = reconstruct(f, c, b, cfg)
        self.assertEqual(rec.status, 'ok')
        value = json.loads(json.dumps(rec.to_dict(), allow_nan=False))
        restored = Reconstruction.from_dict(value)
        np.testing.assert_array_equal(rec.points_mm, restored.points_mm)
        self.assertEqual(value, restored.to_dict())
        for malformed in ([[1., 2.], [3., 4.], [5., 6.]], [[float('nan'), 0., 0.]]):
            with self.assertRaises(ValueError):
                Reconstruction.from_dict({**value, 'points_mm': malformed})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'derived/reconstruction/cell-000001.npz'
            save_reconstruction(rec, path)
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(set(data.files), {'metadata', 'points_mm'} |
                                 {f'silhouette_{cid}' for cid in rec.silhouettes})
                np.testing.assert_array_equal(data['points_mm'], rec.points_mm)
                for cid, mask in rec.silhouettes.items():
                    np.testing.assert_array_equal(data[f'silhouette_{cid}'], mask)
            self.assertEqual(load_reconstruction(path).to_dict(), value)
        other = reconstruct(f, c, b, replace(cfg, chunk_size=701))
        np.testing.assert_array_equal(rec.points_mm, other.points_mm)

    def test_concavity_cannot_be_inferred_from_silhouettes(self):
        f, c, b, cfg = fixture(4)
        original = reconstruct(f, c, b, cfg)
        # Interior appearance changes can model an indentation with the same outline.
        # They supply no geometric constraint to a silhouette estimator.
        for rgb in f.images.values():
            rgb[75:85, 75:85] = 0
        hollow_appearance = reconstruct(f, c, b, cfg)
        self.assertEqual(hollow_appearance.status, 'ok')
        np.testing.assert_array_equal(original.points_mm, hollow_appearance.points_mm)
        self.assertIn('concavities_not_recoverable', hollow_appearance.limitations)

    def test_coverage_drops_for_clustered_views(self):
        f, c, b, cfg = fixture(4)
        # Three repeated viewpoints do not establish two-camera support all around.
        for cid in f.camera_ids:
            c.cameras[cid] = c.cameras['cam0']
            f.images[cid] = f.images['cam0']
        from vision.reconstruction import _coverage
        points = np.array([[-6., -6., 0.], [6., 6., 14.]])
        coverage = _coverage(points, list(c.cameras.values()), 36)
        self.assertLess(coverage, .5)

    def test_sync_boundary_and_belt_plane(self):
        f, c, b, cfg = fixture(4)
        f.exposure_mid_ns['cam0'] = cfg.sync_tolerance_ns
        rec = reconstruct(f, c, b, replace(cfg, bounds_mm=((-10., 10.), (-10., 10.), (0., 19.))))
        self.assertEqual(rec.status, 'ok')
        self.assertGreaterEqual(rec.points_mm[:, 2].min(), 0)

    def test_invalid_observations(self):
        for mode, reason in [('missing', 'MISSING_VIEW'), ('sync', 'SYNC_VIOLATION'),
                             ('time', 'SCHEMA_INVALID'), ('blank', 'SEGMENTATION_FAILED'),
                             ('shape', 'INVALID_IMAGE'), ('dtype', 'INVALID_IMAGE'),
                             ('background', 'INVALID_IMAGE'), ('rotation', 'CALIBRATION_INVALID'),
                             ('rms', 'CALIBRATION_INVALID'), ('run', 'CALIBRATION_INVALID'),
                             ('failed', 'CALIBRATION_INVALID'), ('view', 'MISSING_VIEW')]:
            with self.subTest(mode=mode):
                f, c, b, cfg = fixture(4)
                if mode == 'missing': f.missing = ['cam9']
                if mode == 'view': f.camera_ids = f.camera_ids[:2]
                if mode == 'sync': f.exposure_mid_ns['cam0'] = cfg.sync_tolerance_ns+1
                if mode == 'time': f.exposure_mid_ns['cam0'] = .5
                if mode == 'blank': f.images['cam0'][:] = 0
                if mode == 'shape': f.images['cam0'] = f.images['cam0'][:-1]
                if mode == 'dtype': f.images['cam0'] = f.images['cam0'].astype(float)
                if mode == 'background': del b['cam0']
                if mode == 'rotation': c.cameras['cam0'].T_camera_from_world['R'][0][0] += .1
                if mode == 'rms': c.cameras['cam0'] = replace(c.cameras['cam0'], reprojection_rms_px=2.)
                if mode == 'run': c = replace(c, run_id='another')
                if mode == 'failed': c = replace(c, status='failed')
                rec = reconstruct(f, c, b, cfg)
                self.assertEqual(rec.status, 'failed')
                self.assertEqual(rec.reason_codes, [reason])
                self.assertEqual(rec.points_mm.shape, (0, 3))

    def test_segmentation_clipping_noise_and_low_contrast(self):
        config = ReconstructionConfig()
        bg = np.zeros((30, 30, 3), np.uint8)
        rgb = bg.copy()
        rgb[5:20, 5:20] = 100
        self.assertIsNotNone(segment_silhouette(rgb, bg, config))  # Textureless is valid for outlines.
        rgb[2, 2] = 100
        self.assertIsNone(segment_silhouette(rgb, bg, config))
        rgb = bg.copy()
        rgb[:20, 5:20] = 100
        self.assertIsNone(segment_silhouette(rgb, bg, config))
        rgb = bg+3
        self.assertIsNone(segment_silhouette(rgb, bg, config))

    def test_empty_and_clipped_hull_fail(self):
        f, c, b, cfg = fixture(4)
        for bounds in (((20., 25.), (20., 25.), (0., 14.)),
                       ((-2., 2.), (-2., 2.), (2., 12.))):
            self.assertEqual(reconstruct(f, c, b, replace(cfg, bounds_mm=bounds)).reason_codes,
                             ['RECONSTRUCTION_FAILED'])

    def test_pixel_rounding_depth_and_distortion(self):
        c = CameraCalibration('ok', [5, 5], np.eye(3).tolist(), [0.]*5,
            {'R': np.eye(3).tolist(), 't_mm': [0., 0., 0.]}, 0., 6)
        mask = np.zeros((5, 5), bool)
        mask[0, 1] = True
        points = np.array([[.5, 0, 1], [.499, 0, 1], [-.51, 0, 1], [-.5, 0, -1]])
        np.testing.assert_array_equal(_inside(points, c, mask), [True, False, False, False])
        distorted = replace(c, dist=[.1, .02, .01, -.01, .001])
        p = np.array([[.2, .3, 1.]])
        uv, z = project_points(p, distorted)
        r2 = .13
        radial = 1+.1*r2+.02*r2**2+.001*r2**3
        np.testing.assert_allclose(uv, [[.2*radial+2*.01*.2*.3-.01*(r2+2*.2**2),
                                        .3*radial+.01*(r2+2*.3**2)-2*.01*.2*.3]])
        self.assertEqual(z[0], 1)

    def test_bad_configuration(self):
        for kwargs in ({'voxel_size_mm': 0}, {'voxel_size_mm': float('nan')},
                       {'chunk_size': 0}, {'min_views': 1}, {'max_voxels': 2},
                       {'difference_threshold': 255}, {'bounds_mm': ((0, 0),)*3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ReconstructionConfig(**kwargs)

    @unittest.skipUnless(HAVE_CV2, 'OpenCV required for calibration integration')
    def test_public_only_render_calibrate_reconstruct(self):
        from simulation.generate import generate_run
        from simulation.manifest import PublicRun
        with tempfile.TemporaryDirectory() as tmp:
            root = generate_run(7, Path(tmp)/'run', {'kinds': ['nominal']})
            shutil.rmtree(root/'truth')
            run = PublicRun.open(root/'public')
            cal = calibrate(run)
            self.assertEqual(cal.status, 'ok')
            cell = run.manifest.cells[0]
            images = {cid: run.load_rgb(v['path']) for cid, v in cell['frames'].items()}
            frames = SimpleNamespace(run_id=run.manifest.run_id, trigger_id='trg-000001',
                cell_id=cell['cell_id'], camera_ids=list(images), images=images, image_refs={},
                exposure_mid_ns={cid: 0 for cid in images}, acquired_ns=0, missing=[])
            bg = {cid: run.load_rgb(path) for cid, path in run.manifest.backgrounds.items()}
            rec = reconstruct(frames, cal, bg, ReconstructionConfig())
            self.assertEqual(rec.status, 'ok', rec.reason_codes)
            self.assertGreater(rec.coverage, .7)
            print(f'public-only integration: {len(rec.points_mm)} surface voxels, coverage={rec.coverage:.6f}')


if __name__ == '__main__':
    unittest.main()
