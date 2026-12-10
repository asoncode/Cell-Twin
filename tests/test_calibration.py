"""Calibration tests: exact observations, rendered images, and explicit failures.

Estimation tests need OpenCV-Python and skip cleanly without it (mirroring the
simulation suite's jsonschema skip). Record validation, serialization and board
geometry tests are pure NumPy and always run.
"""
import copy
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from simulation.generate import generate_run
from simulation.manifest import PublicRun, TruthAccessError
from vision.calibration import (
    HAVE_CV2, CalibrationSet, CameraCalibration, board_points, calibrate,
    detect_corners, load_calibration, rectify_stereo, reprojection_rms,
    save_calibration,
)

needs_cv2 = unittest.skipUnless(HAVE_CV2, 'opencv-python not installed')


def make_ok_calibration() -> CalibrationSet:
    """Pure-NumPy ok fixture; usable with or without OpenCV installed."""
    camera = CameraCalibration(
        'ok', [320, 240],
        [[500., 0., 160.], [0., 500., 120.], [0., 0., 1.]], [0.] * 5,
        {'R': np.eye(3).tolist(), 't_mm': [0., 0., 300.]},
        0.2, 6, [], {'cap-000001': 0.2}, {})
    return CalibrationSet('run-7-demo', 'ok', {'cam0': camera},
                          [], 1.0, ['cap-000001'])


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = generate_run(7, Path(cls.tmp.name) / 'run', {'kinds': ['nominal']})
        # Inference must work with truth physically absent.
        shutil.rmtree(cls.root / 'truth')
        cls.public_run = PublicRun.open(cls.root / 'public')
        cls.cal = calibrate(cls.public_run) if HAVE_CV2 else None
        cls.fixture = make_ok_calibration()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_round_trip(self):
        cals = [self.fixture] + ([self.cal] if HAVE_CV2 else [])
        for i, cal in enumerate(cals):
            path = Path(self.tmp.name) / 'derived' / f'calibration-{i}.json'
            save_calibration(cal, path)
            self.assertEqual(load_calibration(path).to_dict(), cal.to_dict())
            self.assertEqual(CalibrationSet.from_dict(cal.to_dict()), cal)
            self.assertEqual(json.loads(path.read_text())['schema_version'], '1.0')

    def test_invalid_loaded_rotation(self):
        value = self.fixture.to_dict()
        value['cameras']['cam0']['T_camera_from_world']['R'][0][0] += .1
        with self.assertRaises(ValueError):
            CalibrationSet.from_dict(value)

    def test_nonfinite_intrinsics(self):
        value = self.fixture.to_dict()
        value['cameras']['cam0']['K'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            CalibrationSet.from_dict(value)

    def test_failed_set_cannot_be_marked_ok(self):
        value = self.fixture.to_dict()
        value['cameras']['cam0']['status'] = 'failed'
        with self.assertRaises(ValueError):
            CalibrationSet.from_dict(value)

    def test_failed_record_invalid_rotation_rejected(self):
        value = self.fixture.to_dict()
        value['status'] = 'failed'
        value['cameras']['cam0']['status'] = 'failed'
        value['cameras']['cam0']['T_camera_from_world']['R'][0][0] += .1
        with self.assertRaises(ValueError):
            CalibrationSet.from_dict(value)

    def test_bad_geometry_and_configuration(self):
        with self.assertRaises(ValueError):
            board_points((9, 6), -1)
        for limit in (0, float('nan')):
            with self.assertRaises(ValueError):
                calibrate(self.public_run, max_reprojection_rms_px=limit)

    @unittest.skipIf(HAVE_CV2, 'needs opencv-python to be absent')
    def test_missing_opencv_raises_clear_error(self):
        with self.assertRaises(ImportError):
            calibrate(self.public_run)
        with self.assertRaises(ImportError):
            detect_corners(np.zeros((240, 320, 3), np.uint8), (9, 6))
        with self.assertRaises(ImportError):
            reprojection_rms(np.zeros((54, 3)), np.zeros((54, 1, 2)),
                             np.zeros(3), np.zeros(3), np.eye(3), np.zeros(5))
        left = self.fixture.cameras['cam0']
        with self.assertRaises(ImportError):
            rectify_stereo(left, left)

    @needs_cv2
    def test_rendered_targets_all_cameras(self):
        self.assertEqual(self.cal.status, 'ok')
        self.assertEqual(len(self.cal.cameras), 4)
        for cam in self.cal.cameras.values():
            self.assertEqual(cam.status, 'ok')
            self.assertGreaterEqual(cam.n_views_used, 4)
            self.assertLess(cam.reprojection_rms_px, .4)
            self.assertEqual(len(cam.per_view_rms_px), cam.n_views_used)
            self.assertEqual(cam.dist, [0.] * 5)
            self.assertEqual(cam.n_views_used + len(cam.rejected_captures), 6)

    @needs_cv2
    def test_rms_limit(self):
        cal = calibrate(self.public_run, max_reprojection_rms_px=.001)
        self.assertEqual(cal.status, 'failed')
        self.assertIn('REPROJECTION_TOO_HIGH', cal.cameras['cam0'].reason_codes)

    @needs_cv2
    def test_blank_images_fail(self):
        with patch.object(PublicRun, 'load_rgb', return_value=np.zeros((240, 320, 3), np.uint8)):
            cal = calibrate(self.public_run)
        self.assertEqual(cal.status, 'failed')
        for cam in cal.cameras.values():
            self.assertIn('REFERENCE_NOT_DETECTED', cam.reason_codes)
            self.assertEqual(cam.n_views_used, 0)
            self.assertIsNone(cam.K)

    @needs_cv2
    def test_bad_image_size(self):
        with patch.object(PublicRun, 'load_rgb', return_value=np.zeros((10, 10, 3), np.uint8)):
            cal = calibrate(self.public_run)
        self.assertEqual(cal.status, 'failed')
        self.assertEqual(set(cal.cameras['cam0'].rejected_captures.values()), {'IMAGE_INVALID'})

    @needs_cv2
    def test_missing_image(self):
        with patch.object(PublicRun, 'load_rgb', side_effect=FileNotFoundError('missing')):
            self.assertEqual(calibrate(self.public_run).status, 'failed')

    @needs_cv2
    def test_one_failed_camera_fails_set(self):
        original = PublicRun.load_rgb
        def load(run, path):
            if path.endswith('/cam0.png'):
                raise FileNotFoundError(path)
            return original(run, path)
        with patch.object(PublicRun, 'load_rgb', load):
            cal = calibrate(self.public_run)
        self.assertEqual(cal.status, 'failed')
        self.assertEqual(cal.cameras['cam0'].status, 'failed')
        self.assertEqual(cal.cameras['cam1'].status, 'ok')
        self.assertEqual(CalibrationSet.from_dict(cal.to_dict()), cal)

    @needs_cv2
    def test_rectification_q_uses_mm(self):
        left = CameraCalibration('ok', [320, 240],
            [[500., 0, 160], [0, 500., 120], [0, 0, 1.]], [0.] * 5,
            {'R': np.eye(3).tolist(), 't_mm': [0., 0., 0.]}, 0., 6)
        right = replace(left, T_camera_from_world={'R': np.eye(3).tolist(), 't_mm': [-70., 0., 0.]})
        rect = rectify_stereo(left, right)
        p = rect['P1']
        u, v = p[0, 2], p[1, 2]
        disparity = p[0, 0] * 70. / 500.
        homogeneous = rect['Q'] @ [u, v, disparity, 1.]
        np.testing.assert_allclose(homogeneous[:3] / homogeneous[3], [0., 0., 500.], atol=1e-8)

    @needs_cv2
    def test_truth_escape_is_not_swallowed(self):
        with patch.object(PublicRun, 'load_rgb', side_effect=TruthAccessError('escape')):
            with self.assertRaises(TruthAccessError):
                calibrate(self.public_run)

    @needs_cv2
    def test_insufficient_views(self):
        manifest = replace(self.public_run.manifest, calibration_captures=self.public_run.manifest.calibration_captures[:1])
        cal = calibrate(replace(self.public_run, manifest=manifest))
        self.assertIn('INSUFFICIENT_VIEWS', cal.cameras['cam0'].reason_codes)

    @needs_cv2
    def test_reference_count(self):
        for references in (0, 2):
            captures = copy.deepcopy(list(self.public_run.manifest.calibration_captures))
            fixture = captures[0].pop('T_world_from_board')
            for c in captures[:references]:
                c['T_world_from_board'] = fixture
            manifest = replace(self.public_run.manifest, calibration_captures=tuple(captures))
            self.assertEqual(calibrate(replace(self.public_run, manifest=manifest)).status, 'failed')

    @needs_cv2
    def test_duplicate_views_fail(self):
        image = self.public_run.load_rgb(self.public_run.manifest.calibration_captures[0]['images']['cam0'])
        with patch.object(PublicRun, 'load_rgb', return_value=image):
            cal = calibrate(self.public_run)
        self.assertIn('DEGENERATE_VIEWS', cal.cameras['cam0'].reason_codes)

    @needs_cv2
    def test_bad_board_config_fails(self):
        manifest = replace(self.public_run.manifest, board={**self.public_run.manifest.board, 'square_size_mm': -1})
        self.assertEqual(calibrate(replace(self.public_run, manifest=manifest)).status, 'failed')

    @needs_cv2
    def test_corner_order_matches_fixture_all_cameras(self):
        # Evaluation-only expected projections; estimator does not import the rig.
        from simulation.rig import build_rig
        fixture = self.public_run.manifest.calibration_captures[0]
        points = board_points((9, 6), 10.)
        pose = fixture['T_world_from_board']
        world = points @ np.array(pose['R']).T + pose['t_mm']
        for camera in build_rig((320, 240)):
            observed = detect_corners(self.public_run.load_rgb(fixture['images'][camera.camera_id]), (9, 6))
            self.assertIsNotNone(observed)
            projected, _ = camera.project(world)
            np.testing.assert_allclose(observed.reshape(-1, 2), projected, atol=.7)

    @needs_cv2
    def test_rotated_image_preserves_corner_identity(self):
        image = self.public_run.load_rgb(self.public_run.manifest.calibration_captures[0]['images']['cam0'])
        original = detect_corners(image, (9, 6)).reshape(-1, 2)
        rotated = detect_corners(np.ascontiguousarray(image[::-1, ::-1]), (9, 6)).reshape(-1, 2)
        np.testing.assert_allclose(rotated, [319, 239] - original, atol=.25)

    @needs_cv2
    def test_exact_observations_recover_parameters_and_world_transform(self):
        # Independent observations bypass only detection, exercising the full fit.
        points = board_points((9, 6), 10.)
        k = np.array([[800., 0, 319.5], [0, 810., 239.5], [0, 0, 1.]])
        distortion = np.array([.03, -.02, .001, -.001, .005])
        observations, captures = [], []
        reference_rv = np.array([.2, -.15, .1])
        reference_t = np.array([-35., -20., 450.])
        rng = np.random.default_rng(5)
        for i in range(16):
            rv = reference_rv if i == 0 else rng.uniform(-.5, .5, 3)
            tv = reference_t if i == 0 else np.array([rng.uniform(-80, 0), rng.uniform(-60, 0), rng.uniform(320, 600)])
            observations.append(cv2.projectPoints(points, rv, tv, k, distortion)[0])
            captures.append({'capture_id': f'cap-{i:06d}', 'images': {'cam0': f'{i}.png'}})
        fixture = {'R': [[1., 0, 0], [0, -1., 0], [0, 0, -1.]], 't_mm': [-40., 25., 0.]}
        captures[0]['T_world_from_board'] = fixture
        manifest = replace(self.public_run.manifest, cameras=({'camera_id': 'cam0', 'image_size_px': [640, 480]},),
                           calibration_captures=tuple(captures))
        with patch.object(PublicRun, 'load_rgb', return_value=np.zeros((480, 640, 3), np.uint8)), \
                patch('vision.calibration.detect_corners', side_effect=observations):
            cal = calibrate(replace(self.public_run, manifest=manifest), estimate_distortion=True)
        self.assertEqual(cal.status, 'ok')
        c = cal.cameras['cam0']
        np.testing.assert_allclose(c.K, k, atol=.01)
        np.testing.assert_allclose(c.dist, distortion, atol=.002)
        expected_r = cv2.Rodrigues(reference_rv)[0] @ np.array(fixture['R']).T
        expected_t = reference_t - expected_r @ fixture['t_mm']
        np.testing.assert_allclose(c.T_camera_from_world['R'], expected_r, atol=1e-5)
        np.testing.assert_allclose(c.T_camera_from_world['t_mm'], expected_t, atol=.01)

    @needs_cv2
    def test_rms_is_euclidean_per_corner(self):
        points = board_points((9, 6), 10.)
        k = np.array([[500., 0, 160], [0, 500., 120], [0, 0, 1.]])
        rv, tv, dist = np.zeros(3), np.array([0., 0, 500]), np.zeros(5)
        projected = cv2.projectPoints(points, rv, tv, k, dist)[0]
        self.assertAlmostEqual(reprojection_rms(points, projected + [3., 4.], rv, tv, k, dist), 5.)

    @needs_cv2
    def test_rectification_epipolar_alignment(self):
        k = [[500., 0, 160], [0, 500., 120], [0, 0, 1.]]
        def camera(rv, tv):
            return CameraCalibration('ok', [320, 240], k, [0.] * 5,
                {'R': cv2.Rodrigues(rv)[0].tolist(), 't_mm': tv.tolist()}, 0., 6)
        left = camera(np.zeros(3), np.zeros(3))
        right = camera(np.array([.01, .03, -.01]), np.array([-70., 1., 0.]))
        rect = rectify_stereo(left, right)
        world = np.array([[0., 0., 400.], [30., 20., 500.], [-20., 40., 600.]])
        coords = []
        for c, rkey, pkey in ((left, 'R1', 'P1'), (right, 'R2', 'P2')):
            uv = cv2.projectPoints(world, cv2.Rodrigues(np.array(c.T_camera_from_world['R']))[0],
                np.array(c.T_camera_from_world['t_mm']), np.array(k), np.zeros(5))[0]
            coords.append(cv2.undistortPoints(uv, np.array(k), np.zeros(5), R=rect[rkey], P=rect[pkey]))
        np.testing.assert_allclose(coords[0][:, 0, 1], coords[1][:, 0, 1], atol=1e-8)
        self.assertEqual(rect['map1x'].shape, (240, 320))
        with self.assertRaises(ValueError):
            rectify_stereo(left, left)
        with self.assertRaises(ValueError):
            rectify_stereo(left, replace(right, status='failed'))


if __name__ == '__main__':
    unittest.main()
