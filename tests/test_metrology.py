"""Metrology tests on analytic fixtures; expected values are test-side only."""
import json
import unittest
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch

import numpy as np

from celltwin.metrology import (Criterion, Decision, Measurement, inspect, inspect_detailed,
                                OVALITY_CRITERION)
from vision import metrology as M
from vision.calibration import CalibrationSet, CameraCalibration
from vision.reconstruction import Reconstruction

# Tilted inspection rig (world mm, OpenCV convention): 4 cameras looking down
# at the cell from 33 degrees below horizontal. Portrait 768x1024 keeps the
# 80 mm cell in frame at ~0.15 mm/px.
RIG_SIZE = (768, 1024)
RIG_FOCAL = 2300.0
RIG_RADIUS = 280.0
RIG_HEIGHT = 220.0
RIG_LOOK_AT = (0.0, 0.0, 35.0)
RIG_AZIMUTHS = (45.0, 135.0, 225.0, 315.0)


def _rig_pose(azimuth_deg):
    center = np.array([RIG_RADIUS * np.cos(np.deg2rad(azimuth_deg)),
                       RIG_RADIUS * np.sin(np.deg2rad(azimuth_deg)), RIG_HEIGHT])
    forward = np.asarray(RIG_LOOK_AT, float) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward))  # camera-from-world rows
    return center, rotation


def make_cameras(rms=0.1, dist=None):
    """Valid calibration records for the tilted rig (mm, px)."""
    width, height = RIG_SIZE
    dist = [0.0] * 5 if dist is None else list(dist)
    cameras = {}
    for i, azimuth in enumerate(RIG_AZIMUTHS):
        center, rotation = _rig_pose(azimuth)
        cameras[f'cam{i}'] = CameraCalibration(
            'ok', [width, height],
            [[RIG_FOCAL, 0.0, (width - 1) / 2], [0.0, RIG_FOCAL, (height - 1) / 2],
             [0.0, 0.0, 1.0]], dist,
            {'R': rotation.tolist(), 't_mm': (-rotation @ center).tolist()}, rms, 6)
    return cameras


def make_cal(rms=0.1, dist=None):
    return CalibrationSet('run-test', 'ok', make_cameras(rms, dist))


def _render_camera(camera, diameter, height, ovality, bulge, tilt_deg, dist):
    """Ray-cast one analytic silhouette (bool mask); belt occlusion omitted.

    Test-only renderer with center-sampled pixels: a pixel is foreground when
    its center ray hits the cell. Rows are chunked to bound peak memory.
    """
    width, height_px = RIG_SIZE
    semi_a = diameter / 2 + ovality / 4
    semi_b = diameter / 2 - ovality / 4
    angle = np.deg2rad(tilt_deg)
    tilt = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0],
                     [-np.sin(angle), 0.0, np.cos(angle)]])
    rotation = np.ascontiguousarray(np.asarray(camera['R'], float))
    center = np.asarray(camera['t_mm'], float)
    center = -rotation.T @ center
    dist = tuple(dist)
    mask = np.zeros((height_px, width), bool)
    for v0 in range(0, height_px, 64):
        v1 = min(v0 + 64, height_px)
        uu, vv = np.meshgrid(np.arange(width), np.arange(v0, v1))
        xd = (uu - (width - 1) / 2) / RIG_FOCAL
        yd = (vv - (height_px - 1) / 2) / RIG_FOCAL
        xu, yu = M._undistort_normalized(xd.ravel(), yd.ravel(), list(dist))
        rays = np.column_stack((xu, yu, np.ones_like(xu))) @ rotation
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        origins = np.broadcast_to(center, rays.shape).copy()
        origins, rays = origins @ tilt.T, rays @ tilt.T
        wall = np.zeros(len(rays), bool)
        wall_t = np.full(len(rays), np.inf)
        z_guess = np.full(len(rays), height / 2)
        for _ in range(4 if bulge is not None else 1):
            if bulge is not None:
                amp, z0, w = bulge
                bump = amp * np.exp(-(((z_guess - z0) / w) ** 2))
            else:
                bump = 0.0
            aa, bb = semi_a + bump, semi_b + bump
            quad_a = (rays[:, 0] / aa) ** 2 + (rays[:, 1] / bb) ** 2
            quad_b = 2 * (origins[:, 0] * rays[:, 0] / aa ** 2
                          + origins[:, 1] * rays[:, 1] / bb ** 2)
            quad_c = (origins[:, 0] / aa) ** 2 + (origins[:, 1] / bb) ** 2 - 1
            disc = quad_b ** 2 - 4 * quad_a * quad_c
            arrival = (-quad_b - np.sqrt(np.maximum(disc, 0))) / (2 * quad_a)
            arrival_z = origins[:, 2] + arrival * rays[:, 2]
            wall = ((disc >= 0) & (arrival > 0) & (arrival_z >= 0) & (arrival_z <= height))
            wall_t = np.where(wall, arrival, np.inf)
            z_guess = np.where(wall, arrival_z, z_guess)
        hit, best = wall.copy(), wall_t.copy()
        with np.errstate(divide='ignore', invalid='ignore'):
            cap_t = [(0 - origins[:, 2]) / rays[:, 2], (height - origins[:, 2]) / rays[:, 2]]
        for arrival in cap_t:
            x = origins[:, 0] + arrival * rays[:, 0]
            y = origins[:, 1] + arrival * rays[:, 1]
            cap = ((arrival > 0) & ((x / semi_a) ** 2 + (y / semi_b) ** 2 <= 1)
                   & (arrival < best))
            best = np.where(cap, arrival, best)
            hit |= cap
        mask[v0:v1] = hit.reshape(v1 - v0, width)
    return mask


@lru_cache(maxsize=32)
def _cached_masks(diameter, height, ovality, bulge, tilt_deg, dist):
    cameras = make_cameras()
    return {cid: _render_camera({'R': c.T_camera_from_world['R'],
                                 't_mm': c.T_camera_from_world['t_mm']},
                                diameter, height, ovality, bulge, tilt_deg, dist)
            for cid, c in cameras.items()}


def render_masks(diameter=46.0, height=80.0, ovality=0.0, bulge=None, tilt_deg=0.0, dist=None):
    """Render consistent silhouettes for the tilted rig (shared cache).

    Callers must copy before corrupting: the cache returns shared arrays.
    """
    key = (bulge if bulge is None else tuple(bulge), tuple([0.0] * 5 if dist is None else dist))
    return _cached_masks(diameter, height, ovality, key[0], tilt_deg, key[1])


def cylinder_points(diameter=46.0, height=80.0, voxel=0.05, n_lateral=3000, n_cap=800,
                    ovality=0.0, bulge=None, tilt_deg=0.0, noise=0.01, seed=0):
    """Mimic hull surface voxel centers: wall rings plus extreme cap rows (mm).

    bulge is (amplitude_mm, z0_mm, width_mm) or None. tilt_deg rotates the body
    about the bottom center and reseats it on the belt with a clipped bottom row.
    """
    rng = np.random.default_rng(seed)
    radius = diameter / 2
    theta = rng.uniform(-np.pi, np.pi, n_lateral)
    z = rng.uniform(voxel, height - voxel, n_lateral)
    semi_a, semi_b = radius + ovality / 4, radius - ovality / 4
    radial = semi_a * semi_b / np.sqrt((semi_b * np.cos(theta)) ** 2 + (semi_a * np.sin(theta)) ** 2)
    if bulge is not None:
        amp, z0, width = bulge
        radial = radial + amp * np.exp(-(((z - z0) / width) ** 2))
    lateral = np.column_stack((radial * np.cos(theta), radial * np.sin(theta), z))
    cap_theta = rng.uniform(-np.pi, np.pi, n_cap)
    cap_radial = radius * np.sqrt(rng.uniform(0, 1, n_cap))
    top = np.column_stack((cap_radial * np.cos(cap_theta), cap_radial * np.sin(cap_theta),
                           np.full(n_cap, height - voxel / 2)))
    bottom = np.column_stack((cap_radial * np.cos(cap_theta), cap_radial * np.sin(cap_theta),
                              np.full(n_cap, voxel / 2)))
    points = np.vstack((lateral, top, bottom)) + rng.normal(0, noise, (2 * n_cap + n_lateral, 3))
    if tilt_deg:
        angle = np.deg2rad(tilt_deg)
        rot = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0],
                        [-np.sin(angle), 0.0, np.cos(angle)]])
        points = points @ rot.T
        points[:, 2] += voxel / 2 - points[:, 2].min()
        belt = np.column_stack((cap_radial * np.cos(cap_theta), cap_radial * np.sin(cap_theta),
                                np.full(n_cap, voxel / 2)))
        points = np.vstack((points, belt))
    # Snap to voxel centers, as carved occupancy would report them.
    return np.floor(points / voxel) * voxel + voxel / 2


def make_rec(points, voxel=0.05, coverage=0.95, masks=None, status='ok', reasons=(),
             camera_ids=('cam0', 'cam1', 'cam2', 'cam3')):
    return Reconstruction(
        run_id='run-test', trigger_id='trg-000001', cell_id='cell-000001', status=status,
        reason_codes=list(reasons), camera_ids_used=list(camera_ids),
        points_mm=np.asarray(points, dtype=np.float64), voxel_size_mm=voxel,
        silhouettes={} if masks is None else dict(masks), coverage=coverage)


def CRITERIA_46_80():
    return {'diameter_mm': Criterion(46.0, 0.15), 'height_mm': Criterion(80.0, 0.15)}


def NOMINAL():
    return make_rec(cylinder_points(), masks=render_masks())


class NominalAccuracyTests(unittest.TestCase):
    def test_nominal_pass(self):
        result = M.measure(NOMINAL(), make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertEqual(result.reason_codes, [])
        self.assertAlmostEqual(result.diameter_mm, 46.0, delta=0.06)
        self.assertAlmostEqual(result.height_mm, 80.0, delta=0.06)
        self.assertLess(result.ovality_mm, 0.04)
        per = result.per_quantity_uncertainty_mm
        self.assertLess(per['diameter_mm'], 0.15)
        self.assertLess(per['height_mm'], 0.15)
        self.assertEqual(result.uncertainty_mm, max(per.values()))
        # Uncertainty covers the observed error on every quantity.
        self.assertLessEqual(abs(result.diameter_mm - 46.0), per['diameter_mm'])
        self.assertLessEqual(abs(result.height_mm - 80.0), per['height_mm'])
        self.assertLessEqual(result.ovality_mm, per['ovality_mm'])
        self.assertEqual(result.coverage, 0.95)
        rotation = np.asarray(result.T_world_from_cell_est['R'])
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=6)
        self.assertLess(float(np.linalg.norm(rotation.T @ rotation - np.eye(3))), 1e-6)
        np.testing.assert_allclose(result.T_world_from_cell_est['t_mm'], [0, 0, 0], atol=0.1)
        dent, bulge = result.features
        self.assertEqual((dent.name, dent.value, dent.observable, dent.reason_codes),
                         ('dent_depth_mm', None, False, ['NOT_OBSERVABLE']))
        self.assertTrue(bulge.observable)
        self.assertLess(bulge.value, 0.12)
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual((decision, codes), (Decision.PASS, []))
        decision, codes = inspect_detailed(result, {**CRITERIA_46_80(), **OVALITY_CRITERION})
        self.assertEqual((decision, codes), (Decision.PASS, []))
        print(f'nominal: diameter={result.diameter_mm:.6f} height={result.height_mm:.6f} '
              f'ovality={result.ovality_mm:.6f} U={result.uncertainty_mm:.6f} '
              f'bulge={bulge.value:.6f}')

    def test_measure_does_not_mutate_inputs(self):
        points = cylinder_points()
        masks = {cid: mask.copy() for cid, mask in render_masks().items()}
        rec, cal = make_rec(points, masks=masks), make_cal()
        before = (points.copy(), {cid: mask.copy() for cid, mask in masks.items()},
                  cal.to_dict())
        M.measure(rec, cal)
        np.testing.assert_array_equal(points, before[0])
        for cid, mask in masks.items():
            np.testing.assert_array_equal(mask, before[1][cid])
        self.assertEqual(cal.to_dict(), before[2])

    def test_determinism(self):
        first = M.measure(NOMINAL(), make_cal())
        second = M.measure(NOMINAL(), make_cal())
        self.assertEqual(first.to_dict(), second.to_dict())


class DefectTests(unittest.TestCase):
    def test_diameter_defect_fails(self):
        rec = make_rec(cylinder_points(diameter=46.30), masks=render_masks(diameter=46.30))
        result = M.measure(rec, make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 46.30, delta=0.06)
        self.assertLessEqual(abs(result.diameter_mm - 46.30),
                             result.per_quantity_uncertainty_mm['diameter_mm'])
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual(decision, Decision.FAIL)
        self.assertEqual(codes, [])

    def test_height_defect_fails(self):
        rec = make_rec(cylinder_points(height=79.75), masks=render_masks(height=79.75))
        result = M.measure(rec, make_cal())
        self.assertAlmostEqual(result.height_mm, 79.75, delta=0.06)
        self.assertLessEqual(abs(result.height_mm - 79.75),
                             result.per_quantity_uncertainty_mm['height_mm'])
        decision, _ = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual(decision, Decision.FAIL)

    def test_ovality_estimate_and_fail(self):
        rec = make_rec(cylinder_points(ovality=0.30), masks=render_masks(ovality=0.30))
        result = M.measure(rec, make_cal())
        self.assertAlmostEqual(result.ovality_mm, 0.30, delta=0.08)
        self.assertLessEqual(abs(result.ovality_mm - 0.30),
                             result.per_quantity_uncertainty_mm['ovality_mm'])
        decision, _ = inspect_detailed(result, {**CRITERIA_46_80(), **OVALITY_CRITERION})
        self.assertEqual(decision, Decision.FAIL)
        print(f'ovality 0.30: estimate={result.ovality_mm:.6f} '
              f'U={result.per_quantity_uncertainty_mm["ovality_mm"]:.6f}')

    def test_small_ovality_straddles(self):
        rec = make_rec(cylinder_points(ovality=0.20), masks=render_masks(ovality=0.20))
        result = M.measure(rec, make_cal())
        decision, codes = inspect_detailed(result, {**CRITERIA_46_80(), **OVALITY_CRITERION})
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('UNCERTAIN', codes)

    def test_bulge_observable(self):
        rec = make_rec(cylinder_points(bulge=(0.35, 45.0, 12.0)),
                       masks=render_masks(bulge=(0.35, 45.0, 12.0)))
        result = M.measure(rec, make_cal())
        bulge = next(f for f in result.features if f.name == 'bulge_max_mm')
        self.assertTrue(bulge.observable)
        self.assertAlmostEqual(bulge.value, 0.35, delta=0.15)
        self.assertGreater(bulge.uncertainty_mm, 0)
        big = make_rec(cylinder_points(bulge=(1.0, 45.0, 12.0)),
                       masks=render_masks(bulge=(1.0, 45.0, 12.0)))
        decision, _ = inspect_detailed(M.measure(big, make_cal()),
                                       {'bulge_max_mm': Criterion(0.0, 0.15)})
        self.assertEqual(decision, Decision.FAIL)
        print(f'bulge 0.35: estimate={bulge.value:.6f} U={bulge.uncertainty_mm:.6f}')

    def test_distorted_cameras(self):
        dist = (0.05, -0.01, 0.002, -0.001, 0.001)
        rec = make_rec(cylinder_points(), masks=render_masks(dist=dist))
        result = M.measure(rec, make_cal(dist=dist))
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 46.0, delta=0.08)
        self.assertLessEqual(abs(result.diameter_mm - 46.0),
                             result.per_quantity_uncertainty_mm['diameter_mm'])

    def test_undistort_round_trip(self):
        rng = np.random.default_rng(9)
        dist = [0.05, -0.01, 0.002, -0.001, 0.001]
        xu = rng.uniform(-0.5, 0.5, 200)
        yu = rng.uniform(-0.5, 0.5, 200)
        k1, k2, p1, p2, k3 = dist
        r2 = xu * xu + yu * yu
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = xu * radial + 2 * p1 * xu * yu + p2 * (r2 + 2 * xu * xu)
        yd = yu * radial + p1 * (r2 + 2 * yu * yu) + 2 * p2 * xu * yu
        xi, yi = M._undistort_normalized(xd, yd, dist)
        np.testing.assert_allclose(np.column_stack((xi, yi)),
                                   np.column_stack((xu, yu)), atol=1e-9)


class UncertaintyTests(unittest.TestCase):
    def test_coarse_voxels_stay_inconclusive(self):
        fine = M.measure(make_rec(cylinder_points(voxel=0.05), voxel=0.05,
                                  masks=render_masks()), make_cal())
        coarse = M.measure(make_rec(cylinder_points(voxel=0.5), voxel=0.5,
                                    masks=render_masks()), make_cal())
        self.assertEqual(coarse.status, 'ok')
        # Height rides on voxel layers, so coarse voxels stay honest and wide ...
        self.assertGreaterEqual(coarse.per_quantity_uncertainty_mm['height_mm'], 0.25)
        self.assertGreater(coarse.per_quantity_uncertainty_mm['height_mm'],
                           fine.per_quantity_uncertainty_mm['height_mm'])
        # ... while the ray diameter is unaffected by voxel size.
        self.assertAlmostEqual(coarse.per_quantity_uncertainty_mm['diameter_mm'],
                               fine.per_quantity_uncertainty_mm['diameter_mm'], delta=0.03)
        decision, codes = inspect_detailed(coarse, CRITERIA_46_80())
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('UNCERTAIN', codes)
        print(f'voxel 0.5: U={coarse.uncertainty_mm:.6f}; voxel 0.05: U={fine.uncertainty_mm:.6f}')

    def test_calibration_rms_inflates_uncertainty(self):
        rec = NOMINAL()
        sharp = M.measure(rec, make_cal(rms=0.1))
        blurry = M.measure(rec, make_cal(rms=0.9))
        self.assertGreater(blurry.uncertainty_mm, sharp.uncertainty_mm)

    def test_uncertainty_never_zero(self):
        rec = make_rec(cylinder_points(noise=0.0), masks=render_masks())
        result = M.measure(rec, make_cal(rms=0.0))
        self.assertGreater(result.uncertainty_mm, 0)


class ObservabilityTests(unittest.TestCase):
    def test_low_coverage_nulls_local_features(self):
        result = M.measure(make_rec(cylinder_points(), coverage=0.5, masks=render_masks()),
                           make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertIsNotNone(result.diameter_mm)
        self.assertIsNone(result.ovality_mm)
        self.assertIn('NOT_OBSERVABLE', result.reason_codes)
        self.assertIn('LOW_COVERAGE', result.reason_codes)
        bulge = next(f for f in result.features if f.name == 'bulge_max_mm')
        self.assertEqual((bulge.value, bulge.observable, bulge.reason_codes),
                         (None, False, ['NOT_OBSERVABLE']))
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual((decision, codes), (Decision.INCONCLUSIVE, ['LOW_COVERAGE']))

    def test_low_coverage_masks_fail(self):
        rec = make_rec(cylinder_points(diameter=47.0), coverage=0.5,
                       masks=render_masks(diameter=47.0))
        result = M.measure(rec, make_cal())
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('LOW_COVERAGE', codes)

    def test_sparse_points_null_ovality(self):
        points = cylinder_points(n_lateral=40)
        result = M.measure(make_rec(points, masks=render_masks()), make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertIsNone(result.ovality_mm)
        self.assertIn('NOT_OBSERVABLE', result.reason_codes)

    def test_dent_criterion_never_passes(self):
        result = M.measure(NOMINAL(), make_cal())
        decision, codes = inspect_detailed(result, {'dent_depth_mm': Criterion(0.0, 0.15)})
        self.assertEqual((decision, codes), (Decision.INCONCLUSIVE, ['NOT_OBSERVABLE']))


class InvalidInputTests(unittest.TestCase):
    def test_failed_reconstruction_propagates(self):
        rec = make_rec(np.empty((0, 3)), status='failed', reasons=['SEGMENTATION_FAILED'])
        result = M.measure(rec, make_cal())
        self.assertEqual((result.status, result.reason_codes), ('failed', ['SEGMENTATION_FAILED']))
        self.assertIsNone(result.diameter_mm)
        self.assertFalse(any(f.observable for f in result.features))
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual((decision, codes), (Decision.INCONCLUSIVE, ['SEGMENTATION_FAILED']))

    def test_calibration_problems(self):
        rec = NOMINAL()
        bad_rotation = make_cal()
        bad_rotation.cameras['cam0'].T_camera_from_world['R'][0][0] += 0.1
        cases = [
            ('run mismatch', replace(make_cal(), run_id='run-other'), 'CALIBRATION_INVALID'),
            ('bad rotation', bad_rotation, 'CALIBRATION_INVALID'),
            ('high rms', make_cal(rms=2.0), 'CALIBRATION_INVALID'),
            ('failed set', replace(make_cal(), status='failed'), 'CALIBRATION_INVALID'),
        ]
        for label, cal, code in cases:
            with self.subTest(label=label):
                result = M.measure(rec, cal)
                self.assertEqual((result.status, result.reason_codes), ('failed', [code]))
        per_view = replace(make_cal().cameras['cam0'], per_view_rms_px={'cap-000001': 2.0})
        cal = replace(make_cal(), cameras={**make_cal().cameras, 'cam0': per_view})
        self.assertEqual(M.measure(rec, cal).reason_codes, ['CALIBRATION_INVALID'])
        rec_missing = replace(rec, camera_ids_used=['cam0', 'cam9'])
        self.assertEqual(M.measure(rec_missing, make_cal()).reason_codes, ['CALIBRATION_INVALID'])

    def test_malformed_records(self):
        base = NOMINAL()
        twins = {
            'non-finite points': (replace(base, points_mm=np.full((20, 3), np.nan)), 'NON_FINITE'),
            'non-finite coverage': (replace(base, coverage=float('nan')), 'NON_FINITE'),
            'empty points': (replace(base, points_mm=np.empty((0, 3))), 'FIT_FAILED'),
            'null voxel': (replace(base, voxel_size_mm=None), 'SCHEMA_INVALID'),
            'zero voxel': (replace(base, voxel_size_mm=0.0), 'SCHEMA_INVALID'),
            'bad coverage': (replace(base, coverage=1.5), 'SCHEMA_INVALID'),
            'bad camera id': (replace(base, camera_ids_used=['camX', 'cam0']), 'SCHEMA_INVALID'),
            'duplicate cameras': (replace(base, camera_ids_used=['cam0', 'cam0']), 'SCHEMA_INVALID'),
            'one camera': (replace(base, camera_ids_used=['cam0']), 'SCHEMA_INVALID'),
            'no cameras': (replace(base, camera_ids_used=[]), 'SCHEMA_INVALID'),
            'bad version': (replace(base, schema_version='2.0'), 'SCHEMA_INVALID'),
            'missing masks': (replace(base, silhouettes={}), 'SCHEMA_INVALID'),
        }
        for label, (rec, code) in twins.items():
            with self.subTest(label=label):
                result = M.measure(rec, make_cal())
                self.assertEqual((result.status, result.reason_codes), ('failed', [code]))

    def test_malformed_masks(self):
        base = NOMINAL()
        width, height = RIG_SIZE
        border = {cid: mask.copy() for cid, mask in render_masks().items()}
        border['cam0'][0, :] = True
        variants = {
            'wrong shape': ({cid: np.zeros((10, 10), bool) for cid in base.camera_ids_used},),
            'wrong dtype': ({cid: np.zeros((height, width), np.uint8)
                             for cid in base.camera_ids_used},),
            'border touch': (border,),
            'missing camera': ({cid: mask for cid, mask in render_masks().items()
                                if cid != 'cam3'},),
        }
        for label, (masks,) in variants.items():
            with self.subTest(label=label):
                result = M.measure(replace(base, silhouettes=masks), make_cal())
                self.assertEqual((result.status, result.reason_codes), ('failed', ['SCHEMA_INVALID']))

    def test_degenerate_masks_fail_fit(self):
        base = NOMINAL()
        width, height = RIG_SIZE
        tiny = np.zeros((height, width), bool)
        tiny[500:503, 300:310] = True  # 3 foreground rows: too few edge rays
        masks = dict(render_masks())
        masks['cam1'] = tiny
        result = M.measure(replace(base, silhouettes=masks), make_cal())
        self.assertEqual((result.status, result.reason_codes), ('failed', ['FIT_FAILED']))

    def test_failed_record_shape(self):
        result = M.measure(make_rec(np.empty((0, 3)), masks=render_masks()), make_cal())
        self.assertEqual(result.coverage, 0.95)
        self.assertEqual(result.T_world_from_cell_est['t_mm'], [0.0, 0.0, 0.0])
        restored = M.MeasurementResult.from_dict(json.loads(json.dumps(result.to_dict())))
        self.assertEqual(restored.to_dict(), result.to_dict())

    def test_wrong_argument_types_raise(self):
        rec, cal = NOMINAL(), make_cal()
        with self.assertRaises(TypeError):
            M.measure('rec', cal)
        with self.assertRaises(TypeError):
            M.measure(rec, 'cal')
        with self.assertRaises(TypeError):
            M.measure(rec, cal, 'config')

    def test_bad_configurations_raise(self):
        for kwargs in ({'min_points': 0}, {'min_lateral_points': -1}, {'huber_delta_mm': 0},
                       {'huber_delta_mm': float('nan')}, {'max_iterations': 0},
                       {'band_margin_fraction': 0.5}, {'max_outlier_fraction': 1.0},
                       {'min_coverage': 2.0}, {'max_tilt_deg': -1}, {'max_bottom_gap_mm': -1},
                       {'min_ovality_bins': 37}, {'min_points': True},
                       {'min_ray_cameras': 1}, {'ray_consistency_fraction': 0.0},
                       {'ray_consistency_fraction': 1.0}, {'min_ray_count': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                M.MetrologyConfig(**kwargs)


class FitGateTests(unittest.TestCase):
    def test_excess_tilt_fails(self):
        rec = make_rec(cylinder_points(tilt_deg=6.0), masks=render_masks(tilt_deg=6.0))
        result = M.measure(rec, make_cal())
        self.assertEqual((result.status, result.reason_codes), ('failed', ['FIT_FAILED']))

    def test_small_tilt_passes(self):
        rec = make_rec(cylinder_points(tilt_deg=2.0), masks=render_masks(tilt_deg=2.0))
        result = M.measure(rec, make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 46.0, delta=0.15)
        rotation = np.asarray(result.T_world_from_cell_est['R'])
        tilt_est = float(np.rad2deg(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))))
        self.assertAlmostEqual(tilt_est, 2.0, delta=0.5)
        # Belt-referenced height reads tall on tilted cells, covered by U.
        self.assertLess(abs(result.height_mm - 80.0), 1.2)
        self.assertLessEqual(abs(result.height_mm - 80.0),
                             result.per_quantity_uncertainty_mm['height_mm'])

    def test_tilt_gate_respects_config(self):
        rec = make_rec(cylinder_points(tilt_deg=5.0), masks=render_masks(tilt_deg=5.0))
        self.assertEqual(M.measure(rec, make_cal(), M.MetrologyConfig(max_tilt_deg=4.0)).status,
                         'failed')
        self.assertEqual(M.measure(rec, make_cal(), M.MetrologyConfig(max_tilt_deg=6.0)).status,
                         'ok')

    def test_robust_to_some_outliers(self):
        rng = np.random.default_rng(3)
        points = cylinder_points()
        n_out = len(points) // 10
        points[:n_out, :2] = rng.uniform(-40, 40, (n_out, 2))
        result = M.measure(make_rec(points, masks=render_masks()), make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 46.0, delta=0.15)

    def test_outlier_flood_fails(self):
        rng = np.random.default_rng(4)
        points = cylinder_points()
        n_out = len(points) // 2
        points[:n_out, :2] = rng.uniform(-40, 40, (n_out, 2))
        masks = {cid: mask.copy() for cid, mask in render_masks().items()}
        for mask in masks.values():  # consistent garbage: flood the silhouettes too
            mask[:] = rng.uniform(size=mask.shape) < 0.5
            mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False
        result = M.measure(make_rec(points, masks=masks), make_cal())
        self.assertEqual((result.status, result.reason_codes), ('failed', ['FIT_FAILED']))

    def test_garbage_masks_fail(self):
        rng = np.random.default_rng(6)
        masks = {cid: mask.copy() for cid, mask in render_masks().items()}
        for mask in masks.values():
            mask[:] = rng.uniform(size=mask.shape) < 0.5
            mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False
        result = M.measure(make_rec(cylinder_points(), masks=masks), make_cal())
        self.assertEqual((result.status, result.reason_codes), ('failed', ['FIT_FAILED']))

    def test_missing_caps_fail(self):
        rng = np.random.default_rng(5)
        theta = rng.uniform(-np.pi, np.pi, 2000)
        rings = np.column_stack((23 * np.cos(theta), 23 * np.sin(theta),
                                 rng.uniform(5, 75, 2000)))
        result = M.measure(make_rec(rings, masks=render_masks()), make_cal())
        self.assertEqual((result.status, result.reason_codes), ('failed', ['FIT_FAILED']))

    def test_floating_hull_fails(self):
        points = cylinder_points() + np.array([0.0, 0.0, 5.0])
        result = M.measure(make_rec(points, masks=render_masks()), make_cal())
        self.assertEqual((result.status, result.reason_codes), ('failed', ['FIT_FAILED']))

    def test_degenerate_geometries_fail(self):
        line = np.column_stack((np.linspace(-20, 20, 100), np.zeros(100),
                                np.linspace(0, 80, 100)))
        flat = np.column_stack((np.linspace(-20, 20, 100), np.linspace(-20, 20, 100),
                                np.full(100, 5.0)))
        few = cylinder_points(n_lateral=10, n_cap=2)
        for label, points in (('collinear', line), ('flat', flat), ('too few', few)):
            with self.subTest(label=label):
                result = M.measure(make_rec(points, masks=render_masks()), make_cal())
                self.assertEqual(result.status, 'failed')


class DecisionTests(unittest.TestCase):
    def test_exact_boundaries(self):
        # Powers of two keep the interval edges exactly representable.
        nominal, tol = 0.0, 0.5
        passing = Measurement(0.25, 1.0, 0.25, 1.0)
        self.assertEqual(inspect_detailed(passing, {'diameter_mm': Criterion(nominal, tol),
                                                    'height_mm': Criterion(1.0, tol)}),
                         (Decision.PASS, []))
        straddling = Measurement(0.75, 1.0, 0.25, 1.0)  # dev - U == tol: not a fail
        decision, codes = inspect_detailed(straddling, {'diameter_mm': Criterion(nominal, tol),
                                                         'height_mm': Criterion(1.0, tol)})
        self.assertEqual((decision, codes), (Decision.INCONCLUSIVE, ['UNCERTAIN']))
        failing = Measurement(1.0, 1.0, 0.25, 1.0)
        self.assertEqual(inspect_detailed(failing, {'diameter_mm': Criterion(nominal, tol),
                                                    'height_mm': Criterion(1.0, tol)}),
                         (Decision.FAIL, []))

    def test_fail_wins_over_straddle(self):
        measurement = Measurement(46.5, 80.14, 0.03, 1.0)
        decision, codes = inspect_detailed(measurement, CRITERIA_46_80())
        self.assertEqual(decision, Decision.FAIL)
        self.assertEqual(codes, ['UNCERTAIN'])

    def test_fail_keeps_unobservable_note(self):
        rec = make_rec(cylinder_points(diameter=47.0), coverage=0.5,
                       masks=render_masks(diameter=47.0))
        result = M.measure(rec, make_cal())
        decision, codes = inspect_detailed(result, {**CRITERIA_46_80(), **OVALITY_CRITERION})
        # Diameter is wildly out, but low coverage is a validity failure: it masks the fail.
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertEqual(codes, ['LOW_COVERAGE'])
        sparse = M.measure(make_rec(cylinder_points(diameter=47.0, n_lateral=40),
                                    masks=render_masks(diameter=47.0)), make_cal())
        decision, codes = inspect_detailed(sparse, {**CRITERIA_46_80(), **OVALITY_CRITERION})
        self.assertEqual(decision, Decision.FAIL)
        self.assertEqual(codes, ['NOT_OBSERVABLE'])

    def test_validity_masks_fail(self):
        measurement = Measurement(float('nan'), 99.0, 0.02, 1.0)
        decision, codes = inspect_detailed(measurement, CRITERIA_46_80())
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('NON_FINITE', codes)

    def test_misconfiguration_codes(self):
        good = Measurement(46.0, 80.0, 0.02, 1.0)
        cases = [
            ({'diametre_mm': Criterion(46.0, 0.15)}, 0.8, 'SCHEMA_INVALID'),
            ({}, 0.8, 'SCHEMA_INVALID'),
            ({'diameter_mm': Criterion(46.0, 0.0)}, 0.8, 'SCHEMA_INVALID'),
            ({'diameter_mm': Criterion(46.0, -0.1)}, 0.8, 'SCHEMA_INVALID'),
            ({'diameter_mm': Criterion(float('nan'), 0.15)}, 0.8, 'NON_FINITE'),
            ({'diameter_mm': 'loose'}, 0.8, 'SCHEMA_INVALID'),
            (CRITERIA_46_80(), 1.5, 'SCHEMA_INVALID'),
            (CRITERIA_46_80(), float('nan'), 'SCHEMA_INVALID'),
        ]
        for criteria, coverage, code in cases:
            with self.subTest(criteria=criteria, coverage=coverage):
                decision, codes = inspect_detailed(good, criteria, coverage)
                self.assertEqual(decision, Decision.INCONCLUSIVE)
                self.assertIn(code, codes)
        self.assertEqual(inspect_detailed(None, CRITERIA_46_80()),
                         (Decision.INCONCLUSIVE, ['SCHEMA_INVALID']))

    def test_coverage_boundary(self):
        measurement = Measurement(46.0, 80.0, 0.02, 0.8)
        self.assertEqual(inspect_detailed(measurement, CRITERIA_46_80(), 0.8)[0], Decision.PASS)
        self.assertEqual(inspect_detailed(measurement, CRITERIA_46_80(), 0.81),
                         (Decision.INCONCLUSIVE, ['LOW_COVERAGE']))

    def test_seed_compat(self):
        self.assertEqual(inspect(Measurement(46, 80, .02)), Decision.PASS)
        pairs = [
            (Measurement(46, 80, .02), Decision.PASS, []),
            (Measurement(46.5, 80, .02), Decision.FAIL, []),
            (Measurement(46.14, 80, .03), Decision.INCONCLUSIVE, ['UNCERTAIN']),
            (Measurement(46, 80, .02, .1), Decision.INCONCLUSIVE, ['LOW_COVERAGE']),
            (Measurement(float('nan'), 80, .02), Decision.INCONCLUSIVE, ['NON_FINITE']),
        ]
        for measurement, expected, codes in pairs:
            with self.subTest(measurement=measurement):
                self.assertEqual(inspect(measurement), expected)
                self.assertEqual(inspect_detailed(measurement, CRITERIA_46_80()),
                                 (expected, codes))
        # Seed records predate ovality: a configured ovality criterion cannot pass.
        decision, codes = inspect_detailed(Measurement(46, 80, .02),
                                           {**CRITERIA_46_80(), **OVALITY_CRITERION})
        self.assertEqual((decision, codes), (Decision.INCONCLUSIVE, ['NOT_OBSERVABLE']))

    def test_default_criteria_and_scalar_mismatch(self):
        result = M.measure(NOMINAL(), make_cal())
        self.assertEqual(inspect_detailed(result), (Decision.PASS, []))
        tampered = replace(result, uncertainty_mm=result.uncertainty_mm + 1.0)
        decision, codes = inspect_detailed(tampered, CRITERIA_46_80())
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('SCHEMA_INVALID', codes)

    def test_feature_dict_form(self):
        holder = type('Holder', (), {'coverage': 1.0, 'uncertainty_mm': 0.02,
                                     'features': [{'name': 'bulge_max_mm', 'value': 0.5,
                                                   'observable': True, 'uncertainty_mm': 0.05}]})
        decision, codes = inspect_detailed(holder, {'bulge_max_mm': Criterion(0.0, 0.15)})
        self.assertEqual((decision, codes), (Decision.FAIL, []))


class RecordTests(unittest.TestCase):
    def test_json_round_trip_and_purity(self):
        result = M.measure(NOMINAL(), make_cal())
        value = json.loads(json.dumps(result.to_dict(), allow_nan=False))

        def walk(node):
            if isinstance(node, dict):
                for item in node.values():
                    walk(item)
            elif isinstance(node, list):
                for item in node:
                    walk(item)
            else:
                self.assertNotIsInstance(node, np.generic)

        walk(result.to_dict())
        self.assertEqual(M.MeasurementResult.from_dict(value).to_dict(), value)

    def test_malformed_records_rejected(self):
        good = M.measure(NOMINAL(), make_cal()).to_dict()
        bad_rotation = json.loads(json.dumps(good))
        bad_rotation['T_world_from_cell_est']['R'][0][0] += 0.1
        variants = {
            'version': {**good, 'schema_version': '2.0'},
            'frame': {**good, 'frame': 'world'},
            'rotation': bad_rotation,
            'scalar mismatch': {**good, 'uncertainty_mm': 999.0},
            'per-quantity keys': {**good, 'per_quantity_uncertainty_mm': {'diameter_mm': 0.1}},
            'ok null diameter': {**good, 'diameter_mm': None},
            'negative diameter': {**good, 'diameter_mm': -1.0},
            'negative ovality': {**good, 'ovality_mm': -0.1},
            'coverage range': {**good, 'coverage': 2.0},
            'failed bare': {**good, 'status': 'failed', 'reason_codes': []},
            'lowercase code': {**good, 'reason_codes': ['low_coverage']},
            'missing feature': {**good, 'features': good['features'][:1]},
            'nan smuggled': {**good, 'diameter_mm': float('nan')},
        }
        null_ovality = json.loads(json.dumps(good))
        null_ovality['ovality_mm'] = None
        null_ovality['per_quantity_uncertainty_mm']['ovality_mm'] = None
        null_ovality['reason_codes'] = []
        variants['null ovality bare'] = null_ovality
        dent = json.loads(json.dumps(good))
        dent['features'][0]['observable'] = True
        variants['dent observable'] = dent
        for label, value in variants.items():
            with self.subTest(label=label), self.assertRaises(ValueError):
                M.MeasurementResult.from_dict(value)

    def test_feature_validation(self):
        base = {'name': 'bulge_max_mm', 'value': 0.1, 'observable': True,
                'reason_codes': [], 'uncertainty_mm': 0.05}
        M.Feature.from_dict(dict(base))
        for label, override in (('null value', {'value': None}),
                                ('null uncertainty', {'uncertainty_mm': None}),
                                ('negative', {'value': -0.1}),
                                ('unobservable valued', {'observable': False}),
                                ('unobservable bare', {'observable': False, 'value': None,
                                                       'uncertainty_mm': None, 'reason_codes': []})):
            with self.subTest(label=label), self.assertRaises(ValueError):
                M.Feature.from_dict({**base, **override})
        M.Feature.from_dict({'name': 'dent_depth_mm', 'value': None, 'observable': False,
                             'reason_codes': ['NOT_OBSERVABLE'], 'uncertainty_mm': None})


class ParityTests(unittest.TestCase):
    def test_circle_fitters_agree(self):
        rng = np.random.default_rng(11)
        theta = rng.uniform(-np.pi, np.pi, 500)
        xy = np.column_stack((23 * np.cos(theta), 23 * np.sin(theta)))
        xy += rng.normal(0, 0.05, xy.shape)
        xy[:25] += rng.uniform(-5, 5, (25, 2))
        (cx, cy, radius), _, _ = M._fit_circle_numpy(xy, 0.75, 50)
        self.assertAlmostEqual(radius, 23.0, delta=0.02)
        if not M.HAVE_SCIPY:
            self.skipTest('SciPy unavailable')
        (sx, sy, sradius), _, _ = M._fit_circle_scipy(xy, 0.75)
        self.assertAlmostEqual(sradius, radius, delta=0.02)
        self.assertAlmostEqual(sx, cx, delta=0.02)
        self.assertAlmostEqual(sy, cy, delta=0.02)

    def test_ray_fitters_agree(self):
        if not M.HAVE_SCIPY:
            self.skipTest('SciPy unavailable')
        cal, masks = make_cal(), render_masks()
        config = M.MetrologyConfig()
        origins, directions = [], []
        for cid in ('cam0', 'cam1', 'cam2', 'cam3'):
            origin, direction, stepped = M._edge_rays(masks[cid], cal.cameras[cid], config)
            self.assertTrue(stepped)
            origins.append(origin)
            directions.append(direction)
        origins = np.vstack(origins)
        directions = np.vstack(directions)
        init = np.array([0.0, 0.0, 0.5, -0.5, 22.0])
        scipy_params, _, _ = M._refine_scipy(origins, directions, init, 0.75)
        numpy_params, _, _ = M._refine_numpy(origins, directions, init, 0.75, 50)
        np.testing.assert_allclose(scipy_params[:4], numpy_params[:4], atol=0.02)
        self.assertAlmostEqual(float(scipy_params[4]), float(numpy_params[4]), delta=0.01)
        self.assertAlmostEqual(float(scipy_params[4]), 23.0, delta=0.05)

    def test_scipy_failure_falls_back(self):
        with patch.object(M, '_refine_scipy', side_effect=M._FitError('boom')):
            with patch.object(M, '_fit_circle_scipy', side_effect=M._FitError('boom')):
                result = M.measure(NOMINAL(), make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 46.0, delta=0.06)

    def test_numpy_path_without_scipy(self):
        with patch.object(M, 'HAVE_SCIPY', False):
            result = M.measure(NOMINAL(), make_cal())
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 46.0, delta=0.06)
        self.assertAlmostEqual(result.height_mm, 80.0, delta=0.06)


def analytic_scene(n_cams):
    """Ray-cast a 12x14 mm cylinder for n_cams level cameras; returns (rec, cal)."""
    from types import SimpleNamespace

    from vision.reconstruction import ReconstructionConfig, reconstruct

    size, focal = 121, 300.0
    grid = np.indices((size, size))
    rays = np.stack(((grid[1] - 60) / focal, (grid[0] - 60) / focal,
                     np.ones((size, size))), axis=-1)
    cameras, images, backgrounds = {}, {}, {}
    for i, angle in enumerate((np.arange(n_cams) + 0.25) * 2 * np.pi / n_cams):
        center = np.array([60 * np.cos(angle), 60 * np.sin(angle), 7.0])
        forward = (np.array([0.0, 0.0, 7.0]) - center) / 60
        right = np.cross([0.0, 0.0, 1.0], forward)
        down = np.cross(forward, right)
        rotation = np.stack((right, down, forward))
        cid = f'cam{i}'
        cameras[cid] = CameraCalibration(
            'ok', [size, size],
            [[focal, 0.0, 60.0], [0.0, focal, 60.0], [0.0, 0.0, 1.0]], [0.0] * 5,
            {'R': rotation.tolist(), 't_mm': (-rotation @ center).tolist()}, 0.05, 6)
        direction = rays @ rotation
        quad_a = np.sum(direction[..., :2] ** 2, axis=-1)
        quad_b = 2 * np.sum(direction[..., :2] * center[:2], axis=-1)
        disc = quad_b ** 2 - 4 * quad_a * (np.sum(center[:2] ** 2) - 36.0)
        hit = (-quad_b - np.sqrt(np.maximum(disc, 0))) / (2 * quad_a)
        depth = center[2] + hit * direction[..., 2]
        mask = (disc >= 0) & (hit > 0) & (depth >= 0) & (depth <= 14)
        backgrounds[cid] = np.zeros((size, size, 3), np.uint8)
        images[cid] = np.repeat((mask * 140).astype(np.uint8)[..., None], 3, axis=2)
    frames = SimpleNamespace(run_id='run-test', trigger_id='trg-000001',
                             cell_id='cell-000001', camera_ids=list(cameras), images=images,
                             image_refs={}, exposure_mid_ns={c: 0 for c in cameras},
                             acquired_ns=0, missing=[])
    cal = CalibrationSet('run-test', 'ok', cameras)
    config = ReconstructionConfig(voxel_size_mm=0.5,
                                  bounds_mm=((-10.0, 10.0), (-10.0, 10.0), (-2.0, 17.0)))
    return reconstruct(frames, cal, backgrounds, config), cal


class IntegrationTests(unittest.TestCase):
    def test_reconstruct_then_measure(self):
        rec, cal = analytic_scene(6)
        self.assertEqual(rec.status, 'ok')
        result = M.measure(rec, cal)
        self.assertEqual(result.status, 'ok')
        # Ray diameter stays honest where hull points carry polygon bias.
        self.assertAlmostEqual(result.diameter_mm, 12.0, delta=0.5)
        self.assertAlmostEqual(result.height_mm, 14.0, delta=0.7)
        self.assertLessEqual(abs(result.diameter_mm - 12.0),
                             result.per_quantity_uncertainty_mm['diameter_mm'])
        self.assertGreaterEqual(result.coverage, 0.8)
        criteria = {'diameter_mm': Criterion(12.0, 0.15), 'height_mm': Criterion(14.0, 0.15)}
        decision, codes = inspect_detailed(result, criteria)
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('UNCERTAIN', codes)
        print(f'integration: diameter={result.diameter_mm:.6f} height={result.height_mm:.6f} '
              f'U={result.uncertainty_mm:.6f} coverage={result.coverage:.6f} '
              f'ovality={result.ovality_mm}')

    def test_four_views(self):
        rec, cal = analytic_scene(4)
        self.assertEqual(rec.status, 'ok')
        result = M.measure(rec, cal)
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 12.0, delta=0.6)
        self.assertAlmostEqual(result.height_mm, 14.0, delta=0.7)
        self.assertLessEqual(abs(result.diameter_mm - 12.0),
                             result.per_quantity_uncertainty_mm['diameter_mm'])
        print(f'four views: diameter={result.diameter_mm:.6f} height={result.height_mm:.6f} '
              f'U={result.uncertainty_mm:.6f}')


def dome_points(height=80.0, radius=23.0, top=88.0, voxel=0.5, seed=0):
    """Synthetic carving dome: tapering rings above the top face (mm).

    Mimics the elevated-view hull artifact: the side surface leaves the
    rim and narrows with height. Deterministic (seeded); ring density
    matches voxel spacing.
    """
    rng = np.random.default_rng(seed)
    rings = []
    for z in np.arange(height + voxel / 2, top, voxel):
        r = radius - 1.9 * (z - height)
        if r < 2.0:
            continue
        n = max(8, int(2 * np.pi * r / voxel))
        theta = rng.uniform(-np.pi, np.pi, n)
        rings.append(np.column_stack((r * np.cos(theta), r * np.sin(theta),
                                      np.full(n, z))))
    return np.vstack(rings)


def fin_points(radius=23.0, excess=7.0, z_lo=5.0, z_hi=75.0, voxel=0.5):
    """Synthetic few-view corner fins: 8 radial columns past the wall (mm).

    Mimics visual-hull polygon corners from elevated views. Fixed
    (no RNG): columns at r = radius + excess over eight azimuths.
    """
    columns = []
    for theta in (np.arange(8) + 0.5) * 2 * np.pi / 8:
        z = np.arange(z_lo, z_hi, voxel)
        columns.append(np.column_stack(((radius + excess) * np.cos(theta) + np.zeros_like(z),
                                        (radius + excess) * np.sin(theta) + np.zeros_like(z),
                                        z)))
    return np.vstack(columns)


def jitter_calibration(delta_mm=2.0, seed=0):
    """Per-camera translation jitter around the tilted rig (mm); RMS kept.

    Mimics fitted-calibration per-camera inconsistencies (focal/depth
    scale errors invisible to training RMS): each camera keeps its
    rotation, intrinsics and RMS but gains an independent translation
    error, so rays disagree across cameras while each stays usable.
    """
    rng = np.random.default_rng(seed)
    base = make_cal()
    cameras = {}
    for cid, cam in base.cameras.items():
        shift = rng.uniform(-delta_mm, delta_mm, 3)
        t = (np.asarray(cam.T_camera_from_world['t_mm'], float) + shift).tolist()
        cameras[cid] = replace(cam, T_camera_from_world={'R': cam.T_camera_from_world['R'],
                                                         't_mm': t})
    return replace(base, cameras=cameras)


def elevated_scene(n_cams=4, cam_h=50.0):
    """Ray-cast a 12x14 mm cylinder for elevated cameras; returns (rec, cal).

    Like analytic_scene but looking down from cam_h at mid-cell, so the
    carved hull carries a dome and fin artifacts with exact calibration.
    Masks union wall and cap hits (face-entry rays miss the wall-only
    test from above); bounds clip the belt like the default pipeline.
    """
    from types import SimpleNamespace

    from vision.reconstruction import ReconstructionConfig, reconstruct

    size, focal = 121, 300.0
    grid = np.indices((size, size))
    rays = np.stack(((grid[1] - 60) / focal, (grid[0] - 60) / focal,
                     np.ones((size, size))), axis=-1)
    cameras, images, backgrounds = {}, {}, {}
    for i, angle in enumerate((np.arange(n_cams) + 0.25) * 2 * np.pi / n_cams):
        center = np.array([60 * np.cos(angle), 60 * np.sin(angle), cam_h])
        forward = np.array([0.0, 0.0, 7.0]) - center
        forward /= np.linalg.norm(forward)
        right = np.cross([0.0, 0.0, 1.0], forward)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.stack((right, down, forward))
        cid = f'cam{i}'
        cameras[cid] = CameraCalibration(
            'ok', [size, size],
            [[focal, 0.0, 60.0], [0.0, focal, 60.0], [0.0, 0.0, 1.0]], [0.0] * 5,
            {'R': rotation.tolist(), 't_mm': (-rotation @ center).tolist()}, 0.05, 6)
        direction = rays @ rotation
        quad_a = np.sum(direction[..., :2] ** 2, axis=-1)
        quad_b = 2 * np.sum(direction[..., :2] * center[:2], axis=-1)
        disc = quad_b ** 2 - 4 * quad_a * (np.sum(center[:2] ** 2) - 36.0)
        root = np.sqrt(np.maximum(disc, 0))
        wall = np.zeros((size, size), bool)
        for hit in ((-quad_b - root) / (2 * quad_a), (-quad_b + root) / (2 * quad_a)):
            depth = center[2] + hit * direction[..., 2]
            wall |= (disc >= 0) & (hit > 0) & (depth >= 0) & (depth <= 14)
        cap = np.zeros((size, size), bool)
        dz = direction[..., 2]
        for zc in (0.0, 14.0):
            with np.errstate(divide='ignore', invalid='ignore'):
                arrival = np.where(np.abs(dz) > 1e-12, (zc - center[2]) / dz, np.inf)
            x = center[0] + arrival * direction[..., 0]
            y = center[1] + arrival * direction[..., 1]
            cap |= (arrival > 0) & (x * x + y * y <= 36.0)
        mask = wall | cap
        backgrounds[cid] = np.zeros((size, size, 3), np.uint8)
        images[cid] = np.repeat((mask * 140).astype(np.uint8)[..., None], 3, axis=2)
    frames = SimpleNamespace(run_id='run-test', trigger_id='trg-000001',
                             cell_id='cell-000001', camera_ids=list(cameras), images=images,
                             image_refs={}, exposure_mid_ns={c: 0 for c in cameras},
                             acquired_ns=0, missing=[])
    cal = CalibrationSet('run-test', 'ok', cameras)
    config = ReconstructionConfig(voxel_size_mm=0.5,
                                  bounds_mm=((-10.0, 10.0), (-10.0, 10.0), (0.0, 22.0)))
    return reconstruct(frames, cal, backgrounds, config), cal


class ArtifactTests(unittest.TestCase):
    def test_dome_left_out_of_height(self):
        points = np.vstack((cylinder_points(), dome_points()))
        result = M.measure(make_rec(points, masks=render_masks()), make_cal())
        self.assertEqual(result.status, 'ok')
        # The taper rings sit near the wall radius but thin out, so the
        # plateau ends at the face instead of admitting dome rings.
        self.assertAlmostEqual(result.height_mm, 80.0, delta=0.06)
        self.assertLessEqual(abs(result.height_mm - 80.0),
                             result.per_quantity_uncertainty_mm['height_mm'])
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual((decision, codes), (Decision.PASS, []))
        print(f'dome: height={result.height_mm:.6f} '
              f'U={result.per_quantity_uncertainty_mm["height_mm"]:.6f}')

    def test_truncation_corrected_by_rays(self):
        clipped = cylinder_points().copy()
        clipped[:, 2] = np.minimum(clipped[:, 2], 77.0)  # wall ends below the face
        result = M.measure(make_rec(clipped, masks=render_masks()), make_cal())
        self.assertEqual(result.status, 'ok')
        # The plateau alone would read 77; trusted silhouette rays recover
        # the rim with an uncertainty that covers the residual.
        self.assertGreater(result.height_mm, 79.0)
        self.assertLess(result.per_quantity_uncertainty_mm['height_mm'], 0.6)
        self.assertLessEqual(abs(result.height_mm - 80.0),
                             result.per_quantity_uncertainty_mm['height_mm'])
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('UNCERTAIN', codes)
        print(f'truncated: height={result.height_mm:.6f} '
              f'U={result.per_quantity_uncertainty_mm["height_mm"]:.6f}')

    def test_fins_veto_ovality_not_fit(self):
        points = np.vstack((cylinder_points(), fin_points()))
        result = M.measure(make_rec(points, masks=render_masks()), make_cal())
        # Corner fins must not fail the fit (fragile tilt gate) nor bias
        # ovality: the estimate is withheld instead.
        self.assertEqual(result.status, 'ok')
        self.assertIsNone(result.ovality_mm)
        self.assertIn('NOT_OBSERVABLE', result.reason_codes)
        self.assertAlmostEqual(result.diameter_mm, 46.0, delta=0.15)
        self.assertAlmostEqual(result.height_mm, 80.0, delta=0.15)
        decision, _ = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual(decision, Decision.PASS)
        print(f'fins: diameter={result.diameter_mm:.6f} height={result.height_mm:.6f} '
              f'ovality={result.ovality_mm}')

    def test_dome_with_biased_calibration_stays_honest(self):
        points = np.vstack((cylinder_points(), dome_points()))
        result = M.measure(make_rec(points, masks=render_masks()), jitter_calibration())
        self.assertEqual(result.status, 'ok')
        # Per-camera inconsistencies spread the triangulation, so the rays
        # cannot correct the top; the artifact floor then covers the bias.
        self.assertGreaterEqual(result.per_quantity_uncertainty_mm['height_mm'], 3.0)
        self.assertLessEqual(abs(result.height_mm - 80.0),
                             result.per_quantity_uncertainty_mm['height_mm'])
        decision, codes = inspect_detailed(result, CRITERIA_46_80())
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('UNCERTAIN', codes)
        print(f'dome+jitter: height={result.height_mm:.6f} '
              f'U={result.per_quantity_uncertainty_mm["height_mm"]:.6f}')

    def test_ray_top_triangulation(self):
        cal, masks = make_cal(), render_masks()
        origins, directions = [], []
        for cid in ('cam0', 'cam1', 'cam2', 'cam3'):
            origin, direction = M._top_rays(masks[cid], cal.cameras[cid])
            origins.append(origin)
            directions.append(direction)
        height, scale, spread = M._ray_top(
            np.vstack(origins), np.vstack(directions), (0.0, 0.0), (0.0, 0.0),
            np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 23.0, 75.0, 90.0)
        self.assertAlmostEqual(height, 80.0, delta=0.3)
        self.assertLess(spread, 0.5)
        print(f'ray top: h={height:.6f} s={scale:.6f} spread={spread:.6f}')

    def test_elevated_exact_stays_honest(self):
        rec, cal = elevated_scene()
        self.assertEqual(rec.status, 'ok')
        self.assertGreater(rec.points_mm[:, 2].max(), 15.0)  # dome present
        result = M.measure(rec, cal)
        self.assertEqual(result.status, 'ok')
        self.assertAlmostEqual(result.diameter_mm, 12.0, delta=0.6)
        self.assertAlmostEqual(result.height_mm, 14.0, delta=1.0)
        self.assertLessEqual(abs(result.diameter_mm - 12.0),
                             result.per_quantity_uncertainty_mm['diameter_mm'])
        self.assertLessEqual(abs(result.height_mm - 14.0),
                             result.per_quantity_uncertainty_mm['height_mm'])
        self.assertGreaterEqual(result.coverage, 0.8)
        criteria = {'diameter_mm': Criterion(12.0, 0.15), 'height_mm': Criterion(14.0, 0.15)}
        decision, codes = inspect_detailed(result, criteria)
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn('UNCERTAIN', codes)
        print(f'elevated: diameter={result.diameter_mm:.6f} height={result.height_mm:.6f} '
              f'U={result.uncertainty_mm:.6f} coverage={result.coverage:.6f} '
              f'ovality={result.ovality_mm}')


if __name__ == '__main__':
    unittest.main()
