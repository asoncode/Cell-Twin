"""Unit tests for v2 pure estimators (deterministic, no simulation)."""
import math
import unittest

import numpy as np

import vision.metrology_v2 as m2
from vision.metrology import _FitError


def ellipse_mask(shape=(480, 640), center=(320, 300), axes=(70, 110)):
    """Filled ellipse silhouette with a flat bottom (belt contact)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    el = (((xx - center[0]) / axes[0]) ** 2
          + ((yy - center[1]) / axes[1]) ** 2) <= 1.0
    el[380:, :] &= xx[380:, :] > 200  # belt-contact narrowing, bottom rows
    el[420:, :] = False
    return el


class ConicTests(unittest.TestCase):
    def test_circle_points(self):
        th = np.linspace(0, 2 * math.pi, 60, endpoint=False)
        pts = np.column_stack((320 + 70 * np.cos(th), 240 + 70 * np.sin(th)))
        conic, mux, muy, s = m2._fit_conic(pts)
        self.assertGreater(4 * conic[0] * conic[2] - conic[1] ** 2, 0)
        self.assertAlmostEqual(mux, 320.0, delta=1.0)
        self.assertAlmostEqual(muy, 240.0, delta=1.0)

    def test_too_few_points(self):
        with self.assertRaises(_FitError):
            m2._fit_conic(np.zeros((5, 2)))

    def test_collinear_fails(self):
        pts = np.column_stack((np.arange(20, dtype=float),
                               np.arange(20, dtype=float)))
        with self.assertRaises(_FitError):
            m2._fit_conic(pts)


class ArcWalkTests(unittest.TestCase):
    def test_walks_from_tip_to_shoulder(self):
        mask = ellipse_mask()
        rows, shoulder = m2._arc_walk_from(mask, 420 - 1)
        self.assertGreaterEqual(len(rows), 6)
        # Shoulder sits past the widest row (bottom-up walk from belt tip).
        widths = np.array([mask[r].sum() for r in
                           np.flatnonzero(mask.any(axis=1))])
        self.assertLess(shoulder, int(np.flatnonzero(mask.any(axis=1))[0]) + 400)

    def test_empty_mask_fails(self):
        with self.assertRaises(_FitError):
            m2._arc_walk_from(np.zeros((480, 640), bool), 0)


class RimResidualTests(unittest.TestCase):
    def test_ray_through_ring_is_zero(self):
        params = [0.1, 0.3, 80.0, 23.0, 0.0, 0.0]
        ring = m2._rim_ring(params)
        p = ring[0]
        origin = np.array([[p[0] + 100.0, p[1], p[2] + 100.0]])
        direction = p - origin[0]
        direction /= np.linalg.norm(direction)
        r = m2._rim_residuals(params, origin, direction.reshape(1, -1))
        self.assertLess(r[0], 1e-6)

    def test_far_ray_is_large(self):
        params = [0.0, 0.0, 80.0, 23.0, 0.0, 0.0]
        origin = np.array([[400.0, 0.0, 320.0]])
        direction = np.array([[-1.0, 0.0, 0.0]])
        r = m2._rim_residuals(params, origin, direction)
        self.assertGreater(r[0], 100.0)


class WallBulgeTests(unittest.TestCase):
    def _camera(self):
        class Cam:
            K = [[1408.0, 0.0, 320.0], [0.0, 1408.0, 240.0],
                 [0.0, 0.0, 1.0]]
            dist = [0.0] * 5
            T_camera_from_world = {"R": np.eye(3).tolist(),
                                   "t_mm": [0.0, 0.0, 475.0]}
        return Cam()

    def _wall_mask(self, bump=0.0):
        mask = np.zeros((480, 640), bool)
        for v in range(480):
            half = 70.0 + bump * math.exp(-((v - 250) / 12.0) ** 2)
            # Linear tapers so both arc walks terminate (no clamped rows:
            # clamping trips the plateau rule early).
            if v < 60:
                half = 8.0 + v * (62.0 / 60.0)
            elif v > 420:
                half = 8.0 + (479 - v) * (62.0 / 59.0)
            mask[v, int(320 - half):int(320 + half)] = True
        return mask

    def test_straight_wall_near_zero(self):
        cam = self._camera()
        l, r, _ = m2._wall_edge_bulge(self._wall_mask(), cam, 0.34)
        self.assertLess(l, 0.15)
        self.assertLess(r, 0.15)

    def test_bump_detected(self):
        cam = self._camera()
        l, r, peaks = m2._wall_edge_bulge(self._wall_mask(bump=3.0), cam, 0.34)
        # 3 px bump at gsd 0.34 ~ 1.0 mm, minus smoothing dilution.
        self.assertGreater(max(l, r), 0.5)
        self.assertEqual(len(peaks), 2)


class GrazeTests(unittest.TestCase):
    def test_tangent_ray_height(self):
        # Horizontal ray tangent to R=23 cylinder at z=45.
        o = np.array([[100.0, 23.0, 45.0]])
        d = np.array([[-1.0, 0.0, 0.0]])
        z = m2._ray_graze_z(o, d, 0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(z[0], 45.0, places=6)


class SpreadTests(unittest.TestCase):
    def test_consistent_views_small_spread(self):
        rng = np.random.default_rng(0)
        byview = {}
        for c in range(4):
            th = np.linspace(-1.2, 1.2, 40)
            ring = np.column_stack((23 * np.cos(th), 23 * np.sin(th),
                                    np.full_like(th, 80.0)))
            o = np.tile([300.0, 300.0, 320.0], (40, 1))
            d = ring - o
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            byview[f"cam{c}"] = (o, d)
        s = m2._per_view_rim_spread(byview, 0.0, 0.0, 80.0, 23.0, 0.15)
        self.assertLess(s, 0.20)

    def test_shifted_view_trips(self):
        byview = {}
        for c in range(4):
            th = np.linspace(-1.2, 1.2, 40)
            z = 80.0 + (1.0 if c == 3 else 0.0)
            ring = np.column_stack((23 * np.cos(th), 23 * np.sin(th),
                                    np.full_like(th, z)))
            o = np.tile([300.0, 300.0, 320.0], (40, 1))
            d = ring - o
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            byview[f"cam{c}"] = (o, d)
        s = m2._per_view_rim_spread(byview, 0.0, 0.0, 80.0, 23.0, 0.15)
        self.assertGreater(s, 0.20)


if __name__ == "__main__":
    unittest.main()
