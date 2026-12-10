"""Parity and fallback for the optional standalone pinhole experiment."""
import unittest
from unittest.mock import patch
import numpy as np

from native import reference
from benchmarks.pipeline import distribution


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.P = np.ascontiguousarray([[[1., 0., 0., 0.], [0., 1., 0., 0.],
                                       [0., 0., 1., 0.]]])
        self.masks = np.ones((1, 3, 3), dtype=bool)

    def test_rounding_depth_nonfinite_and_edges(self):
        points = np.array([[0., 0., 1.], [-.5, 0., 1.], [-.50001, 0., 1.],
                           [2.49, 0., 1.], [2.5, 0., 1.], [0., 0., 0.],
                           [0., 0., -1.], [np.nan, 0., 1.], [np.inf, 0., 1.]])
        expected = [True, True, False, True, False, False, False, False, False]
        np.testing.assert_array_equal(reference.carve_reference(points, self.P, self.masks), expected)

    def test_empty_and_mask_intersection(self):
        self.assertEqual(reference.carve_reference(np.empty((0, 3)), self.P, self.masks).shape, (0,))
        masks = np.ones((2, 3, 3), dtype=bool)
        masks[1, 0, 0] = False
        points = np.array([[0., 0., 1.], [1., 1., 1.]])
        np.testing.assert_array_equal(reference.carve_reference(
            points, np.repeat(self.P, 2, axis=0), masks), [False, True])

    def test_invalid_arrays(self):
        good = np.ones((4, 3))
        cases = [(good.astype(np.float32), self.P, self.masks),
                 (good[::-1], self.P, self.masks), (good[:, :2], self.P, self.masks),
                 (good, self.P, self.masks.astype(np.uint8)),
                 (good, self.P[:0], self.masks), (good, self.P, self.masks[:, :0])]
        for args in cases:
            with self.subTest(shapes=[x.shape for x in args]):
                with self.assertRaises(ValueError):
                    reference.carve_reference(*args)

    def test_importerror_fallback_and_opt_in(self):
        points = np.ones((1, 3))
        with patch.object(reference, '_native_carve', None):
            np.testing.assert_array_equal(reference.carve(points, self.P, self.masks,
                use_native=True), reference.carve_reference(points, self.P, self.masks))
        with patch.object(reference, '_native_carve') as native:
            reference.carve(points, self.P, self.masks)
            native.assert_not_called()

    def test_missing_distributions_are_not_zero(self):
        self.assertEqual(distribution([])['p99_ms'], None)
        self.assertEqual(distribution([1_000_000, 3_000_000])['p50_ms'], 2.)


@unittest.skipIf(reference._native_carve is None, 'optional extension not built/importable')
class NativeTests(unittest.TestCase):
    setUp = ReferenceTests.setUp

    def test_random_parity(self):
        rng = np.random.default_rng(10)
        points = np.ascontiguousarray(rng.normal(size=(20000, 3)))
        matrices = np.ascontiguousarray(rng.normal(size=(4, 3, 4)))
        masks = rng.random((4, 32, 48)) > .3
        np.testing.assert_array_equal(reference._native_carve(points, matrices, masks),
                                      reference.carve_reference(points, matrices, masks))

    def test_boundary_and_nonfinite_parity(self):
        points = np.array([[x, 0., z] for x in [-.5, np.nextafter(-.5, -1),
            np.nextafter(-.5, 0), 2.5, np.nan, np.inf] for z in [1., 0., -1.]])
        np.testing.assert_array_equal(reference._native_carve(points, self.P, self.masks),
                                      reference.carve_reference(points, self.P, self.masks))
        self.assertEqual(reference._native_carve(np.empty((0, 3)), self.P, self.masks).shape, (0,))

    def test_native_validation(self):
        for points, matrices, masks in [(np.ones((3, 2)), self.P, self.masks),
                (np.ones((2, 3), dtype=np.float32), self.P, self.masks),
                (np.ones((2, 3))[::-1], self.P, self.masks),
                (np.ones((2, 3)), self.P, self.masks.astype(np.uint8))]:
            with self.assertRaises(ValueError):
                reference._native_carve(points, matrices, masks)


if __name__ == '__main__':
    unittest.main()
