"""Standalone pinhole carving experiment; points are float64 world-frame mm."""
import numpy as np

try:
    from celltwin_native import carve as _native_carve
except ImportError:
    _native_carve = None


def validate(points_mm: np.ndarray, P: np.ndarray, masks: np.ndarray) -> None:
    """Reject implicit copies, dtype conversion and malformed projection batches."""
    for array, dtype, ndim in ((points_mm, np.float64, 2), (P, np.float64, 3),
                               (masks, np.bool_, 3)):
        if (not isinstance(array, np.ndarray) or array.dtype != dtype
                or array.ndim != ndim or not array.flags.c_contiguous
                or not array.dtype.isnative or not array.flags.aligned):
            raise ValueError('expected native-endian C-contiguous arrays of exact dtype/rank')
    if (points_mm.shape[1] != 3 or P.shape[1:] != (3, 4)
            or P.shape[0] != masks.shape[0] or min(masks.shape) <= 0):
        raise ValueError('expected points (N,3), P (M,3,4), masks (M,H,W), M,H,W > 0')


def carve_reference(points_mm: np.ndarray, P: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """All-view occupancy; positive depth, floor(uv+.5), out-of-frame/nonfinite false.

    No distortion. Matrix dot products use explicit left-associated operations
    matching the C++ leaf, including at half-pixel boundaries. Empty points work.
    """
    validate(points_mm, P, masks)
    occupied = np.ones(len(points_mm), dtype=bool)
    for matrix, mask in zip(P, masks):
        with np.errstate(all='ignore'):
            q = ((points_mm[:, 0, None] * matrix[:, 0] +
                  points_mm[:, 1, None] * matrix[:, 1]) +
                  points_mm[:, 2, None] * matrix[:, 2]) + matrix[:, 3]
            uv = np.floor(q[:, :2] / q[:, 2, None] + .5)
        valid = ((q[:, 2] > 0) & np.isfinite(q).all(axis=1) & np.isfinite(uv).all(axis=1)
                 & (uv[:, 0] >= 0) & (uv[:, 0] < mask.shape[1])
                 & (uv[:, 1] >= 0) & (uv[:, 1] < mask.shape[0]))
        indices = uv[valid].astype(np.int64)
        inside = np.zeros(len(points_mm), dtype=bool)
        inside[valid] = mask[indices[:, 1], indices[:, 0]]
        occupied &= inside
    return occupied


def carve(points_mm: np.ndarray, P: np.ndarray, masks: np.ndarray,
          *, use_native: bool = False) -> np.ndarray:
    """Opt-in dispatch; compiler-free reference remains the default and fallback."""
    validate(points_mm, P, masks)
    if use_native and _native_carve is not None:
        return _native_carve(points_mm, P, masks)
    return carve_reference(points_mm, P, masks)
