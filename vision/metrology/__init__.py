"""Observation-only cylinder metrology; all lengths are float64 millimeters.

Fits a robust cylinder to visual-hull surface points and silhouette edge rays
in the world frame (X along belt travel, Z up, origin on the belt at the
station center) and reports diameter, height, ovality, coverage and k=2
uncertainties. Hull points seed the fit; the diameter comes from a tangent
fit to silhouette edge rays, which stays unbiased with few cameras where
hull points carry circumscribed-polygon bias. Height comes from a wall
plateau corrected by rim-ray triangulation when the cameras agree, and
ovality from a hull harmonic that corner fins veto. Dents and other
concavities are not observable from silhouettes by design and are always
reported as such. SciPy is used for robust fitting when importable;
otherwise a deterministic NumPy fallback runs, so this module works
without SciPy.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from vision.calibration import CalibrationSet
from vision.reconstruction import Reconstruction

try:  # SciPy is optional; the NumPy path is the portable default.
    from scipy.optimize import least_squares

    HAVE_SCIPY = True
except ImportError:  # pragma: no cover - environment dependent
    least_squares = None  # type: ignore

    HAVE_SCIPY = False

__all__ = [
    'HAVE_SCIPY',
    'Feature',
    'MeasurementResult',
    'MetrologyConfig',
    'measure',
]

_SCHEMA_VERSION = '1.0'
_FRAME = 'cell_estimated'
_DENT_NAME = 'dent_depth_mm'
_BULGE_NAME = 'bulge_max_mm'
_OVALITY_BINS = 36
_CODE_PATTERN = re.compile(r'^[A-Z][A-Z_]*$')
_NAME_PATTERN = re.compile(r'^[a-z][a-z0-9_]*$')


class _FitError(ValueError):
    """Internal signal for a degenerate or inconsistent geometric fit."""


@dataclass(frozen=True)
class MetrologyConfig:
    """Tunable estimation gates; lengths in mm, angles in degrees."""

    min_coverage: float = 0.8
    max_tilt_deg: float = 5.0
    min_points: int = 16
    min_lateral_points: int = 24
    min_feature_points: int = 64
    min_ovality_bins: int = 27
    huber_delta_mm: float = 0.75
    max_iterations: int = 50
    band_margin_fraction: float = 0.15
    max_outlier_fraction: float = 0.4
    max_bottom_gap_mm: float = 1.0
    ray_row_margin_fraction: float = 0.15
    max_ray_rows_per_camera: int = 200
    min_ray_cameras: int = 2
    min_rays_per_camera: int = 8
    min_ray_count: int = 32
    hull_outlier_radius_fraction: float = 0.2
    ray_consistency_fraction: float = 0.5

    def __post_init__(self) -> None:
        for name in ('min_points', 'min_lateral_points', 'min_feature_points',
                     'min_ovality_bins', 'max_iterations', 'max_ray_rows_per_camera',
                     'min_ray_cameras', 'min_rays_per_camera', 'min_ray_count'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        floats = (self.min_coverage, self.max_tilt_deg, self.huber_delta_mm,
                  self.band_margin_fraction, self.max_outlier_fraction,
                  self.max_bottom_gap_mm, self.ray_row_margin_fraction,
                  self.hull_outlier_radius_fraction, self.ray_consistency_fraction)
        if (any(isinstance(v, bool) or not isinstance(v, (int, float))
                or not np.isfinite(v) for v in floats)
                or not 0 <= self.min_coverage <= 1 or self.max_tilt_deg < 0
                or self.huber_delta_mm <= 0 or self.min_ovality_bins > _OVALITY_BINS
                or not 0 <= self.band_margin_fraction < 0.5
                or not 0 <= self.max_outlier_fraction < 1 or self.max_bottom_gap_mm < 0
                or not 0 <= self.ray_row_margin_fraction < 0.5
                or self.hull_outlier_radius_fraction < 0 or self.min_ray_cameras < 2
                or not 0 < self.ray_consistency_fraction < 1):
            raise ValueError('invalid metrology configuration')


def _as_float(value: Any, name: str) -> float | None:
    """Convert a JSON number to float; None stays None; anything else raises."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a number or null')
    return float(value)


def _check_codes(codes: Any) -> list[str]:
    if not isinstance(codes, list) or any(not isinstance(c, str) or not _CODE_PATTERN.match(c)
                                          for c in codes) or len(set(codes)) != len(codes):
        raise ValueError('invalid reason codes')
    return list(codes)


def _check_transform(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError('missing rigid transform')
    r = np.asarray(value.get('R'), float)
    t = np.asarray(value.get('t_mm'), float)
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all()
            or not np.isfinite(t).all() or abs(np.linalg.det(r) - 1) > 1e-6
            or np.linalg.norm(r.T @ r - np.eye(3)) > 1e-6):
        raise ValueError('invalid rigid transform')
    return {'R': r.tolist(), 't_mm': t.tolist()}


@dataclass(frozen=True)
class Feature:
    """One local defect feature; lengths in mm, uncertainty k=2."""

    name: str
    value: float | None
    observable: bool
    reason_codes: list[str] = field(default_factory=list)
    uncertainty_mm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {'name': self.name, 'value': self.value, 'observable': self.observable,
                'reason_codes': list(self.reason_codes), 'uncertainty_mm': self.uncertainty_mm}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Feature:
        feat = cls(name=value['name'], value=_as_float(value.get('value'), 'value'),
                   observable=value['observable'], reason_codes=list(value['reason_codes']),
                   uncertainty_mm=_as_float(value.get('uncertainty_mm'), 'uncertainty_mm'))
        if (not isinstance(feat.name, str) or not _NAME_PATTERN.match(feat.name)
                or not isinstance(feat.observable, bool)):
            raise ValueError('invalid feature identity')
        _check_codes(feat.reason_codes)
        for number in (feat.value, feat.uncertainty_mm):
            if number is not None and (not np.isfinite(number) or number < 0):
                raise ValueError('invalid feature value')
        if feat.observable:
            if feat.value is None or feat.uncertainty_mm is None:
                raise ValueError('observable feature needs value and uncertainty')
        elif feat.value is not None or feat.uncertainty_mm is not None or not feat.reason_codes:
            raise ValueError('unobservable feature must be null with a reason')
        if feat.name == _DENT_NAME and (feat.observable or 'NOT_OBSERVABLE' not in feat.reason_codes):
            raise ValueError('dents are never observable from silhouettes')
        json.dumps(feat.to_dict(), allow_nan=False)
        return feat


@dataclass(frozen=True)
class MeasurementResult:
    """Dimension measurement; lengths in mm, uncertainties k=2, frame cell_estimated."""

    run_id: str
    trigger_id: str
    cell_id: str
    status: str
    reason_codes: list[str]
    T_world_from_cell_est: dict[str, Any]
    diameter_mm: float | None
    height_mm: float | None
    ovality_mm: float | None
    uncertainty_mm: float | None
    per_quantity_uncertainty_mm: dict[str, float | None]
    coverage: float
    features: list[Feature] = field(default_factory=list)
    frame: str = _FRAME
    schema_version: str = _SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value['features'] = [f.to_dict() for f in self.features]
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> MeasurementResult:
        data = dict(value)
        data['features'] = [Feature.from_dict(v) for v in data['features']]
        data['T_world_from_cell_est'] = _check_transform(data['T_world_from_cell_est'])
        for key in ('diameter_mm', 'height_mm', 'ovality_mm', 'uncertainty_mm'):
            data[key] = _as_float(data.get(key), key)
        per = data['per_quantity_uncertainty_mm']
        if not isinstance(per, dict) or set(per) != {'diameter_mm', 'height_mm', 'ovality_mm'}:
            raise ValueError('per-quantity uncertainties must cover all quantities')
        data['per_quantity_uncertainty_mm'] = {k: _as_float(v, k) for k, v in per.items()}
        rec = cls(**data)
        if (rec.schema_version != _SCHEMA_VERSION or rec.frame != _FRAME
                or rec.status not in ('ok', 'failed')
                or any(not isinstance(v, str) for v in (rec.run_id, rec.trigger_id, rec.cell_id))
                or isinstance(rec.coverage, bool) or not isinstance(rec.coverage, (int, float))
                or not np.isfinite(rec.coverage) or not 0 <= rec.coverage <= 1):
            raise ValueError('invalid measurement record')
        rec = replace(rec, coverage=float(rec.coverage))
        _check_codes(rec.reason_codes)
        for number in (rec.diameter_mm, rec.height_mm):
            if number is not None and (not np.isfinite(number) or number <= 0):
                raise ValueError('invalid measured value')
        if rec.ovality_mm is not None and (not np.isfinite(rec.ovality_mm) or rec.ovality_mm < 0):
            raise ValueError('invalid measured value')
        for number in list(rec.per_quantity_uncertainty_mm.values()) + [rec.uncertainty_mm]:
            if number is not None and (not np.isfinite(number) or number < 0):
                raise ValueError('invalid uncertainty')
        pairs = (('diameter_mm', rec.diameter_mm), ('height_mm', rec.height_mm),
                 ('ovality_mm', rec.ovality_mm))
        for key, number in pairs:
            if (number is None) != (rec.per_quantity_uncertainty_mm[key] is None):
                raise ValueError('value and uncertainty must agree on null')
        present = [u for u in rec.per_quantity_uncertainty_mm.values() if u is not None]
        if (rec.uncertainty_mm is None) != (not present):
            raise ValueError('scalar uncertainty must track per-quantity values')
        if present and rec.uncertainty_mm != max(present):
            raise ValueError('scalar uncertainty must equal the per-quantity maximum')
        if {f.name for f in rec.features} != {_DENT_NAME, _BULGE_NAME}:
            raise ValueError('measurement must report exactly dent and bulge features')
        if rec.status == 'failed':
            if (not rec.reason_codes or rec.diameter_mm is not None or rec.height_mm is not None
                    or rec.ovality_mm is not None or any(f.observable for f in rec.features)):
                raise ValueError('failed measurement must be null with reasons')
        elif rec.diameter_mm is None or rec.height_mm is None:
            raise ValueError('successful measurement needs diameter and height')
        elif rec.ovality_mm is None and 'NOT_OBSERVABLE' not in rec.reason_codes:
            raise ValueError('null ovality needs NOT_OBSERVABLE')
        json.dumps(rec.to_dict(), allow_nan=False)
        return rec


def _huber_weights(residual_mm: np.ndarray, delta_mm: float) -> np.ndarray:
    """Huber weights: 1 inside delta_mm, delta/|e| outside; all lengths in mm."""
    weights = np.ones_like(residual_mm)
    big = np.abs(residual_mm) > delta_mm
    weights[big] = delta_mm / np.abs(residual_mm[big])
    return weights


def _fit_circle_numpy(xy_mm: np.ndarray, delta_mm: float,
                      max_iterations: int) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray]:
    """Robust circle fit by IRLS over the weighted Kasa algebraic solution.

    Returns ((cx, cy, r), geometric residuals, huber weights), all in mm.
    Raises _FitError for degenerate or non-finite data.
    """
    x, y = xy_mm[:, 0], xy_mm[:, 1]
    cx, cy = float(np.median(x)), float(np.median(y))
    radius = float(np.median(np.hypot(x - cx, y - cy)))
    if not all(np.isfinite(v) for v in (cx, cy, radius)) or radius <= 0:
        raise _FitError('degenerate circle initialization')
    area = x * x + y * y
    design = np.column_stack((x, y, np.ones_like(x)))
    for _ in range(max_iterations):
        residual = np.hypot(x - cx, y - cy) - radius
        scale = np.sqrt(_huber_weights(residual, delta_mm))
        solution, _, rank, _ = np.linalg.lstsq(design * scale[:, None], -(area * scale), rcond=None)
        if rank < 3:
            raise _FitError('rank-deficient circle fit')
        d, e, f = (float(v) for v in solution)
        disc = (d * d + e * e) / 4 - f
        if not np.isfinite(disc) or disc <= 0:
            raise _FitError('non-circular solution')
        updated = (-d / 2, -e / 2, float(np.sqrt(disc)))
        if max(abs(a - b) for a, b in zip(updated, (cx, cy, radius))) < 1e-9:
            cx, cy, radius = updated
            break
        cx, cy, radius = updated
    residual = np.hypot(x - cx, y - cy) - radius
    if not all(np.isfinite(v) for v in (cx, cy, radius)) or radius <= 0:
        raise _FitError('non-finite circle fit')
    return (cx, cy, radius), residual, _huber_weights(residual, delta_mm)


def _fit_circle_scipy(xy_mm: np.ndarray, delta_mm: float) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray]:
    """Robust geometric circle fit with SciPy Huber loss; mm throughout.

    Raises _FitError when SciPy is unavailable or the solver fails.
    """
    if not HAVE_SCIPY:
        raise _FitError('SciPy unavailable')
    x, y = xy_mm[:, 0], xy_mm[:, 1]
    cx, cy = float(np.median(x)), float(np.median(y))
    radius = float(np.median(np.hypot(x - cx, y - cy)))
    if not all(np.isfinite(v) for v in (cx, cy, radius)) or radius <= 0:
        raise _FitError('degenerate circle initialization')
    try:
        result = least_squares(lambda p: np.hypot(x - p[0], y - p[1]) - p[2],
                               np.array([cx, cy, radius]), loss='huber', f_scale=delta_mm,
                               verbose=0)
    except (ValueError, RuntimeError) as exc:
        raise _FitError(f'circle solver failed: {exc}') from exc
    cx, cy, radius = (float(v) for v in result.x)
    if not result.success or not all(np.isfinite(v) for v in (cx, cy, radius)) or radius <= 0:
        raise _FitError('circle solver did not converge')
    residual = np.hypot(x - cx, y - cy) - radius
    return (cx, cy, radius), residual, _huber_weights(residual, delta_mm)


def _fit_circle(xy_mm: np.ndarray, config: MetrologyConfig
              ) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray]:
    """Primary circle fit (SciPy when available) with NumPy fallback on solver failure."""
    if HAVE_SCIPY:
        try:
            return _fit_circle_scipy(xy_mm, config.huber_delta_mm)
        except _FitError:
            pass
    return _fit_circle_numpy(xy_mm, config.huber_delta_mm, config.max_iterations)


def _undistort_normalized(xd: np.ndarray, yd: np.ndarray,
                          dist: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Invert OpenCV five-coefficient distortion by fixed-point iteration."""
    k1, k2, p1, p2, k3 = (float(v) for v in dist)
    if k1 == 0.0 and k2 == 0.0 and p1 == 0.0 and p2 == 0.0 and k3 == 0.0:
        return xd.copy(), yd.copy()
    x, y = xd.copy(), yd.copy()
    for _ in range(10):
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / radial, (yd - dy) / radial
    return x, y


def _edge_rays(mask: np.ndarray, camera: Any,
               config: MetrologyConfig) -> tuple[np.ndarray, np.ndarray, bool]:
    """Back-project left/right silhouette edges of wall rows to world rays.

    Returns (origins (M, 3) mm, unit directions (M, 3), stepped). Pixel centers
    carry integer coordinates, so the edge between the extreme foreground pixel
    and its background neighbor sits at +-0.5 px. `stepped` is True when both
    edges visit at least 8 distinct columns, so subpixel phases average out;
    vertical edges share one phase and keep a full-pixel systematic.
    Raises _FitError when the mask yields too few edge rays.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) < 3:
        raise _FitError('too few silhouette rows')
    margin = int(len(rows) * config.ray_row_margin_fraction)
    rows = rows[margin:len(rows) - margin] if margin else rows
    if len(rows) < 2:
        raise _FitError('too few wall rows')
    if len(rows) > config.max_ray_rows_per_camera:
        rows = rows[np.linspace(0, len(rows) - 1, config.max_ray_rows_per_camera).astype(int)]
    pairs = []
    left_cols, right_cols = [], []
    for row in rows:
        cols = np.flatnonzero(mask[int(row)])
        if len(cols) >= 3:
            pairs.append((float(cols[0]) - 0.5, float(cols[-1]) + 0.5, float(row)))
            left_cols.append(int(cols[0]))
            right_cols.append(int(cols[-1]))
    if len(pairs) * 2 < config.min_rays_per_camera:
        raise _FitError('too few edge rays')
    stepped = len(set(left_cols)) >= 8 and len(set(right_cols)) >= 8
    u = np.array([[left, right] for left, right, _ in pairs]).ravel()
    v = np.repeat([row for _, _, row in pairs], 2)
    origins, directions = _pixel_rays(u, v, camera)
    return origins, directions, stepped


def _pixel_rays(us: np.ndarray, vs: np.ndarray, camera: Any) -> tuple[np.ndarray, np.ndarray]:
    """Back-project pixel centers to world rays (origins mm, unit directions).

    Raises _FitError when the rays are non-finite.
    """
    k = np.asarray(camera.K, float)
    xd, yd = (us - k[0, 2]) / k[0, 0], (vs - k[1, 2]) / k[1, 1]
    xu, yu = _undistort_normalized(xd, yd, camera.dist)
    rotation = np.asarray(camera.T_camera_from_world['R'], float)
    offset = np.asarray(camera.T_camera_from_world['t_mm'], float)
    directions = np.column_stack((xu, yu, np.ones_like(xu))) @ rotation
    norms = np.linalg.norm(directions, axis=1)
    origins = np.repeat((-rotation.T @ offset)[None, :], len(directions), axis=0)
    if not np.isfinite(directions).all() or (norms == 0).any():
        raise _FitError('non-finite rays')
    return origins, directions / norms[:, None]


def _top_rays(mask: np.ndarray, camera: Any) -> tuple[np.ndarray, np.ndarray]:
    """Rays through the top-rim row's span edges (pixel boundaries).

    The top-rim image is one of the two extreme foreground rows (which
    one depends on the camera orientation), identified by ray direction:
    rays reaching for the higher rim point more upward. The row holds
    the rim's full-width line for level views and the far-arc tip for
    elevated ones; its span edges graze the rim circle in both
    geometries (the center would pierce the face for level views).
    Raises _FitError for degenerate masks.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        raise _FitError('too few silhouette rows')
    edge_rows = [int(rows[0]), int(rows[-1])]
    centers = []
    for row in edge_rows:
        cols = np.flatnonzero(mask[row])
        if not len(cols):
            raise _FitError('empty silhouette row')
        centers.append((float(cols[0]) + float(cols[-1])) / 2)
    _, directions = _pixel_rays(np.array(centers), np.array([float(r) for r in edge_rows]), camera)
    top = edge_rows[0] if directions[0, 2] >= directions[1, 2] else edge_rows[1]
    cols = np.flatnonzero(mask[top])
    us = np.array([float(cols[0]) - 0.5, float(cols[-1]) + 0.5])
    vs = np.array([float(top), float(top)])
    return _pixel_rays(us, vs, camera)


_THETA = np.linspace(0.0, 2 * np.pi, 360, endpoint=False)


def _line_circle_dist(origin: np.ndarray, direction: np.ndarray, center: np.ndarray,
                      u_vec: np.ndarray, v_vec: np.ndarray, radius: float) -> float:
    """Minimum distance (mm) from a unit ray to a 3D circle."""
    ring = (center[None, :] + radius * (np.cos(_THETA)[:, None] * u_vec
                                        + np.sin(_THETA)[:, None] * v_vec))
    return float(np.min(np.linalg.norm(np.cross(ring - origin, direction), axis=1)))


def _ray_top(top_origins: np.ndarray, top_directions: np.ndarray, slopes: tuple[float, float],
             base: tuple[float, float], u_vec: np.ndarray, v_vec: np.ndarray,
             radius: float, lo: float, hi: float) -> tuple[float, float, float]:
    """Triangulate the rim height from grazing top rays; mm throughout.

    Each ray takes the lowest height whose line-to-rim-circle distance is
    within 0.05 mm of its best over a 0.5 mm scan refined to 0.1 mm; the
    lowest near-minimum is the rim crossing rather than the ray's upper
    wall-cylinder exit. Returns (median height, 1.4826*MAD scale, max-min
    spread); the spread exposes per-camera calibration inconsistencies
    that the median would hide. Raises _FitError when non-finite.
    """
    ax, ay = slopes
    bx, by = base
    heights = []
    for origin, direction in zip(top_origins, top_directions):
        def dist(h: float) -> float:
            return _line_circle_dist(origin, direction, np.array([ax * h + bx, ay * h + by, h]),
                                     u_vec, v_vec, radius)

        grid = np.arange(lo, hi + 1e-9, 0.5)
        best = min(dist(float(h)) for h in grid) + 0.05
        coarse = next((float(h) for h in grid if dist(float(h)) <= best), None)
        if coarse is None:
            raise _FitError('non-finite top')
        fine = np.arange(max(lo, coarse - 0.5), min(hi, coarse + 0.5) + 1e-9, 0.1)
        refined = next((float(h) for h in fine if dist(float(h)) <= best), coarse)
        heights.append(refined)
    heights = np.asarray(heights)
    median = float(np.median(heights))
    scale = float(1.4826 * np.median(np.abs(heights - median)))
    spread = float(heights.max() - heights.min())
    if not all(np.isfinite(v) for v in (median, scale, spread)):
        raise _FitError('non-finite top')
    return median, scale, spread


def _ray_gaps(params: np.ndarray, origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Skew-line distance from each ray to the cylinder axis, minus radius (mm).

    params is [ax, ay, bx, by, r]: axis direction [ax, ay, 1], axis point
    [bx, by, 0], radius r.
    """
    axis = np.array([params[0], params[1], 1.0])
    axis /= np.linalg.norm(axis)
    center = np.array([params[2], params[3], 0.0])
    normal = np.cross(directions, axis)
    denom = np.maximum(np.linalg.norm(normal, axis=1), 1e-9)
    return np.abs(np.sum((origins - center) * normal, axis=1)) / denom - params[4]


def _refine_scipy(origins: np.ndarray, directions: np.ndarray, init: np.ndarray, delta_mm: float):
    """Robust tangent-ray cylinder fit with SciPy Huber loss; mm throughout."""
    if not HAVE_SCIPY:
        raise _FitError('SciPy unavailable')
    lower = [-np.inf, -np.inf, -np.inf, -np.inf, 0.0]
    upper = [np.inf] * 5
    try:
        result = least_squares(_ray_gaps, np.asarray(init, float), args=(origins, directions),
                               loss='huber', f_scale=delta_mm, bounds=(lower, upper), verbose=0)
    except (ValueError, RuntimeError) as exc:
        raise _FitError(f'ray solver failed: {exc}') from exc
    params = np.asarray(result.x, float)
    if not result.success or not np.isfinite(params).all() or params[4] <= 0:
        raise _FitError('ray solver did not converge')
    gaps = _ray_gaps(params, origins, directions)
    if not np.isfinite(gaps).all():
        raise _FitError('non-finite ray gaps')
    return params, gaps, _huber_weights(gaps, delta_mm)


def _refine_numpy(origins: np.ndarray, directions: np.ndarray, init: np.ndarray,
                  delta_mm: float, max_iterations: int):
    """Robust tangent-ray cylinder fit by Gauss-Newton IRLS; mm throughout."""
    params = np.asarray(init, float).copy()
    if not np.isfinite(params).all() or params[4] <= 0:
        raise _FitError('degenerate ray initialization')
    for _ in range(max_iterations):
        gaps = _ray_gaps(params, origins, directions)
        if not np.isfinite(gaps).all():
            raise _FitError('non-finite ray gaps')
        scale = np.sqrt(_huber_weights(gaps, delta_mm))
        steps = 1e-6 * (1 + np.abs(params))
        columns = [(_ray_gaps(params + step * unit, origins, directions) - gaps) / step
                   for step, unit in zip(steps, np.eye(5))]
        jacobian = np.column_stack(columns)
        if not np.isfinite(jacobian).all():
            raise _FitError('non-finite ray Jacobian')
        step, _, rank, _ = np.linalg.lstsq(jacobian * scale[:, None], -(gaps * scale), rcond=None)
        if rank < 5:
            raise _FitError('rank-deficient ray fit')
        params = params + step
        if float(np.max(np.abs(step) / (1 + np.abs(params)))) < 1e-9:
            break
        if not np.isfinite(params).all() or params[4] <= 0:
            raise _FitError('divergent ray fit')
    gaps = _ray_gaps(params, origins, directions)
    if not np.isfinite(params).all() or params[4] <= 0 or not np.isfinite(gaps).all():
        raise _FitError('non-finite ray fit')
    return params, gaps, _huber_weights(gaps, delta_mm)


def _refine_rays(origins: np.ndarray, directions: np.ndarray, init: np.ndarray,
                 config: MetrologyConfig):
    """Primary ray refinement (SciPy when available) with NumPy fallback."""
    if HAVE_SCIPY:
        try:
            return _refine_scipy(origins, directions, init, config.huber_delta_mm)
        except _FitError:
            pass
    return _refine_numpy(origins, directions, init, config.huber_delta_mm, config.max_iterations)


def _failed(rec: Reconstruction, reasons: list[str], coverage: float) -> MeasurementResult:
    """Assemble a validated failed record with identity pose and null values."""
    codes = list(dict.fromkeys(c for c in reasons
                               if isinstance(c, str) and _CODE_PATTERN.match(c))) or ['SCHEMA_INVALID']
    ids = [v if isinstance(v, str) else 'invalid' for v in (rec.run_id, rec.trigger_id, rec.cell_id)]
    result = MeasurementResult(
        run_id=ids[0], trigger_id=ids[1], cell_id=ids[2], status='failed',
        reason_codes=codes,
        T_world_from_cell_est={'R': np.eye(3).tolist(), 't_mm': [0.0, 0.0, 0.0]},
        diameter_mm=None, height_mm=None, ovality_mm=None, uncertainty_mm=None,
        per_quantity_uncertainty_mm={'diameter_mm': None, 'height_mm': None, 'ovality_mm': None},
        coverage=float(coverage),
        features=[Feature(_DENT_NAME, None, False, ['NOT_OBSERVABLE']),
                  Feature(_BULGE_NAME, None, False, codes)])
    return MeasurementResult.from_dict(result.to_dict())


def _usable_cameras(rec: Reconstruction, cal: CalibrationSet) -> list[str] | str:
    """Return sorted used camera IDs, or a reason code when calibration is unusable."""
    try:
        CalibrationSet.from_dict(cal.to_dict())
    except (ValueError, TypeError, KeyError, AttributeError):
        return 'CALIBRATION_INVALID'
    if (cal.run_id != rec.run_id or cal.reference_frame != 'world'
            or cal.schema_version != _SCHEMA_VERSION or cal.status != 'ok'):
        return 'CALIBRATION_INVALID'
    used = rec.camera_ids_used
    if (not isinstance(used, list) or len(used) < 2 or len(set(used)) != len(used)
            or any(not isinstance(c, str) or not re.fullmatch(r'cam[0-9]+', c) for c in used)):
        return 'SCHEMA_INVALID'
    for cid in used:
        camera = cal.cameras.get(cid)
        if (camera is None or camera.status != 'ok'
                or camera.reprojection_rms_px > cal.max_reprojection_rms_px
                or any(v > cal.max_reprojection_rms_px for v in camera.per_view_rms_px.values())):
            return 'CALIBRATION_INVALID'
    return sorted(used, key=lambda c: int(c[3:]))


def measure(rec: Reconstruction, cal: CalibrationSet,
            config: MetrologyConfig | None = None) -> MeasurementResult:
    """Fit a robust cylinder to hull surface points and report dimensions in mm.

    Pure with respect to its inputs: no files, no global state, deterministic.
    Expected observation/fit failures return status='failed' with reason codes.
    Raises TypeError for wrong argument types (programming errors).
    """
    if not isinstance(rec, Reconstruction) or not isinstance(cal, CalibrationSet):
        raise TypeError('measure needs a Reconstruction and a CalibrationSet')
    config = config or MetrologyConfig()
    if not isinstance(config, MetrologyConfig):
        raise TypeError('config must be a MetrologyConfig')
    points = rec.points_mm
    coverage_ok = (isinstance(rec.coverage, (int, float)) and not isinstance(rec.coverage, bool)
                   and np.isfinite(rec.coverage) and 0 <= rec.coverage <= 1)
    coverage = float(rec.coverage) if coverage_ok else 0.0
    if rec.schema_version != _SCHEMA_VERSION or rec.status not in ('ok', 'failed'):
        return _failed(rec, ['SCHEMA_INVALID'], coverage)
    if (not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 3
            or not isinstance(rec.coverage, (int, float)) or isinstance(rec.coverage, bool)
            or rec.voxel_size_mm is None or isinstance(rec.voxel_size_mm, bool)
            or not isinstance(rec.voxel_size_mm, (int, float))
            or not isinstance(rec.reason_codes, list)
            or any(not isinstance(c, str) or not _CODE_PATTERN.match(c) for c in rec.reason_codes)
            or len(set(rec.reason_codes)) != len(rec.reason_codes)
            or (rec.status == 'failed' and not rec.reason_codes)
            or not isinstance(rec.camera_ids_used, list)):
        return _failed(rec, ['SCHEMA_INVALID'], coverage)
    if not np.isfinite(points).all() or not np.isfinite(rec.coverage):
        return _failed(rec, ['NON_FINITE'], coverage)
    if not 0 <= rec.coverage <= 1 or not np.isfinite(rec.voxel_size_mm) or rec.voxel_size_mm <= 0:
        return _failed(rec, ['SCHEMA_INVALID'], coverage)
    if rec.status == 'failed':
        return _failed(rec, list(rec.reason_codes), rec.coverage)
    usable = _usable_cameras(rec, cal)
    if isinstance(usable, str):
        return _failed(rec, [usable], rec.coverage)
    if not isinstance(rec.silhouettes, dict):
        return _failed(rec, ['SCHEMA_INVALID'], rec.coverage)
    for cid in usable:
        camera = cal.cameras[cid]
        expected = (camera.image_size_px[1], camera.image_size_px[0])
        mask = rec.silhouettes.get(cid)
        if (not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != expected
                or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
            return _failed(rec, ['SCHEMA_INVALID'], rec.coverage)
    if len(points) < config.min_points:
        return _failed(rec, ['FIT_FAILED'], rec.coverage)
    try:
        return _estimate(rec, cal, usable, config)
    except _FitError:
        return _failed(rec, ['FIT_FAILED'], rec.coverage)


def _estimate(rec: Reconstruction, cal: CalibrationSet, used: list[str],
              config: MetrologyConfig) -> MeasurementResult:
    """Cylinder fit, ovality/bulge estimation and k=2 uncertainty; mm throughout."""
    points = np.asarray(rec.points_mm, dtype=np.float64)
    voxel = float(rec.voxel_size_mm)
    zmin, zmax = float(points[:, 2].min()), float(points[:, 2].max())
    span = zmax - zmin
    if not np.isfinite(span) or span <= 0:
        raise _FitError('degenerate height span')
    margin = max(config.band_margin_fraction * span, voxel)
    lo, hi = zmin + margin, zmax - margin
    if lo >= hi:
        raise _FitError('degenerate lateral band')
    lateral = points[(points[:, 2] > lo) & (points[:, 2] < hi)]
    if len(lateral) < config.min_lateral_points:
        raise _FitError('too few lateral points')
    # Hull seed: axis through robust circle centers of the lower and upper
    # lateral halves. Circle fits use radial information, so symmetric
    # corner fins barely move them, while a point-weighted regression
    # follows the fins' sampling asymmetry and reports false tilt on
    # upright cells. The seed never gates; the precise tangent-ray gate
    # below is authoritative for tilt.
    zmed = float(np.median(lateral[:, 2]))
    low, high = lateral[lateral[:, 2] <= zmed], lateral[lateral[:, 2] > zmed]
    if len(low) < 6 or len(high) < 6:
        raise _FitError('degenerate axis fit')
    (clx, cly, _), _, _ = _fit_circle(low[:, :2], config)
    (chx, chy, _), _, _ = _fit_circle(high[:, :2], config)
    z_low, z_high = float(np.median(low[:, 2])), float(np.median(high[:, 2]))
    if z_high - z_low < voxel:
        raise _FitError('degenerate axis fit')
    ax = (chx - clx) / (z_high - z_low)
    ay = (chy - cly) / (z_high - z_low)
    bx = clx - ax * z_low
    by = cly - ay * z_low
    if not all(np.isfinite(v) for v in (ax, ay, bx, by)):
        raise _FitError('degenerate axis fit')
    axis = np.array([ax, ay, 1.0])
    axis /= np.linalg.norm(axis)
    across = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    norm = float(np.linalg.norm(across))
    if norm < 1e-9:
        raise _FitError('degenerate cell frame')
    u_vec, v_vec = across / norm, np.cross(axis, across / norm)
    zmid = (lo + hi) / 2
    origin = np.array([ax * zmid + bx, ay * zmid + by, zmid])

    def plane_xy(sample: np.ndarray) -> np.ndarray:
        centered = sample - origin
        return np.column_stack((centered @ u_vec, centered @ v_vec))

    # Hull circle seeds the radius; the gate tolerates few-view polygon spread.
    # The median radius seeds the ray solver: corner fins inflate the fitted
    # circle but barely move the median.
    (du, dv, hull_radius), hull_residual, _ = _fit_circle(plane_xy(lateral), config)
    if hull_radius <= 0:
        raise _FitError('non-positive radius')
    hull_tol = max(config.huber_delta_mm, config.hull_outlier_radius_fraction * hull_radius)
    if float(np.mean(np.abs(hull_residual) > hull_tol)) > config.max_outlier_fraction:
        raise _FitError('outlier fraction exceeds gate')
    seed_radius = float(np.median(np.hypot(plane_xy(lateral)[:, 0] - du,
                                           plane_xy(lateral)[:, 1] - dv)))
    if not np.isfinite(seed_radius) or seed_radius <= 0:
        raise _FitError('non-positive radius')
    # Tangent-ray refinement: unbiased with few cameras. Every used camera must
    # contribute edge rays; degenerate views fail instead of dropping silently.
    ray_sets = []
    top_sets = []
    all_stepped = True
    for cid in used:
        origins, directions, stepped = _edge_rays(rec.silhouettes[cid], cal.cameras[cid], config)
        all_stepped = all_stepped and stepped
        keep = np.linalg.norm(np.cross(directions, axis), axis=1) > 1e-6
        origins, directions = origins[keep], directions[keep]
        if len(origins) < config.min_rays_per_camera:
            raise _FitError('too few usable edge rays')
        ray_sets.append((origins, directions))
        top_sets.append(_top_rays(rec.silhouettes[cid], cal.cameras[cid]))
    if len(ray_sets) < config.min_ray_cameras:
        raise _FitError('too few ray cameras')
    origins = np.vstack([o for o, _ in ray_sets])
    directions = np.vstack([d for _, d in ray_sets])
    top_origins = np.vstack([o for o, _ in top_sets])
    top_directions = np.vstack([d for _, d in top_sets])
    if len(origins) < config.min_ray_count:
        raise _FitError('too few edge rays')
    seed_point = np.array([bx, by, 0.0]) + du * u_vec + dv * v_vec
    init = np.array([ax, ay, seed_point[0], seed_point[1], seed_radius])
    try:
        params, gaps, ray_weights = _refine_rays(origins, directions, init, config)
    except _FitError:
        upright = np.array([0.0, 0.0, seed_point[0], seed_point[1], seed_radius])
        params, gaps, ray_weights = _refine_rays(origins, directions, upright, config)
    ax, ay, bx, by, radius = (float(v) for v in params)
    if float(np.arctan(np.hypot(ax, ay))) > np.deg2rad(config.max_tilt_deg) + 1e-12:
        raise _FitError('refined tilt exceeds gate')
    if abs(radius - hull_radius) > config.ray_consistency_fraction * hull_radius:
        raise _FitError('rays disagree with hull')
    axis = np.array([ax, ay, 1.0])
    axis /= np.linalg.norm(axis)
    across = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    norm = float(np.linalg.norm(across))
    if norm < 1e-9:
        raise _FitError('degenerate cell frame')
    u_vec, v_vec = across / norm, np.cross(axis, across / norm)
    origin = np.array([ax * zmid + bx, ay * zmid + by, zmid])

    def refined_xy(sample: np.ndarray) -> np.ndarray:
        centered = sample - origin
        return np.column_stack((centered @ u_vec, centered @ v_vec))

    gap_scale = float(1.4826 * np.median(np.abs(gaps - np.median(gaps))))
    if not np.isfinite(gap_scale):
        raise _FitError('non-finite gap scale')
    # Ground sample distance at the cell center; wall and fin tolerances
    # scale with it and the voxel size. Computed before height because the
    # wall plateau needs them.
    center = np.array([ax * zmid + bx, ay * zmid + by, zmid])
    cal_terms, gsd_terms = [], []
    for cid in used:
        camera = cal.cameras[cid]
        focal = (camera.K[0][0] + camera.K[1][1]) / 2
        transform = camera.T_camera_from_world
        depth = float(np.asarray(transform['R'], float)[2] @ center + transform['t_mm'][2])
        if not np.isfinite(depth) or depth <= 0:
            raise _FitError('cell center behind camera')
        gsd_terms.append(depth / focal)
        cal_terms.append(camera.reprojection_rms_px * depth / focal)
    u_cal = float(max(cal_terms))
    gsd = float(max(gsd_terms))
    pixel_allowance = gsd / 2 if all_stepped else gsd
    wall_tol = max(3 * voxel, 1.5 * gsd)
    # Caps must exist (tilt-aware slabs cover a tilted face disk), but height
    # comes from the wall plateau: carving leaves a tapered dome above the
    # top face whose edge rings sit near the wall radius, so a wide radial
    # gate admits dome rings millimeters above the face.
    slab = 2 * radius * np.sin(np.deg2rad(config.max_tilt_deg)) + voxel
    top_slab = points[points[:, 2] >= zmax - slab]
    bottom_slab = points[points[:, 2] <= zmin + slab]
    top_interior = top_slab[np.hypot(*refined_xy(top_slab).T) < 0.7 * radius]
    bottom_interior = bottom_slab[np.hypot(*refined_xy(bottom_slab).T) < 0.7 * radius]
    if len(top_interior) < 4 or len(bottom_interior) < 4:
        raise _FitError('missing cap interior')
    radial_all = np.hypot(*refined_xy(points).T)
    lateral_refined = refined_xy(lateral)
    lateral_radii = np.hypot(lateral_refined[:, 0], lateral_refined[:, 1])
    # Consensus wall radius: the ray radius absorbs part of a local bulge,
    # which would push the true wall outside a tight gate. Each z-band of
    # near-ray lateral points votes its median radius; the 30th percentile
    # vote is the un-bulged wall, since bulges push band radii up while
    # wall bands anchor the low side. Caps never vote: their clustered
    # rows would outvote sparse lateral bands.
    net = np.abs(lateral_radii - radius) <= max(1.0, wall_tol)
    near_idx = np.flatnonzero(net)
    votes = []
    if len(near_idx) >= 16:
        order = np.argsort(lateral[near_idx][:, 2], kind='stable')
        for idx in np.array_split(order, min(12, max(2, len(near_idx) // 8))):
            if len(idx) >= 8:
                votes.append(float(np.median(lateral_radii[near_idx][idx])))
    wall_radius = float(np.percentile(votes, 30)) if len(votes) >= 2 else radius
    if not np.isfinite(wall_radius) or wall_radius <= 0:
        raise _FitError('non-positive radius')
    wall = points[np.abs(radial_all - wall_radius) <= wall_tol]
    if len(wall) < 4:
        raise _FitError('missing wall')
    # Wall plateau: per-layer wall counts. Wall layers hold the full
    # near-wall ring; dome layers hold a thinning edge ring. The wall
    # extent ends where counts fall below three quarters of the typical
    # (70th percentile) layer, which gaps such as a mid-wall bulge
    # exclusion cannot move. The bottom is belt-clipped, so it needs no
    # plateau: it anchors at the lowest wall points. Taper ambiguity for
    # the uncertainty budget comes from the wall points above the
    # plateau and the 50%-to-5% decay width.
    wall_span = float(wall[:, 2].max() - wall[:, 2].min())
    layer_w = max(voxel, wall_span * 8 / max(len(wall), 1))
    lo_edge = float(wall[:, 2].min()) - voxel / 2
    layer = np.floor((wall[:, 2] - lo_edge) / layer_w).astype(int)
    counts = np.bincount(layer, minlength=int(layer.max()) + 1)
    ref_count = float(np.percentile(counts, 70))
    if not np.isfinite(ref_count) or ref_count < 4:
        raise _FitError('missing wall')
    top_edge = max(i for i, c in enumerate(counts) if c >= 0.75 * ref_count)
    z50_edge = max(i for i, c in enumerate(counts) if c >= 0.5 * ref_count)
    z05_edge = max(i for i, c in enumerate(counts) if c >= max(1.0, 0.05 * ref_count))
    top_hi = min(lo_edge + (top_edge + 1) * layer_w, float(wall[:, 2].max()) + voxel / 2)
    excluded = float(wall[:, 2].max()) - top_hi
    u_taper = max(excluded / 2 if excluded > 0 else 0.0, (z05_edge - z50_edge) * layer_w / 2)
    # A tilted top rim spans layers; the window covers the full rim ellipse
    # so the median is its center instead of the extreme crescent. The
    # bottom references the belt: tilted rims spread upward, so only the
    # lowest slice counts and the float gate stays meaningful.
    rim_window = 2 * radius * np.sin(np.arctan(np.hypot(ax, ay))) + voxel
    top = wall[wall[:, 2] >= top_hi - rim_window - voxel / 2]
    bot_w = max(2 * voxel, rim_window / 4)
    bottom = wall[wall[:, 2] <= float(wall[:, 2].min()) + bot_w]
    if len(top) < 2 or len(bottom) < 2:
        raise _FitError('missing wall')
    z_top = float(np.median(top[:, 2])) + voxel / 2
    z_bottom = float(np.median(bottom[:, 2])) - voxel / 2
    if z_bottom > config.max_bottom_gap_mm:
        raise _FitError('hull floats above the belt')
    # Ray-top check: elevated views carve the upper wall and rim out of the
    # hull (truncation), while level views can leave a dome above the face;
    # the plateau follows either artifact. Silhouette top edges graze the
    # true rim directly, so a plateau/ray disagreement beyond pixel scale
    # hands the top to the rays -- but only when the cameras agree with
    # each other. Per-camera calibration inconsistencies (focal/depth
    # scale errors invisible to training RMS) spread the triangulation by
    # millimeters; then the rays cannot correct the plateau, and the hull
    # extent above the plateau floors the uncertainty instead.
    z_top_plateau = z_top
    # The bracket reaches above the hull: truncation hides the true rim
    # above every hull point. A median locked to a bracket edge means the
    # rim escaped the bracket, which counts as untrusted, never as truth.
    lo, hi = z_top - 5, z_top + 10
    h_ray, s_ray, spread = _ray_top(top_origins, top_directions, (ax, ay), (bx, by), u_vec,
                                    v_vec, wall_radius, lo, hi)
    # Floor at one ground pixel: symmetric views can share one subpixel
    # phase, so the inter-ray spread may miss a common edge bias.
    s_ray = max(s_ray, gsd)
    agree = max(1.0, 2 * gsd)
    trusted = spread <= agree and lo + 0.5 < h_ray < hi - 0.5
    ray_regime = trusted and abs(h_ray - z_top) > agree
    if ray_regime:
        z_top = h_ray
    height = (z_top - z_bottom) / axis[2]
    diameter = 2 * radius
    if not all(np.isfinite(v) for v in (diameter, height)) or height <= 0:
        raise _FitError('non-finite dimensions')
    # Ovality from the 2-theta harmonic of near-wall hull radii. Few-view
    # corner fins sit millimeters proud of the wall and would alias into
    # the harmonic, so fins veto the estimate instead of biasing it.
    # Bulge comes from ray gaps.
    fin_excess = float(np.percentile(lateral_radii, 99)) - wall_radius
    fin_tol = max(1.5, 4 * voxel, 2 * gsd)
    inlier_xy = lateral_refined[np.abs(lateral_radii - wall_radius) <= wall_tol]
    theta = np.arctan2(inlier_xy[:, 1], inlier_xy[:, 0]) if len(inlier_xy) else np.empty(0)
    bins = np.clip(np.floor((theta + np.pi) / (2 * np.pi) * _OVALITY_BINS).astype(int),
                    0, _OVALITY_BINS - 1)
    populated = sum(np.sum(bins == b) >= 3 for b in range(_OVALITY_BINS))
    ovality: float | None = None
    u_ovality_fit: float | None = None
    harmonics = np.column_stack((np.ones_like(theta), np.cos(2 * theta), np.sin(2 * theta)))
    radii = np.hypot(inlier_xy[:, 0], inlier_xy[:, 1]) if len(inlier_xy) else np.empty(0)
    if len(radii):
        solution, _, rank, _ = np.linalg.lstsq(harmonics, radii, rcond=None)
    else:
        solution, rank = np.zeros(3), 0
    if (rec.coverage >= config.min_coverage and fin_excess <= fin_tol
            and len(radii) >= config.min_feature_points
            and populated >= config.min_ovality_bins and rank == 3):
        _, amp_c, amp_s = (float(v) for v in solution)
        ovality = 4 * float(np.hypot(amp_c, amp_s))
        u_ray = 4 * gap_scale * float(np.sqrt(2 / max(len(origins), 8)))
        resid_rms = float(np.sqrt(np.mean((harmonics @ solution - radii) ** 2)))
        u_harm = 4 * resid_rms / np.sqrt(max(len(radii), 1))
        u_ovality_fit = float(np.sqrt(u_ray ** 2 + u_harm ** 2))
    bulge: float | None = None
    if rec.coverage >= config.min_coverage and len(origins) >= config.min_feature_points:
        bulge = max(0.0, float(np.percentile(gaps, 99)))
    # k=2 uncertainty: estimator noise, calibration RMS on the object plane,
    # the dome taper width, plus linear discretization allowances
    # (pixel edges, voxel layers).
    u_quant = voxel / np.sqrt(12)
    u_diameter_fit = 2 * gap_scale / np.sqrt(max(1, len(origins) / 16))
    u_top = float(np.std(top[:, 2], ddof=1) / np.sqrt(len(top))) if len(top) >= 2 else voxel / 2
    u_bottom = float(np.std(bottom[:, 2], ddof=1) / np.sqrt(len(bottom))) if len(bottom) >= 2 else voxel / 2
    # Ray regime: the top comes from triangulated rim tangents, so its
    # scatter is the inter-ray scale and voxel terms cover the bottom only.
    u_top_eff = s_ray if ray_regime else u_top
    u_height_fit = float(np.sqrt(u_top_eff ** 2 + u_bottom ** 2 + (voxel / 4) ** 2))
    # Tilt floats the bottom face center above the belt clip by up to r*sin(tilt);
    # the unseen bottom face cannot correct this, so it enters the budget.
    u_tilt_bottom = radius * np.sin(np.arctan(np.hypot(ax, ay)))
    u_diameter = 2 * float(np.sqrt(u_cal ** 2 + u_diameter_fit ** 2)) + pixel_allowance
    n_quant = 1 if ray_regime else 2
    taper_term = 0.0 if ray_regime else u_taper ** 2
    u_height = (2 * float(np.sqrt(n_quant * u_quant ** 2 + u_cal ** 2 + u_height_fit ** 2
                                  + u_tilt_bottom ** 2 + taper_term)) + voxel / 2)
    if not trusted:
        # Artifact floor: uncorrectable top artifacts (truncation below the
        # face, dome above it) hide inside the hull extent above the wall
        # plateau; half that extent, past the expected top voxel layer,
        # floors the half-width so the height straddles instead of failing.
        artifact = max(0.0, zmax - z_top_plateau - voxel / 2) / 2
        u_height = max(u_height, artifact)
    per_quantity = {'diameter_mm': u_diameter, 'height_mm': u_height, 'ovality_mm': None}
    if ovality is not None and u_ovality_fit is not None:
        per_quantity['ovality_mm'] = (2 * float(np.sqrt(u_quant ** 2 + u_cal ** 2 + u_ovality_fit ** 2))
                                      + voxel / 2)
    u_bulge: float | None = None
    if bulge is not None:
        u_bulge = 2 * float(np.sqrt(u_cal ** 2 + gap_scale ** 2)) + pixel_allowance
    if not all(np.isfinite(v) for v in (u_diameter, u_height)
               + (() if per_quantity['ovality_mm'] is None else (per_quantity['ovality_mm'],))
               + (() if u_bulge is None else (u_bulge,))):
        raise _FitError('non-finite uncertainty')
    rotation = np.column_stack((u_vec, v_vec, axis))
    bottom_center = np.array([ax * z_bottom + bx, ay * z_bottom + by, z_bottom])
    codes: list[str] = []
    if rec.coverage < config.min_coverage:
        codes.append('LOW_COVERAGE')
    if ovality is None or bulge is None:
        codes.append('NOT_OBSERVABLE')
    result = MeasurementResult(
        run_id=rec.run_id, trigger_id=rec.trigger_id, cell_id=rec.cell_id, status='ok',
        reason_codes=codes,
        T_world_from_cell_est={'R': rotation.tolist(), 't_mm': [float(v) for v in bottom_center]},
        diameter_mm=float(diameter), height_mm=float(height),
        ovality_mm=None if ovality is None else float(ovality),
        uncertainty_mm=float(max(u for u in per_quantity.values() if u is not None)),
        per_quantity_uncertainty_mm={k: None if v is None else float(v)
                                     for k, v in per_quantity.items()},
        coverage=float(rec.coverage),
        features=[Feature(_DENT_NAME, None, False, ['NOT_OBSERVABLE']),
                  Feature(_BULGE_NAME, None if bulge is None else float(bulge),
                          bulge is not None, [] if bulge is not None else ['NOT_OBSERVABLE'],
                          None if u_bulge is None else float(u_bulge))])
    return MeasurementResult.from_dict(result.to_dict())
