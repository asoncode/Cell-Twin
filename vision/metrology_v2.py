"""Direct multi-view geometric metrology (v2).

V1 fits a cylinder to hull surface points and derives height from a wall
plateau: both inherit voxel discretization, dome/truncation artifacts, and
the wide uncertainty that forces every decision inconclusive. Diagnosis
(docs/research/STUDY2.md) showed the v1 tangent-ray diameter path is
unbiased to ~0.005 mm given good inputs, while height needs direct rim
triangulation and ovality needs a ray-based ellipse fit.

V2 therefore measures from calibrated rays, using the hull only as an axis
seed and a cross-check:

* diameter: robust tangent-ray circle refinement (shared v1 machinery),
* height: multi-row rim-circle triangulation minus a belt-anchored bottom,
* ovality: elliptical-cylinder fit to tangent rays (NEW: v1's hull
  harmonic is vetoed by few-view corner fins),
* bulge: 99th percentile ray gap (shared v1 concept),
* uncertainty: calibrated residual allowances from development data
  (docs/research/STUDY2.md §uncertainty), verified by held-out coverage.

Output uses the v1 :class:`~vision.metrology.MeasurementResult` schema
unchanged. Untrusted geometry fails closed (``FIT_FAILED``); nothing is
invented. No truth is read.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np
from scipy.optimize import least_squares

from vision.metrology import (
    Feature,
    MeasurementResult,
    MetrologyConfig,
    _edge_rays,
    _fit_circle,
    _FitError,
    _pixel_rays,
    _ray_gaps,
    _refine_rays,
)
from vision.reconstruction_v2 import estimate_rim_top, project_points


@dataclass(frozen=True)
class MetrologyV2Config:
    """v2 estimator controls; distances in mm."""

    min_points: int = 200
    min_ray_cameras: int = 2
    min_ray_count: int = 200
    max_tilt_deg: float = 2.0
    ray_consistency_fraction: float = 0.05
    min_coverage: float = 0.8
    min_feature_points: int = 200
    huber_delta_mm: float = 0.5
    # Uncertainty calibration (STUDY2.md §uncertainty). Micro-guards
    # ride inside the formal propagation; Type-A floors (max with the
    # formal value) cover the 33-cell dev residual envelope and are
    # verified by held-out coverage. The bulge null bias is the dev
    # mean null reading (extreme-value bias of a max over ~190 rows),
    # subtracted before reporting (blank correction).
    edge_allowance_mm: float = 0.005
    rim_allowance_mm: float = 0.005
    ovality_allowance_mm: float = 0.005
    cal_diff_mm: float = 0.010
    floor_diameter_mm: float = 0.030
    floor_height_mm: float = 0.050
    floor_ovality_mm: float = 0.065
    floor_bulge_mm: float = 0.050
    bulge_null_bias_mm: float = 0.0735
    # Belt-seating 1-sigma floor: cells rest at z=0 by station design;
    # covers bottom-face flatness and belt compliance (Type B).
    seating_sigma_mm: float = 0.010
    # Inter-view rim-height agreement gate (mm); see estimate comment.
    max_view_spread_mm: float = 0.20


def _failed(rec, reasons: list[str], coverage: float) -> MeasurementResult:
    codes = list(dict.fromkeys(reasons)) or ["FIT_FAILED"]
    ids = [getattr(rec, v, "invalid") for v in ("run_id", "trigger_id", "cell_id")]
    ids = [v if isinstance(v, str) else "invalid" for v in ids]
    result = MeasurementResult(
        run_id=ids[0], trigger_id=ids[1], cell_id=ids[2], status="failed",
        reason_codes=codes,
        T_world_from_cell_est={"R": np.eye(3).tolist(), "t_mm": [0.0, 0.0, 0.0]},
        diameter_mm=None, height_mm=None, ovality_mm=None, uncertainty_mm=None,
        per_quantity_uncertainty_mm={"diameter_mm": None, "height_mm": None,
                                     "ovality_mm": None},
        coverage=float(coverage),
        features=[Feature("dent_depth_mm", None, False, ["NOT_OBSERVABLE"]),
                  Feature("bulge_max_mm", None, False, codes)])
    return MeasurementResult.from_dict(result.to_dict())


def _validate(rec, cal) -> tuple[list[str], float]:
    """Shared input checks; returns (used camera ids, coverage) or raises."""
    from vision.calibration import CalibrationSet
    from vision.reconstruction import Reconstruction

    if not isinstance(rec, Reconstruction):
        raise TypeError("measure2 needs a Reconstruction")
    if not isinstance(cal, CalibrationSet):
        raise TypeError("measure2 needs a CalibrationSet")
    try:
        CalibrationSet.from_dict(cal.to_dict())
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise _FitError("bad calibration") from exc
    if (cal.run_id != rec.run_id or cal.reference_frame != "world"
            or cal.schema_version != "1.0" or cal.status != "ok"):
        raise _FitError("bad calibration")
    pts = rec.points_mm
    if (not isinstance(pts, np.ndarray) or pts.ndim != 2 or pts.shape[1] != 3
            or not np.isfinite(pts).all()):
        raise _FitError("bad points")
    coverage = float(rec.coverage) if np.isfinite(rec.coverage) else 0.0
    if rec.status != "ok":
        raise _FitError("bad reconstruction")
    used = rec.camera_ids_used
    if (not isinstance(used, list) or len(used) < 2 or len(set(used)) != len(used)):
        raise _FitError("bad camera list")
    for cid in used:
        camera = cal.cameras.get(cid)
        if (camera is None or camera.status != "ok"
                or camera.reprojection_rms_px > cal.max_reprojection_rms_px
                or any(v > cal.max_reprojection_rms_px
                       for v in camera.per_view_rms_px.values())):
            raise _FitError("bad camera calibration")
        expected = (camera.image_size_px[1], camera.image_size_px[0])
        mask = rec.silhouettes.get(cid)
        if (not isinstance(mask, np.ndarray) or mask.dtype != bool
                or mask.shape != expected or mask[0].any() or mask[-1].any()
                or mask[:, 0].any() or mask[:, -1].any()):
            raise _FitError("bad silhouette")
    return sorted(used, key=lambda c: int(c[3:])), coverage


_THETA = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
_COS, _SIN = np.cos(_THETA), np.sin(_THETA)


def _ray_graze_z(origins, directions, ax, ay, bx, by):
    """Grazing height of each ray (mm): closest approach to the axis line.

    For a tangent ray this is exactly the contact height, independent
    of radius. Used only to exclude bulge-band rays from the second
    circle pass.
    """
    axis = np.array([ax, ay, 1.0])
    axis /= np.linalg.norm(axis)
    center = np.array([bx, by, 0.0])
    w = origins - center
    u = directions - np.outer(directions @ axis, axis)
    v = w - np.outer(w @ axis, axis)
    uu = np.einsum("ij,ij->i", u, u)
    vu = np.einsum("ij,ij->i", v, u)
    t = -vu / np.maximum(uu, 1e-12)
    return origins[:, 2] + t * directions[:, 2]


def _arc_walk_from(mask, tip, max_rows=150):
    """Walk one arc from a tip inward; returns (arc rows, shoulder row).

    Proceeds inward while the span widens, stopping at the wall plateau
    (4+ constant rows), a strict narrowing (wall taper past the arc
    maximum), or max_rows (pure safety cap; the belt arc alone spans
    ~84 rows). Sparse tip rows (<8 px) are skipped. Raises _FitError
    when too few arc rows exist.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) < 8:
        raise _FitError("too few silhouette rows")
    order = rows if tip == int(rows[0]) else rows[::-1]
    widths = np.array([int(mask[int(r)].sum()) for r in order])
    collected = []
    plateau, prev = 0, -1
    for row, width in zip(order, widths):
        if len(collected) >= max_rows:
            break
        if width < 8:
            continue
        if prev >= 0:
            if width < prev:
                break
            plateau = plateau + 1 if width == prev else 0
            if plateau >= 4 and len(collected) >= 6:
                break
        prev = width
        collected.append(int(row))
    if len(collected) < 6:
        raise _FitError("too few arc rows")
    return collected, collected[-1]


def _arc_walk(mask, camera, max_rows=150):
    """Walk the rim arc; returns (arc rows, tip row, shoulder row).

    The rim tip is the extreme row whose center ray points more upward
    (v1 rule); both extremes are arc tips (rim above, belt contact
    below), so a width comparison cannot tell them apart.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) < 8:
        raise _FitError("too few silhouette rows")
    edge = [int(rows[0]), int(rows[-1])]
    centers = []
    for row in edge:
        cols = np.flatnonzero(mask[row])
        if not len(cols):
            raise _FitError("empty rim row")
        centers.append((float(cols[0]) + float(cols[-1])) / 2)
    _, dirs = _pixel_rays(np.asarray(centers),
                          np.asarray([float(r) for r in edge]), camera)
    tip = edge[0] if dirs[0, 2] >= dirs[1, 2] else edge[1]
    collected, shoulder = _arc_walk_from(mask, tip, max_rows)
    return collected, tip, shoulder


def _fit_conic(points):
    """Direct least-squares ellipse (Fitzgibbon) in normalized coords.

    Returns (conic (A, B, C, D, E, F), mux, muy, s) with the conic in
    normalized coordinates u'=(u-mux)/s. Raises _FitError when the
    solution is not an ellipse. Deterministic; needs >= 6 points.
    """
    pts = np.asarray(points, float)
    if len(pts) < 12:
        raise _FitError("too few conic points")
    mux, muy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    s = float(max(pts[:, 0].std(), pts[:, 1].std(), 1.0))
    x, y = (pts[:, 0] - mux) / s, (pts[:, 1] - muy) / s
    d1 = np.column_stack((x * x, x * y, y * y))
    d2 = np.column_stack((x, y, np.ones_like(x)))
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    try:
        tmp = np.linalg.solve(s3, s2.T)
    except np.linalg.LinAlgError as exc:
        raise _FitError("singular conic fit") from exc
    m = s1 - s2 @ tmp
    c_inv = np.array([[0.0, 0.0, 0.5], [0.0, -1.0, 0.0], [0.5, 0.0, 0.0]])
    c1 = np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 0.0], [2.0, 0.0, 0.0]])
    try:
        _, vecs = np.linalg.eig(c_inv @ m)
    except np.linalg.LinAlgError as exc:
        raise _FitError("conic eigensolve failed") from exc
    # The ellipse minimizes cost under 4AC-B^2=1; test all three
    # eigenvectors (C^-1 M is non-symmetric, so eigenvalue ordering is
    # unreliable) and keep the valid minimum-cost real part.
    best, best_cost = None, np.inf
    for j in range(vecs.shape[1]):
        v = vecs[:, j]
        if not np.isfinite(v).all():
            continue
        a1 = np.real(v)
        q = float(a1 @ c1 @ a1)
        if q <= 1e-12:
            continue
        a1 = a1 / math.sqrt(q)
        cost = float(a1 @ m @ a1)
        if np.isfinite(cost) and cost < best_cost:
            best, best_cost = a1, cost
    if best is None:
        raise _FitError("non-elliptic conic")
    a = np.concatenate((best, -tmp @ best))
    if not np.isfinite(a).all() or 4 * a[0] * a[2] - a[1] ** 2 <= 0:
        raise _FitError("non-elliptic conic")
    return a, mux, muy, s


def _rim_arc_rays(mask, camera, max_rows=150, resample=True):
    """Rim-arc rays, optionally resampled at a 2D ellipse fit.

    Raw arc staircases carry one coherent subpixel phase per view (~4
    effective samples), which limits rim height to +/-0.06 mm. The
    back-rim arc is exactly half a projected ellipse, so fitting the
    conic to the edge pixels and resampling each kept row at the conic
    intersection beats the phase limit for centroid-like parameters
    (height, radius). Shape parameters (ovality) use raw span ends
    instead: the half-arc leaves each view's ellipse axes weakly
    constrained, and resampling would imprint per-view extrapolation
    errors as false ovality (dev: +0.16 mm). Rows the conic misses
    (shoulders) are skipped; a failed conic falls back to raw span
    ends rather than failing the measurement.
    """
    collected, _, _ = _arc_walk(mask, camera, max_rows)
    rows = collected[:-3] if len(collected) > 9 else collected
    raw = []
    for row in rows:
        cols = np.flatnonzero(mask[row])
        if len(cols) < 8:
            continue
        raw.append((row, float(cols[0]) - 0.5, float(cols[-1]) + 0.5))
    if len(raw) < 6:
        raise _FitError("too few rim rows")
    if not resample:
        us = [u for _, l, r in raw for u in (l, r)]
        vs = [float(v) for v, _, _ in raw for _ in (0, 1)]
        return _pixel_rays(np.asarray(us), np.asarray(vs), camera)
    pts = np.array([[u, v] for v, l, r in raw for u in (l, r)])
    try:
        conic, mux, muy, s = _fit_conic(pts)
        # Geometric prefilter (Sampson distance) + refit, deterministic.
        x = (pts[:, 0] - mux) / s
        y = (pts[:, 1] - muy) / s
        f = (conic[0] * x * x + conic[1] * x * y + conic[2] * y * y
             + conic[3] * x + conic[4] * y + conic[5])
        gx = 2 * conic[0] * x + conic[1] * y + conic[3]
        gy = conic[1] * x + 2 * conic[2] * y + conic[4]
        samp = np.abs(f) / np.sqrt(np.maximum(gx * gx + gy * gy, 1e-12)) * s
        kept = pts[samp <= 1.5]
        if len(kept) >= 12:
            conic, mux, muy, s = _fit_conic(kept)
        a, b, c, d, e = conic[0], conic[1], conic[2], conic[3], conic[4]
        us, vs = [], []
        for row, _, _ in raw:
            yn = (float(row) - muy) / s
            qa = a
            qb = b * yn + d
            qc = c * yn * yn + e * yn + conic[5]
            disc = qb * qb - 4 * qa * qc
            if abs(qa) < 1e-12 or disc < 0:
                continue
            root = math.sqrt(disc) / (2 * qa)
            mid = -qb / (2 * qa)
            ends = (mid - root, mid + root)
            if any(abs(un) > 3.0 for un in ends):
                continue
            for un in ends:
                us.append(un * s + mux)
                vs.append(float(row))
        if len(us) >= 12:
            return _pixel_rays(np.asarray(us), np.asarray(vs), camera)
    except _FitError:
        pass
    us = [u for _, l, r in raw for u in (l, r)]
    vs = [float(v) for v, _, _ in raw for _ in (0, 1)]
    return _pixel_rays(np.asarray(us), np.asarray(vs), camera)


def _wall_edge_bulge(mask, camera, gsd_mm_per_px, max_rows=150,
                     exclude_v=None):
    """Max outward wall-edge deviation per side, in mm.

    Wall rows run between the belt-arc and rim-arc shoulders (both
    arcs walked and excluded, inset 2 rows). Each side's column
    staircase is Huber-fitted with a
    parabola (a line reports the perspective contour bow as a bulge;
    the parabola absorbs it while staying too stiff to follow a local
    bump). Two passes: the first locates the peak row, the second
    refits excluding +/-27 rows around it so the bump cannot pull the
    baseline; the smoothed (21-row) outward residual peak against the
    clean fit is the side's reading (a max over ~190 rows needs wide
    smoothing: 9 rows leave a ~0.13 mm noise peak, 21 rows ~0.08 mm,
    while a sigma-12 mm bulge dilutes only ~10%). Fitting absorbs the
    edge-phase
    beat that corrupts per-row means (dev: +/-0.15 mm slice swings from
    subpixel phase alignment). When exclude_v is given (consensus
    bulge row from all edges), the first pass is skipped and the
    exclusion centers on it: a diluted bump can lose argmax to a noise
    peak on individual edges (dev: 3/8 edges mislocate), but the
    consensus across edges is robust. Returns (left peak, right peak)
    in mm plus the two peak pixels ((u, v) edge coordinates) for
    bulge-band localization. Raises _FitError when too few wall rows
    exist.
    """
    rows_all = np.flatnonzero(mask.any(axis=1))
    _, tip, rim_shoulder = _arc_walk(mask, camera, max_rows)
    belt_tip = int(rows_all[0] if tip == int(rows_all[-1]) else rows_all[-1])
    _, belt_shoulder = _arc_walk_from(mask, belt_tip, max_rows)
    lo, hi = sorted((rim_shoulder, belt_shoulder))
    wall = [int(r) for r in rows_all if lo + 2 <= r <= hi - 2]
    if len(wall) < 60:
        raise _FitError("too few wall rows")
    rr = np.asarray(wall, float)
    xc = rr - float(np.median(rr))
    out, peaks = [], []
    for side, sign in ((0, 1.0), (-1, -1.0)):
        cols = np.array([np.flatnonzero(mask[r])[side] for r in wall], float)

        def fit(xx, yy):
            def resid(p):
                return p[0] * xx * xx + p[1] * xx + p[2] - yy

            try:
                sol = least_squares(
                    resid, np.array([0.0, 0.0, float(np.median(yy))]),
                    loss="huber", f_scale=0.5, max_nfev=100)
            except (ValueError, TypeError) as exc:
                raise _FitError(f"edge curve failed: {exc}") from exc
            if not sol.success or not np.isfinite(sol.cost):
                raise _FitError("edge curve failed")
            return sol.x

        if exclude_v is None:
            p1 = fit(xc, cols)
            dev1 = sign * (p1[0] * xc * xc + p1[1] * xc + p1[2] - cols)
            center = int(np.argmax(dev1))
            keep = (np.arange(len(wall)) < center - 27) | (
                np.arange(len(wall)) > center + 27)
        else:
            keep = np.abs(rr - float(exclude_v)) > 27.0
        if int(keep.sum()) < 30:
            raise _FitError("too few wall rows")
        p2 = fit(xc[keep], cols[keep])
        dev = sign * (p2[0] * xc * xc + p2[1] * xc + p2[2] - cols) * gsd_mm_per_px
        smooth = np.convolve(np.pad(dev, 10, mode="edge"), np.full(21, 1 / 21),
                             mode="valid")
        peak = float(smooth.max())
        if not np.isfinite(peak):
            raise _FitError("non-finite edge deviation")
        out.append(max(0.0, peak))
        k = int(np.argmax(smooth))
        edge_u = float(cols[k] - 0.5 if side == 0 else cols[k] + 0.5)
        peaks.append((edge_u, float(wall[k])))
    return out[0], out[1], peaks


def _rim_ring(params):
    """(180, 3) samples of the rim ellipse.

    params = [cx, cy, h, rm, ex, ey]: center, height, mean radius, and
    Cartesian ellipticity (delta*cos2phi, delta*sin2phi) with
    delta=(a-b)/2. Cartesian form keeps the Jacobian smooth at zero
    (polar delta/phi is singular there, unidentifiable on circles).
    Ovality = 2(a-b) = 4*delta.
    """
    cx, cy, h, rm, ex, ey = params
    delta = math.hypot(ex, ey)
    phi = math.atan2(ey, ex) / 2.0
    a, b = rm + delta, rm - delta
    cp, sp = math.cos(phi), math.sin(phi)
    px = a * _COS * cp - b * _SIN * sp
    py = a * _COS * sp + b * _SIN * cp
    return np.column_stack((cx + px, cy + py, np.full_like(px, h)))


def _rim_residuals(params, origins, directions):
    """Min point-ray distance from each ray to the rim ellipse ring (mm).

    The minimum over ring samples is parabolically refined: raw
    sample-snapping (0.8 mm spacing at 180 samples) lets the fit cheat
    by aligning samples rather than the curve, scattering height by
    +/-0.05 mm even with perfect calibration.
    """
    ring = _rim_ring(params)
    if not np.isfinite(ring).all():
        return np.full(len(origins), 1e6)
    rel = ring[None, :, :] - origins[:, None, :]
    dist = np.linalg.norm(np.cross(rel, directions[:, None, :]), axis=2)
    k = np.argmin(dist, axis=1)
    n = dist.shape[1]
    y1 = dist[np.arange(len(origins)), k]
    y0 = dist[np.arange(len(origins)), (k - 1) % n]
    y2 = dist[np.arange(len(origins)), (k + 1) % n]
    denom = y0 - 2 * y1 + y2
    interior = (y1 < y0) & (y1 < y2) & (np.abs(denom) > 1e-12)
    refined = y1 - 0.125 * (y0 - y2) ** 2 / np.where(interior, denom, 1.0)
    return np.where(interior, np.minimum(refined, y1), y1)


def _fit_circle_stage(O, D, init, delta_mm):
    """Robust (Huber) 4-param rim circle [cx, cy, h, rm]."""
    init = np.asarray(init, float)

    def resid(p):
        return _rim_residuals([p[0], p[1], p[2], p[3], 0.0, 0.0], O, D)

    lower = [init[0] - 2.0, init[1] - 2.0, init[2] - 1.5, 20.0]
    upper = [init[0] + 2.0, init[1] + 2.0, init[2] + 1.5, 26.0]
    try:
        sol = least_squares(resid, init, loss="huber", f_scale=delta_mm,
                            bounds=(lower, upper), max_nfev=100)
    except (ValueError, TypeError) as exc:
        raise _FitError(f"rim circle failed: {exc}") from exc
    if not sol.success or not np.isfinite(sol.cost):
        raise _FitError("rim circle failed")
    out = resid(sol.x)
    if not np.isfinite(out).all():
        raise _FitError("rim circle failed")
    return sol.x, out


def _per_view_rim_spread(byview, cx, cy, h_init, rm, delta_mm):
    """Max-min per-view rim height with center and radius fixed (mm).

    Each view's arc minimizes the Huber cost over height on a 0.1 mm
    grid (+/-1.5 mm, parabolically refined): a single arc leaves (h,
    rm) ill-conditioned for gradient optimizers, but height alone is
    total and exact by grid search. The spread exposes single-view
    corruption (calibration faults, segmentation damage) that the
    joint fit would average into a biased height. Raises _FitError
    when any view has no finite cost.
    """
    hs = []
    grid = h_init + 0.1 * np.arange(-15, 16)
    for cid in sorted(byview):
        o, d = byview[cid]
        costs = []
        for h in grid:
            r = _rim_residuals([cx, cy, float(h), rm, 0.0, 0.0], o, d)
            if not np.isfinite(r).all():
                costs.append(np.inf)
            else:
                costs.append(float(np.sum(np.minimum(r, delta_mm) ** 2)))
        costs = np.asarray(costs)
        k = int(np.argmin(costs))
        if not np.isfinite(costs[k]):
            raise _FitError("per-view rim failed")
        h_best = float(grid[k])
        if 0 < k < len(grid) - 1 and all(
                np.isfinite(costs[k - 1:k + 2])):
            y0, y1, y2 = costs[k - 1], costs[k], costs[k + 1]
            denom = y0 - 2 * y1 + y2
            if abs(denom) > 1e-12:
                h_best += float(0.05 * (y0 - y2) / denom)
        if not np.isfinite(h_best):
            raise _FitError("non-finite per-view height")
        hs.append(h_best)
    if not hs:
        raise _FitError("no per-view heights")
    return float(max(hs) - min(hs))


def _fit_rim_ellipse(O, D, circle, delta_mm):
    """Robust (Huber) 6-param rim ellipse from the circle stage."""
    cx, cy, h, rm = (float(v) for v in circle)
    init = np.array([cx, cy, h, rm, 0.0, 0.0])
    lower = [cx - 2.0, cy - 2.0, h - 1.5, 20.0, -0.5, -0.5]
    upper = [cx + 2.0, cy + 2.0, h + 1.5, 26.0, 0.5, 0.5]
    try:
        sol = least_squares(_rim_residuals, init, args=(O, D), loss="huber",
                            f_scale=delta_mm, bounds=(lower, upper),
                            max_nfev=300)
    except (ValueError, TypeError) as exc:
        raise _FitError(f"rim ellipse failed: {exc}") from exc
    if not sol.success or not np.isfinite(sol.cost):
        raise _FitError("rim ellipse failed")
    out = _rim_residuals(sol.x, O, D)
    if not np.isfinite(out).all():
        raise _FitError("rim ellipse failed")
    return sol.x, out


def measure2(rec, cal, config: MetrologyV2Config | None = None) -> MeasurementResult:
    """Direct multi-view measurement; v1 ``MeasurementResult`` schema."""
    config = config or MetrologyV2Config()
    # Tighter Huber knee than v1 (0.5): local bulge rays (gaps ~0.35 mm)
    # must downweight so the body-diameter fit excludes the bulge band,
    # while edge noise (~0.08 mm) stays in the linear region. The bulge
    # itself is reported separately as a feature, never hidden.
    v1cfg = MetrologyConfig(huber_delta_mm=0.15)
    try:
        used, coverage = _validate(rec, cal)
    except _FitError as exc:
        cov = 0.0
        try:
            cov = float(rec.coverage)
        except (AttributeError, TypeError, ValueError):
            pass
        return _failed(rec, ["FIT_FAILED"], cov if np.isfinite(cov) else 0.0)
    except TypeError:
        raise
    points = np.asarray(rec.points_mm, dtype=np.float64)
    voxel = float(rec.voxel_size_mm)
    try:
        if len(points) < config.min_points:
            raise _FitError("too few points")
        return _estimate2(rec, cal, used, coverage, config, v1cfg)
    except _FitError:
        return _failed(rec, ["FIT_FAILED"], coverage)


def _estimate2(rec, cal, used, coverage, config, v1cfg) -> MeasurementResult:
    points = np.asarray(rec.points_mm, dtype=np.float64)
    voxel = float(rec.voxel_size_mm)
    zmin, zmax = float(points[:, 2].min()), float(points[:, 2].max())
    span = zmax - zmin
    if not np.isfinite(span) or span <= 0:
        raise _FitError("degenerate span")
    margin = max(0.1 * span, voxel)
    lo, hi = zmin + margin, zmax - margin
    if lo >= hi:
        raise _FitError("degenerate band")
    lateral = points[(points[:, 2] > lo) & (points[:, 2] < hi)]
    if len(lateral) < 100:
        raise _FitError("too few lateral points")
    # Axis seed from hull circle halves (v1 technique; seed only).
    zmed = float(np.median(lateral[:, 2]))
    lowpart, highpart = lateral[lateral[:, 2] <= zmed], lateral[lateral[:, 2] > zmed]
    if len(lowpart) < 6 or len(highpart) < 6:
        raise _FitError("degenerate axis fit")
    (clx, cly, _), _, _ = _fit_circle(lowpart[:, :2], v1cfg)
    (chx, chy, _), _, _ = _fit_circle(highpart[:, :2], v1cfg)
    zl, zh = float(np.median(lowpart[:, 2])), float(np.median(highpart[:, 2]))
    if zh - zl < voxel:
        raise _FitError("degenerate axis fit")
    ax, ay = (chx - clx) / (zh - zl), (chy - cly) / (zh - zl)
    bx, by = clx - ax * zl, cly - ay * zl
    axis = np.array([ax, ay, 1.0])
    axis /= np.linalg.norm(axis)
    # Edge rays from every used view; degenerate views fail, never drop.
    ray_sets = []
    for cid in used:
        origins, directions, _ = _edge_rays(rec.silhouettes[cid], cal.cameras[cid], v1cfg)
        keep = np.linalg.norm(np.cross(directions, axis), axis=1) > 1e-6
        origins, directions = origins[keep], directions[keep]
        if len(origins) < v1cfg.min_rays_per_camera:
            raise _FitError("too few edge rays")
        ray_sets.append((origins, directions))
    if len(ray_sets) < config.min_ray_cameras:
        raise _FitError("too few ray cameras")
    O = np.vstack([o for o, _ in ray_sets])
    D = np.vstack([d for _, d in ray_sets])
    if len(O) < config.min_ray_count:
        raise _FitError("too few edge rays")
    # Circle refinement seeds the radius; ellipse refines shape + ovality.
    (dux, duy, hull_r), _, _ = _fit_circle(lateral[:, :2], v1cfg)
    seed_r = float(np.median(np.hypot(lateral[:, 0] - dux, lateral[:, 1] - duy)))
    init = np.array([ax, ay, bx, by, seed_r])
    try:
        params, gaps, _ = _refine_rays(O, D, init, v1cfg)
    except _FitError:
        params, gaps, _ = _refine_rays(
            O, D, np.array([0.0, 0.0, bx, by, seed_r]), v1cfg)
    ax, ay, bx, by, radius = (float(v) for v in params)
    # Bulge profiles (image domain) double as a bulge-band localizer: a
    # broad bulge contaminates ~40% of wall rays, past Huber's
    # breakdown, so a detected bulge (debiased median > 0.12 mm,
    # far above the ~0.00 debiased null) triggers consensus-z0 refits:
    # the circle refits excluding |graze_z - z0| < 15 mm, and each
    # wall edge refits excluding the consensus bulge rows (per-edge
    # argmax mislocates on diluted edges; the consensus does not). A
    # failed refit keeps its first pass (fails safe: still detects,
    # just diluted).
    bulge_readings, peak_px = [], []
    l1_by_view, gsd_by_view = {}, {}
    for cid in used:
        camera = cal.cameras[cid]
        focal = (camera.K[0][0] + camera.K[1][1]) / 2
        axis_pt = np.array([ax * 40 + bx, ay * 40 + by, 40.0])
        R = np.asarray(camera.T_camera_from_world["R"], float)
        t = np.asarray(camera.T_camera_from_world["t_mm"], float)
        depth = float(R[2] @ axis_pt + t[2])
        if not np.isfinite(depth) or depth <= 0:
            raise _FitError("cell behind camera")
        gsd_by_view[cid] = depth / focal
        left, right, peaks = _wall_edge_bulge(rec.silhouettes[cid], camera,
                                              depth / focal)
        bulge_readings += [left, right]
        l1_by_view[cid] = (left, right)
        peak_px += [(cid, u, v) for u, v in peaks]
    bulge: float | None = None
    bulge_spread: float | None = None
    if len(bulge_readings) >= 4:
        raw = float(np.median(bulge_readings))
        bulge_spread = float(1.4826 * np.median(
            np.abs(np.asarray(bulge_readings) - raw)))
        if not np.isfinite(raw) or not np.isfinite(bulge_spread):
            raise _FitError("non-finite bulge")
        # Blank correction: the max-over-rows statistic carries a stable
        # +0.0735 mm extreme-value bias on null cells (dev-calibrated).
        bulge = max(0.0, raw - config.bulge_null_bias_mm)
    if bulge is not None and bulge > 0.12 and len(peak_px) >= 4:
        z0s = []
        for cid, u, v in peak_px:
            try:
                o, d = _pixel_rays(np.array([u]), np.array([v]),
                                   cal.cameras[cid])
            except _FitError:
                continue
            z0s.append(float(_ray_graze_z(o, d, ax, ay, bx, by)[0]))
        if len(z0s) >= 4:
            z0 = float(np.median(z0s))
            if np.isfinite(z0):
                keep = np.abs(_ray_graze_z(O, D, ax, ay, bx, by) - z0) >= 15.0
                if int(keep.sum()) >= config.min_ray_count:
                    try:
                        params2, gaps2, _ = _refine_rays(
                            O[keep], D[keep], params, v1cfg)
                    except _FitError:
                        pass
                    else:
                        params, gaps = params2, gaps2
                        O, D = O[keep], D[keep]
                        ax, ay, bx, by, radius = (float(v) for v in params)
                l2 = []
                for cid in used:
                    try:
                        uv, _ = project_points(np.array([[bx, by, z0]]),
                                               cal.cameras[cid])
                        v0 = float(uv[0, 1])
                        if not np.isfinite(v0):
                            raise _FitError("non-finite bulge row")
                        l, r, _ = _wall_edge_bulge(
                            rec.silhouettes[cid], cal.cameras[cid],
                            gsd_by_view[cid], exclude_v=v0)
                        l2 += [l, r]
                    except _FitError:
                        l2 += list(l1_by_view[cid])
                if len(l2) >= 4:
                    raw2 = float(np.median(l2))
                    spread2 = float(1.4826 * np.median(
                        np.abs(np.asarray(l2) - raw2)))
                    if np.isfinite(raw2) and np.isfinite(spread2):
                        bulge_readings = l2
                        bulge = max(0.0, raw2 - config.bulge_null_bias_mm)
                        bulge_spread = spread2
    if float(np.arctan(np.hypot(ax, ay))) > np.deg2rad(config.max_tilt_deg) + 1e-12:
        raise _FitError("tilt exceeds gate")
    # Independent cross-checks (v1's hull-circle comparison is unusable:
    # octagon fins inflate the fitted circle by ~1.2 mm even with perfect
    # masks). (a) Median silhouette width over central rows, back-projected
    # at axis depth, must agree across views (catches single-view
    # corruption). (b) The hull's inner radial envelope (5th percentile,
    # the visual hull's tight direction) must match the fitted diameter.
    # Thresholds are divergence guards, far above dev residuals.
    widths = []
    for cid in used:
        mask = rec.silhouettes[cid]
        rows = np.flatnonzero(mask.any(axis=1))
        vmed = float(np.median(rows))
        window = rows[np.abs(rows - vmed) <= 0.1 * len(rows)]
        spans = []
        for row in window:
            cols = np.flatnonzero(mask[int(row)])
            if len(cols) >= 8:
                spans.append(float(cols[-1]) - float(cols[0]) + 1.0)
        if len(spans) < 8:
            raise _FitError("too few width rows")
        camera = cal.cameras[cid]
        focal = (camera.K[0][0] + camera.K[1][1]) / 2
        R = np.asarray(camera.T_camera_from_world["R"], float)
        t = np.asarray(camera.T_camera_from_world["t_mm"], float)
        axis_pt = np.array([ax * 40 + bx, ay * 40 + by, 40.0])
        depth = float(R[2] @ axis_pt + t[2])
        if not np.isfinite(depth) or depth <= 0:
            raise _FitError("cell behind camera")
        widths.append(float(np.median(spans)) * depth / focal)
    widths = np.asarray(widths)
    if float(widths.max() - widths.min()) > 1.0:
        raise _FitError("silhouette widths disagree")
    axis = np.array([ax, ay, 1.0])
    axis /= np.linalg.norm(axis)
    gap_scale = float(1.4826 * np.median(np.abs(gaps - np.median(gaps))))
    if not np.isfinite(gap_scale):
        raise _FitError("non-finite gap scale")
    # Fit-quality divergence guards: the ray residuals must look like edge
    # quantization (sub-mm MAD), and the radius must land in the station's
    # part class (46 mm cells; a fit outside 40-52 mm diverged).
    if gap_scale > 0.5:
        raise _FitError("ray residuals too large")
    if not 20.0 <= radius <= 26.0:
        raise _FitError("radius outside part class")
    # Diameter from the global circle fit (averages all rows, immune to
    # the edge-phase beat; bulge-band rays already excluded above).
    diameter = 2 * radius
    # Rim ellipse: arc span ends from every used view constrain the 3D rim
    # ellipse (center, height, axes, orientation) directly. The circle
    # stage seeds height; the ellipse stage adds ovality. Height is
    # belt-anchored: cells rest at z=0 by station design (conventions
    # §2.2; verified exact on dev truth), and the hull must reach the
    # belt or the measurement fails loudly instead of guessing a bottom.
    if zmin > 1.0:
        raise _FitError("hull floats above the belt")
    rim_O, rim_D, raw_O, raw_D = [], [], [], []
    byview = {}
    for cid in used:
        o, d = _rim_arc_rays(rec.silhouettes[cid], cal.cameras[cid],
                             resample=True)
        rim_O.append(o)
        rim_D.append(d)
        byview[cid] = (o, d)
        o, d = _rim_arc_rays(rec.silhouettes[cid], cal.cameras[cid],
                             resample=False)
        raw_O.append(o)
        raw_D.append(d)
    rim_O = np.vstack(rim_O)
    rim_D = np.vstack(rim_D)
    raw_O = np.vstack(raw_O)
    raw_D = np.vstack(raw_D)
    rim_init = float(zmax - 0.5)
    try:
        scan, _, _, trusted, _ = estimate_rim_top(
            {c: rec.silhouettes[c] for c in used}, cal)
        if trusted and scan is not None and np.isfinite(scan):
            rim_init = float(scan)
    except (ValueError, TypeError, KeyError, IndexError):
        pass
    circ, circ_resid = _fit_circle_stage(
        rim_O, rim_D, [bx, by, rim_init, radius], v1cfg.huber_delta_mm)
    rim_h, rim_rm = float(circ[2]), float(circ[3])
    if abs(rim_rm - radius) > 0.3 or abs(rim_h - rim_init) > 1.0:
        raise _FitError("rim disagrees with wall")
    # Inter-view agreement: dev spread is <= 0.06 mm; independent
    # per-view calibration corruption at 10x the estimated error budget
    # spreads >= 0.52 mm (ablation). Between them sits the gate.
    spread = _per_view_rim_spread(byview, float(circ[0]), float(circ[1]),
                                  rim_h, rim_rm, v1cfg.huber_delta_mm)
    if spread > config.max_view_spread_mm:
        raise _FitError("views disagree")
    rim_scale = float(1.4826 * np.median(np.abs(circ_resid - np.median(circ_resid))))
    if not np.isfinite(rim_scale) or rim_scale > 0.5:
        raise _FitError("rim residuals too large")
    # Ovality stays optional (v1 shape): a failed ellipse yields
    # NOT_OBSERVABLE with diameter/height intact, never a failed
    # measurement.
    ovality: float | None = None
    ovality_scale: float | None = None
    try:
        ell, ell_resid = _fit_rim_ellipse(raw_O, raw_D, circ, v1cfg.huber_delta_mm)
        delta = math.hypot(float(ell[4]), float(ell[5]))
        a, b = float(ell[3]) + delta, float(ell[3]) - delta
        if b <= 0 or 2 * (a - b) > 1.0:
            raise _FitError("non-elliptic rim")
        ovality = 2 * (a - b)
        ovality_scale = float(1.4826 * np.median(np.abs(ell_resid - np.median(ell_resid))))
        if not np.isfinite(ovality) or not np.isfinite(ovality_scale):
            raise _FitError("non-finite ovality")
        # Height stays with the subpixel circle stage; the raw-ray
        # ellipse contributes shape only.
    except _FitError:
        ovality, ovality_scale = None, None
    across = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    norm = float(np.linalg.norm(across))
    if norm < 1e-9:
        raise _FitError("degenerate frame")
    u_vec, v_vec = across / norm, np.cross(axis, across / norm)
    height = rim_h / axis[2]
    if not all(np.isfinite(v) for v in (diameter, height)) or height <= 0:
        raise _FitError("non-finite dimensions")
    if ovality is not None and not np.isfinite(ovality):
        raise _FitError("non-finite dimensions")
    # Coverage + observability gates ride as codes (v1 shape); the decide
    # step turns them into holds.
    codes: list[str] = []
    if coverage < config.min_coverage:
        codes.append("LOW_COVERAGE")
    if ovality is None or bulge is None:
        codes.append("NOT_OBSERVABLE")
    # Uncertainty (STUDY2.md §uncertainty), k=2 throughout. Every v2
    # quantity is differential (widths, rim-minus-belt, shape, edge
    # deviations), so the absolute reprojection-RMS term is replaced by
    # the differential calibration contribution (0.010 mm), bounded
    # empirically by the truth-vs-estimated calibration swap: swapping
    # perfect calibration in changes dev diameter by <= 0.003 mm and
    # leaves height scatter unchanged. Each quantity then takes the max
    # of its formal fit-SE propagation (per-cell adaptivity: bad fits
    # widen honestly) and a Type-A floor calibrated on 33 dev cells
    # (seeds 7/19/31, standard material, seeded light) to cover the
    # observed residual envelope; held-out coverage verifies the floors.
    u_cal = config.cal_diff_mm
    u_dia_fit = 2 * gap_scale / np.sqrt(max(1, len(O) / 16))
    u_diameter = max(2 * float(np.sqrt(u_cal**2 + u_dia_fit**2))
                     + config.edge_allowance_mm, config.floor_diameter_mm)
    u_rim_fit = 1.2533 * rim_scale / np.sqrt(max(8, len(rim_O) / 16))
    u_height = max(2 * float(np.sqrt(u_cal**2 + u_rim_fit**2
                                     + config.seating_sigma_mm**2))
                   + config.rim_allowance_mm, config.floor_height_mm)
    u_ovality = None
    if ovality is not None and ovality_scale is not None:
        u_ov_fit = 2 * ovality_scale * np.sqrt(2.0 / max(1, len(raw_O) / 16))
        u_ovality = max(2 * float(np.sqrt(u_cal**2 + u_ov_fit**2))
                        + config.ovality_allowance_mm, config.floor_ovality_mm)
    u_bulge = None
    if bulge is not None and bulge_spread is not None:
        u_bulge_fit = 1.2533 * bulge_spread / np.sqrt(max(1, len(bulge_readings)))
        u_bulge = max(2 * float(np.sqrt(u_cal**2 + u_bulge_fit**2))
                      + config.edge_allowance_mm, config.floor_bulge_mm)
    if not all(np.isfinite(v) for v in (u_diameter, u_height)
               + (() if u_ovality is None else (u_ovality,))
               + (() if u_bulge is None else (u_bulge,))):
        raise _FitError("non-finite uncertainty")
    rotation = np.column_stack((u_vec, v_vec, axis))
    bottom_center = np.array([bx, by, 0.0])
    per_quantity = {"diameter_mm": u_diameter, "height_mm": u_height,
                    "ovality_mm": u_ovality}
    result = MeasurementResult(
        run_id=rec.run_id, trigger_id=rec.trigger_id, cell_id=rec.cell_id,
        status="ok", reason_codes=codes,
        T_world_from_cell_est={"R": rotation.tolist(),
                               "t_mm": [float(v) for v in bottom_center]},
        diameter_mm=float(diameter), height_mm=float(height),
        ovality_mm=None if ovality is None else float(ovality),
        uncertainty_mm=float(max(v for v in per_quantity.values() if v is not None)),
        per_quantity_uncertainty_mm={k: None if v is None else float(v)
                                     for k, v in per_quantity.items()},
        coverage=float(coverage),
        features=[Feature("dent_depth_mm", None, False, ["NOT_OBSERVABLE"]),
                  Feature("bulge_max_mm", None if bulge is None else float(bulge),
                          bulge is not None,
                          [] if bulge is not None else ["NOT_OBSERVABLE"],
                          None if u_bulge is None else float(u_bulge))])
    return MeasurementResult.from_dict(result.to_dict())
