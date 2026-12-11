"""Hysteresis segmentation and rim-gated visual-hull carving (v2).

Two diagnosed v1 failure modes are addressed without weakening any safety
gate (docs/research/STUDY2.md):

1. **Shading-stripe splits.** The v1 single threshold (diff > 5) cuts the
   silhouette where bulge-band shading approaches the background, splitting
   the mask into disconnected components that must then fail. Hysteresis
   keeps weak pixels (diff > 2) connected to the strong core, rejoining
   stripe gaps while still failing empty, border-touching, or genuinely
   disconnected masks.

2. **Unbounded phantom top.** With accurate calibration the silhouette hull
   extends above the cell without bound (every elevated view sees the top
   face where the phantom projects), tripping the volume-boundary guard.
   V1 only carves successfully because miscalibration accidentally trims the
   phantom. V2 triangulates the rim height from silhouette top edges FIRST
   (rays only, no hull) and carves with the volume top gated just above the
   trusted rim. An untrusted rim falls back to the full volume, where the
   boundary guard still fails closed.

Output uses the v1 :class:`~vision.reconstruction.Reconstruction` schema
unchanged. No truth is read; no files are written.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vision.reconstruction import (
    Reconstruction,
    ReconstructionConfig,
    _coverage,
    project_points,
)


@dataclass(frozen=True)
class ReconstructionV2Config:
    """v2 carving controls; distances in mm, thresholds in gray levels."""

    voxel_size_mm: float = 1.0
    min_views: int = 3
    sync_tolerance_ns: int = 1_000_000
    chunk_size: int = 200_000
    coverage_sectors: int = 36
    bounds_mm: tuple[tuple[float, float], ...] = ((-40.0, 40.0), (-40.0, 40.0), (0.0, 90.0))
    # Hysteresis: strong core (v1 threshold) + weak halo joined by connectivity.
    strong_threshold: int = 5
    weak_threshold: int = 2
    # Rim gate: carve top = trusted rim + margin. The margin absorbs the
    # nominal-radius seed error (~0.2 mm) with wide headroom.
    rim_margin_mm: float = 2.0
    rim_rows: int = 3


def segment2(rgb: np.ndarray, background: np.ndarray,
             config: ReconstructionV2Config | None = None) -> np.ndarray | None:
    """Hysteresis foreground mask, or None for observation failures.

    Same failure contract as v1 ``segment_silhouette``: empty, border
    touching, or disconnected-excess masks fail. Hysteresis only rejoins
    weak pixels touching the strong core; it never invents components.
    """
    config = config or ReconstructionV2Config()
    if (not isinstance(rgb, np.ndarray) or not isinstance(background, np.ndarray)
            or rgb.dtype != np.uint8 or background.dtype != np.uint8
            or rgb.shape != background.shape or rgb.ndim != 3 or rgb.shape[2] != 3):
        return None
    diff = np.max(np.abs(rgb.astype(np.int16) - background.astype(np.int16)), axis=2)
    strong = diff > config.strong_threshold
    if not strong.any():
        return None
    weak = diff > config.weak_threshold
    labels = np.zeros(weak.shape, np.int32)
    n, _ = cv2.connectedComponents(weak.astype(np.uint8), labels, connectivity=8)
    if n <= 1:
        return None
    keep = np.unique(labels[strong])
    keep = keep[keep > 0]
    if not len(keep):
        return None
    mask = np.isin(labels, keep)
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None
    # v1's disconnected-excess guard, unchanged in spirit: exactly one
    # connected foreground component may exist.
    n2, lab2, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n2 <= 1:
        return None
    foreground = int(1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = lab2 == foreground
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None
    return mask


def _pixel_rays(us: np.ndarray, vs: np.ndarray, camera) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(camera.K, float)
    xd, yd = (us - k[0, 2]) / k[0, 0], (vs - k[1, 2]) / k[1, 1]
    rotation = np.asarray(camera.T_camera_from_world["R"], float)
    offset = np.asarray(camera.T_camera_from_world["t_mm"], float)
    directions = np.column_stack((xd, yd, np.ones_like(xd))) @ rotation
    norms = np.linalg.norm(directions, axis=1)
    origins = np.repeat((-rotation.T @ offset)[None, :], len(directions), axis=0)
    if not np.isfinite(directions).all() or (norms == 0).any():
        raise ValueError("non-finite rays")
    return origins, directions / norms[:, None]


_THETA = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)


def _line_circle_dist(origin, direction, center, radius) -> float:
    ring = center[None, :] + radius * np.column_stack(
        (np.cos(_THETA), np.sin(_THETA), np.zeros_like(_THETA)))
    return float(np.min(np.linalg.norm(np.cross(ring - origin, direction), axis=1)))


def estimate_rim_top(masks: dict[str, np.ndarray], cal,
                     config: ReconstructionV2Config | None = None,
                     radius_mm: float = 23.0,
                     ) -> tuple[float | None, float, float, bool]:
    """Triangulate the top-rim height from silhouette top edges.

    Multi-row extension of the v1 ray-top idea, runnable before any hull
    exists: span edges of the top ``rim_rows`` rows of every mask become
    rays, each taking its lowest near-minimum line-to-circle distance over a
    0.25 mm scan with parabolic refinement. The circle is horizontal at the
    origin (cells are upright by station design; jitter is <=0.4 mm and the
    gate margin absorbs it).

    Returns (median height or None, MAD scale, max-min spread, trusted,
    ray count). Trusted requires inter-camera agreement within
    ``max(1.0, 2*gsd)`` and an interior (non-bracket-locked) median — the
    v1 trust rule.
    """
    config = config or ReconstructionV2Config()
    origins, directions = [], []
    try:
        for cid in sorted(masks, key=lambda c: int(c[3:])):
            mask, camera = masks[cid], cal.cameras[cid]
            rows = np.flatnonzero(mask.any(axis=1))
            if len(rows) < config.rim_rows:
                return None, float("nan"), float("nan"), False, 0
            # Top rim = the extreme row whose center ray points more upward.
            edge_rows = [int(rows[0]), int(rows[-1])]
            centers = []
            for row in edge_rows:
                cols = np.flatnonzero(mask[row])
                if not len(cols):
                    return None, float("nan"), float("nan"), False, 0
                centers.append((float(cols[0]) + float(cols[-1])) / 2)
            _, dirs = _pixel_rays(np.array(centers),
                                  np.array([float(r) for r in edge_rows]), camera)
            top = edge_rows[0] if dirs[0, 2] >= dirs[1, 2] else edge_rows[1]
            step = 1 if top == rows.min() else -1
            us, vs = [], []
            # Scan inward for usable span rows: the extreme rim tip can be a
            # few pixels wide, so sparse rows are skipped, not fatal.
            row = top
            for _ in range(12):
                cols = np.flatnonzero(mask[row])
                if len(cols) >= 8:
                    us += [float(cols[0]) - 0.5, float(cols[-1]) + 0.5]
                    vs += [float(row), float(row)]
                    if len(vs) >= 2 * config.rim_rows:
                        break
                row += step
            if not us:
                return None, float("nan"), float("nan"), False, 0
            o, d = _pixel_rays(np.asarray(us), np.asarray(vs), camera)
            origins.append(o)
            directions.append(d)
    except (ValueError, KeyError, IndexError):
        return None, float("nan"), float("nan"), False, 0
    O = np.vstack(origins)
    D = np.vstack(directions)
    gsd = max(
        float(np.asarray(cal.cameras[c].T_camera_from_world["R"], float)[2] @ np.array([0.0, 0.0, 40.0])
              + cal.cameras[c].T_camera_from_world["t_mm"][2])
        / ((cal.cameras[c].K[0][0] + cal.cameras[c].K[1][1]) / 2)
        for c in masks
    )
    lo, hi = 60.0, 90.0
    heights = []
    for origin, direction in zip(O, D):
        def dist(h: float) -> float:
            return _line_circle_dist(origin, direction, np.array([0.0, 0.0, h]), radius_mm)

        grid = np.arange(lo, hi + 1e-9, 0.25)
        vals = np.array([dist(float(h)) for h in grid])
        if not np.isfinite(vals).all():
            return None, float("nan"), float("nan"), False, 0
        best = vals.min() + 0.05
        idx = next((i for i, v in enumerate(vals) if v <= best), None)
        if idx is None:
            return None, float("nan"), float("nan"), False, 0
        h0 = float(grid[idx])
        if 0 < idx < len(grid) - 1:  # parabolic refinement around the minimum
            y0, y1, y2 = vals[idx - 1], vals[idx], vals[idx + 1]
            denom = (y0 - 2 * y1 + y2) or 1e-12
            h0 = h0 - 0.125 * (y2 - y0) / denom
        heights.append(h0)
    heights = np.asarray(heights)
    median = float(np.median(heights))
    scale = float(1.4826 * np.median(np.abs(heights - median)))
    spread = float(heights.max() - heights.min())
    if not all(np.isfinite(v) for v in (median, scale, spread)):
        return None, scale, spread, False
    scale = max(scale, gsd)
    agree = max(1.0, 2 * gsd)
    trusted = bool(spread <= agree and lo + 0.5 < median < hi - 0.5)
    return median, scale, spread, trusted, len(heights)


def _inside(points: np.ndarray, camera, mask: np.ndarray) -> np.ndarray:
    uv, z = project_points(points, camera)
    rounded = np.floor(uv + 0.5)
    valid = (z > 0) & np.isfinite(rounded).all(axis=1)
    valid &= ((rounded[:, 0] >= 0) & (rounded[:, 0] < mask.shape[1])
              & (rounded[:, 1] >= 0) & (rounded[:, 1] < mask.shape[0]))
    indices = rounded[valid].astype(np.int64)
    inside = np.zeros(len(points), bool)
    inside[valid] = mask[indices[:, 1], indices[:, 0]]
    return inside


def reconstruct2(frames, cal, backgrounds: dict[str, np.ndarray],
                 config: ReconstructionV2Config | None = None) -> Reconstruction:
    """Rim-gated silhouette carving; v1 ``Reconstruction`` schema.

    Same input guards as v1 (sync, schema, calibration quality, image
    shapes); then hysteresis segmentation, rim triangulation, and a carve
    whose volume top is gated just above a trusted rim. Any failure returns
    status='failed' with reason codes, never partial geometry.
    """
    from vision.calibration import CalibrationSet

    config = config or ReconstructionV2Config()
    masks: dict[str, np.ndarray] = {}
    used: list[str] = []

    def failed(reason: str) -> Reconstruction:
        return Reconstruction(frames.run_id, frames.trigger_id, frames.cell_id,
                              "failed", [reason], used.copy(),
                              np.empty((0, 3), np.float64),
                              config.voxel_size_mm, masks.copy())

    if not isinstance(cal, CalibrationSet):
        return failed("CALIBRATION_INVALID")
    try:
        CalibrationSet.from_dict(cal.to_dict())
    except (ValueError, TypeError, KeyError, AttributeError):
        return failed("CALIBRATION_INVALID")
    if (cal.run_id != frames.run_id or cal.reference_frame != "world"
            or cal.schema_version != "1.0" or cal.status != "ok"):
        return failed("CALIBRATION_INVALID")
    if frames.missing or len(frames.camera_ids) < config.min_views:
        return failed("MISSING_VIEW")
    if (any(not isinstance(cid, str) or not cid.startswith("cam")
            or not cid[3:].isascii() or not cid[3:].isdigit()
            for cid in frames.camera_ids)
            or len(set(frames.camera_ids)) != len(frames.camera_ids)
            or set(frames.images) != set(frames.camera_ids)
            or set(frames.exposure_mid_ns) != set(frames.camera_ids)):
        return failed("SCHEMA_INVALID")
    times = list(frames.exposure_mid_ns.values())
    if any(type(t) is not int or t < 0 for t in times):
        return failed("SCHEMA_INVALID")
    if max(times) - min(times) > config.sync_tolerance_ns:
        return failed("SYNC_VIOLATION")
    for cid in sorted(frames.camera_ids, key=lambda x: int(x[3:])):
        c = cal.cameras.get(cid)
        if (c is None or c.status != "ok"
                or c.reprojection_rms_px > cal.max_reprojection_rms_px
                or any(v > cal.max_reprojection_rms_px for v in c.per_view_rms_px.values())):
            return failed("CALIBRATION_INVALID")
        rgb, bg = frames.images[cid], backgrounds.get(cid)
        shape = (c.image_size_px[1], c.image_size_px[0], 3)
        if any(not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != shape
               for a in (rgb, bg)):
            return failed("INVALID_IMAGE")
        mask = segment2(rgb, bg, config)
        if mask is None:
            return failed("SEGMENTATION_FAILED")
        masks[cid] = mask
        used.append(cid)
    # Rim gate: triangulate the top before carving so the phantom column
    # above the cell cannot reach the volume top. The gated top face is
    # artificial, so occupancy may touch it (unlike a true volume escape);
    # phantom walls above the rim are clipped from the surface points below.
    rim, _, spread, trusted, _ = estimate_rim_top(masks, cal, config)
    bounds = [list(b) for b in config.bounds_mm]
    gated_top = False
    if trusted and rim is not None:
        gated = min(bounds[2][1], rim + config.rim_margin_mm)
        gated_top = gated < bounds[2][1]
        bounds[2][1] = gated
    bounds = np.asarray(bounds)
    step = config.voxel_size_mm
    shape = tuple(np.ceil(np.diff(bounds, axis=1).ravel() / step).astype(int))
    if min(shape) < 2 or np.prod(shape) > 5_000_000:
        return failed("RECONSTRUCTION_FAILED")
    occupancy = np.zeros(shape, bool)
    flat = occupancy.ravel()
    for start in range(0, flat.size, config.chunk_size):
        end = min(start + config.chunk_size, flat.size)
        indices = np.column_stack(np.unravel_index(np.arange(start, end), shape))
        points = bounds[:, 0] + (indices + 0.5) * step
        inside = np.all(points < bounds[:, 1], axis=1)
        for cid in used:
            inside &= _inside(points, cal.cameras[cid], masks[cid])
        flat[start:end] = inside
    if not occupancy.any():
        return failed("RECONSTRUCTION_FAILED")
    if any(np.take(occupancy, edge, axis=axis).any()
           for axis in range(3) for edge in (0, -1)
           if not (axis == 2 and edge == 0 and bounds[2, 0] == 0)
           and not (gated_top and axis == 2 and edge == -1)):
        return failed("RECONSTRUCTION_FAILED")
    # Non-wrapping 6-neighborhood: np.roll would join the volume top to
    # the bottom, so whether the belt face counts as surface would depend
    # on occupancy touching the gated top (dev: 1679 vs 391 bottom points
    # for identical belts). Out-of-volume neighbors are empty by design.
    interior = occupancy.copy()
    for axis in range(3):
        fwd = np.zeros_like(occupancy)
        bwd = np.zeros_like(occupancy)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        fwd[tuple(hi)] = occupancy[tuple(lo)]
        bwd[tuple(lo)] = occupancy[tuple(hi)]
        interior &= fwd & bwd
    indices = np.argwhere(occupancy & ~interior)
    points = np.asarray(bounds[:, 0] + (indices + 0.5) * step, np.float64)
    if gated_top and rim is not None:
        # Phantom walls live above the rim by construction; real wall and
        # top-face points sit at or below it (rim error is ~0.1 mm on dev).
        points = points[points[:, 2] <= rim + 0.5]
    if len(points) < 4 or np.any(np.ptp(points, axis=0) < step):
        return failed("RECONSTRUCTION_FAILED")
    return Reconstruction(
        frames.run_id, frames.trigger_id, frames.cell_id, "ok", [],
        used, points, step, masks,
        coverage=_coverage(points, [cal.cameras[c] for c in used], config.coverage_sectors))


def save_reconstruction2(*args, **kwargs):
    """Same NPZ contract as v1 (shared schema)."""
    from vision.reconstruction import save_reconstruction

    return save_reconstruction(*args, **kwargs)
