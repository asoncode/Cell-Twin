"""Observation-only visual hull. All geometry is float64 world-frame millimeters."""
from __future__ import annotations

import json
from pathlib import Path
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Protocol

import numpy as np

from vision.calibration import CalibrationSet, CameraCalibration


class FrameSetLike(Protocol):
    run_id: str
    trigger_id: str
    cell_id: str
    camera_ids: list[str]
    images: dict[str, np.ndarray]
    image_refs: dict[str, str]
    exposure_mid_ns: dict[str, int]
    acquired_ns: int
    missing: list[str]


@dataclass(frozen=True)
class ReconstructionConfig:
    """Fixed public search volume in world mm; no per-part pose prior."""
    voxel_size_mm: float = 0.5
    bounds_mm: tuple[tuple[float, float], ...] = ((-40., 40.), (-40., 40.), (0., 90.))
    min_views: int = 3
    sync_tolerance_ns: int = 1_000_000
    difference_threshold: float = 5.
    min_foreground_pixels: int = 16
    chunk_size: int = 65536
    max_voxels: int = 5_000_000
    coverage_sectors: int = 36

    def __post_init__(self) -> None:
        for name in ('min_views', 'sync_tolerance_ns', 'min_foreground_pixels',
                     'chunk_size', 'max_voxels', 'coverage_sectors'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        bounds = np.asarray(self.bounds_mm, float)
        if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 1] <= bounds[:, 0])
                or isinstance(self.voxel_size_mm, bool)
                or not np.isfinite(self.voxel_size_mm) or self.voxel_size_mm <= 0
                or not np.isfinite(self.difference_threshold)
                or not 0 < self.difference_threshold < 255 or self.min_views < 2):
            raise ValueError('invalid reconstruction configuration')
        shape = np.ceil(np.diff(bounds, axis=1).ravel() / self.voxel_size_mm)
        if np.any(shape < 3) or np.prod(shape) > self.max_voxels:
            raise ValueError('inspection volume exceeds voxel budget or is too thin')


@dataclass(frozen=True)
class Reconstruction:
    run_id: str
    trigger_id: str
    cell_id: str
    status: str
    reason_codes: list[str]
    camera_ids_used: list[str]
    points_mm: np.ndarray
    voxel_size_mm: float | None
    silhouettes: dict[str, np.ndarray]
    method: str = 'visual_hull_voxel'
    limitations: list[str] = field(default_factory=lambda: [
        'concavities_not_recoverable', 'finite_view_outer_approximation',
        'voxel_and_pixel_quantization', 'upright_lateral_coverage_proxy',
        'stereo_and_structured_light_not_implemented', 'belt_plane_clips_unseen_bottom'])
    coverage: float = 0.
    schema_version: str = '1.0'

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible record; masks are vision-derived, never simulator masks."""
        value = asdict(self)
        value['points_mm'] = self.points_mm.tolist()
        value['silhouettes'] = {k: v.tolist() for k, v in self.silhouettes.items()}
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Reconstruction:
        value = dict(value)
        points = np.asarray(value['points_mm'], np.float64)
        if points.shape == (0,):
            points = points.reshape(0, 3)  # JSON has no shape information for [].
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('points_mm must have shape (N, 3)')
        value['points_mm'] = points
        value['silhouettes'] = {k: np.asarray(v, bool) for k, v in value['silhouettes'].items()}
        result = cls(**value)
        if (result.schema_version != '1.0' or result.status not in ('ok', 'failed')
                or not np.isfinite(result.points_mm).all()
                or not np.isfinite(result.coverage) or not 0 <= result.coverage <= 1
                or (result.voxel_size_mm is not None and
                    (not np.isfinite(result.voxel_size_mm) or result.voxel_size_mm <= 0))
                or any(v.ndim != 2 for v in result.silhouettes.values())
                or (result.status == 'failed' and not result.reason_codes)
                or (result.status == 'ok' and not len(result.points_mm))):
            raise ValueError('invalid reconstruction record')
        return result


def segment_silhouette(rgb: np.ndarray, background: np.ndarray,
                       config: ReconstructionConfig) -> np.ndarray | None:
    """Max-channel RGB difference; reject empty, clipped or disconnected masks.

    Enclosed holes are filled to obtain an outer silhouette. No largest-blob
    filtering hides segmentation failures. Uses
    four-connected foreground; NumPy/stdlib fallback requires no OpenCV/SciPy.
    Invalid image arrays are handled by reconstruct before this helper is called.
    """
    mask = np.max(np.abs(rgb.astype(np.int16) - background.astype(np.int16)), axis=2) > config.difference_threshold
    if (np.count_nonzero(mask) < config.min_foreground_pixels or mask[0].any()
            or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
        return None
    # Flood-fill only foreground; reject any second component, including noise.
    remaining = mask.copy()
    y, x = np.argwhere(mask)[0]
    stack = [(int(y), int(x))]
    remaining[y, x] = False
    while stack:
        y, x = stack.pop()
        for yy, xx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if remaining[yy, xx]:
                remaining[yy, xx] = False
                stack.append((yy, xx))
    if remaining.any():
        return None
    # Enclosed unchanged pixels are not evidence of see-through geometry.
    # Flood exterior background, then fill only unreachable interior holes.
    exterior = np.pad(~mask, 1, constant_values=False)
    stack = [(1, 1)]
    exterior[1, 1] = False
    while stack:
        y, x = stack.pop()
        for yy, xx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if exterior[yy, xx]:
                exterior[yy, xx] = False
                stack.append((yy, xx))
    return mask | exterior[1:-1, 1:-1]


def project_points(points_mm: np.ndarray, camera: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Project world mm with OpenCV five-coefficient distortion; return uv, depth.

    Integer pixel centers; mask index is floor(uv + 0.5), never bankers' rounding.
    """
    transform = camera.T_camera_from_world
    xyz = points_mm @ np.asarray(transform['R'], float).T + transform['t_mm']
    z = xyz[:, 2]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        x, y = xyz[:, 0] / z, xyz[:, 1] / z
        k1, k2, p1, p2, k3 = camera.dist
        r2 = x*x + y*y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2*k3))
        xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
        yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
        k = np.asarray(camera.K)
        uv = np.column_stack((k[0, 0]*xd + k[0, 2], k[1, 1]*yd + k[1, 2]))
    return uv, z


def _inside(points: np.ndarray, camera: CameraCalibration, mask: np.ndarray) -> np.ndarray:
    uv, z = project_points(points, camera)
    rounded = np.floor(uv + .5)
    valid = (z > 0) & np.isfinite(rounded).all(axis=1)
    valid &= ((rounded[:, 0] >= 0) & (rounded[:, 0] < mask.shape[1])
              & (rounded[:, 1] >= 0) & (rounded[:, 1] < mask.shape[0]))
    indices = rounded[valid].astype(np.int64)
    inside = np.zeros(len(points), bool)
    inside[valid] = mask[indices[:, 1], indices[:, 0]]
    return inside


def _coverage(points: np.ndarray, cameras: list[CameraCalibration], sectors: int) -> float:
    """Fraction of upright lateral azimuth sectors visible in >=2 cameras.

    Sector centers lie on a cylinder estimated from the hull bounding box, with
    radius the maximum XY extent. Requires positive outward-normal visibility;
    silhouette membership alone cannot establish visibility of the back surface.
    """
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = float(np.max(np.ptp(points[:, :2], axis=0)) / 2)
    angles = (np.arange(sectors) + .5) * 2*np.pi/sectors
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    support = np.zeros(sectors, int)
    for c in cameras:
        t = c.T_camera_from_world
        camera_center = -np.asarray(t['R']).T @ np.asarray(t['t_mm'])
        support += normals @ (camera_center[:2] - center[:2]) > radius
    return float(np.mean(support >= 2))


def reconstruct(frames: FrameSetLike, cal: CalibrationSet,
                backgrounds: dict[str, np.ndarray],
                config: ReconstructionConfig | None = None) -> Reconstruction:
    """Carve calibrated RGB silhouettes into surface voxel centers in world mm.

    Expected observation failures return status='failed', never usable geometry.
    Fixed bounds are a public station configuration. No files or truth are read.
    """
    config = config or ReconstructionConfig()
    masks: dict[str, np.ndarray] = {}
    used: list[str] = []

    def failed(reason: str) -> Reconstruction:
        return Reconstruction(frames.run_id, frames.trigger_id, frames.cell_id,
            'failed', [reason], used.copy(), np.empty((0, 3), np.float64),
            config.voxel_size_mm, masks.copy())

    if cal.run_id != frames.run_id or cal.reference_frame != 'world' or cal.schema_version != '1.0':
        return failed('CALIBRATION_INVALID')
    # Reject invalid rotations anywhere, including unused/failed calibration records.
    try:
        if not np.isfinite(cal.max_reprojection_rms_px) or cal.max_reprojection_rms_px <= 0:
            return failed('CALIBRATION_INVALID')
        for camera in cal.cameras.values():
            CameraCalibration.from_dict(camera.to_dict())
    except (ValueError, TypeError, KeyError):
        return failed('CALIBRATION_INVALID')
    if frames.missing or len(frames.camera_ids) < config.min_views:
        return failed('MISSING_VIEW')
    if (any(not isinstance(cid, str) or not cid.startswith('cam')
                or not cid[3:].isascii() or not cid[3:].isdigit() for cid in frames.camera_ids)
            or len(set(frames.camera_ids)) != len(frames.camera_ids)
            or set(frames.images) != set(frames.camera_ids)
            or set(frames.exposure_mid_ns) != set(frames.camera_ids)):
        return failed('SCHEMA_INVALID')
    times = list(frames.exposure_mid_ns.values())
    if any(type(t) is not int or t < 0 for t in times):
        return failed('SCHEMA_INVALID')
    if max(times) - min(times) > config.sync_tolerance_ns:
        return failed('SYNC_VIOLATION')
    if cal.status != 'ok':
        return failed('CALIBRATION_INVALID')
    for cid in sorted(frames.camera_ids, key=lambda x: int(x[3:])):
        c = cal.cameras.get(cid)
        if (c is None or c.status != 'ok'
                or c.reprojection_rms_px > cal.max_reprojection_rms_px
                or any(v > cal.max_reprojection_rms_px for v in c.per_view_rms_px.values())):
            return failed('CALIBRATION_INVALID')
        rgb, bg = frames.images[cid], backgrounds.get(cid)
        shape = (c.image_size_px[1], c.image_size_px[0], 3)
        if any(not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != shape for a in (rgb, bg)):
            return failed('INVALID_IMAGE')
        mask = segment_silhouette(rgb, bg, config)
        if mask is None:
            return failed('SEGMENTATION_FAILED')
        masks[cid] = mask
        used.append(cid)
    bounds = np.asarray(config.bounds_mm)
    step = config.voxel_size_mm
    shape = tuple(np.ceil(np.diff(bounds, axis=1).ravel()/step).astype(int))
    occupancy = np.zeros(shape, bool)
    flat = occupancy.ravel()
    for start in range(0, flat.size, config.chunk_size):
        end = min(start + config.chunk_size, flat.size)
        indices = np.column_stack(np.unravel_index(np.arange(start, end), shape))
        points = bounds[:, 0] + (indices + .5)*step
        inside = np.all(points < bounds[:, 1], axis=1)
        for cid in used:
            inside &= _inside(points, cal.cameras[cid], masks[cid])
        flat[start:end] = inside
    if not occupancy.any():
        return failed('RECONSTRUCTION_FAILED')
    if any(np.take(occupancy, edge, axis=axis).any()
           for axis in range(3) for edge in (0, -1)
           if not (axis == 2 and edge == 0 and bounds[2, 0] == 0)):
        return failed('RECONSTRUCTION_FAILED')
    interior = occupancy.copy()
    for axis in range(3):
        interior &= np.roll(occupancy, 1, axis) & np.roll(occupancy, -1, axis)
    indices = np.argwhere(occupancy & ~interior)
    points = np.asarray(bounds[:, 0] + (indices + .5)*step, np.float64)
    if len(points) < 4 or np.any(np.ptp(points, axis=0) < step):
        return failed('RECONSTRUCTION_FAILED')
    return Reconstruction(frames.run_id, frames.trigger_id, frames.cell_id, 'ok', [],
        used, points, step, masks, coverage=_coverage(points, [cal.cameras[c] for c in used], config.coverage_sectors))


def save_reconstruction(rec: Reconstruction, path: str | Path) -> None:
    """Save explicit derived/<cell_id>.npz output with no pickled objects."""
    Reconstruction.from_dict(rec.to_dict())
    metadata = {f.name: getattr(rec, f.name) for f in fields(rec)
                if f.name not in ('points_mm', 'silhouettes')}
    metadata['silhouette_ids'] = list(rec.silhouettes)
    arrays = {f'silhouette_{cid}': mask for cid, mask in rec.silhouettes.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # File handle prevents NumPy silently appending a suffix to the requested path.
    with path.open('wb') as stream:
        np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata, allow_nan=False)),
                            points_mm=rec.points_mm, **arrays)


def load_reconstruction(path: str | Path) -> Reconstruction:
    """Load and validate a saved reconstruction; pickle loading is disabled."""
    with np.load(path, allow_pickle=False) as data:
        value = json.loads(str(data['metadata']))
        ids = value.pop('silhouette_ids')
        value['points_mm'] = data['points_mm']
        value['silhouettes'] = {cid: data[f'silhouette_{cid}'] for cid in ids}
        return Reconstruction.from_dict(value)
