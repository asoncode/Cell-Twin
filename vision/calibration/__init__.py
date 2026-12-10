"""Observation-only OpenCV calibration; lengths and translations are millimeters."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simulation.manifest import PublicRun, TruthAccessError

try:  # pragma: no cover - environment dependent
    import cv2  # type: ignore

    HAVE_CV2 = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

    HAVE_CV2 = False

_CV2_ERRORS: tuple[type[BaseException], ...] = (cv2.error,) if HAVE_CV2 else ()


def _require_cv2() -> None:
    """Raise a clear error when OpenCV-Python is unavailable.

    Record types, validation and (de)serialization stay importable and usable
    without cv2; only estimation entry points need it.
    """
    if not HAVE_CV2:
        raise ImportError(
            "vision.calibration estimation needs opencv-python "
            "(or opencv-python-headless); records and validation still work."
        )


def _transform(value: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(value, dict) or 'R' not in value or 't_mm' not in value:
        raise ValueError('missing rigid transform')
    r, t = np.asarray(value['R'], float), np.asarray(value['t_mm'], float)
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all()
            or not np.isfinite(t).all() or abs(np.linalg.det(r) - 1) > 1e-6
            or np.linalg.norm(r.T @ r - np.eye(3)) > 1e-6):
        raise ValueError('invalid rigid transform')
    return r, t


@dataclass(frozen=True)
class CameraCalibration:
    """Intrinsics in px; T_camera_from_world translation in mm."""
    status: str
    image_size_px: list[int]
    K: list[list[float]] | None = None
    dist: list[float] | None = None
    T_camera_from_world: dict[str, Any] | None = None
    reprojection_rms_px: float | None = None
    n_views_used: int = 0
    reason_codes: list[str] = field(default_factory=list)
    per_view_rms_px: dict[str, float] = field(default_factory=dict)
    rejected_captures: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CameraCalibration:
        camera = cls(**value)
        if camera.status not in ('ok', 'failed'):
            raise ValueError('invalid camera status')
        if (len(camera.image_size_px) != 2
                or any(type(x) is not int or x <= 0 for x in camera.image_size_px)):
            raise ValueError('invalid image size')
        if camera.T_camera_from_world is not None:
            _transform(camera.T_camera_from_world)
        if (type(camera.n_views_used) is not int or camera.n_views_used < 0
                or any(not np.isfinite(v) or v < 0 for v in camera.per_view_rms_px.values())
                or (camera.reprojection_rms_px is not None and
                    (not np.isfinite(camera.reprojection_rms_px) or camera.reprojection_rms_px < 0))):
            raise ValueError('invalid calibration metrics')
        if camera.status == 'ok':
            k = np.asarray(camera.K, float)
            d = np.asarray(camera.dist, float)
            if (k.shape != (3, 3) or d.shape != (5,) or not np.isfinite(k).all()
                    or not np.isfinite(d).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                    or not np.allclose(k[2], [0, 0, 1], atol=1e-12)
                    or abs(k[0, 1]) > 1e-12 or abs(k[1, 0]) > 1e-12
                    or camera.reprojection_rms_px is None
                    or not np.isfinite(camera.reprojection_rms_px)
                    or camera.reprojection_rms_px < 0 or camera.n_views_used < 4):
                raise ValueError('invalid camera calibration')
            _transform(camera.T_camera_from_world)
        # Also reject nonfinite diagnostics on failed records.
        json.dumps(camera.to_dict(), allow_nan=False)
        return camera


@dataclass(frozen=True)
class CalibrationSet:
    run_id: str
    status: str
    cameras: dict[str, CameraCalibration]
    reason_codes: list[str] = field(default_factory=list)
    max_reprojection_rms_px: float = 1.0
    source_captures: list[str] = field(default_factory=list)
    reference_frame: str = 'world'
    schema_version: str = '1.0'

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value['cameras'] = {k: v.to_dict() for k, v in self.cameras.items()}
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CalibrationSet:
        value = dict(value)
        value['cameras'] = {k: CameraCalibration.from_dict(v)
                            for k, v in value['cameras'].items()}
        cal = cls(**value)
        if (cal.schema_version != '1.0' or cal.reference_frame != 'world'
                or cal.status not in ('ok', 'failed') or not cal.cameras
                or not np.isfinite(cal.max_reprojection_rms_px)
                or cal.max_reprojection_rms_px <= 0):
            raise ValueError('invalid calibration set')
        if cal.status == 'ok' and any(c.status != 'ok' or
                c.reprojection_rms_px > cal.max_reprojection_rms_px or
                any(v > cal.max_reprojection_rms_px for v in c.per_view_rms_px.values())
                for c in cal.cameras.values()):
            raise ValueError('unusable camera in successful calibration')
        json.dumps(cal.to_dict(), allow_nan=False)
        return cal


def save_calibration(cal: CalibrationSet, path: str | Path) -> None:
    """Save validated contract JSON, normally to derived/calibration.json."""
    CalibrationSet.from_dict(cal.to_dict())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal.to_dict(), indent=2, allow_nan=False) + '\n')


def load_calibration(path: str | Path) -> CalibrationSet:
    """Load JSON, rejecting invalid rotations and nonfinite values."""
    return CalibrationSet.from_dict(json.loads(Path(path).read_text()))


def board_points(inner_corners: tuple[int, int], square_size_mm: float) -> np.ndarray:
    """Return row-major (N,3) inner corners in board frame, in mm."""
    nx, ny = inner_corners
    if (type(nx) is not int or type(ny) is not int or min(nx, ny) < 3
            or not np.isfinite(square_size_mm) or square_size_mm <= 0):
        raise ValueError('invalid checkerboard geometry')
    return np.array([(i * square_size_mm, j * square_size_mm, 0)
                     for j in range(ny) for i in range(nx)], np.float32)


def detect_corners(rgb: np.ndarray, inner_corners: tuple[int, int]) -> np.ndarray | None:
    """Detect oriented corners in integer-center OpenCV pixel coordinates.

    The target must have black square (0,0), viewed from its printed side,
    and mixed odd/even inner dimensions, which resolve the 180-degree ambiguity.
    """
    nx, ny = inner_corners
    if nx % 2 == ny % 2:
        raise ValueError('board needs mixed odd/even inner dimensions')
    _require_cv2()
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, (nx, ny),
        cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    grid = corners.reshape(ny, nx, 2)
    a, b = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
    if a[0] * b[1] - a[1] * b[0] < 0:
        grid = grid[:, ::-1]
    # Sample interior square centers through a homography (perspective-safe).
    xy = np.array([(i, j) for j in range(ny) for i in range(nx)], np.float32)
    h, _ = cv2.findHomography(xy, grid.reshape(-1, 2))
    centers = np.array([[(i + .5, j + .5) for i in range(nx - 1)]
                        for j in range(ny - 1)], np.float32)
    uv = cv2.perspectiveTransform(centers.reshape(-1, 1, 2), h).reshape(-1, 2)
    ij = np.floor(uv + .5).astype(int)
    if (np.any(ij < 0) or np.any(ij[:, 0] >= gray.shape[1])
            or np.any(ij[:, 1] >= gray.shape[0])):
        return None
    intensity = gray[ij[:, 1], ij[:, 0]]
    parity = np.array([(i + j) % 2 for j in range(ny - 1) for i in range(nx - 1)])
    difference = float(np.median(intensity[parity == 1])) - float(np.median(intensity[parity == 0]))
    if abs(difference) < 15:
        return None
    if difference < 0:
        grid = grid[::-1, ::-1]
    return np.ascontiguousarray(grid.reshape(-1, 1, 2), dtype=np.float32)


def reprojection_rms(points_mm: np.ndarray, observed_px: np.ndarray,
                     rvec: np.ndarray, t_mm: np.ndarray,
                     K: np.ndarray, dist: np.ndarray) -> float:
    """Root mean squared Euclidean image residual, in px per corner."""
    _require_cv2()
    projected, _ = cv2.projectPoints(points_mm, rvec, t_mm, K, dist)
    residual = projected.reshape(-1, 2) - observed_px.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def calibrate(run: PublicRun, *, max_reprojection_rms_px: float = 1.0,
              estimate_distortion: bool = False) -> CalibrationSet:
    """Estimate cameras from public RGB only, anchoring the single fixture pose.

    Default is a zero-distortion pinhole prior for virtual renders. Set
    estimate_distortion=True to fit all five OpenCV distortion coefficients.
    At least four distinct detected views including the reference are required.
    Expected observation/fit failures return failed records; TruthAccessError
    propagates. Raises ImportError when OpenCV-Python is unavailable.
    """
    if not np.isfinite(max_reprojection_rms_px) or max_reprojection_rms_px <= 0:
        raise ValueError('max_reprojection_rms_px must be positive')
    _require_cv2()
    manifest = run.manifest
    captures = manifest.calibration_captures
    sources = [c['capture_id'] for c in captures]
    cameras: dict[str, CameraCalibration] = {}
    try:
        refs = [c for c in captures if 'T_world_from_board' in c]
        if len(refs) != 1:
            raise ValueError('exactly one reference required')
        ref = refs[0]
        r_wb, t_wb = _transform(ref['T_world_from_board'])
        inner = tuple(manifest.board['inner_corners'])
        if manifest.board['type'] != 'checkerboard' or inner[0] % 2 == inner[1] % 2:
            raise ValueError('unsupported target')
        points = board_points(inner, manifest.board['square_size_mm'])
    except (ValueError, KeyError, TypeError, IndexError):
        cameras = {c['camera_id']: CameraCalibration('failed', list(c['image_size_px']),
                   reason_codes=['CALIBRATION_INVALID']) for c in manifest.cameras}
        return CalibrationSet(manifest.run_id, 'failed', cameras, ['CALIBRATION_INVALID'],
                              max_reprojection_rms_px, sources)
    for camera in sorted(manifest.cameras, key=lambda c: int(c['camera_id'][3:])):
        cid, size = camera['camera_id'], list(camera['image_size_px'])
        observations, ids, rejected = [], [], {}
        for capture in captures:
            capid = capture['capture_id']
            try:
                image = run.load_rgb(capture['images'][cid])
                if image.shape != (size[1], size[0], 3):
                    raise ValueError('wrong image size')
                corners = detect_corners(image, inner)
                if corners is None:
                    rejected[capid] = 'TARGET_NOT_DETECTED'
                    continue
            except TruthAccessError:
                raise
            except (OSError, ValueError, KeyError, *_CV2_ERRORS):
                rejected[capid] = 'IMAGE_INVALID'
                continue
            observations.append(corners)
            ids.append(capid)
        reason = None
        if ref['capture_id'] not in ids:
            reason = 'REFERENCE_NOT_DETECTED'
        elif len(ids) < 4:
            reason = 'INSUFFICIENT_VIEWS'
        elif len({p.round(1).tobytes() for p in observations}) < 4:
            reason = 'DEGENERATE_VIEWS'
        if reason:
            cameras[cid] = CameraCalibration('failed', size, n_views_used=len(ids),
                reason_codes=['CALIBRATION_INVALID', reason], rejected_captures=rejected)
            continue
        try:
            flags = 0 if estimate_distortion else (cv2.CALIB_ZERO_TANGENT_DIST |
                cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
            rms, k, dist, rvecs, tvecs = cv2.calibrateCamera(
                [points] * len(ids), observations, tuple(size), None, None, flags=flags)
            per_view = {capid: reprojection_rms(points, obs, rv, tv, k, dist)
                        for capid, obs, rv, tv in zip(ids, observations, rvecs, tvecs)}
            index = ids.index(ref['capture_id'])
            r_cb = cv2.Rodrigues(rvecs[index])[0]
            r_cw = r_cb @ r_wb.T
            t_cw = tvecs[index].reshape(3) - r_cw @ t_wb
            # Reject behind-camera or nearly frontoparallel-only solutions.
            normals = np.array([cv2.Rodrigues(rv)[0][:, 2] for rv in rvecs])
            if np.max(np.linalg.norm(normals - normals[0], axis=1)) < .05:
                raise ValueError('insufficient angular diversity')
            if any(np.min((points @ cv2.Rodrigues(rv)[0].T + tv.reshape(3))[:, 2]) <= 0
                   for rv, tv in zip(rvecs, tvecs)):
                raise ValueError('target behind camera')
            good = max(rms, *per_view.values()) <= max_reprojection_rms_px
            result = CameraCalibration('ok' if good else 'failed', size, k.tolist(),
                dist.reshape(5).tolist(), {'R': r_cw.tolist(), 't_mm': t_cw.tolist()},
                float(rms), len(ids), [] if good else ['CALIBRATION_INVALID', 'REPROJECTION_TOO_HIGH'],
                per_view, rejected)
            # Validate even if the fit will be rejected on residuals.
            CameraCalibration.from_dict({**result.to_dict(), 'status': 'ok'})
            cameras[cid] = result
        except (*_CV2_ERRORS, ValueError, np.linalg.LinAlgError):
            cameras[cid] = CameraCalibration('failed', size, n_views_used=len(ids),
                reason_codes=['CALIBRATION_INVALID', 'FIT_FAILED'], rejected_captures=rejected)
    ok = bool(cameras) and all(c.status == 'ok' for c in cameras.values())
    return CalibrationSet(manifest.run_id, 'ok' if ok else 'failed', cameras,
        [] if ok else ['CALIBRATION_INVALID'], max_reprojection_rms_px, sources)


def rectify_stereo(left: CameraCalibration, right: CameraCalibration) -> dict[str, np.ndarray]:
    """Return OpenCV rectification R1/R2/P1/P2/Q and remap arrays.

    Relative transform maps left-camera mm into right-camera mm. Q therefore
    reconstructs mm in the rectified left frame. Invalid pairs raise ValueError.
    Raises ImportError when OpenCV-Python is unavailable.
    """
    for camera in (left, right):
        CameraCalibration.from_dict(camera.to_dict())
        if camera.status != 'ok':
            raise ValueError('failed stereo camera')
    if left.image_size_px != right.image_size_px:
        raise ValueError('stereo images must have equal size')
    _require_cv2()
    rl, tl = _transform(left.T_camera_from_world)
    rr, tr = _transform(right.T_camera_from_world)
    r = rr @ rl.T
    t = tr - r @ tl
    if np.linalg.norm(t) < 1e-6:
        raise ValueError('zero stereo baseline')
    kl, kr = np.asarray(left.K, float), np.asarray(right.K, float)
    dl, dr = np.asarray(left.dist, float), np.asarray(right.dist, float)
    size = tuple(left.image_size_px)
    r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(kl, dl, kr, dr, size, r, t.reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map1x, map1y = cv2.initUndistortRectifyMap(kl, dl, r1, p1, size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(kr, dr, r2, p2, size, cv2.CV_32FC1)
    return dict(R1=r1, R2=r2, P1=p1, P2=p2, Q=q,
                map1x=map1x, map1y=map1y, map2x=map2x, map2y=map2y)
