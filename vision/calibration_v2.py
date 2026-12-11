"""Joint multi-camera bundle-adjustment calibration (v2).

V1 calibrates each camera independently and anchors the world frame through a
single reference pose. Diagnosis (docs/research/STUDY2.md) showed this leaves
a ~2% focal/depth ambiguity and 11-27 mm pose errors that board RMS cannot
see, because near-coplanar boards underdetermine absolute scale along the
view axis and per-camera solutions disagree.

This module refines v1 estimates with a joint least-squares bundle
adjustment over all cameras and board poses simultaneously:

* one shared focal length (identical camera model, square pixels),
* principal point fixed at the image center,
* zero distortion (same prior as v1),
* the reference board pose fixed at its published fixture values,
* all other board poses free but SHARED across cameras.

The shared board poses are the key constraint: a focal/depth trade that fits
one camera no longer fits the others. Output uses the v1
:class:`~vision.calibration.CalibrationSet` schema unchanged, so v2
calibrations flow through the existing pipeline, storage, and UI.

Documented design priors (shared focal, centered principal point, zero
distortion, upright rigid rig) are modeling assumptions, not ground truth:
no truth files are read. The estimator fails closed (``CALIBRATION_INVALID``)
whenever v1 gating fails, the adjustment diverges, or residuals exceed the
RMS gate. ``native_used`` semantics are unaffected (NumPy/SciPy/OpenCV only).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from vision.calibration import (
    CalibrationSet,
    CameraCalibration,
    board_points,
    calibrate,
    detect_corners,
)

# Mirror v1's hard gates (literals in calibrate()): >=4 distinct views
# including the reference, and board-normal diversity above 0.05.
_MIN_VIEWS = 4
_TILT_DIVERSITY_MIN = 0.05


@dataclass(frozen=True)
class CalibrationV2Config:
    """Bundle-adjustment controls; distances in mm, RMS in px."""

    max_reprojection_rms_px: float = 1.0
    min_views: int = _MIN_VIEWS
    tilt_diversity_min: float = _TILT_DIVERSITY_MIN
    max_nfev: int = 200
    # Shared focal sanity: refined f must stay within this fraction of init.
    focal_bracket: float = 0.25


def _transform(value: dict) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(value["R"], float), np.asarray(value["t_mm"], float)


def _collect(run) -> tuple[dict, dict, list[str], list[str], np.ndarray]:
    """Detect corners for every (camera, capture); anchor pose of reference."""
    manifest = run.manifest
    captures = manifest.calibration_captures
    refs = [c for c in captures if "T_world_from_board" in c]
    if len(refs) != 1:
        raise ValueError("need exactly one anchored reference capture")
    ref_id = refs[0]["capture_id"]
    r_wb, t_wb = _transform(refs[0]["T_world_from_board"])
    inner = tuple(manifest.board["inner_corners"])
    points = board_points(inner, manifest.board["square_size_mm"]).astype(np.float64)
    cams = sorted(
        (c["camera_id"] for c in manifest.cameras), key=lambda c: int(c[3:])
    )
    obs: dict[tuple[str, str], np.ndarray] = {}
    for cam in manifest.cameras:
        cid = cam["camera_id"]
        for cap in captures:
            corners = detect_corners(run.load_rgb(cap["images"][cid]), inner)
            if corners is not None:
                obs[(cid, cap["capture_id"])] = corners.reshape(-1, 2).astype(np.float64)
    nonref = [c["capture_id"] for c in captures if c["capture_id"] != ref_id]
    return obs, {"R": r_wb, "t": t_wb}, cams, nonref, points


def _init_board_poses(obs, cams, nonref, ref_id, init_cal, points):
    """Seed non-reference board poses by chaining solvePnP through v1 poses."""
    seeds = {}
    for capid in nonref:
        Rs, ts = [], []
        for cid in cams:
            if (cid, capid) not in obs:
                continue
            K0 = np.asarray(init_cal.cameras[cid].K, float)
            ok, rvec, tvec = cv2.solvePnP(
                points.astype(np.float32),
                obs[(cid, capid)].astype(np.float32),
                K0,
                None,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue
            R_cb = cv2.Rodrigues(rvec)[0]
            t_cb = tvec.reshape(3)
            R_cw = np.asarray(init_cal.cameras[cid].T_camera_from_world["R"], float)
            t_cw = np.asarray(init_cal.cameras[cid].T_camera_from_world["t_mm"], float)
            R_wc = R_cw.T
            Rs.append(R_wc @ R_cb)
            ts.append(R_wc @ t_cb - R_wc @ t_cw)
        if not Rs:
            raise ValueError(f"no v1-chained seed for {capid}")
        U, _, Vt = np.linalg.svd(np.mean(Rs, axis=0))
        det = np.linalg.det(U @ Vt)
        U[:, -1] *= np.sign(det)
        seeds[capid] = (U @ Vt, np.mean(ts, axis=0))
    return seeds


def _pack(f, cams, cam_poses, nonref, boards) -> np.ndarray:
    x = [f]
    for cid in cams:
        rv, _ = cv2.Rodrigues(cam_poses[cid][0])
        x += [rv[0, 0], rv[1, 0], rv[2, 0], *cam_poses[cid][1]]
    for capid in nonref:
        rv, _ = cv2.Rodrigues(boards[capid][0])
        x += [rv[0, 0], rv[1, 0], rv[2, 0], *boards[capid][1]]
    return np.asarray(x, float)


def calibrate2(run, config: CalibrationV2Config | None = None) -> CalibrationSet:
    """Joint bundle-adjustment calibration over public checkerboard RGB.

    Returns a v1-schema :class:`CalibrationSet` (status ``ok``) or raises
    ``ValueError`` with a ``CALIBRATION_INVALID``-class message; callers map
    failures to failed records, never to silent estimates.
    """
    config = config or CalibrationV2Config()
    manifest = run.manifest
    sizes = {c["camera_id"]: c["image_size_px"] for c in manifest.cameras}
    # Stage 1: v1 gating + initialization. Every v1 safety gate (views,
    # diversity, RMS, reference anchor) applies unchanged.
    init = calibrate(run, max_reprojection_rms_px=config.max_reprojection_rms_px)
    if init.status != "ok":
        raise ValueError("v1 initialization failed; refusing to refine")
    obs, ref, cams, nonref, points = _collect(run)
    ref_ids = [c["capture_id"] for c in manifest.calibration_captures
               if "T_world_from_board" in c]
    for cid in cams:
        views = sorted(capid for (c, capid) in obs if c == cid)
        if len(views) < config.min_views:
            raise ValueError(f"too few v2 views for {cid}")
        if ref_ids[0] not in views:
            raise ValueError(f"reference view missing for {cid}")
    try:
        seeds = _init_board_poses(obs, cams, nonref, ref_ids[0], init, points)
    except (ValueError, cv2.error) as exc:
        raise ValueError(f"board seed failed: {exc}") from exc
    f0 = float(np.mean([init.cameras[c].K[0][0] for c in cams]))
    cam_poses = {
        cid: (
            np.asarray(init.cameras[cid].T_camera_from_world["R"], float),
            np.asarray(init.cameras[cid].T_camera_from_world["t_mm"], float),
        )
        for cid in cams
    }
    x0 = _pack(f0, cams, cam_poses, nonref, seeds)
    NC = len(cams)

    def unpack(x):
        f = x[0]
        cp, bp = {}, {}
        for i, cid in enumerate(cams):
            v = x[1 + i * 6 : 1 + (i + 1) * 6]
            R, _ = cv2.Rodrigues(v[0:3])
            cp[cid] = (f, R, v[3:6])
        base = 1 + NC * 6
        for j, capid in enumerate(nonref):
            v = x[base + j * 6 : base + (j + 1) * 6]
            R, _ = cv2.Rodrigues(v[0:3])
            bp[capid] = (R, v[3:6])
        return cp, bp

    def residuals(x):
        cp, bp = unpack(x)
        out = []
        for (cid, capid), corners in obs.items():
            f, R_cw, t_cw = cp[cid]
            w, h = sizes[cid]
            cx, cy = (w - 1) / 2, (h - 1) / 2
            if capid == ref_ids[0]:
                R_wb, t_wb = ref["R"], ref["t"]
            else:
                R_wb, t_wb = bp[capid]
            Pw = points @ R_wb.T + t_wb
            Pc = Pw @ R_cw.T + t_cw
            if np.any(Pc[:, 2] <= 0):
                return np.full(sum(v.size for v in obs.values()) + 1, 1e6)
            u = f * Pc[:, 0] / Pc[:, 2] + cx
            v = f * Pc[:, 1] / Pc[:, 2] + cy
            out.append(np.column_stack((u - corners[:, 0], v - corners[:, 1])).ravel())
        return np.concatenate(out)

    r0 = residuals(x0)
    if not np.isfinite(r0).all():
        raise ValueError("non-finite initial residuals")
    try:
        sol = least_squares(
            residuals, x0, method="lm", max_nfev=config.max_nfev,
            ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(f"bundle adjustment failed: {exc}") from exc
    if not sol.success or not np.isfinite(sol.cost) or sol.cost >= 0.5 * float(r0 @ r0):
        raise ValueError("bundle adjustment did not converge")
    cp, _ = unpack(sol.x)
    f = float(sol.x[0])
    if not np.isfinite(f) or f <= 0 or abs(f - f0) > config.focal_bracket * f0:
        raise ValueError("refined focal outside sanity bracket")
    # Stage 2: per-camera/per-view RMS from joint residuals for the v1 schema.
    cameras = {}
    all_res2, all_n = 0.0, 0
    for cid in cams:
        w, h = sizes[cid]
        K = [[f, 0.0, (w - 1) / 2], [0.0, f, (h - 1) / 2], [0.0, 0.0, 1.0]]
        R_cw, t_cw = cp[cid][1], cp[cid][2]
        per_view = {}
        s2, n = 0.0, 0
        for (c, capid), corners in sorted(obs.items()):
            if c != cid:
                continue
            if capid == ref_ids[0]:
                R_wb, t_wb = ref["R"], ref["t"]
            else:
                R_wb, t_wb = unpack(sol.x)[1][capid]
            Pw = points @ R_wb.T + t_wb
            Pc = Pw @ R_cw.T + t_cw
            u = f * Pc[:, 0] / Pc[:, 2] + (w - 1) / 2
            v = f * Pc[:, 1] / Pc[:, 2] + (h - 1) / 2
            r = np.column_stack((u - corners[:, 0], v - corners[:, 1]))
            rms = float(np.sqrt(np.mean(r**2)))
            if rms > config.max_reprojection_rms_px:
                raise ValueError(f"v2 view {capid}/{cid} exceeds RMS gate")
            per_view[capid] = rms
            s2 += float(np.sum(r**2))
            n += r.size
        rms = float(np.sqrt(s2 / n))
        if rms > config.max_reprojection_rms_px:
            raise ValueError(f"v2 camera {cid} exceeds RMS gate")
        all_res2 += s2
        all_n += n
        cameras[cid] = CameraCalibration(
            status="ok", image_size_px=[w, h], K=K, dist=[0.0] * 5,
            T_camera_from_world={"R": R_cw.tolist(), "t_mm": t_cw.tolist()},
            reprojection_rms_px=rms, n_views_used=len(per_view),
            per_view_rms_px=per_view)
    overall = float(np.sqrt(all_res2 / all_n))
    if overall > config.max_reprojection_rms_px:
        raise ValueError("v2 overall RMS exceeds gate")
    return CalibrationSet.from_dict({
        "run_id": manifest.run_id, "status": "ok",
        "cameras": {k: v.to_dict() for k, v in cameras.items()},
        "max_reprojection_rms_px": config.max_reprojection_rms_px,
        "source_captures": sorted({capid for (_, capid) in obs}),
        "reference_frame": "world", "schema_version": "1.0"})
