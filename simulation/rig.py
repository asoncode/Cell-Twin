"""Camera rig, calibration board geometry and lighting convention.

Contracts: ``docs/contracts/conventions.md`` §2 (frames, transforms).

World frame (right-handed, mm): origin at the station center on the belt top
surface, +X along conveyor travel, +Z up, +Y = Z × X. Cameras use the OpenCV
convention (+X right, +Y down, +Z forward into the scene).

Blender cameras instead look down −Z with +Y up, so Blender poses convert with
``R_cv_from_blender = diag(1, -1, -1)`` (conventions §2.3). Only this module
(and the Blender script built on it) may handle Blender conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# diag(1, -1, -1): OpenCV-from-Blender camera rotation. It is its own inverse,
# so the same matrix converts in both directions.
D_CV_FROM_BLENDER = np.diag([1.0, -1.0, -1.0])

# Calibration board: 9 x 6 inner corners, 10 mm squares (contracts example).
BOARD_INNER_CORNERS = (9, 6)
BOARD_SQUARE_MM = 10.0

# Reference capture: board lying flat on the belt, printed side up. Board +Z
# (which points into the board, away from a camera facing the printed side)
# maps to world −Z, so the printed face looks up at the cameras. Inner corners
# then span world x in [-40, 40] mm and y in [-25, 25] mm (messages.md §4).
REFERENCE_R_WORLD_FROM_BOARD = np.diag([1.0, -1.0, -1.0])
REFERENCE_T_WORLD_FROM_BOARD_MM = np.array([-40.0, 25.0, 0.0])

# Key light direction (unit vector pointing from the scene TOWARD the light),
# in world coordinates: elevation 55 deg above the belt, azimuth 20 deg from
# +X toward +Y. The light sits up-line of travel, toward +Y, high above the
# belt. Shading uses max(0, n . light_dir); the Blender sun matches this.
_LIGHT_EL_RAD = np.deg2rad(55.0)
_LIGHT_AZ_RAD = np.deg2rad(20.0)
LIGHT_DIR_WORLD = np.array(
    [
        np.cos(_LIGHT_EL_RAD) * np.cos(_LIGHT_AZ_RAD),
        np.cos(_LIGHT_EL_RAD) * np.sin(_LIGHT_AZ_RAD),
        np.sin(_LIGHT_EL_RAD),
    ]
)
LIGHT_DIR_WORLD = LIGHT_DIR_WORLD / np.linalg.norm(LIGHT_DIR_WORLD)


def cv_to_blender_rotation(R_world_from_cv: np.ndarray) -> np.ndarray:
    """Convert an OpenCV camera orientation to the Blender equivalent.

    ``R_world_from_blender = R_world_from_cv @ diag(1, -1, -1)``.
    """
    R = np.asarray(R_world_from_cv, dtype=float)
    return R @ D_CV_FROM_BLENDER


def blender_to_cv_rotation(R_world_from_blender: np.ndarray) -> np.ndarray:
    """Convert a Blender camera orientation back to OpenCV convention."""
    R = np.asarray(R_world_from_blender, dtype=float)
    return R @ D_CV_FROM_BLENDER


def rotation_is_valid(R: np.ndarray) -> bool:
    """Check conventions §2.6 rotation validity (det +1, orthonormal)."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        return False
    if abs(float(np.linalg.det(R)) - 1.0) > 1e-6:
        return False
    return bool(float(np.linalg.norm(R.T @ R - np.eye(3))) <= 1e-6)


@dataclass(frozen=True)
class CameraSpec:
    """True camera geometry in world frame (mm) and pixels. Truth, not public."""

    camera_id: str
    width_px: int
    height_px: int
    K: np.ndarray  # (3, 3) float, pixels
    dist: tuple[float, float, float, float, float]  # OpenCV k1,k2,p1,p2,k3
    R_camera_from_world: np.ndarray  # (3, 3)
    t_camera_from_world_mm: np.ndarray  # (3,) mm
    center_world_mm: np.ndarray  # (3,) mm, optical center in world
    R_world_from_camera: np.ndarray  # (3, 3)

    def project(self, points_world_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points (N, 3) mm to pixel (u, v) and depth mm.

        Zero distortion is assumed (the rig models ideal pinholes); points at
        or behind the camera return non-finite pixels.
        """
        pts = np.asarray(points_world_mm, dtype=float).reshape(-1, 3)
        p_cam = pts @ self.R_camera_from_world.T + self.t_camera_from_world_mm
        z = p_cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * p_cam[:, 0] / z + self.K[0, 2]
            v = self.K[1, 1] * p_cam[:, 1] / z + self.K[1, 2]
        uv = np.stack([u, v], axis=-1)
        uv[z <= 0.0] = np.nan
        return uv, z


def look_at_rotation(center_mm: Sequence[float], target_mm: Sequence[float]) -> np.ndarray:
    """Build ``R_world_from_camera`` (OpenCV) for a camera looking at a target.

    Camera +Z points from the center toward the target; camera +X is kept as
    horizontal as possible against world up (0, 0, 1). The result is
    right-handed: X × Y = Z.
    """
    center = np.asarray(center_mm, dtype=float)
    target = np.asarray(target_mm, dtype=float)
    zc = target - center
    n = float(np.linalg.norm(zc))
    if n < 1e-9:
        raise ValueError("camera center equals look-at target")
    zc = zc / n
    up = np.array([0.0, 0.0, 1.0])
    xc = np.cross(up, zc)
    n = float(np.linalg.norm(xc))
    if n < 1e-9:
        raise ValueError("look direction is parallel to world up")
    xc = xc / n
    yc = np.cross(zc, xc)
    return np.stack([xc, yc, zc], axis=-1)


def build_rig(
    image_size_px: Sequence[int] = (320, 240),
    azimuths_deg: Sequence[float] = (45.0, 135.0, 225.0, 315.0),
    radius_mm: float = 380.0,
    height_mm: float = 320.0,
    look_at_mm: Sequence[float] = (0.0, 0.0, 35.0),
    focal_px: float | None = None,
) -> list[CameraSpec]:
    """Build the 4-camera inspection rig (true geometry, mm + pixels).

    Cameras sit on a circle of ``radius_mm`` around the station center at
    ``height_mm`` above the belt, looking at ``look_at_mm`` (mid-cell height).
    The default focal length scales with image width (``2.2 * width``) so the
    field of view stays constant across resolutions; the principal point is
    the image center ``((w - 1) / 2, (h - 1) / 2)`` per the contracts example.
    """
    width, height = int(image_size_px[0]), int(image_size_px[1])
    if width < 1 or height < 1:
        raise ValueError(f"bad image size: {image_size_px!r}")
    if focal_px is None:
        focal_px = 2.2 * width
    if focal_px <= 0:
        raise ValueError(f"bad focal length: {focal_px!r}")
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]])
    specs = []
    for i, az in enumerate(azimuths_deg):
        rad = np.deg2rad(float(az))
        center = np.array(
            [radius_mm * np.cos(rad), radius_mm * np.sin(rad), height_mm]
        )
        R_wc = look_at_rotation(center, look_at_mm)
        assert rotation_is_valid(R_wc)
        R_cw = R_wc.T
        t_cw = -R_cw @ center
        specs.append(
            CameraSpec(
                camera_id=f"cam{i}",
                width_px=width,
                height_px=height,
                K=K.copy(),
                dist=(0.0, 0.0, 0.0, 0.0, 0.0),
                R_camera_from_world=R_cw,
                t_camera_from_world_mm=t_cw,
                center_world_mm=center,
                R_world_from_camera=R_wc,
            )
        )
    return specs


def board_inner_corners(
    R_world_from_board: np.ndarray,
    t_world_from_board_mm: np.ndarray,
    inner_corners: tuple[int, int] = BOARD_INNER_CORNERS,
    square_mm: float = BOARD_SQUARE_MM,
) -> np.ndarray:
    """World positions (N, 3) mm of the checkerboard inner corners.

    Ordered as OpenCV ``findChessboardCorners`` orders them: row by row,
    corner ``(i, j)`` at board ``(i * s, j * s, 0)`` (conventions §2.5).
    """
    R = np.asarray(R_world_from_board, dtype=float)
    t = np.asarray(t_world_from_board_mm, dtype=float)
    nx, ny = inner_corners
    corners_board = np.array(
        [[i * square_mm, j * square_mm, 0.0] for j in range(ny) for i in range(nx)]
    )
    return corners_board @ R.T + t


# Non-reference capture poses: the board is raised above the belt and tilted
# so calibration sees varied viewpoints. (center_xyz_mm, yaw, tilt_x, tilt_y).
# Kept conservative so every inner corner stays inside all four views; the
# test suite asserts this (tests/test_simulation.py::test_board_visible_all_cameras).
CAPTURE_POSES: tuple[tuple[tuple[float, float, float], float, float, float], ...] = (
    ((0.0, 0.0, 55.0), 15.0, 12.0, -8.0),
    ((25.0, -15.0, 75.0), -25.0, -10.0, 12.0),
    ((-25.0, 20.0, 65.0), 40.0, 16.0, 6.0),
    ((0.0, -15.0, 70.0), 120.0, -8.0, -14.0),
    ((15.0, 15.0, 70.0), 180.0, 12.0, -10.0),
    ((0.0, -15.0, 85.0), -30.0, 10.0, 8.0),
)


# V2 capture poses: stronger tilts (up to 19 deg) for focal-length
# observability. V1's near-coplanar boards leave a focal/depth ambiguity of
# ~2% that low board RMS cannot see. Five of 28 views clip the board at
# 640x480 (deterministic per pose), but every camera keeps the reference
# plus at least three tilted views, satisfying the >=4-view gate with
# stronger perspective diversity than v1. The default table is unchanged.
CAPTURE_POSES_V2: tuple[tuple[tuple[float, float, float], float, float, float], ...] = (
    ((0.0, 0.0, 50.0), 10.0, 17.0, -10.0),
    ((12.0, -8.0, 62.0), -18.0, -14.0, 17.0),
    ((-12.0, 10.0, 58.0), 30.0, 19.0, 7.0),
    ((0.0, -8.0, 60.0), 100.0, -12.0, -17.0),
    ((8.0, 8.0, 60.0), 160.0, 15.0, -12.0),
    ((0.0, -8.0, 68.0), -22.0, -17.0, 10.0),
)


def capture_poses(n: int, style: str = "v1") -> list[tuple[np.ndarray, np.ndarray]]:
    """Reference pose first, then raised/tilted poses (world mm)."""
    table = CAPTURE_POSES if style == "v1" else CAPTURE_POSES_V2 if style == "v2" else None
    if table is None:
        raise ValueError(f"bad capture style ('v1' or 'v2'): {style!r}")
    if not 1 <= n <= 1 + len(table):
        raise ValueError(f"bad capture count (1..{1 + len(table)}): {n!r}")
    poses = [
        (REFERENCE_R_WORLD_FROM_BOARD.copy(), REFERENCE_T_WORLD_FROM_BOARD_MM.copy())
    ]
    for center, yaw, tx, ty in table[: max(0, n - 1)]:
        poses.append(board_pose(center, yaw, tx, ty))
    return poses


def board_pose(
    center_mm: Sequence[float],
    yaw_deg: float = 0.0,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    inner_corners: tuple[int, int] = BOARD_INNER_CORNERS,
    square_mm: float = BOARD_SQUARE_MM,
) -> tuple[np.ndarray, np.ndarray]:
    """Pose a board so its inner-corner grid centers on ``center_mm`` (world).

    Tilts apply to the flat-on-belt reference orientation (printed side up):
    ``R = Rz(yaw) @ Rx(tilt_x) @ Ry(tilt_y) @ R_reference``. With zero angles
    and center ``(0, 0, 0)`` this reproduces the exact reference pose.
    """
    nx, ny = inner_corners
    grid_center_board = np.array([(nx - 1) * square_mm / 2.0, (ny - 1) * square_mm / 2.0, 0.0])
    yaw, tx, ty = (np.deg2rad(a) for a in (yaw_deg, tilt_x_deg, tilt_y_deg))
    Rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(tx), -np.sin(tx)], [0.0, np.sin(tx), np.cos(tx)]]
    )
    Ry = np.array(
        [[np.cos(ty), 0.0, np.sin(ty)], [0.0, 1.0, 0.0], [-np.sin(ty), 0.0, np.cos(ty)]]
    )
    R = Rz @ Rx @ Ry @ REFERENCE_R_WORLD_FROM_BOARD
    t = np.asarray(center_mm, dtype=float) - R @ grid_center_board
    return R, t
