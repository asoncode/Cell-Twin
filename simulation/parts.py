"""Parametric cylindrical parts and the deterministic defect plan.

Contracts: ``docs/PROJECT_SPEC.md`` (nominal 46 mm diameter × 80 mm height
cylinders; defects are diameter/height offsets, ovality, bulges, dents) and
``docs/contracts/conventions.md`` §2.2 (cell frame: origin at the bottom-face
center, +Z along the cell axis, +X parallel to world +X at nominal pose).

All magnitudes are explicit millimeters (angles in radians where persisted).
Surface scratches are out of scope for this task (spec: optional and separate
from geometry) and are not generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

NOMINAL_DIAMETER_MM = 46.0
NOMINAL_HEIGHT_MM = 80.0

# Pose jitter bounds (truth): cells never sit exactly at nominal pose, so
# reconstruction must estimate the pose from observations.
JITTER_XY_MM = 0.4
JITTER_YAW_RAD = np.deg2rad(2.0)


@dataclass(frozen=True)
class Bulge:
    """Outward radial bump: ``amp_mm * exp(-((z - z0) / width)^2)``."""

    amp_mm: float
    z0_mm: float
    width_mm: float


@dataclass(frozen=True)
class Dent:
    """Inward radial dent, Gaussian in arc length and height."""

    depth_mm: float
    theta0_rad: float  # azimuth in the cell frame, atan2(y, x)
    z0_mm: float
    width_theta_mm: float  # arc-length sigma at the nominal radius
    width_z_mm: float


@dataclass(frozen=True)
class PartSpec:
    """Parametric cell geometry in the cell frame (mm, radians)."""

    diameter_mm: float = NOMINAL_DIAMETER_MM
    height_mm: float = NOMINAL_HEIGHT_MM
    ovality_mm: float = 0.0  # max - min diameter over cross-sections
    bulge: Bulge | None = None
    dent: Dent | None = None

    @property
    def radius_mm(self) -> float:
        return self.diameter_mm / 2.0

    @property
    def semi_a_mm(self) -> float:
        """Semi-axis along cell +X (ovality splits evenly around nominal)."""
        return self.radius_mm + self.ovality_mm / 4.0

    @property
    def semi_b_mm(self) -> float:
        """Semi-axis along cell +Y."""
        return self.radius_mm - self.ovality_mm / 4.0

    def defects_truth(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if abs(self.diameter_mm - NOMINAL_DIAMETER_MM) > 0.0:
            out.append(
                {
                    "type": "diameter_offset",
                    "offset_mm": self.diameter_mm - NOMINAL_DIAMETER_MM,
                }
            )
        if abs(self.height_mm - NOMINAL_HEIGHT_MM) > 0.0:
            out.append(
                {"type": "height_offset", "offset_mm": self.height_mm - NOMINAL_HEIGHT_MM}
            )
        if self.ovality_mm > 0.0:
            out.append({"type": "ovality", "ovality_mm": self.ovality_mm})
        if self.bulge is not None:
            out.append(
                {
                    "type": "bulge",
                    "amp_mm": self.bulge.amp_mm,
                    "z0_mm": self.bulge.z0_mm,
                    "width_mm": self.bulge.width_mm,
                }
            )
        if self.dent is not None:
            out.append(
                {
                    "type": "dent",
                    "depth_mm": self.dent.depth_mm,
                    "theta0_rad": self.dent.theta0_rad,
                    "z0_mm": self.dent.z0_mm,
                    "width_theta_mm": self.dent.width_theta_mm,
                    "width_z_mm": self.dent.width_z_mm,
                }
            )
        return out


def surface_target_q(theta: np.ndarray, z: np.ndarray, spec: PartSpec) -> np.ndarray:
    """Normalized lateral-surface radius ``q`` with ``q = 1`` the base ellipse.

    The surface satisfies ``sqrt((x/a)^2 + (y/b)^2) = q(theta, z)``. Bulges
    push ``q > 1``, dents pull ``q < 1``. Used by the analytic renderer and by
    the Blender dense-mesh displacement so both stay consistent.
    """
    theta = np.asarray(theta, dtype=float)
    z = np.asarray(z, dtype=float)
    q = np.ones(np.broadcast_shapes(theta.shape, z.shape))
    r = spec.radius_mm
    if spec.bulge is not None:
        b = spec.bulge
        q = q + (b.amp_mm / r) * np.exp(-(((z - b.z0_mm) / b.width_mm) ** 2))
    if spec.dent is not None:
        d = spec.dent
        dtheta = (theta - d.theta0_rad + np.pi) % (2.0 * np.pi) - np.pi
        arc = dtheta * r
        q = q - (d.depth_mm / r) * np.exp(
            -((arc / d.width_theta_mm) ** 2) - (((z - d.z0_mm) / d.width_z_mm) ** 2)
        )
    return q


@dataclass(frozen=True)
class CellPlan:
    """One cell to render: geometry plus its true pose jitter."""

    cell_id: str
    spec: PartSpec
    kind: str  # nominal, diameter, height, ovality, bulge, dent
    jx_mm: float
    jy_mm: float
    yaw_rad: float
    albedo_delta: float  # small seeded brightness shift, in 0-255 units

    def T_world_from_cell(self) -> tuple[np.ndarray, np.ndarray]:
        """True cell pose: yaw about Z plus an (x, y) translation (mm)."""
        c, s = np.cos(self.yaw_rad), np.sin(self.yaw_rad)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        t = np.array([self.jx_mm, self.jy_mm, 0.0])
        return R, t


_DEFAULT_KINDS = ("nominal", "diameter", "height", "ovality", "bulge", "dent")

# Independent RNG stream for the default kind order, so shuffling never
# disturbs the per-cell geometry draw order in :func:`plan_cells`.
_KIND_ORDER_XOR = 0x51ED734B


def default_kind_order(seed: int) -> tuple[str, ...]:
    """Seeded permutation of the six default defect kinds.

    Cell position must not reveal the defect label, so the default plan is a
    seeded shuffle of all kinds — not a fixed sequence. Deterministic per
    seed; every seed covers all six kinds exactly once.
    """
    rng = np.random.default_rng(seed ^ _KIND_ORDER_XOR)
    return tuple(rng.permutation(_DEFAULT_KINDS).tolist())


# Extended kinds for protocol 2.0 (borderline + near-nominal magnitudes).
# Additive: the six default kinds and their magnitudes are unchanged, and
# default plans still shuffle exactly those six.
_EXTENDED_KINDS = _DEFAULT_KINDS + (
    "diameter_borderline",
    "height_borderline",
    "ovality_borderline",
    "diameter_small",
    "height_small",
)


def _spec_for_kind(kind: str, rng: np.random.Generator) -> PartSpec:
    if kind == "nominal":
        return PartSpec()
    if kind == "diameter":
        return PartSpec(diameter_mm=NOMINAL_DIAMETER_MM + 0.30)
    if kind == "diameter_borderline":
        return PartSpec(diameter_mm=NOMINAL_DIAMETER_MM + 0.10)
    if kind == "diameter_small":
        return PartSpec(diameter_mm=NOMINAL_DIAMETER_MM + 0.05)
    if kind == "height":
        return PartSpec(height_mm=NOMINAL_HEIGHT_MM - 0.25)
    if kind == "height_borderline":
        return PartSpec(height_mm=NOMINAL_HEIGHT_MM - 0.10)
    if kind == "height_small":
        return PartSpec(height_mm=NOMINAL_HEIGHT_MM - 0.05)
    if kind == "ovality":
        return PartSpec(ovality_mm=0.20)
    if kind == "ovality_borderline":
        return PartSpec(ovality_mm=0.10)
    if kind == "bulge":
        return PartSpec(bulge=Bulge(amp_mm=0.35, z0_mm=45.0, width_mm=12.0))
    if kind == "dent":
        theta0 = float(rng.uniform(-np.pi, np.pi))
        return PartSpec(
            dent=Dent(
                depth_mm=0.40,
                theta0_rad=theta0,
                z0_mm=50.0,
                width_theta_mm=6.0,
                width_z_mm=8.0,
            )
        )
    raise ValueError(f"unknown defect kind: {kind!r}")


def plan_cells(seed: int, kinds: Sequence[str] | None = None) -> list[CellPlan]:
    """Build the deterministic per-cell plan for a run.

    With ``kinds=None`` the six default kinds run in seeded-shuffled order
    (:func:`default_kind_order`), so cell position never reveals the label.
    An explicit ``kinds`` list is positional (cell ``i`` gets ``kinds[i]``)
    for debugging. The RNG call order is fixed (per cell: jx, jy, yaw,
    albedo, then dent angle for dent cells), so a seed always yields the same
    plan. IDs are ``cell-000001`` ... and never encode the defect kind
    (conventions §4).
    """
    kinds = tuple(kinds) if kinds is not None else default_kind_order(seed)
    for kind in kinds:
        if kind not in _EXTENDED_KINDS:
            raise ValueError(f"unknown defect kind: {kind!r}")
    rng = np.random.default_rng(seed)
    plans = []
    for i, kind in enumerate(kinds):
        jx = float(rng.uniform(-JITTER_XY_MM, JITTER_XY_MM))
        jy = float(rng.uniform(-JITTER_XY_MM, JITTER_XY_MM))
        yaw = float(rng.uniform(-JITTER_YAW_RAD, JITTER_YAW_RAD))
        albedo = float(rng.uniform(-4.0, 4.0))
        spec = _spec_for_kind(kind, rng)
        plans.append(
            CellPlan(
                cell_id=f"cell-{i + 1:06d}",
                spec=spec,
                kind=kind,
                jx_mm=jx,
                jy_mm=jy,
                yaw_rad=yaw,
                albedo_delta=albedo,
            )
        )
    return plans


def run_light_scale(seed: int) -> float:
    """Seeded run-level light intensity in [0.95, 1.05] (documented variation).

    Uses an independent RNG stream so appearance draws never disturb the
    geometry plan's draw order.
    """
    return float(0.95 + 0.10 * np.random.default_rng(seed ^ 0x9E3779B9).random())
