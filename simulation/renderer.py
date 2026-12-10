"""Documented NumPy analytic renderer (pinhole ray casting).

This is the default observation generator while Blender validation is pending.
For every pixel it casts a ray through an ideal pinhole (zero distortion) and
intersects, in world millimeters:

* the belt plane (``z = 0``) with procedural conveyor slats,
* zero or one calibration checkerboard plane (exact square boundaries, so
  OpenCV corner detectors see crisp corners),
* zero or one parametric cell (elliptical cylinder + caps, Newton-refined for
  bulge/dent defects),
* otherwise a smooth background gradient.

Coplanar ties (board/cell bottom face vs. belt) resolve in favor of the object
so the reference board's corners sit exactly at ``z = 0``. Shading is
Lambertian plus a small Blinn-Phong term around the documented key light
(:data:`simulation.rig.LIGHT_DIR_WORLD`); it is illustrative, not a material
model, and every appearance knob is recorded in ``truth/manifest.json``.

Determinism: rendering is a pure function of (camera, scene, appearance); no
RNG is consumed during rendering. Image resolution ``(H, W, 3)`` uint8 RGB.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parts import CellPlan, PartSpec, surface_target_q
from .rig import BOARD_INNER_CORNERS, BOARD_SQUARE_MM, LIGHT_DIR_WORLD, CameraSpec

MATERIALS: dict[str, tuple[float, float, float]] = {
    # Side-wall albedo (R, G, B) in 0-255 units before shading.
    "standard": (178.0, 180.0, 184.0),
    "light": (205.0, 207.0, 212.0),
    "dark": (120.0, 122.0, 128.0),
}
CAP_DARKEN = 25.0  # top/bottom caps render darker than the side wall
TOP_RING = (14.0, 17.0)  # terminal-face ring radii (mm), drawn darker

BELT_BASE = np.array([64.0, 66.0, 72.0])
SKY_TOP = np.array([88.0, 92.0, 104.0])
SKY_BOTTOM = np.array([36.0, 38.0, 44.0])
BOARD_BLACK = 25.0
BOARD_WHITE = 235.0


@dataclass(frozen=True)
class Appearance:
    material: str = "standard"
    light_scale: float = 1.0  # multiplies the diffuse term, ~[0.95, 1.05]

    def __post_init__(self) -> None:
        if self.material not in MATERIALS:
            raise ValueError(f"unknown material: {self.material!r}")
        if not 0.5 <= self.light_scale <= 1.5:
            raise ValueError(f"bad light_scale: {self.light_scale!r}")


def camera_rays(spec: CameraSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(origin (3,), dirs (H, W, 3))`` world-frame unit rays."""
    us = (np.arange(spec.width_px) - spec.K[0, 2]) / spec.K[0, 0]
    vs = (np.arange(spec.height_px) - spec.K[1, 2]) / spec.K[1, 1]
    uu, vv = np.meshgrid(us, vs)
    dcam = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
    dirs = dcam @ spec.R_world_from_camera.T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return spec.center_world_mm.copy(), np.ascontiguousarray(dirs)


def _shade_belt(x_mm: np.ndarray, y_mm: np.ndarray, light: Appearance) -> np.ndarray:
    del y_mm
    color = np.broadcast_to(BELT_BASE, x_mm.shape + (3,)).copy()
    slat = ((np.floor(x_mm / 25.0) % 2.0) * 2.0 - 1.0) * 4.0
    color += slat[..., None]
    center_line = np.abs(x_mm) < 0.5
    color[center_line] += 22.0  # station-center witness line along travel X
    diffuse = 0.35 + 0.65 * float(LIGHT_DIR_WORLD[2]) * light.light_scale
    return color * diffuse


def _shade_sky(dirs: np.ndarray) -> np.ndarray:
    e = np.clip(dirs[..., 2], 0.0, 1.0) ** 0.7
    return SKY_BOTTOM + (SKY_TOP - SKY_BOTTOM) * e[..., None]


def _to_frame(o: np.ndarray, d: np.ndarray, R: np.ndarray, t: np.ndarray):
    """World rays ``(o, d)`` into a frame defined by ``T_world_from_frame``."""
    o_f = (o - t) @ R
    d_f = d @ R
    return o_f, d_f


def intersect_board(
    o: np.ndarray,
    d: np.ndarray,
    R_wb: np.ndarray,
    t_wb: np.ndarray,
    inner_corners: tuple[int, int] = BOARD_INNER_CORNERS,
    square_mm: float = BOARD_SQUARE_MM,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-board intersection. Returns ``(t_hit, square_parity)``.

    ``t_hit`` is +inf for misses; ``square_parity`` is 0/1 (black/white) at
    board ``(x, y)`` with square index parity ``(ix + iy) % 2`` over the full
    10 x 7 square extent ``[-s, 9s] x [-s, 6s]``.
    """
    nx, ny = inner_corners
    ob, db = _to_frame(o, d, np.asarray(R_wb, float), np.asarray(t_wb, float))
    t_hit = np.full(o.shape[:-1], np.inf)
    parity = np.zeros(o.shape[:-1], dtype=np.int8)
    # Single-sided printed face: the visible half-space is board z < 0 (the
    # outward normal is -Z), so front-face rays travel in +Z_board.
    hit = db[..., 2] > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(hit, -ob[..., 2] / db[..., 2], np.inf)
    ok = hit & (t > 0.0)
    t_safe = np.where(ok, t, 0.0)  # keep misses finite; they are masked out below
    px = ob[..., 0] + t_safe * db[..., 0]
    py = ob[..., 1] + t_safe * db[..., 1]
    inside = ok & (px >= -square_mm) & (px <= nx * square_mm) & (py >= -square_mm) & (
        py <= ny * square_mm
    )
    ix = np.floor(px / square_mm).astype(int)
    iy = np.floor(py / square_mm).astype(int)
    parity[inside] = ((ix[inside] + iy[inside]) % 2).astype(np.int8)
    t_hit[inside] = t[inside]
    return t_hit, parity


def _shade_board(parity: np.ndarray, R_wb: np.ndarray, light: Appearance) -> np.ndarray:
    outward = -np.asarray(R_wb, float) @ np.array([0.0, 0.0, 1.0])  # printed side
    diffuse = 0.30 + 0.70 * max(0.0, float(outward @ LIGHT_DIR_WORLD)) * light.light_scale
    gray = np.where(parity == 0, BOARD_BLACK, BOARD_WHITE).astype(float)
    return np.stack([gray, gray, gray], axis=-1) * diffuse


def intersect_cell(
    o: np.ndarray, d: np.ndarray, spec: PartSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ray-cell intersection in the cell frame.

    Returns ``(t_hit, kind, theta, z)`` with ``kind`` 0 = miss, 1 = side wall,
    2 = cap; ``theta``/``z`` are the surfaces coordinates of the hit. Side
    hits are Newton-refined against :func:`surface_target_q` when the part
    carries a bulge or dent, and nominal misses are re-tested against the
    bulged surface so outward defects expand the silhouette.
    """
    a, b, h = spec.semi_a_mm, spec.semi_b_mm, spec.height_mm
    ox, oy, oz = o[..., 0], o[..., 1], o[..., 2]
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    eps = 1e-9
    t_best = np.full(o.shape[:-1], np.inf)
    kind = np.zeros(o.shape[:-1], dtype=np.int8)

    A = (dx / a) ** 2 + (dy / b) ** 2
    B = 2.0 * (ox * dx / a**2 + oy * dy / b**2)
    C = (ox / a) ** 2 + (oy / b) ** 2 - 1.0
    disc = B * B - 4.0 * A * C
    ok = (A > eps) & (disc >= 0.0)
    root = np.sqrt(np.maximum(disc, 0.0))
    for t_cand in ((-B - root) / (2.0 * A), (-B + root) / (2.0 * A)):
        zc = oz + t_cand * dz
        take = ok & (t_cand > eps) & (zc >= 0.0) & (zc <= h) & (t_cand < t_best)
        t_best[take] = t_cand[take]
        kind[take] = 1
    for zc in (0.0, h):
        with np.errstate(divide="ignore", invalid="ignore"):
            t_cand = np.where(np.abs(dz) > eps, (zc - oz) / dz, np.inf)
        xc = ox + t_cand * dx
        yc = oy + t_cand * dy
        inside = (t_cand > eps) & ((xc / a) ** 2 + (yc / b) ** 2 <= 1.0)
        take = inside & (t_cand < t_best)
        t_best[take] = t_cand[take]
        kind[take] = 2

    theta = np.zeros(o.shape[:-1])
    zpos = np.zeros(o.shape[:-1])
    hit = np.isfinite(t_best)
    theta[hit] = np.arctan2(o[..., 1][hit] + t_best[hit] * dy[hit], o[..., 0][hit] + t_best[hit] * dx[hit])
    zpos[hit] = oz[hit] + t_best[hit] * dz[hit]

    if spec.bulge is not None or spec.dent is not None:
        side = hit & (kind == 1)
        if np.any(side):
            t_best[side] = _refine_side_hits(
                o[side], d[side], t_best[side], spec, a, b
            )
            theta[side] = np.arctan2(o[..., 1][side] + t_best[side] * dy[side],
                                     o[..., 0][side] + t_best[side] * dx[side])
            zpos[side] = oz[side] + t_best[side] * dz[side]

    # Grazing rays: outward (bulge) defects extend past the nominal cylinder,
    # so rays that miss it can still hit the true surface. Without this pass
    # bulge silhouettes are identical to nominal and no silhouette baseline
    # could observe them. Inward-only (dent) defects need no extra pass: their
    # surface lies inside the nominal one, so dents stay hidden from
    # silhouettes (the documented visual-hull limitation).
    excess = _max_outward_excess(spec)
    if excess > 0.0:
        miss = ~np.isfinite(t_best)
        if np.any(miss):
            of = o[miss].reshape(-1, 3)
            df = d[miss].reshape(-1, 3)
            t_graze, kind_graze = _intersect_grazing(of, df, spec, a, b, h, excess)
            found = np.isfinite(t_graze)
            if np.any(found):
                tb = t_best.reshape(-1)
                kk = kind.reshape(-1)
                th = theta.reshape(-1)
                zp = zpos.reshape(-1)
                m = miss.reshape(-1)
                tb[m] = np.where(found, t_graze, tb[m])
                kk[m] = np.where(found, kind_graze, kk[m])
                slots = np.nonzero(m)[0][found]
                th[slots] = np.arctan2(of[found, 1] + t_graze[found] * df[found, 1],
                                       of[found, 0] + t_graze[found] * df[found, 0])
                zp[slots] = of[found, 2] + t_graze[found] * df[found, 2]
    return t_best, kind, theta, zpos


def _surface_residual(px, py, pz, spec: PartSpec, a: float, b: float) -> np.ndarray:
    q = np.sqrt((px / a) ** 2 + (py / b) ** 2)
    theta = np.arctan2(py, px)
    return q - surface_target_q(theta, pz, spec)


def _max_outward_excess(spec: PartSpec) -> float:
    """Upper bound on ``surface_target_q - 1`` over the lateral surface.

    The bulge term peaks at ``z0`` with ``amp_mm / r``; the dent term is never
    positive. A strictly positive excess means grazing rays that miss the
    nominal cylinder can still hit the true (bulged) surface.
    """
    if spec.bulge is None:
        return 0.0
    return spec.bulge.amp_mm / spec.radius_mm


_GRAZE_STEP_MM = 0.1
_GRAZE_BISECT_ITERS = 32
_GRAZE_CAP_TOL_MM = 1e-6


def _intersect_grazing(
    o: np.ndarray, d: np.ndarray, spec: PartSpec, a: float, b: float, h: float,
    excess: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect nominal-miss rays with outward (bulge) defects.

    Args:
        o, d: ``(N, 3)`` ray origins/directions in the cell frame.
        excess: ``_max_outward_excess(spec)``, strictly positive.

    Returns ``(t_hit, kind)`` with ``t_hit`` +inf for misses and ``kind``
    1 = side wall, 2 = cap. Rays through the bounding cylinder of radius
    ``max(a, b) * (1 + excess)`` are marched at 0.1 mm steps; the first
    outside-to-inside sign change of the surface residual brackets the hit,
    which bisection then refines.
    """
    n = o.shape[0]
    t_hit = np.full(n, np.inf)
    kind = np.zeros(n, dtype=np.int8)
    if n == 0 or excess <= 0.0:
        return t_hit, kind
    R = max(a, b) * (1.0 + excess)
    eps = 1e-9
    ox, oy, oz = o[:, 0], o[:, 1], o[:, 2]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    # Side interval of the bounding circle x^2 + y^2 = R^2.
    A = dx * dx + dy * dy
    B = 2.0 * (ox * dx + oy * dy)
    C = ox * ox + oy * oy - R * R
    axial = A < eps
    disc = B * B - 4.0 * A * C
    t1 = np.full(n, -np.inf)
    t2 = np.full(n, np.inf)
    ok = axial & (C <= 0.0)
    qua = ~axial & (disc >= 0.0)
    root = np.sqrt(np.maximum(disc, 0.0))
    t1[qua] = (-B[qua] - root[qua]) / (2.0 * A[qua])
    t2[qua] = (-B[qua] + root[qua]) / (2.0 * A[qua])
    ok[qua] = True
    # z slab [0, h].
    zlo = np.full(n, -np.inf)
    zhi = np.full(n, np.inf)
    flat = np.abs(dz) <= eps
    ok[flat & ((oz < 0.0) | (oz > h))] = False
    move = ~flat
    za = (0.0 - oz[move]) / dz[move]
    zb = (h - oz[move]) / dz[move]
    zlo[move] = np.minimum(za, zb)
    zhi[move] = np.maximum(za, zb)
    t_enter = np.maximum(np.maximum(t1, zlo), eps)
    t_exit = np.minimum(t2, zhi)
    ok &= t_enter < t_exit
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return t_hit, kind
    # Marching grid (M, N): rows shorter than N are padded by clipping to
    # t_exit, which cannot move the first inside sample of any row.
    span = t_exit[idx] - t_enter[idx]
    nmax = int(np.ceil(span.max() / _GRAZE_STEP_MM)) + 1
    t_grid = t_enter[idx][:, None] + np.arange(nmax)[None, :] * _GRAZE_STEP_MM
    np.minimum(t_grid, t_exit[idx][:, None], out=t_grid)
    px = ox[idx][:, None] + t_grid * dx[idx][:, None]
    py = oy[idx][:, None] + t_grid * dy[idx][:, None]
    pz = oz[idx][:, None] + t_grid * dz[idx][:, None]
    f = np.sqrt((px / a) ** 2 + (py / b) ** 2) - surface_target_q(
        np.arctan2(py, px), pz, spec
    )
    inside = f <= 0.0
    has = inside.any(axis=1)
    if not np.any(has):
        return t_hit, kind
    rows = np.nonzero(has)[0]
    j_star = inside[has].argmax(axis=1)  # first inside sample per row
    t_hi_full = np.empty(rows.size)
    t_lo_full = np.empty(rows.size)
    grid_has = t_grid[has]
    for k, j in enumerate(j_star):
        t_hi_full[k] = grid_has[k, j]
        t_lo_full[k] = grid_has[k, j - 1] if j > 0 else t_enter[idx[has][k]]
    need = j_star > 0  # j == 0 means t_enter is already inside: accept it
    if np.any(need):
        ob, db = o[idx[has][need]], d[idx[has][need]]
        t_lo, t_hi = t_lo_full[need].copy(), t_hi_full[need].copy()
        for _ in range(_GRAZE_BISECT_ITERS):
            t_mid = 0.5 * (t_lo + t_hi)
            mx = ob[:, 0] + t_mid * db[:, 0]
            my = ob[:, 1] + t_mid * db[:, 1]
            mz = ob[:, 2] + t_mid * db[:, 2]
            f_mid = np.sqrt((mx / a) ** 2 + (my / b) ** 2) - surface_target_q(
                np.arctan2(my, mx), mz, spec
            )
            inner = f_mid <= 0.0
            t_hi[inner] = t_mid[inner]
            t_lo[~inner] = t_mid[~inner]
        t_hi_full[need] = t_hi
    t_final = t_hi_full
    sel = idx[has]
    pz_hit = oz[sel] + t_final * dz[sel]
    cap = (pz_hit <= _GRAZE_CAP_TOL_MM) | (pz_hit >= h - _GRAZE_CAP_TOL_MM)
    t_hit[sel] = t_final
    kind[sel] = np.where(cap, 2, 1).astype(np.int8)
    return t_hit, kind


def _refine_side_hits(o, d, t0, spec: PartSpec, a: float, b: float) -> np.ndarray:
    """Newton-solve ``q - s(theta, z) = 0`` along each ray from ``t0``."""
    t = t0.copy()
    e = 1e-4
    for _ in range(12):
        p = o + t[:, None] * d
        f = _surface_residual(p[:, 0], p[:, 1], p[:, 2], spec, a, b)
        pp = o + (t + e)[:, None] * d
        pm = o + (t - e)[:, None] * d
        fp = _surface_residual(pp[:, 0], pp[:, 1], pp[:, 2], spec, a, b)
        fm = _surface_residual(pm[:, 0], pm[:, 1], pm[:, 2], spec, a, b)
        df = (fp - fm) / (2.0 * e)
        step = np.where(np.abs(df) > 1e-9, f / df, 0.0)
        t = t - np.clip(step, -2.0, 2.0)
    return np.clip(t, t0 - 5.0, t0 + 5.0)


def _cell_normals_cell_frame(px, py, pz, kind, spec: PartSpec, a: float, b: float):
    n = np.zeros((px.shape[0], 3))
    cap = kind == 2
    n[cap & (pz <= spec.height_mm / 2.0)] = (0.0, 0.0, -1.0)
    n[cap & (pz > spec.height_mm / 2.0)] = (0.0, 0.0, 1.0)
    side = kind == 1
    if np.any(side):
        h = 1e-3
        idx = np.nonzero(side)[0]
        pxs, pys, pzs = px[side], py[side], pz[side]
        gx = (
            _surface_residual(pxs + h, pys, pzs, spec, a, b)
            - _surface_residual(pxs - h, pys, pzs, spec, a, b)
        ) / (2.0 * h)
        gy = (
            _surface_residual(pxs, pys + h, pzs, spec, a, b)
            - _surface_residual(pxs, pys - h, pzs, spec, a, b)
        ) / (2.0 * h)
        gz = (
            _surface_residual(pxs, pys, pzs + h, spec, a, b)
            - _surface_residual(pxs, pys, pzs - h, spec, a, b)
        ) / (2.0 * h)
        g = np.stack([gx, gy, gz], axis=-1)
        g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)
        n[idx] = g
    return n


def render_cell_image(
    spec_cam: CameraSpec,
    plan: CellPlan,
    light: Appearance,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one cell view. Returns ``(rgb uint8, mask bool)`` (truth mask)."""
    origin, dirs = camera_rays(spec_cam)
    H, W = spec_cam.height_px, spec_cam.width_px
    o = np.broadcast_to(origin, dirs.shape).copy()
    R_wc, t_wc = plan.T_world_from_cell()
    spec = plan.spec

    img = _shade_sky(dirs)
    belt_t = _belt_t(o, dirs)
    belt_hit = np.isfinite(belt_t)
    belt_p = o + np.where(belt_hit, belt_t, 0.0)[..., None] * dirs
    img[belt_hit] = _shade_belt(belt_p[..., 0][belt_hit], belt_p[..., 1][belt_hit], light)

    oc, dc = _to_frame(o, dirs, R_wc, t_wc)
    t_cell, kind, _theta, _z = intersect_cell(oc, dc, spec)
    # Ties resolve to the cell so its bottom face (z = 0) wins over the belt.
    cell_hit = np.isfinite(t_cell) & (t_cell <= belt_t + 1e-6)
    if np.any(cell_hit):
        img[cell_hit] = _shade_cell_pixels(
            dirs[cell_hit], oc[cell_hit], dc[cell_hit], t_cell[cell_hit],
            kind[cell_hit], R_wc, spec, plan, light,
        )
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    return rgb, cell_hit


def _shade_cell_pixels(dirs_w, oc, dc, t_hit, kind, R_wc, spec, plan, light):
    p = oc + t_hit[:, None] * dc
    a, b = spec.semi_a_mm, spec.semi_b_mm
    n_cell = _cell_normals_cell_frame(p[:, 0], p[:, 1], p[:, 2], kind, spec, a, b)
    n_w = n_cell @ R_wc.T
    diffuse = np.maximum(0.0, n_w @ LIGHT_DIR_WORLD) * light.light_scale
    view = -dirs_w
    hh = LIGHT_DIR_WORLD[None, :] + view
    hh /= np.maximum(np.linalg.norm(hh, axis=-1, keepdims=True), 1e-12)
    spec_term = np.maximum(0.0, np.sum(n_w * hh, axis=-1)) ** 40.0 * 0.45

    albedo = np.array(MATERIALS[light.material]) + plan.albedo_delta
    color = np.broadcast_to(albedo, (p.shape[0], 3)).copy()
    cap = kind == 2
    color[cap] -= CAP_DARKEN
    top = cap & (p[:, 2] > spec.height_mm / 2.0)
    if np.any(top):
        rr = np.sqrt(p[top, 0] ** 2 + p[top, 1] ** 2)
        ring = (rr >= TOP_RING[0]) & (rr <= TOP_RING[1])
        idx = np.nonzero(top)[0][ring]
        color[idx] -= 45.0
    shaded = color * (0.25 + 0.75 * diffuse)[:, None] + 255.0 * spec_term[:, None]
    return shaded


def _belt_t(o: np.ndarray, d: np.ndarray) -> np.ndarray:
    t = np.full(o.shape[:-1], np.inf)
    hit = d[..., 2] < -1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        t_cand = np.where(hit, -o[..., 2] / d[..., 2], np.inf)
    ok = hit & (t_cand > 0.0)
    t[ok] = t_cand[ok]
    return t


def render_background(spec_cam: CameraSpec, light: Appearance) -> np.ndarray:
    """Render the empty scene (belt + background gradient) for one camera."""
    origin, dirs = camera_rays(spec_cam)
    o = np.broadcast_to(origin, dirs.shape).copy()
    img = _shade_sky(dirs)
    belt_t = _belt_t(o, dirs)
    belt_hit = np.isfinite(belt_t)
    belt_p = o + np.where(belt_hit, belt_t, 0.0)[..., None] * dirs
    img[belt_hit] = _shade_belt(belt_p[..., 0][belt_hit], belt_p[..., 1][belt_hit], light)
    return np.clip(img, 0, 255).astype(np.uint8)


def render_board_image(
    spec_cam: CameraSpec,
    R_wb: np.ndarray,
    t_wb: np.ndarray,
    light: Appearance,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one calibration view. Returns ``(rgb uint8, board mask bool)``."""
    origin, dirs = camera_rays(spec_cam)
    o = np.broadcast_to(origin, dirs.shape).copy()
    img = _shade_sky(dirs)
    belt_t = _belt_t(o, dirs)
    belt_hit = np.isfinite(belt_t)
    belt_p = o + np.where(belt_hit, belt_t, 0.0)[..., None] * dirs
    img[belt_hit] = _shade_belt(belt_p[..., 0][belt_hit], belt_p[..., 1][belt_hit], light)
    t_board, parity = intersect_board(o, dirs, R_wb, t_wb)
    # Ties resolve to the board so reference corners sit exactly at z = 0.
    board_hit = np.isfinite(t_board) & (t_board <= belt_t + 1e-6)
    if np.any(board_hit):
        img[board_hit] = _shade_board(parity[board_hit], R_wb, light)
    return np.clip(img, 0, 255).astype(np.uint8), board_hit
