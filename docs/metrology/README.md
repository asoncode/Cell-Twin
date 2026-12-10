# Geometric metrology

`vision.metrology.measure(rec, cal, config)` turns a `vision.reconstruction`
hull plus its silhouettes into dimensions in millimeters: diameter, height,
ovality, coverage and k=2 uncertainties. `celltwin.metrology.inspect_detailed`
turns a measurement into a `pass`/`fail`/`inconclusive` decision with reason
codes. Everything is pure Python/NumPy with an optional SciPy solver; the
NumPy fallback gives identical results to six decimals on the test fixtures,
so no compiler, SciPy or OpenCV is needed to run metrology.

```python
from vision.metrology import MetrologyConfig, measure
from celltwin.metrology import inspect_detailed

result = measure(rec, cal, MetrologyConfig())
if result.status == 'ok':
    decision, codes = inspect_detailed(result)  # default 46/80 mm criteria
else:
    decision, codes = 'inconclusive', result.reason_codes
```

`measure` reads no files and keeps no state. Expected observation and fit
failures return `status='failed'` with reason codes; only wrong argument
types raise. Silhouettes and calibration stay required inputs: a record that
lacks them is `SCHEMA_INVALID`, and a failed reconstruction propagates its
own reason codes.

## Why rays, not just hull points

A visual hull is a circumscribed-polygon outer approximation. Fitting a
circle to hull surface points inherits that bias: on a 12 mm analytic
cylinder with 4 cameras the hull-circle diameter reads 12.63 (+0.63),
while the silhouette edges still constrain the true surface. Metrology
therefore fits the diameter to silhouette edge rays (tangent lines to the
wall), which stay unbiased with few cameras; the same 4-view scene then
reads 12.14 with uncertainty covering the error. Hull points seed the fit,
gate bad geometry, and supply height and ovality.

## Algorithm

All lengths below are millimeters; angles in degrees unless noted.

1. Validate the reconstruction (finite `(N, 3)` world-frame points,
   positive voxel size, coverage in [0, 1], usable calibration for every
   used camera with RMS within limits) and the silhouettes (bool masks at
   the calibrated image size, no border contact). At least two cameras are
   required.
2. Hull seed: axis through robust circle centers of the lower and upper
   lateral halves (Huber IRLS, SciPy `least_squares` when importable).
   Circle fits use radial information, so symmetric corner fins barely
   move them, while a point-weighted regression follows the fins'
   sampling asymmetry and reports false tilt on upright cells. The seed
   never gates; the precise ray gate below is authoritative for tilt.
3. Hull circle in the plane perpendicular to the seed axis. The outlier
   gate tolerates few-view polygon spread
   (`max(huber_delta_mm, 0.2 * radius)`, at most 40% outliers). A
   consensus wall radius (30th percentile of per-band median radii of
   near-ray lateral points) anchors the tight wall selection below; the
   ray radius absorbs part of a local bulge, which would otherwise push
   the true wall outside the gate.
4. Edge rays: for each used camera, take wall rows (middle 70% of the
   foreground row span, at most 200 rows), find the extreme foreground
   pixels, and back-project the +-0.5 px pixel-boundary edges through the
   calibrated intrinsics, five-coefficient distortion (fixed-point
   undistort) and extrinsics. Every used camera must contribute rays.
5. Robust tangent fit of axis slopes, base center and radius to the rays
   (Huber NLS, SciPy or Gauss-Newton IRLS). The refined tilt must pass
   the gate and the radius must agree with the hull seed within 50%.
6. Caps and height: tilt-aware slabs must contain face-interior points
   (rejects wall-only clouds). Height is the wall-plateau extent along
   the fitted axis: per-layer counts of points near the consensus wall
   radius (`max(3*voxel, 1.5*GSD)` gate) end where they fall below three
   quarters of the typical layer, which excludes the thinning dome edge
   rings that a wide radial gate admits millimeters above the face. The
   bottom anchors at the lowest wall slice (belt-referenced: cells rest
   on the belt in this process); the top median spans the rim ellipse.
   Silhouette top edges graze the true rim directly, so each
   triangulates a rim height and a plateau/ray disagreement beyond
   pixel scale hands the top to the ray median -- but only when the
   cameras agree with each other (max-min spread within
   `max(1.0 mm, 2*GSD)`). Elevated views carve the upper wall and rim
   out of the hull (truncation, -2.5 mm on the default rig), which the
   rays correct when trusted; per-camera calibration inconsistencies
   spread the triangulation instead, and then the hull extent above the
   plateau floors the uncertainty (see below) rather than the height
   failing confidently.
7. Ovality from the 2-theta harmonic of near-wall hull radii
   (`4 * amplitude`, exact for small ellipticity), gated on coverage,
   point density and angular spread, and vetoed when the 99th
   percentile lateral radius exceeds the wall by more than
   `max(1.5 mm, 4*voxel, 2*GSD)`: few-view corner fins sit millimeters
   proud and would alias into the harmonic. Bulge from the 99th
   percentile of ray gaps. Dents are always `(null,
   observable=false, NOT_OBSERVABLE)`; concavities cannot be recovered
   from silhouettes.
8. Coverage is preserved from reconstruction: the fraction of 36 azimuth
   sectors with two-camera support. Values that cannot be computed are
   JSON `null`, never NaN.

## Uncertainty (k=2)

`per_quantity_uncertainty_mm` holds the expanded half-width per quantity
and `uncertainty_mm` is their maximum, so the seed `inspect` stays valid.
Terms, all in mm:

| Term | Diameter | Height | Ovality | Bulge |
|---|---|---|---|---|
| Fit noise (ray-gap MAD scale) | yes, /sqrt(rays/16), x2 | wall-ring scatter, or inter-ray scale in ray regime | harmonic precision from ray noise plus harmonic misfit | point noise |
| Calibration RMS mapped by ground sample distance | yes | yes | yes | yes |
| Voxel quantization | — | `voxel/sqrt(12)` per face (bottom face only in ray regime) | floor | — |
| Pixel-edge allowance | GSD/2, or full GSD when edges share one subpixel phase | — | — | same as diameter |
| Voxel discretization allowance | — | `voxel/2` | `voxel/2` | — |
| Tilt bottom-float `r*sin(tilt)` | — | yes | — | — |
| Dome taper width (plateau 50%-to-5% decay, excluded extent) | — | yes (plateau regime) | — | — |
| Artifact floor (half hull extent above plateau) | — | yes (untrusted triangulation only) | — | — |

The pixel allowance is adaptive: sloped edges visit many pixel phases and
average quantization down (GSD/2), while vertical edges on symmetric views
share one phase and keep a full-pixel systematic (observed +0.069 mm on
every edge of a symmetric 6-view scene at 0.2 mm/px). Height has no
equivalent averaging: coarse voxels honestly report wide intervals (0.73
at 0.5 mm voxels), so the default rig resolves trends, not the
illustrative +-0.15 mm tolerance, on height. When the triangulation is
untrusted (inter-camera spread beyond pixel scale), the height half-width
is floored at half the hull extent above the wall plateau past the
expected top voxel layer (5.25 mm on the default pipeline, covering the
2.5 mm truncation bias twice over). Uncertainty never reads zero.

## Decisions

`celltwin.metrology` keeps the seed `Decision`, `Measurement` and
`inspect` byte-for-byte and adds `Criterion(nominal, tolerance)`,
`DEFAULT_CRITERIA` (46.0/80.0 +- 0.15), `OVALITY_CRITERION` (0.0 +- 0.15)
and `inspect_detailed(measurement, criteria=None, min_coverage=0.8)`,
which accepts seed measurements and full results (duck-typed, no NumPy):

- Validity first: failed status, non-finite values, bad coverage,
  unknown criteria and schema violations give `inconclusive` even when a
  criterion would fail. Empty criteria are a configuration error.
- Then per criterion: `dev + U <= tol` conforms, `dev - U > tol` rejects,
  otherwise straddles (`UNCERTAIN`). Fail wins over straddles; fail and
  pass may carry informational codes.
- A configured but null/unobservable quantity or feature
  (`NOT_OBSERVABLE`) can never pass but never masks a fail.
- Ovality needs no one-sided special case: values are non-negative, so
  nominal 0.0 with the two-sided rule is the one-sided check.

## Frames

`T_world_from_cell_est` maps the estimated cell frame to world: +Z along
the fitted axis (upper hemisphere), +X as close to world +X as
perpendicularity allows, `Y = Z x X`, origin at the axis/bottom-plane
intersection. Identity on failed records (unknown pose placeholder).

## Limits

- Elevated views truncate the hull: opposite cameras carve the upper
  wall and rim away, so wall points end ~2.5 mm below the face on the
  default rig while a dome rises ~8 mm above it. The plateau finds the
  wall end; trusted rays recover the rim; untrusted rays leave the
  artifact floor in charge. Height on the default pipeline is therefore
  inconclusive by design, never a confident pass or fail.
- Fitted calibration extrapolates poorly with height: training RMS is
  0.1 px on near-belt boards, but per-camera focal/depth scale errors
  of +-3.6% shift top-rim projections by up to 8 px at z = 80 mm while
  the belt agrees to 0.1 px (measured on seed 7, fitting vs rig truth).
  This spreads rim triangulation across cameras by ~8 mm and is the
  reason the default pipeline distrusts it. The inter-camera spread
  exposes independent per-camera errors; a common-mode scale error
  across all cameras would stay invisible (see message to calibration:
  board poses spanning z would constrain it).
- Bottom face is belt-referenced, not measured: floating cells fail the
  gap gate, and tilted cells read tall by up to `r*sin(tilt)`, covered
  by the tilt term. Simulation cells sit on the belt, matching this.
- Bulge reads the observed tangent lines only (a local maximum over
  observed angles, slight under-read on wide bulges as the robust mean
  absorbs them); unseen sectors may hide more. Low coverage reports it
  `NOT_OBSERVABLE`.
- Calibration RMS is a training residual mapped to the object plane, an
  approximation, not a calibrated surface error.
- Ovality assumes small ellipticity (linearized harmonic) and needs
  dense, well-spread hull angles; corner fins veto it outright on the
  default pipeline (`NOT_OBSERVABLE`).
- Few-view polygon corners are tolerated by the hull gates but never used
  as wall evidence; the ray fit carries the diameter.
- The default 320x240 simulation rig (0.67 mm/px) cannot honestly resolve
  the illustrative +-0.15 mm tolerance; fixtures use ~0.15 mm/px.
  Diameter carries a ~-0.2 mm edge-threshold bias there, covered by its
  uncertainty.

## Configuration

`MetrologyConfig` defaults: `min_coverage` 0.8, `max_tilt_deg` 5.0,
`min_points` 16, `min_lateral_points` 24, `min_feature_points` 64,
`min_ovality_bins` 27 of 36, `huber_delta_mm` 0.75, `max_iterations` 50,
`band_margin_fraction` 0.15, `max_outlier_fraction` 0.4,
`max_bottom_gap_mm` 1.0, `ray_row_margin_fraction` 0.15,
`max_ray_rows_per_camera` 200, `min_ray_cameras` 2,
`min_rays_per_camera` 8, `min_ray_count` 32,
`hull_outlier_radius_fraction` 0.2, `ray_consistency_fraction` 0.5.
Invalid values raise `ValueError` at construction.

## Reproduce and measured checks

```sh
python3 -m unittest tests.test_metrology -v
python -m unittest tests.test_metrology -v
python3 -m unittest discover -s tests
```

58 metrology tests pass on both interpreters (2 SciPy-parity tests skip
where SciPy is absent); the full suite is 164 tests, OK. Fixtures render
analytic silhouettes for a tilted 4-camera rig at ~0.15 mm/px plus hull
voxel centers, all deterministic (seeded, no solver randomness):

| Fixture (expected) | Measured | U (k=2) | Decision |
|---|---|---|---|
| Nominal 46x80 | 46.006 / 80.000 / ovality 0.001 | 0.108 | pass, incl. ovality |
| Diameter 46.30 | 46.30 +- 0.06 | covers | fail |
| Height 79.75 | 79.75 +- 0.06 | covers | fail |
| Ovality 0.30 | 0.300 | 0.069 | fail with ovality criterion |
| Ovality 0.20 | straddles | covers | inconclusive + UNCERTAIN |
| Bulge 0.35 | 0.264 observed | 0.275 | observable; 1.0 bulge fails its criterion |
| Tilt 2 deg | tilt 2.0 +- 0.5 | covers height | ok |
| Tilt 6 deg | — | — | failed FIT_FAILED |
| 0.5 mm voxels | same diameter | 0.734 | inconclusive + UNCERTAIN |
| Distorted cameras | 46.00 +- 0.08 | covers | ok |
| 6-view 12x14 @ 0.5 vox | 12.137 / 14.000 | covers | inconclusive (height U) |
| 4-view 12x14 @ 0.5 vox | 12.137 / 14.000 | covers | ok, covered |
| Dome 80-88 + exact cal | 80.000 | 0.083 | pass (dome excluded) |
| Truncated wall (ends 77) | 79.925 | 0.319 | inconclusive + UNCERTAIN (ray-corrected) |
| Fins +7 mm | d/h exact, ovality null | covers | pass + NOT_OBSERVABLE |
| Dome + biased cal | 80.775 | 3.475 | inconclusive + UNCERTAIN (artifact floor) |
| Elevated exact 12x14 | 11.983 / 14.500 | covers | inconclusive + UNCERTAIN |

Every accuracy fixture also asserts its error is covered by its own
uncertainty. Invalid calibration, bad records, degenerate masks,
degenerate geometry, outlier floods and tilted/floating hulls map to the
documented reason codes; decision boundaries (inclusive pass edge,
exclusive fail edge, validity masking fail, fail over straddle) are
tested with exactly representable values. On the default synthetic
pipeline (seed 7, fitted calibration, 0.5 mm voxels) every
reconstructable cell now reports inconclusive + UNCERTAIN with
ovality null: height reads ~77.5 with U 5.25 covering the truncation
bias, diameter straddles with U ~0.94, and no nominal cell fails
confidently. No physical validation is claimed; Blender and
real-sensor behavior remain pending like the rest of the MVP.
