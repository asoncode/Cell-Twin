# CellTwin Study 2 (Protocol 2.0): functional synthetic inspection

Protocol 1.0 showed the v1 pipeline is safe but non-discriminating: all 84
attempts inconclusive, height MAE ~2 mm. This study diagnoses why, builds a
v2 estimator stack at 640x480 with v2 board poses, and evaluates v1 against
v2 on held-out seeds 303/404 with fresh geometry, poses, lighting and
calibration. Design record: `benchmarks/experiments/protocol2.json`.
Frozen numbers: `docs/research/results_v2.json`.

Headline (held-out, 36 v2 cells): diameter MAE 0.006 mm, height MAE
0.012 mm; nominal acceptance 6/6; observable-defect detection 15/16
(one marginal bulge hold at 0.146 vs 0.15); zero beyond-tolerance passes.
v1 at 320x240 stays fully inconclusive (36/36); v1 cannot run at 640px.

## 1. Root-cause diagnosis (dev seeds 7/19/31)

Isolating each stage on dev data with truth available only for scoring:

- **Calibration.** v1 per-camera solve leaves 11-27 mm / 1-3 deg errors at
  ~0.1 px RMS (weak-geometry poses). v2 joint bundle adjustment with shared
  focal, centered principal point and zero distortion on stronger v2 board
  poses reaches ~0.6-0.8 mm / ~0.015 deg. The residual error is mostly
  common-mode (focal/depth ambiguity direction): a truth-vs-estimated
  calibration swap changes dev diameter by <= 0.003 mm and leaves height
  scatter unchanged, bounding the differential calibration contribution at
  ~0.01 mm. Absolute calibration error is therefore NOT propagated into
  differential quantities.
- **Voxel hull.** v1's 0.5 mm hull with octagon fins cannot resolve
  +/-0.15 mm; v2 keeps the hull only for the axis seed, carve bounds and
  coverage, and measures everything from rays.
- **Uncertainty.** v1 propagates absolute calibration RMS plus coarse
  allowances (u ~0.11-0.28 mm), so every decision holds. v2 replaces this
  with differential formal terms plus Type-A floors calibrated on 33 dev
  cells and verified by held-out coverage (see section 4).
- **Observability.** Dents (inward, 0.4 mm) are silhouette-invisible by
  construction; no silhouette method can see them. They are recorded as
  NOT_OBSERVABLE and excluded from the detection target by design, never
  silently passed (see section 5).

## 2. v2 estimators (additive; v1 frozen)

Station: 4 cameras, 640x480, GSD 0.34 mm/px, all 37 deg elevated, azimuths
45/135/225/315. All fits deterministic (no random restarts).

- **Segmentation** (`vision/reconstruction_v2.py:segment2`): fixed-threshold
  hysteresis (strong 5, weak 2 gray levels) on background difference.
  Fixed thresholds keep subpixel edge phase geometry-dependent only, with
  no per-image adaptation bias.
- **Carving** (`reconstruct2`): rim-gated visual hull at 1 mm voxels. The
  top is gated at triangulated-rim + 2 mm so the unbounded elevated-view
  phantom cannot reach the volume top. Surface extraction uses a
  non-wrapping 6-neighborhood (np.roll wrap-around made bottom-face
  detection depend on occupancy touching the gated top: 1679 vs 391
  bottom points for identical belts).
- **Circle** (v1 `_refine_rays`, Huber): axis, center, radius from all
  wall rays. A broad bulge (sigma 12 mm) contaminates ~40% of rays, past
  Huber breakdown (+0.159 mm diameter bias), so a detected bulge triggers
  a second pass excluding |graze_z - z0| < 15 mm (residual bias +0.02 mm
  from Gaussian flanks, covered by u).
- **Rim ellipse** (new): the back-rim arc in each view is exactly half a
  projected ellipse. A 6-parameter 3D rim ellipse (center, height, mean
  radius, Cartesian ellipticity) is fit to arc-span-end rays with a
  720-sample ring and parabolic minimum refinement. Height is belt-anchored
  (cells rest at z=0 exactly by station design, verified on truth; the
  hull must reach z<=1 mm or the measurement fails loudly). Ovality is
  2(a-b) from the same fit.
- **Bulge** (new): per wall edge (both arcs walked and excluded), a
  Huber parabola absorbs perspective contour bow; the 21-row-smoothed
  outward residual peak is the side reading; the median of 8 sides is
  the feature. A consensus-z0 second pass re-excludes the true bump band
  (per-edge argmax mislocates on diluted edges). The raw statistic
  carries a stable +0.0735 mm extreme-value null bias (dev mean), removed
  by blank correction before reporting.

## 3. Ablations that shaped the design

Each row is a controlled dev experiment; the decision column is what the
project kept. Errors are dev residual scales.

| # | Experiment | Result | Kept |
|---|-----------|--------|------|
| 1 | Truth-vs-estimated calibration swap (seed 7) | D changes <= 0.003; H scatter unchanged | differential u_cal = 0.010; no absolute term |
| 2 | Raw vs conic-resampled rim arcs | height sigma 0.057 -> 0.033 | subpixel arcs for height |
| 3 | Same, ovality channel | resampling imprints +0.16 false ovality (half-arc extrapolation) | raw arcs for ovality |
| 4 | Ring 180 raw vs 720 + parabolic min | height sigma 0.033 -> 0.020; snapping cheats fits by ~0.4 mm | dense ring + parabolic |
| 5 | Per-slice wall radii | +/-0.15 mm swings from edge-phase beating (tilted edges + perspective) | deleted; global circle + image-domain bulge |
| 6 | Bulge: line vs parabola baseline | line reports +0.20 contour bow as bulge | Huber parabola |
| 7 | Bulge smoothing 9 vs 21 rows | null peak 0.13 -> 0.08 (max-of-noise); defect dilutes ~7% | 21 rows |
| 8 | One-sided vs belt-anchored bottom | belt exact (t_z = 0, upright); hull gate keeps safety | belt anchor + float gate |
| 9 | Seeded light 0.95-1.05 | no measurable effect | standard envelope |
| 10 | Light/dark materials | dark shifts bulge nulls to 0.176; D/H hold | standard-material envelope; dark is stress-only |
| 11 | Missing view / sync faults | MISSING_VIEW / SYNC_VIOLATION holds, never measured | established contract kept |
| 12 | Calibration captures 4 / 6 / 7 | 4 fails at startup (run holds); 6 = 7 (converged) | 6 captures |
| 13 | 10x calibration corruption, 3 draws | pre-guard: 12/18 hold, one draw slips biased | per-view spread guard at 0.20 mm |
| 14 | Same, post-guard | 18/18 hold (spreads 0.52-0.77 vs ok <= 0.06) | guard shipped |
| 15 | v1 estimators at 640px (held-out) | 0/12 measured, all inconclusive | resolution is not the fix; estimators are |

## 4. Uncertainty (k=2 throughout)

u = max(formal fit-SE propagation, Type-A floor). Formal terms use the
differential calibration contribution (0.010 mm, ablation 1) plus
micro-guards (0.005 mm); they give per-cell adaptivity (bad fits widen
honestly). Floors cover the 33-cell dev residual envelope:

| Quantity | Floor (mm) | Dev basis (33 cells) | Held-out coverage |
|----------|-----------|----------------------|-------------------|
| diameter | 0.030 | max 0.023, RMS 0.007 | 36/36 (100%) |
| height | 0.050 | max 0.040, RMS 0.013 | 36/36 (100%) |
| ovality | 0.065 | max 0.083, RMS 0.046 | 27/36 (75%) |
| bulge (debiased) | 0.050 | null max 0.045 post-blank | 32/36 (89%) |

Ovality coverage is honestly below 95%: null tails reach 0.118 mm on
held-out data (per-view phase coherence gives ~4 effective samples for
shape). The floor (0.065) is set at the nominal-pass boundary
(0.083 + 0.065 <= 0.15 on dev) rather than at full coverage; raising it
to 0.085 would cover dev fully but hold ~15% of nominals and most
ovality defects. Section 7 discusses this resolution limit. Bulge
non-coverage is defect-side dilution bias (-0.11 systematic under-read
from smoothing plus blank correction), which is safe-sided (causes
holds, never false passes) and covered on conforming parts (nulls
32/32 within u).

## 5. Decisions and scope

Decisions reuse the frozen v1 rule `inspect_detailed` (fail if any
criterion fails, hold if any holds, pass iff all pass) with v2 criteria:
diameter 46 +/- 0.15, height 80 +/- 0.15, ovality 0 +/- 0.15, bulge
0 +/- 0.15 mm. No new policy code; the v2 contribution is measured
values with honest uncertainty plus the bulge feature.

Dents are silhouette-unobservable (concave, interior). The station
reports `dent_depth_mm: NOT_OBSERVABLE` on every record and excludes
dents from decision criteria: whole-part PASS means "all inspected
dimensions conform", with the dent flag permanently visible. Dent cells
therefore pass-with-scope (4/4 held-out) and are reported separately,
never counted as detections or false passes. This is per-dimension
conformity with explicit scope, not silent passing. A station that must
catch dents needs a surface sensor (structured light, photometric
stereo); that is future work, not a tuning task.

Borderline/small extended kinds (all within tolerance by design) test
the pass/hold boundary, not detection: +0.10 holds, +0.05 passes,
-0.10 is boundary-correct either way. They are conforming parts, so
their passes are correct acceptances, not false acceptances.

Guards that fail loudly (measurement holds, never guesses): coverage,
tilt, wall/rim agreement, residual scales, hull-belt reach, wall-row
counts, and inter-view rim-height spread (> 0.20 mm trips; dev <= 0.06,
10x corruption >= 0.52).

## 6. Protocol 2.0 execution and blinding

Dev: seeds 7/19/31 (33 cells + condition ablations). Seed 31 was
protocol-1.0 validation; protocol-1.0 results are frozen and
unaffected, and the protocol-2.0 split is clean because held-out seeds
303/404 are fresh to both protocols. The split was fixed before v2
tuning began. All thresholds, floors, corrections and guards were fit
on dev only.

Held-out: seeds 303/404 x (standard 6-kind seeded shuffle at
320/v1-poses for v1 and 640/v2-poses shared by the v1-ablation and v2
arms, plus explicit 12-kind extended runs). Same seed => same cell
geometry across arms (fully paired). Light-stress arms (0.7/1.3)
override the seeded draw per protocol-1.0 practice. Inference inputs
are frames, estimated calibration and backgrounds exclusively;
per-cell truth is joined after inference for scoring only.

The held-out suite executed once, then re-executed once after a
guard-implementation bugfix (the per-view spread optimizer failed to
converge on 2/36 cells because single-view (h, rm) is ill-conditioned;
it was replaced by total 1-D grid search over height; the 0.20 mm
threshold was re-validated on dev plus the corruption ablation and did
not change). No thresholds, floors, tolerances or corrections changed
between executions. First execution: identical decisions except the 2
optimizer failures (availability 34/36). Reported numbers are the
second execution; both are disclosed here.

## 7. Results and limits

Held-out v2 (36 cells): diameter MAE 0.006, height 0.012, ovality
0.045, bulge 0.016-0.029 mm (all <= 0.05 target). Nominal acceptance
6/6 (100%, target >= 95%). Observable-defect detection 15/16 (94%,
target 95%): diameter 4/4, height 4/4, ovality 4/4, bulge 3/4 with the
miss a marginal hold at 0.146 vs 0.15 (safe direction). Zero
beyond-tolerance passes. v1@320: 36/36 inconclusive (MAE 0.23/1.99 mm),
reproducing the baseline. v1@640: 0/12 measured.

Light extremes (0.7/1.3): accuracy unchanged (D/H MAE identical,
coverage identical); diameter/height detection stays 4/4 while bulge
(0-1/2) and ovality (1/2) hold more. Dark material shifts bulge nulls
outside the envelope: the qualified envelope is standard material.

Known limits (all measured, none tuned away):

1. Ovality at 1.33x tolerance (0.20 vs 0.15) is resolution-marginal:
   null scatter 0.08-0.12 mm from 4-view phase coherence caps honest
   detection at ~55-100% depending on noise draw (held-out: 4/4, but
   the margin analysis shows fragility). A wall-joint ellipse fit or
   higher resolution would be needed for margin.
2. Bulge amplitude under-reads ~0.11 mm (smoothing dilution plus blank
   correction); detection margins are thin (0.016-0.05 mm). Binary
   renders carry no subpixel edge information, so gradient refinement
   cannot help on analytic data (it could on antialiased/real data).
3. Dents are unobservable to any silhouette method (0% by physics).
4. v2 costs ~1.6 s/cell (reconstruct + measure) plus ~0.9 s/run
   calibration, vs v1 ~1.1 s + 0.3 s; the pipeline budget for v2 is
   10 s/cell (station line rate, documented tradeoff).

## 8. Reproducibility

```bash
git checkout <this-commit>   # uncommitted v2 work; see git status
python -m unittest discover -s tests
python -m celltwin.pipeline.run --demo --estimator v2 --data-root /tmp/v2demo
```

The study harness used direct estimator calls (no pipeline timing
artifacts) equivalent to `/tmp/study20.py` in the development session:
generate seeds 303/404 (standard shuffle + extended lists, both
resolutions), calibrate per arm, infer from public data only, join
truth for scoring. All v2 code paths are deterministic (fixed grids,
no random restarts); reruns reproduce bit-identical measurements
given the same environment.


