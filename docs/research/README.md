# Synthetic geometry study, protocol 1.0

This study evaluates analytic synthetic RGB observations only. All 84 inspection
attempts were inconclusive. Of 36 reference attempts, 21 produced diameter and
height measurements; 15 failed segmentation. Conditional reference MAE was
0.158 mm for base diameter and 2.060 mm for height. These are not real-world
accuracy estimates or evidence of resolving the illustrative ±0.15 mm tolerance.

## Locked design and evaluation

`benchmarks/experiments/protocol.json` was written before executing the study.
Development seeds are 7 and 19, validation seed is 31, and study-held-out scene
seeds are 101 and 202. They are disjoint at the scene level: all cameras, defect
variants, lighting treatments and voxel treatments for a seed stay together.
There is no learned model, training run or parameter search in this task; these
are reserved development/validation partitions, not claims of trained models.
The production inference defaults were not tuned on these results. The live
regression fixture uses development seed 7. Prior exploration elsewhere in the
project is not claimed to be blinded by this split.

Each held-out seed generates all six default part kinds in its seeded shuffled
order at 320×240 pixels. Paired light scales 0.7, 1.0 and 1.3 replace only the
generator's run-level light-scale draw. Geometry, pose, albedo and camera rig
stay fixed within each seed. Background, boards and cells are rendered at the
same treatment, and calibration is refitted from public checkerboard images
for each scene. Thus this is an end-to-end lighting treatment, not an isolated
segmentation or fixed-calibration experiment. Material stays `standard`.

The reference uses 1 mm voxels. The coarse ablation uses 2 mm voxels on the
same RGB and calibration. The missing-view ablation removes one RGB camera
and declares it missing, at light scale 1.0 only. This tests safe invalid-input
handling, not graceful degradation with an intentionally configured three-view
rig. There are 36 reference, 36 coarse and 12 missing-view attempts. The 84
attempts reuse 12 unique cells from two independent scene seeds; they are not
84 independent samples. No significance or population confidence claim is made.

All inference for all scenes completes before the evaluator opens any cell
truth JSON. Inference receives only `PublicRun`, derived calibration and RGB.
Truth does not supply poses, calibration matrices, masks, depth, bounds, fits
or decisions. Evaluation joins frozen predictions by cell ID. This is API and
execution-order separation, not an operating-system access-control claim.
The live regression calls real OpenCV calibration, reconstruction and metrology;
spies count calls and reject `Path.read_text` truth access during inference.

The evaluator subtracts truth from estimates in millimeters, reporting signed
bias, MAE, maximum absolute error, available/missing counts and expanded-interval
coverage. Missing estimates remain null, never zero error. Invalid nonfinite
predictions and missing truth raise errors. The truth diameter is the base
diameter parameter, not maximum bulged diameter; ovality is the specified
max-minus-min diameter. Bulge amplitude and dent depth label strata but their
local recovery errors are **unavailable** in this study, not inferred from
base-diameter errors. Coordinates use right-handed world X along travel, Z up,
and OpenCV camera axes. Pose translation is in world XY millimeters.

Baselines are an observation-free nominal prior (46/80/0 mm), and the deliberately
naive world-axis hull bounding box (mean XY span as diameter, Z span as height;
ovality unavailable). They have no uncertainty estimates and never issue safety
decisions. Production ray metrology and its unchanged decision policy supply
the reported decisions. The nominal prior can have low error in this narrowly
nominal population while completely ignoring observations and defects.

## Measured results

Full per-attempt predictions, reasons, uncertainty, errors and stratified
summaries are in `results.json`. Condition strata use only the reference arm;
arm summaries include their own complete attempted denominator. The overall
summary pools treatments and is not an independent-sample accuracy estimate.

| Treatment | Diameter/height available / attempted | Diameter MAE, mm | Height MAE, mm |
|---|---:|---:|---:|
| Reference, 1 mm voxels | 21/36 | 0.158 | 2.060 |
| Coarse, 2 mm voxels | 21/36 | 0.158 | 2.345 |
| Missing camera | 0/12 | unavailable | unavailable |
| Reference, light 0.7 | 0/12 | unavailable | unavailable |
| Reference, light 1.0 | 9/12 | 0.168 | 2.194 |
| Reference, light 1.3 | 12/12 | 0.151 | 1.958 |

The 21 successful reference/coarse pairs are the same cells and light
treatments. Coarsening raises conditional height MAE by 0.286 mm, with diameter
effect below 0.000001 mm. Light 0.7 always produced `SEGMENTATION_FAILED`;
missing-camera attempts always produced `MISSING_VIEW`. All were inconclusive.
No production gates were changed to obtain successful outputs.

On the same 21 successful reference attempts, ray metrology greatly reduces
the bounding-box baseline's geometric overestimation. The comparison does not
count the 15 failures as successful measurements:

| Method | Diameter MAE, mm | Height MAE, mm |
|---|---:|---:|
| Nominal prior | 0.043 | 0.036 |
| Hull bounding box | 14.838 | 7.036 |
| Ray metrology | 0.158 | 2.060 |

Error by default defect magnitude (reference only; one magnitude per kind):

| Kind / magnitude, mm | Available / attempted | Diameter MAE, mm | Height MAE, mm |
|---|---:|---:|---:|
| Nominal / 0 | 3/6 | 0.186 | 2.000 |
| Diameter offset / +0.30 | 3/6 | 0.189 | 2.000 |
| Height offset / −0.25 | 3/6 | 0.181 | 2.083 |
| Ovality / 0.20 | 4/6 | 0.199 | 2.250 |
| Bulge radial amplitude / 0.35 | 4/6 | 0.016 | 2.000 |
| Dent depth / 0.40 | 4/6 | 0.198 | 2.000 |

The size strata are confounded with defect kind; a within-kind size sweep and
detection threshold curve are unavailable. A small base-diameter error on bulges
does not establish bulge detection, and the dent row does not establish recovery
of concavity. Reference ovality is unavailable in all 36 attempts. At 2 mm
voxels it becomes available on 21 attempts but has 0.916 mm MAE, showing that
availability alone is not accuracy.

Predefined pose bins use translation radius <0.3 mm (`near`) versus ≥0.3 mm
(`far`): near has 12/18 available, diameter/height MAE 0.192/2.125 mm; far has
9/18 available, MAE 0.113/1.972 mm. These are descriptive seeded-jitter strata,
confounded with kind and seed, not a controlled pose ablation. The generator
limits XY jitter to ±0.4 mm and yaw to ±2°; tilt and broader pose sweeps are
unavailable. Upright nearly cylindrical cells provide little yaw challenge.

All 21 reference diameter and height intervals cover their errors. Diameter
expanded half-widths are 0.934–0.952 mm, height 4.5–5.0 mm: this apparent 100%
coverage reflects wide intervals and repeated scenes, not calibrated confidence
on new populations. Height bias is negative (truncated wall); coarse ovality
is positively biased despite its wide covering intervals. All decisions remain
inconclusive, including nominal cells; no defect classification success is
claimed. The study does not estimate false-pass or detection rates for a
production population.

## Domain gap and unavailable experiments

The analytic renderer shares shape assumptions with the part specification,
which makes this a software consistency/robustness check. Metallic reflective
surfaces can create view-dependent highlights, saturation and dark edges;
changing one diffuse light scalar is not a validated BRDF or reflection model.
No measured reflectance, real sensor noise, lens drift, motion blur or exposure
control has been validated. Image-background subtraction is visibly fragile
at low light even in this simplified domain.

The belt and elevated camera rig cause occlusion and hull truncation. Removing
a view tests failure handling only; additional clutter, partial occluders and
camera-placement sweeps remain unavailable. Visual hulls cannot recover hidden
concavities. Calibration board reprojection error is not independent 3D error
at cell height; common-mode scale bias may evade camera-consistency checks.
Reported uncertainties do not establish real-world interval coverage.

Blender/physically based rendering, stereo/structured-light comparisons, real
images and physical metrology are unavailable here. No physical equipment was
used, no manufacturer tolerances are asserted, and no affiliation is implied.

## Reproduction and verification

Run from the repository root with NumPy, Pillow, OpenCV and the project's
metrology dependencies available:

```sh
python -m benchmarks.experiments.study --out docs/research/results.json
python -m unittest benchmarks.experiments.test_study -v
python -m unittest tests.test_calibration tests.test_reconstruction tests.test_metrology benchmarks.experiments.test_study -v
```

`python` above is an interpreter with the full stack from
`requirements.txt`. On an interpreter without OpenCV the gate still runs,
with the live-vision test skipping (`4 passed, 1 skipped`).

The first command completed 84 attempts on Python 3.14.4, NumPy 2.5.5,
OpenCV 5.1.0, SciPy 1.18.1, Pillow 13.0.0, macOS 15.3.1 arm64.
Generated images and truth are temporary;
only a small JSON measurement report is retained. The report contains no images
or generated input dataset. There is no performance claim in this study.

The OpenCV interpreter ran all five experiment tests successfully, including
the live ordering test (three real calibrations and seven real reconstruction
and metrology calls). The default `python3` lacks OpenCV: four tests passed and
the live test explicitly skipped. These tests are outside `tests/`, so ordinary
`unittest discover -s tests` does not run them; the explicit command above is a
required separate gate; run it yourself to reproduce this evidence.

The combined calibration/reconstruction/metrology/experiment command also ran:
99 tests, OK with one expected skip for the absent-OpenCV branch on the
OpenCV-enabled interpreter. The live experiment ordering test was executed,
not skipped, in that run. Git status and the new-file diff were inspected;
changes are limited to the two assigned directories and no commit was made.
