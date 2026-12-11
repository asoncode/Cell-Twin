# Camera calibration

`vision.calibration.calibrate(PublicRun)` estimates intrinsics and camera-to-world
mapping from rendered RGB checkerboard images. It reads only through `PublicRun`;
there are no rig, simulator pose, depth, mask or truth inputs. The one surveyed
fixture transform in the public manifest anchors the world frame. No physical
calibration or manufacturing accuracy is claimed.

## Reproduce

Requires Python 3.10+ and NumPy; estimation additionally requires OpenCV-Python
(headless is sufficient). The module is import-safe without OpenCV: record
types, board geometry, validation and save/load work, while `calibrate`,
`detect_corners`, `reprojection_rms` and `rectify_stereo` raise `ImportError`
with an install hint. Estimation tests skip cleanly in that case, mirroring
the simulation suite's `jsonschema` skip; serialization and geometry tests
still run. Validation here used Python 3.14, NumPy 2.5.5 and OpenCV 5.1.0 from
a full-stack interpreter (`pip install -r requirements.txt`); the default
`python3` lacked OpenCV. Use a Python interpreter containing OpenCV for the
estimation tests below.

```sh
python -m simulation.generate --help
python -m unittest discover -s tests -p 'test_calibration.py' -v
```

Example, with a generated run:

```python
from pathlib import Path
from simulation.generate import generate_run
from simulation.manifest import PublicRun
from vision.calibration import calibrate, save_calibration, rectify_stereo

root = generate_run(7, Path('artifacts/runs/run-7-demo'), {'kinds': ['nominal']})
run = PublicRun.open(root / 'public')
cal = calibrate(run)
save_calibration(cal, root / 'derived/calibration.json')
if cal.status != 'ok':
    raise RuntimeError(cal.to_dict())
rectification = rectify_stereo(cal.cameras['cam0'], cal.cameras['cam1'])
```

The function returns a frozen `CalibrationSet` containing frozen
`CameraCalibration` records. Both support `to_dict()` / `from_dict()`;
`save_calibration` / `load_calibration` validate the JSON boundary. Nested lists
and dictionaries should be treated as read-only by consumers. Saving is explicit;
calibration does not write files itself.

## Estimation and conservative defaults

1. Build row-major board points `(i*s, j*s, 0)` in **millimeters**, using only the
   public board dimensions and square size.
2. Detect subpixel corners with OpenCV's sector-based detector
   `findChessboardCornersSB` (normalization, exhaustive search, accuracy refinement).
   It needs no subsequent `cornerSubPix`. No white border is synthesized.
3. Orient the detected grid from the printed front face, then sample square
   centers through a fitted homography. The rendered board has black square
   `(0,0)` and mixed odd/even inner dimensions (9 by 6). Its square colors resolve
   the detector's 180-degree ambiguity. Contrast below 15 gray levels is rejected.
   Same-parity dimensions and other board types are unsupported and fail explicitly.
   A different target must preserve this printed orientation convention or extend
   the public target contract before use.
4. Require at least four distinct detected captures, including the reference.
   Fit `K` with `calibrateCamera`, retaining every detected view and its residual.
   Default distortion is fixed to zero: a documented ideal-pinhole prior for the
   virtual renderers, rather than a read of generator identity or true parameters.
   `calibrate(run, estimate_distortion=True)` instead fits `[k1,k2,p1,p2,k3]`.
   Intrinsics, principal point and aspect ratio are estimated; no true focal length
   or true principal point is supplied.
5. Reject fits with nonfinite values, nonpositive focal lengths, invalid rotations,
   corners behind the camera, or fitted board normals with less than 0.05 Euclidean
   spread relative to the reference normal. This is a basic degeneracy guard,
   not an uncertainty estimate or proof of good conditioning.
6. Anchor the reference extrinsics: given `R_cb,t_cb` from its observed corners and
   public fixture `R_wb,t_wb`, store `R_cw = R_cb @ R_wb.T` and
   `t_cw = t_cb - R_cw @ t_wb`. All translations remain **mm**.

The `T_camera_from_world` transform maps world points into OpenCV camera
coordinates: +X right, +Y down, +Z forward. It is not the camera center in world
coordinates. Inversion gives that center as `-R_cw.T @ t_cw`.

## Pixel convention

OpenCV detector and `projectPoints` outputs already use `(0,0)` as the center of
the top-left pixel. Keep them unchanged: there is **no 0.5 px correction**.
The renderer casts rays through these same integer centers. For discrete image
sampling here, round nonnegative continuous coordinates with
`floor(uv + 0.5)`, then use `image[v,u]`. Downstream silhouette comparisons must
use that same rule and check bounds; NumPy's ties-to-even `round` is different.
RGB input arrays are converted with `COLOR_RGB2GRAY`; file decoding and BGR-to-RGB
conversion remain owned by `PublicRun.load_rgb`.

## Metrics and failures

`reprojection_rms_px` is `sqrt(sum(||observed-projected||²)/N)` over all used
corners, in **px per corner**, matching OpenCV's returned RMS. The
`per_view_rms_px` dictionary reports the same metric for each capture. Both
aggregate and every individual view must meet `max_reprojection_rms_px` (default
1.0 px). A failing view is not silently removed to meet the threshold.

Each missing, unreadable, wrong-sized or undetected capture is listed in
`rejected_captures` with `IMAGE_INVALID` or `TARGET_NOT_DETECTED`. A camera can
succeed with rejected nonreference captures if enough valid views remain.
Failures include `CALIBRATION_INVALID` plus `REFERENCE_NOT_DETECTED`,
`INSUFFICIENT_VIEWS`, `DEGENERATE_VIEWS`, `FIT_FAILED` or
`REPROJECTION_TOO_HIGH`. Invalid reference count/geometry fails the whole set.
One failed camera fails the set; successful camera records remain inspectable.
Failed fits may omit matrices; no missing observation produces a successful
camera. Truth-access exceptions deliberately propagate. Invalid caller thresholds
raise `ValueError` as configuration errors.

Consumers must check set/camera status and the configured RMS limit before using
matrices. Loaders reject rotations when `abs(det(R)-1)>1e-6` or
`||R.T@R-I||_F>1e-6`, including matrices retained on a failed record.

## Stereo rectification

`rectify_stereo(left, right)` derives the relative transform from calibrated
world extrinsics: `R_rl=R_rw@R_lw.T`, `t_rl=t_rw-R_rl@t_lw`. It calls OpenCV
`stereoRectify`, then `initUndistortRectifyMap`, returning `R1,R2,P1,P2,Q` and
float32 `map1x,map1y,map2x,map2y`. Apply these maps to RGB images using
`cv2.remap`. Equal image sizes and a nonzero baseline are required. Failed cameras
raise `ValueError`. Rectification is available for inspection and future stereo;
it does not make surface texture or concavities observable. Widely separated
cameras may have little common field of view. OpenCV may select horizontal or
vertical epipolar alignment; inspect `P2` before interpreting disparity.

`Q` reconstructs **mm in the rectified left camera frame**, using the disparity
axis selected by OpenCV. Its output is not world coordinates. World conversion is
`p_world = R_lw.T @ (R1.T @ p_rectified_left - t_lw)`.

## Validation and limits

The tests generate seed-7 analytic images, delete the truth directory before
calibration, verify orientation against independent evaluation projections in all
four cameras, exercise failure/serialization paths, recover intrinsics and all
five distortion coefficients from independently projected exact observations,
and check stereo epipolar alignment and Q's millimeter scale.

On the default 320 by 240, six-capture analytic run, valid view counts were
4/5/4/6 for cam0/cam1/cam2/cam3, with RMS approximately
0.108/0.166/0.095/0.143 px. Misses were cam0 captures 2 and 5, cam1 capture 3,
and cam2 captures 3 and 6 (one-based). These detection failures are retained in
records and should inform future simulation target improvements. Detection
succeeded for every reference view. At 640 by 480 it still missed cam2 captures
3 and 6; resolution alone does not resolve every detection failure.

Small rasterized targets and modest pose variation can yield weakly constrained
principal points despite low training reprojection RMS. These tests do not
establish dimension accuracy at the cell surface, uncertainty bounds or the
illustrative ±0.15 mm inspection tolerance. Validate downstream reconstruction
against independently held-out observations/evaluation truth before drawing
such conclusions. Full distortion estimation needs broader coverage than the
small default fixture sequence. Blender-rendered detection remains unvalidated
in this task; the tested image path uses the NumPy analytic fallback.

Recorded checks in this checkout:

- `python -m unittest discover -s tests -p test_calibration.py -v` (full stack):
  24 ran, 23 passed, 1 skipped (`test_missing_opencv_raises_clear_error`,
  which needs OpenCV absent).
- `python3 -m unittest discover -s tests -p test_calibration.py -v` (no OpenCV):
  24 ran, 7 passed (records, serialization, board geometry), 17 estimation
  tests skipped with `opencv-python not installed`.
- `python -m unittest discover -s tests -v` (full stack):
  94 ran, 92 passed, 2 skipped (this task's absent-OpenCV test and
  simulation's `test_manifest_matches_json_schema`, optional `jsonschema`
  unavailable).
- `python3 -m unittest discover -s tests -v` (no OpenCV): 94 ran, 77 passed,
  17 skipped (calibration estimation only); all other suites unaffected.
