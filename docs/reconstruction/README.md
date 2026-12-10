# Silhouette reconstruction

`vision.reconstruction.reconstruct(frames, cal, backgrounds, config)` is a pure
Python/NumPy visual-hull baseline. It accepts the structural `FrameSetLike`
protocol from the platform contract and a `vision.calibration.CalibrationSet`
(normally loaded using `load_calibration`). It reads no files, simulator depth,
simulator masks, rig settings, per-part pose, or truth. `vision` remains a
namespace package. No compiler, OpenCV or SciPy is required for reconstruction;
OpenCV is required only for the upstream calibration integration test.

## Use and output

```python
from vision.reconstruction import ReconstructionConfig, reconstruct, save_reconstruction

rec = reconstruct(frames, calibration, backgrounds, ReconstructionConfig())
if rec.status == 'ok':
    save_reconstruction(rec, output_dir / 'derived/reconstruction' / f'{rec.cell_id}.npz')
else:
    # Pipeline must produce inconclusive/hold and preserve rec.reason_codes.
    print(rec.reason_codes)
```

`backgrounds` is a camera-ID dictionary of public empty-scene RGB uint8 arrays.
`frames.images` has the same channel order and shape. IDs and acquisition times
come from the platform; reconstruction never invents a trigger or loads images.
`Reconstruction` is a frozen record with JSON `to_dict`/`from_dict` and explicit
NPZ save/load helpers. NPZ contains `points_mm`, `silhouette_<camera_id>` arrays
as required by `docs/contracts/data_layout.md` §1, and JSON `metadata` (including
the ordered `silhouette_ids` list), never pickled objects. Loading disables
pickle. Consumers should treat nested dictionaries/arrays as read-only.
Saving is explicit, outside the reconstruction stage.

`points_mm` contains **surface voxel centers**, float64 `(N, 3)`, in right-handed
world coordinates: X along belt travel, Z up, origin on the belt at the station
center. It is not a subvoxel surface, mesh, or dense stereo point cloud. All
lengths, bounds and translations are millimeters. `voxel_size_mm` must propagate
to metrology uncertainty; no claim of resolving the illustrative ±0.15 mm
criteria follows from a 0.5 mm grid.

## Algorithm and conservative defaults

1. Validate run identity, calibration frame/version, all rotations, camera
   intrinsics/distortion, RMS limits, RGB/background shapes/dtypes, required
   observations, and integer timestamps. Missing views fail even if enough other
   cameras remain; no invalid observation is silently dropped. Exposure spread
   must be at most 1,000,000 ns (inclusive). Minimum views defaults to three.
2. Threshold the maximum absolute RGB-channel difference against the matching
   public background (default **5 intensity levels**, strict `>`). Reject fewer
   than 16 foreground pixels, border contact, and multiple four-connected blobs.
   Fill enclosed holes by exterior-background flood fill to form a solid outer
   silhouette. No component filtering or dilation conceals disconnected noise.
   Low contrast that fragments an outline fails segmentation. This low threshold
   suits deterministic empty-background simulation; it has not been validated
   for sensor noise, changing backgrounds, reflections or physical acquisition.
3. Enumerate a fixed public inspection volume, default X/Y in [-40,40) mm,
   Z in [0,90) mm, at 0.5 mm voxel spacing. Centers start at lower bound plus
   half a voxel. Project chunks of 65,536 candidates into every calibrated
   camera, applying all five OpenCV distortion coefficients in NumPy.
   Pixel `(0,0)` is the top-left pixel **center**. Convert float `(u,v)` to
   array index `(row,column) = (floor(v+0.5), floor(u+0.5))`; negative depth,
   nonfinite pixels and out-of-image projections carve a candidate away.
4. Intersect all silhouette cones. Empty/degenerate hulls and hulls touching the
   search-volume edges fail with `RECONSTRUCTION_FAILED`. The sole exception is
   the lower Z boundary when configured at exactly **0 mm**: the known public
   belt plane clips the unseen bottom. Cameras above the belt cannot establish
   a lower face independently, so this is an explicit station prior, not a
   measured bottom. The expanded XY bounds accommodate four-view hull corners.
5. Return centers of occupied voxels with at least one empty six-neighbor. The
   algorithm uses boolean occupancy/interior grids, bounded by 5,000,000 voxels;
   projected coordinates are chunked. Configuration validation rejects thin or
   oversized volumes, invalid ranges and nonpositive budgets before inference.

Bad observations return `status='failed'`, reason codes, and empty `(0,3)` points.
Reasons include `MISSING_VIEW`, `SCHEMA_INVALID`, `SYNC_VIOLATION`,
`CALIBRATION_INVALID`, `INVALID_IMAGE`, `SEGMENTATION_FAILED`, and
`RECONSTRUCTION_FAILED`. Callers must inspect status; a failed result is never
usable metrology input. Reconstruction does not issue pass/fail decisions.

## Coverage and observability

`coverage` estimates the fraction of 36 equal **upright lateral** azimuth sectors
with support from at least two usable cameras. Sector centers use hull bounding
box center and the larger XY half-span as a conservative cylinder radius. For
each sector normal `n`, a camera supports it if
`n dot (camera_center_xy - hull_center_xy) > radius`. All returned hull points
already satisfy the cameras' silhouettes. This is an angular visibility proxy,
not a measured area or a precision/confidence probability. It does not certify
the top, bottom, a dent interior, an occluded object, or a tilted/noncylindrical
surface. Metrology should preserve/refine this meaning and enforce its
`min_coverage` threshold. Clustered views reduce coverage, even if plentiful.

Visual hulls are finite-view outer approximations; the occupied object can be
larger than its real convex surface. Silhouettes cannot distinguish shapes with
the same outlines. **Dents and hidden concavities are not recoverable** and must
be marked `observable=false` / `NOT_OBSERVABLE` downstream. Filling enclosed RGB
holes intentionally prevents interpreting shading/texture as holes in geometry.
Bulges are observable only when they change at least one outline. Surface
samples and a voxel size alone do not establish a calibrated uncertainty bound.

Stereo and structured light are deferred stretch work. There is no stereo depth
fallback and no structured-light input contract here. A uniform, textureless
foreground can supply a valid silhouette, but it cannot supply trustworthy
stereo correspondence; any future stereo consumer must report failure /
`NOT_OBSERVABLE` for insufficient texture rather than invent depth or substitute
simulator depth. Low **contrast** against the background produces explicit
`SEGMENTATION_FAILED` in this baseline. This distinction avoids falsely claiming
that valid outlines require textured surfaces.

## Reproduce and measured synthetic checks

```sh
python3 -m unittest discover -s tests -p 'test_reconstruction.py' -v
python -m unittest discover -s tests -p 'test_reconstruction.py' -v
python3 -m unittest discover -s tests -v
python -m unittest discover -s tests -v
```

The temporary interpreter path is the existing local environment, not a portable
project dependency. With Python 3.14/NumPy 2.5.5/OpenCV 5.1.0 there, all 12
reconstruction tests ran. The default interpreter runs 11 and skips only the
OpenCV calibration integration test. No package installation is necessary.

Tests independently ray-cast RGB observations of a 12 mm diameter, 14 mm tall
cylinder (12 cameras) and a 12×12×14 mm box (16 cameras) at 161×161 px with
400 px focal length and cameras 60 mm from the axis. With 0.5 mm voxels:

| Analytic fixture | Measured error | Angular coverage |
|---|---|---|
| Cylinder | max lateral radial error 0.288170 mm; height-span error 0.500000 mm | 1.0 |
| Box | max absolute exact-box signed surface distance 0.250000 mm | 1.0 |

These are executable synthetic fixture checks, not physical accuracy estimates,
not Tesla tolerances, and not production precision claims. Errors are computed
only in tests against their explicit analytic geometry, never in inference.
The public-only test generates seed 7 nominal rendered RGB, physically deletes
`truth/`, calibrates from public checkerboards, and reconstructs at default
0.5 mm spacing: 63,447 surface voxels and coverage 0.888889. It asserts successful
observation-only reconstruction, not geometry accuracy against hidden truth.

Other tests cover chunk-size invariance, JSON/NPZ round trips, empty/clipped
volumes, plane clipping, inclusive sync boundary, invalid calibration/observations,
textureless silhouettes, low contrast, noise/border failures, distorted
projection, half-pixel rounding, interior-appearance invariance (concavity
limitation), and reduced coverage for clustered viewpoints. Blender and physical
validation are pending and outside this task's baseline.

Final repository checks on this candidate: `python3 -m unittest discover -s tests -v`
ran 106 tests, OK with 18 optional-environment skips; the OpenCV interpreter's
same command ran 106 tests, OK with two skips (missing jsonschema and the
absence-of-OpenCV-only test). No existing tests were modified.
