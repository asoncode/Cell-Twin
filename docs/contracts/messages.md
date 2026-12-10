# Messages and records (v1.0)

Every record below is a JSON object (persisted) or an equivalent frozen Python dataclass
(in-process). In-process dataclasses must provide `to_dict()` and `from_dict()`, which
round-trip losslessly to the JSON form. All records carry `schema_version: "1.0"` when
persisted. Units and frames follow [conventions.md](conventions.md).

Machine-checkable schemas for boundary JSON documents are in [schemas/](schemas/). Where a
schema and this prose disagree, raise it with the architect. The prose takes precedence
until the next revision.

## 1. Run manifest — `public/manifest.json` (producer: simulation)

The only entry point for the inference path. It **must not** reference `truth/`.

```json
{
  "schema_version": "1.0",
  "run_id": "run-7-demo",
  "seed": 7,
  "created_utc": "2026-12-09T14:00:00Z",
  "generator": {"name": "analytic", "version": "0.1.0"},
  "units": {"length": "mm", "time": "ns"},
  "nominal": {"diameter_mm": 46.0, "height_mm": 80.0},
  "cameras": [
    {"camera_id": "cam0", "image_size_px": [1024, 768]}
  ],
  "board": {"type": "checkerboard", "inner_corners": [9, 6], "square_size_mm": 10.0},
  "calibration_captures": [
    {"capture_id": "cap-000001",
     "images": {"cam0": "calibration/cap-000001/cam0.png"},
     "T_world_from_board": {"R": [[1,0,0],[0,-1,0],[0,0,-1]], "t_mm": [-40.0, 25.0, 0.0]}},
    {"capture_id": "cap-000002",
     "images": {"cam0": "calibration/cap-000002/cam0.png"}}
  ],
  "backgrounds": {"cam0": "background/cam0.png"},
  "cells": [
    {"cell_id": "cell-000001", "t_offset_ns": 0,
     "frames": {"cam0": {"path": "cells/cell-000001/cam0.png", "exposure_offset_ns": 0}}}
  ]
}
```

- All paths are POSIX paths **relative to `public/`**. Paths containing `..` or absolute paths
  are invalid (`SCHEMA_INVALID`).
- `cameras` gives image size only. Intrinsics and extrinsics are *estimated* by calibration and
  never published here. A simulation rig config with true poses goes to `truth/`.
- A cell may deliberately omit a camera, or carry a frame with a skewed `exposure_offset_ns`,
  to exercise fault handling. The manifest does not flag these faults, and the pipeline must
  detect them itself.
- `nominal` is the public design target, not the truth of any particular cell.

## 2. Trigger (producer: controls → pipeline)

```json
{"schema_version": "1.0", "run_id": "run-7-demo", "trigger_id": "trg-000001",
 "cell_id": "cell-000001", "trigger_ns": 1200000000, "deadline_ns": 2200000000}
```

## 3. FrameSet (producer: pipeline acquisition/replay, in-process)

| Field | Type | Notes |
|---|---|---|
| `run_id`, `trigger_id`, `cell_id` | str | Copied from the trigger |
| `camera_ids` | list[str] | Cameras that delivered a frame, in sorted order |
| `images` | dict[camera_id, ndarray (H, W, 3) uint8 RGB] | Not persisted. Files are referenced by path. |
| `image_refs` | dict[camera_id, str] | Relative path within `public/`, for traceability |
| `exposure_mid_ns` | dict[camera_id, int] | Station clock |
| `acquired_ns` | int | When the set was complete or abandoned |
| `missing` | list[str] | Expected camera IDs with no frame |

## 4. CalibrationSet — `derived/calibration.json` (producer: vision.calibration)

```json
{
  "schema_version": "1.0",
  "run_id": "run-7-demo",
  "status": "ok",
  "reason_codes": [],
  "reference_frame": "world",
  "cameras": {
    "cam0": {
      "status": "ok",
      "image_size_px": [1024, 768],
      "K": [[1400.0, 0.0, 511.5], [0.0, 1400.0, 383.5], [0.0, 0.0, 1.0]],
      "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
      "T_camera_from_world": {"R": [[1,0,0],[0,1,0],[0,0,1]], "t_mm": [0.0, 0.0, 300.0]},
      "reprojection_rms_px": 0.21,
      "n_views_used": 12
    }
  },
  "max_reprojection_rms_px": 1.0,
  "source_captures": ["cap-000001"]
}
```

- `status` is `ok` or `failed` at the set level, and also per camera. A camera with
  `status: failed` may omit `K`, `dist` and its transform.
- The world frame is anchored by exactly one **reference capture**: a calibration capture in
  which the board lies flat on the belt at a fixture pose. Its manifest entry carries
  `"T_world_from_board": {"R": ..., "t_mm": ...}`, and other captures omit the field. This is
  the **only** public pose. It models a fixture surveyed at install time and is not hidden
  truth. If there is no reference capture, or more than one, the result is
  `CALIBRATION_INVALID`. In the example, `R = diag(1, -1, -1)` is a board lying printed side up:
  board +Z, which points into the board, maps to world −Z. The 9×6 board with 10 mm squares
  then spans world x ∈ [−40, 40] mm and y ∈ [−25, 25] mm.
- Consumers must treat a camera as unusable if `status != "ok"`,
  `reprojection_rms_px > max_reprojection_rms_px`, or its rotation fails the check in
  conventions §2.6.

## 5. Reconstruction (producer: vision.reconstruction, in-process + `derived/reconstruction/<cell_id>.npz`)

| Field | Type | Notes |
|---|---|---|
| `run_id`, `trigger_id`, `cell_id` | str | |
| `status` | `ok` / `failed` | |
| `reason_codes` | list[str] | |
| `method` | str | For example `visual_hull_voxel` |
| `camera_ids_used` | list[str] | |
| `points_mm` | ndarray (N, 3) float64, **world frame** | Surface samples or occupied voxel centers |
| `voxel_size_mm` | float or null | Resolution, which bounds the achievable uncertainty |
| `silhouettes` | dict[camera_id, ndarray (H, W) bool] | Derived by vision from RGB + public background. These are **not** simulator masks. |
| `limitations` | list[str] | Must include `"concavities_not_recoverable"` for silhouette methods |

## 6. Measurement (producer: vision.metrology)

```json
{
  "schema_version": "1.0",
  "run_id": "run-7-demo", "trigger_id": "trg-000001", "cell_id": "cell-000001",
  "status": "ok", "reason_codes": [],
  "frame": "cell_estimated",
  "T_world_from_cell_est": {"R": [[1,0,0],[0,1,0],[0,0,1]], "t_mm": [0.1, -0.2, 0.0]},
  "diameter_mm": 46.02, "height_mm": 79.97, "ovality_mm": 0.04,
  "uncertainty_mm": 0.05,
  "per_quantity_uncertainty_mm": {"diameter_mm": 0.05, "height_mm": 0.04, "ovality_mm": 0.06},
  "coverage": 0.94,
  "features": [
    {"name": "dent_depth_mm", "value": null, "observable": false, "reason_codes": ["NOT_OBSERVABLE"]},
    {"name": "bulge_max_mm", "value": 0.03, "observable": true, "uncertainty_mm": 0.06}
  ]
}
```

- `uncertainty_mm` is the seed's single conservative scalar. Metrology sets it to the maximum of
  `per_quantity_uncertainty_mm`, so the existing `celltwin.metrology.inspect` remains valid.
- When a value cannot be computed it is `null` with a reason code, never `NaN`.
- `features` with `observable: false` cannot satisfy a criterion. If a criterion is configured
  for that feature, the decision is `inconclusive`.

## 7. InspectionResult (producer: pipeline decision stage)

See [schemas/inspection_result.schema.json](schemas/inspection_result.schema.json).

```json
{
  "schema_version": "1.0",
  "run_id": "run-7-demo", "result_id": "res-000001",
  "trigger_id": "trg-000001", "cell_id": "cell-000001",
  "decision": "pass",
  "reason_codes": [],
  "criteria": {"diameter_mm": {"nominal": 46.0, "tolerance": 0.15},
               "height_mm": {"nominal": 80.0, "tolerance": 0.15}},
  "min_coverage": 0.8,
  "measurement": {"...": "Measurement record (§6) or null if not reached"},
  "inputs": {"image_refs": {"cam0": "cells/cell-000001/cam0.png"},
             "calibration_ref": "derived/calibration.json"},
  "timing_ns": {"trigger_ns": 1200000000, "acquired_ns": 1201000000,
                "reconstructed_ns": 1350000000, "measured_ns": 1360000000,
                "decided_ns": 1361000000, "actioned_ns": null},
  "deadline_ns": 2200000000,
  "software": {"celltwin_version": "0.1.0", "git_commit": null, "native_used": false}
}
```

## 8. ControllerAction (producer: controls)

```json
{"schema_version": "1.0", "run_id": "run-7-demo", "trigger_id": "trg-000001",
 "cell_id": "cell-000001", "result_id": "res-000001",
 "action": "continue", "on_time": true, "reason_codes": [],
 "actioned_ns": 1361500000, "deadline_ns": 2200000000}
```

`result_id` is `null` when the action came from expiry (no result accepted).

## 9. Truth records — `truth/` only (producer: simulation, consumer: evaluation only)

`truth/cells/<cell_id>.json`: `T_world_from_cell`, `diameter_mm`, `height_mm`, applied defects
(`type`, parameters in mm, location in the cell frame), and the seed. `truth/rig.json`: true
intrinsics and extrinsics per camera, in the same format as the CalibrationSet camera entries.
`truth/masks/`: optional simulator silhouettes, used only for segmentation evaluation. The
evaluation output format is owned by research (`docs/research/`).
