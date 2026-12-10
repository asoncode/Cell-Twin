# Conventions: units, frames, time and identifiers (v1.0)

## 1. Units

| Quantity | Unit | Field suffix | Type |
|---|---|---|---|
| Length, position, translation, radius, uncertainty | millimeter | `_mm` | float64 |
| Image coordinates, image size | pixel | `_px` (or documented `u`, `v`, `width`, `height`) | float64 / int |
| Angle (internal, persisted) | radian | `_rad` | float64 |
| Angle (human-edited config only) | degree | `_deg` | float64 |
| Timestamp, duration, deadline | nanosecond | `_ns` | int (Python `int`, SQLite `INTEGER`) |
| Fractions (coverage, ratios) | dimensionless in [0, 1] | none | float64 |

Rules:
- Do not use meters anywhere in CellTwin data. Blender scenes are in meters by default, so
  simulation code converts at its boundary (`mm = m * 1000.0`) and documents the conversion.
- Do not store timestamps or durations as floats. Convert to seconds only for display.
- `NaN` and `inf` are never valid measurement values. JSON cannot encode them, and producers
  must not emit them. A value that cannot be measured is JSON `null` and carries a reason code
  (see [states_and_deadlines.md](states_and_deadlines.md)).

## 2. Coordinate frames

All frames are **right-handed** Cartesian frames in millimeters.

### 2.1 World frame `W`
- Origin: the inspection station center, on the top surface of the conveyor belt.
- **+X**: conveyor travel direction.
- **+Z**: up, opposite gravity, normal to the belt surface.
- **+Y**: `Z × X`, which points to the left when facing the direction of travel.
- The belt top surface is the plane `z_mm = 0`.

### 2.2 Cell frame `C` (one per cell)
- Origin: the center of the cell's bottom face.
- **+Z**: the cell axis, pointing from the bottom face to the top (terminal) face.
- **+X / +Y**: perpendicular to the axis. +X is parallel to the world +X at nominal pose, and
  `Y = Z × X`.
- At nominal pose the cell stands upright and `T_world_from_cell` is a pure translation
  `(x_mm, y_mm, 0)`. At trigger time the nominal position is the world origin.
- The actual pose, including any jitter, is **truth** and is stored only under `truth/`.
  Reconstruction must estimate the pose from observations.

### 2.3 Camera frame `K_<camera_id>` — OpenCV convention
- Origin: the optical center.
- **+X**: image right. **+Y**: image down. **+Z**: forward, along the optical axis into the scene.
- This frame is right-handed (`X × Y = Z`).
- **Blender cameras differ**: they look down −Z with +Y up. Simulation must convert with
  `R_cv_from_blender = diag(1, -1, -1)`, so that `R_world_from_cv = R_world_from_blender @ diag(1, -1, -1)`.
  No other module may handle Blender conventions.

### 2.4 Image / pixel coordinates
- `(u, v)` in pixels. `u` increases to the right and `v` increases downward.
- Following OpenCV, `(0.0, 0.0)` is the **center** of the top-left pixel.
- Arrays are indexed `image[v, u]` (row, column), shape `(height, width, 3)`, `uint8`,
  channel order **RGB** in memory and in PNG files. OpenCV loads BGR, so loaders must call
  `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`. This is the only place BGR may appear.

### 2.5 Calibration board frame `B`
- Origin: the first inner checkerboard corner, as OpenCV `findChessboardCorners` orders it.
- **+X**: along a board row, toward increasing column index. **+Y**: toward increasing row index.
- **+Z**: `X × Y`, pointing into the board, away from a camera that faces the printed side.
- Corners lie at `(i * square_size_mm, j * square_size_mm, 0)`.

### 2.6 Transforms
- A transform is named `T_<to>_from_<from>`. It maps a point from frame `<from>` into frame `<to>`:
  `p_to = R @ p_from + t`, with `R` a 3×3 rotation (det = +1) and `t` in millimeters.
- Persist transforms as `{"R": [[...],[...],[...]], "t_mm": [x, y, z]}`, with rows of `R` in
  row-major order.
- Composition: `T_a_from_c = T_a_from_b ∘ T_b_from_c`.
- OpenCV extrinsics `rvec, tvec` from `solvePnP` and `calibrateCamera` equal
  `T_camera_from_world` (or `T_camera_from_board`). Store them under that name and never as
  "camera pose" without a frame subscript.
- Validation: a rotation is invalid if `|det(R) - 1| > 1e-6` or `‖RᵀR − I‖_F > 1e-6`.
  Consumers that receive an invalid rotation must reject the whole calibration.

### 2.7 Intrinsics and distortion
- `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` in pixels.
- Distortion uses the OpenCV 5-coefficient order `[k1, k2, p1, p2, k3]`. More coefficients need
  a contract revision.
- `image_size_px = [width, height]`.

## 3. Time

### 3.1 Clocks
| Clock | Field | Meaning | Use |
|---|---|---|---|
| Station monotonic clock | `*_ns` (for example `trigger_ns`, `deadline_ns`, `decided_ns`) | Integer nanoseconds from the injected `Clock` (see [python_interfaces.md](python_interfaces.md#clock)). In live replay this is `time.monotonic_ns()`, and in tests it is a deterministic `VirtualClock`. The epoch is arbitrary but shared by every component in one run. | **All** ordering, deadlines and latency |
| Wall clock (UTC) | `*_utc` | ISO 8601 string with an explicit `Z`, for example `2026-12-09T14:03:22.123456Z` | Persistence and display only. **Never** use it for deadline or ordering logic. |

- Every component in one run must use the same `Clock` instance. Timestamps from different runs
  are not comparable.
- Simulation writes **relative** times in the run manifest (`t_offset_ns`, measured from replay
  start). The replay source converts them with `station_ns = replay_start_ns + t_offset_ns`.
  Simulated times are therefore never confused with the station clock.

### 3.2 Frame timing
- `exposure_mid_ns` is the station-clock time at the middle of a frame's exposure.
- A frame set is **synchronized** when
  `max(exposure_mid_ns) - min(exposure_mid_ns) <= sync_tolerance_ns`. The default is
  `1_000_000` ns (1 ms).
- An unsynchronized frame set is invalid input, and the cell result is `inconclusive` with
  reason `SYNC_VIOLATION`.

### 3.3 Latency stages
Every result records these station-clock timestamps, so latency is measured, not estimated:
`trigger_ns`, `acquired_ns` (frame set complete), `reconstructed_ns`, `measured_ns`,
`decided_ns`, `actioned_ns`. A stage that did not run records `null`. Rendering time is
measured separately by simulation and is never included in these stages.

## 4. Identifiers

All IDs are ASCII strings that match `^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$`. They are
case-sensitive, and producers emit them in lowercase.

| ID | Format produced by default | Uniqueness | Assigned by |
|---|---|---|---|
| `run_id` | `run-<seed>-<label>`, for example `run-7-demo` | per data root | simulation (from CLI/config) |
| `camera_id` | `cam0`, `cam1`, `cam2`, `cam3` (`^cam[0-9]+$`) | per run, stable across runs | simulation camera rig config |
| `cell_id` | `cell-000001` (zero-padded 6-digit sequence) | per run | simulation (the part entering the line) |
| `trigger_id` | `trg-000001` | per run | controls (virtual photo-eye) |
| `capture_id` | `cap-000001` (calibration captures) | per run | simulation |
| `result_id` | `res-<trigger_id-suffix>`, for example `res-000001` | per run | pipeline, one per trigger |

- A globally unique key is always the pair `(run_id, <id>)`.
- The MVP has exactly one trigger per cell. A second trigger for a `cell_id` that is already
  pending or completed is a protocol error: it is rejected (`DUPLICATE_ID`) and logged, and it
  does not change the first cell's outcome.
- A result is accepted only if its `(trigger_id, cell_id)` pair matches the pending trigger. A
  mismatch, unknown ID or already-completed ID is rejected (`ID_MISMATCH` / `UNKNOWN_ID`).
  The original cell then ends in `hold` through deadline expiry.
- `camera_id` ordering is lexicographic-numeric (`cam0 < cam1 < …`). Arrays indexed by camera
  follow that order, and every multi-camera record lists its `camera_ids` explicitly.
- IDs must not encode truth (for example, no `cell-000004-dented`).
