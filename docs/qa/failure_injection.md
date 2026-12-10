# Failure-injection catalog

All injectors live in `scripts/qa/fault_injection.py`. Each is pure
(deep-copies its input, applies one fault) and deterministic. The shared
`run_qa_cells` harness replays in-memory cells through the real
`InspectionPipeline` on a fresh `VirtualClock`, `Controller` and SQLite
store, and returns the persisted evidence. `scripts/qa/run_matrix.py`
executes the single-cell matrix below; multi-cell and boundary cases live
in `tests/test_qa.py`.

## Scenario matrix (single cell, 10 s budget, seed 7)

| Scenario | Injector / variant | Decision | Reason codes | Action |
|---|---|---|---|---|
| healthy | — / `pass` | pass | — | continue |
| missing-view | `inject_missing_view(cam0)` | inconclusive | MISSING_VIEW | hold |
| corrupt-path | `inject_corrupt_path(cam0)` | inconclusive | INVALID_IMAGE, MISSING_VIEW | hold |
| sync-skew | `inject_sync_skew(cam1, 5 ms)` + real reconstruct | inconclusive | SYNC_VIOLATION | hold |
| fail-measurement | `fail` (46.40 mm, U 0.01) | fail | — | reject |
| uncertain | `uncertain` (46.10 mm, U 0.10) | inconclusive | UNCERTAIN | hold |
| low-coverage | `low_coverage` (coverage 0.3) | inconclusive | LOW_COVERAGE | hold |
| nan-measurement | `nan` (diameter NaN) | inconclusive | INTERNAL_ERROR | hold |
| failed-fit | `failed_fit` | inconclusive | FIT_FAILED | hold |

Further injectors: `inject_duplicate_cell_id`, `inject_bad_cell_id`,
`inject_calibration_drift` (rigid camera-center shift + focal scale,
structurally valid by construction), `corrupt_truth`,
`renumber_cells`. Measurement variants are listed in
`MEASUREMENT_VARIANTS`, including `ovality_none`.

## Real-vision isolation runs

`build_real_vision_run(run_dir)` writes a minimal self-contained run for
the release-gate truth-isolation tests: four 81×81 ring-camera views of
a 12 mm × 14 mm cylinder rendered with the same math as the in-memory
analytic fixture, matching backgrounds, a dummy calibration capture, a
validated `CalibrationSet` with the same geometry, and a `truth/` decoy
directory claiming 999 mm (a value that must never appear in results).
No generator or truth data is involved, so the run is reproducible on
both validated interpreters with only NumPy and Pillow.

`run_qa_cells(..., real_reconstruct=True, real_measure=True)` replays
that run through the genuine `vision.reconstruction.reconstruct` and
`vision.metrology.measure` with no mocks; passing an explicit `measure`
mock alongside `real_measure=True` is a `ValueError`. The isolation
tests wrap both stages in call-through counting wrappers via
`patch_hooks` and assert exactly one call each, an `ok` measurement
near 12×14 mm, a persisted `derived/reconstruction/*.npz`, and
record/action/trigger/transition identity (modulo wall-clock `at_utc`
and `meta`) across the truth removed/corrupted replay.

## Mock honesty

- `fake_reconstruction_ok` and `measurement_variant` are labeled
  stand-ins. They bypass observation checks, so a skewed frame set with a
  mocked reconstruct would wrongly pass; every sync/shape test therefore
  uses the real `vision.reconstruction.reconstruct`, and the
  release-gate truth-isolation tests use both real stages (see above).
  Mocked isolation runs remain only as harness-level determinism pins.
- The hand calibration in tests/runner is a well-formed identity rig, not
  an estimate. It satisfies shape checks so acquisition faults surface
  with their own codes; it is never presented as calibration accuracy.
- Real calibration estimation is covered by `tests/test_calibration.py`;
  QA pins its consumption (RMS limits, invalid rotations, drift response).

## Multi-cell and boundary coverage (tests only)

- Fault isolation: skewed + dropped frames hold only their own cells.
- Drift: 0.5/2.0 mm shifts translate the hull rigidly; 15 mm fails safe
  with RECONSTRUCTION_FAILED and empty points.
- RMS: equal to the limit passes; limit + 1e-9 (scalar or per-view) is
  CALIBRATION_INVALID.
- Tolerance edges with exact binary fractions: deviation + U == tol
  passes; deviation − U == tol is inconclusive (fail is strict `>`).
- Coverage 0.8 passes; 0.7999 is LOW_COVERAGE.
- NaN measurements hold with INTERNAL_ERROR and the run continues; no NaN
  token is persisted (SQLite and `events.jsonl` are scanned).
- Decided 1 ns after the deadline holds; decided at the deadline
  continues. Expired cells keep their traceability row but never change
  the expiry hold. Pre-expired cells skip vision entirely.
- Seeded controller fuzz (400 ops: duplicates, mismatches, unknown IDs,
  out-of-order, late/impossible timestamps, expiry) ends with exactly one
  terminal action per accepted trigger and an empty pending queue.
