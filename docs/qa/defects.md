# Filed defects and observations

Unresolved implementation defects found by QA. Each entry has a reproducer,
observed evidence, and severity. QA gates assert only behavior that holds;
these items are tracked here instead of being relaxed into passing tests.

## QA-001: VirtualClock multi-cell race (high, open, owner: platform)

The producer thread advances the shared `VirtualClock` to the next
scheduled trigger while the worker thread stamps stage times, so both the
recorded timestamps and — near a deadline boundary — the pass/hold
outcome depend on thread scheduling. Replay with `VirtualClock` is
therefore not deterministic for multi-cell runs, contradicting the
"replay timestamps are reproducible" claim in `docs/platform/README.md`.

Evidence (mocked vision stages, 3 cells, 500 ms spacing):

- 15 trials: 2 distinct timing vectors (cell-000001 `decided_ns` 500 ms
  vs 1000 ms).
- 60 trials with a 750 ms budget: 59× all-pass, 1× cell-000001
  inconclusive + DEADLINE_EXCEEDED — a safety-relevant outcome flake.

Reproducer (never a gate; scheduling-dependent, always exits 0):

```sh
python scripts/qa/repro_virtual_clock_race.py --trials 60
```

QA gating impact: multi-cell tests assert only decisions, codes and
actions under a generous budget (10 s `GENEROUS` config in `tests/test_qa.py`),
where the race cannot reach any deadline; exact timestamps are asserted
only for single-cell runs, which are deterministic.

## QA-002: manifest ID regex allows a trailing newline (low, open, owner: simulation)

`simulation/manifest.py` validates IDs with `^...$`, where `$` matches
before a trailing newline, so `cell-000001\n` passes `PublicRun.open`.
`celltwin/controls.py` deliberately uses `\A...\Z` for the same pattern.
The outcome stays safe — replay construction rejects the ID before any
acquisition and creates no database — but the manifest layer should
reject it like every other malformed ID.

Covered by `test_newline_id_passes_manifest_but_fails_replay` and
`test_file_manifest_rejects_malformed_ids`, which pin the safe outcome
while documenting the layer gap.

## QA-003: `truth/manifest.json` render timings break full-tree determinism (info, open, owner: simulation)

Same-seed generation is byte-identical everywhere except
`truth/manifest.json`, whose `render_ms` block holds measured wall-clock
perf-counter timings. The measurements are honest ("rendering time is
measured separately"), but any "byte-deterministic generation" claim must
be scoped to `public/` plus truth geometry (rig, cells, masks), which QA
asserts in `test_public_tree_byte_identical_same_seed`. Either scope the
claim or move timings out of the manifest.

## QA-004: calibration detail codes missing from the contract vocabulary (info, open, owner: architect)

`vision/calibration` emits `TARGET_NOT_DETECTED`,
`REFERENCE_NOT_DETECTED`, `INSUFFICIENT_VIEWS`, `DEGENERATE_VIEWS`,
`REPROJECTION_TOO_HIGH` and `IMAGE_INVALID` in calibration records, but
`docs/contracts/states_and_deadlines.md` §2 lists no such codes, and new
codes are a MINOR contract change. No database row in the QA fault matrix
contains them (calibration failures fail fast at startup), so
`test_reason_code_vocabulary` passes; the contract table should still
adopt or explicitly exclude them.

## QA-005: no single interpreter runs the whole suite (info, resolved at release, owner: release)

At QA time no single interpreter carried every stack:

- Default Python 3.14: 380 pre-existing tests pass, 21 skip (no
  OpenCV/SciPy: calibration estimation and real-vision integration).
- Full vision-stack interpreter: calibration/vision tests run, but
  `tests/test_ui.py` failed to import (no plotly) and jsonschema checks
  skipped.

QA adds 57 tests that pass on both (1 jsonschema-gated skip on the
vision-stack interpreter). Resolved for the public release:
`requirements.txt` provisions one interpreter with all dependencies
(including Plotly), CI installs it, and `tests/test_ui.py` now skips its
plotly-gated checks instead of failing to import when Plotly is absent.
