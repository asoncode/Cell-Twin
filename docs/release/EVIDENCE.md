# Release verification evidence

> Historical evidence from the v1.0 release (before the website and the protocol 2.0
> study). Since then the website vendors Three.js and two fonts, the v2 estimators
> separate pass from fail, and the `test_ui` Plotly loader error below is fixed
> (plotly-gated checks now skip with `plotly not installed`); see the
> [README](../../README.md) and [LICENSES.md](LICENSES.md) for the current state.

Commands below were executed by the release task in the candidate checkout on
macOS arm64. No single interpreter on this host carries both the vision stack
(NumPy/SciPy/OpenCV) and the UI stack (Streamlit/Plotly), so results are
reported per interpreter. Counts below are `unittest` "Ran / passed / skipped /
errors" lines, not rounded summaries.

## Interpreters

| Label | Python | NumPy | SciPy | OpenCV | Pillow | Streamlit | Plotly |
|---|---|---|---|---|---|---|---|
| system `python3` | 3.14.4 | 2.4.4 | missing | missing | 12.2.0 | 1.57.0 | 6.7.0 |
| `cvvenv` | 3.14.4 | 2.5.5 | 1.18.1 | 5.1.0 | 13.0.0 | missing | missing |

## Demo (new release command)

```sh
python scripts/demo/run_demo.py --data-root /tmp/celltwin-release-evidence
# exit 0
```

Full output (paths are the evidence run's; per-cell values reproduce on rerun):

```text
interpreter: 3.14.4 (python)
numpy: 2.5.5
scipy: 1.18.1
cv2: 5.1.0
PIL: 13.0.0
streamlit: not installed (optional)
plotly: not installed (optional)
running: python -m celltwin.pipeline.run --demo --data-root /tmp/celltwin-release-evidence --config <repo>/docs/platform/demo.json
{"database": "/tmp/celltwin-release-evidence/results/celltwin.sqlite", "summary": {"held": 3, "inspected": 3, "overflowed": 0, "queue_high_water": 1}}

database: /tmp/celltwin-release-evidence/results/celltwin.sqlite
terminal records: 3
  trg-000001 (cell-000001): decision=inconclusive reasons=UNCERTAIN diameter_mm=45.78255442145124 height_mm=77.00000532111562
  trg-000002 (cell-000002): decision=inconclusive reasons=SEGMENTATION_FAILED diameter_mm=None height_mm=None
  trg-000003 (cell-000003): decision=inconclusive reasons=UNCERTAIN diameter_mm=45.769023115985185 height_mm=78.00000066537733

Demo complete. Holds above are expected safe outputs, never passes.
```

Environment gate on both interpreters:

```sh
python scripts/demo/run_demo.py --check-only  # exit 0 (can run)
python3 scripts/demo/run_demo.py --check-only                         # exit 2 (reports missing scipy, cv2)
```

The evidence run directory was removed after verification; `artifacts/`
stays untracked.

Re-verification on the release retry (separate fresh execution, new output
directory, same host/interpreters as the table above):

```sh
python scripts/demo/run_demo.py --data-root /tmp/celltwin-release-verify
# exit 0
```

Output was identical to the evidence run above except for the data-root path:
3 terminal records, 3 inspected, 3 held, queue high-water 1, and the same
per-cell decisions, reason codes (`UNCERTAIN` / `SEGMENTATION_FAILED` /
`UNCERTAIN`), and floating-point measurements bit-for-bit
(`diameter_mm=45.78255442145124/None/45.769023115985185`,
`height_mm=77.00000532111562/None/78.00000066537733`). Both `--check-only`
gates, both `tests/` suite runs (445 OK skipped=24 on system `python3`;
397 with 1 loader error and 6 skipped on `cvvenv`), both experiment-gate
runs (5/5 on `cvvenv`, 4 passed + 1 skipped on system `python3`), and both
skip-reason breakdowns were also re-executed in the retry and reproduce the
counts above exactly. The retry run directory was likewise removed;
`artifacts/` stays untracked. Independent orchestrator rerun of the demo
command above remains welcome as a further confirmation step; this file
records the two worker-side executions it must match (exit 0, 3 inspected,
3 held, same reason codes and values).

Gate-fix re-verification (dependency-gate defect repair): review found the
environment gate listed Pillow as optional while scene generation
(`simulation/generate.py::_save_png`) unconditionally imports it, so the
gate could report "can run" on an interpreter that cannot generate scenes.
The gate now requires Pillow (`REQUIRED_MODULES` includes `PIL`;
Streamlit/Plotly stay optional), pinned by `scripts/demo/test_demo_gate.py`:

```sh
python3 scripts/demo/test_demo_gate.py -v
# Ran 3 tests ... OK (both interpreters: system python3 and cvvenv)
```

End-to-end proof on the full-stack interpreter with Pillow blocked
(`sys.modules['PIL'] = None`, NumPy/SciPy/OpenCV present): `--check-only`
now prints `missing required module: PIL` and exits 2 instead of the
previous false exit 0. With Pillow present, `cvvenv --check-only` exits 0
and a fresh demo run (`--data-root /tmp/celltwin-release-gatefix`, since
removed) exits 0 with the same 3 inspected / 3 held summary and bit-for-bit
identical per-cell decisions, reason codes, and measurements as the
evidence run above.

## Test suite (`tests/`)

```sh
python3 -m unittest discover -s tests
# Ran 445 tests ... OK (skipped=24)  -> 421 passed, 24 skipped, 0 failed
```

Skip breakdown (system `python3`, no SciPy/OpenCV): 19 need OpenCV
(17 `opencv-python not installed`, 1 calibration integration, 1 estimate
calibration), 2 need SciPy, 3 need the optional unbuilt native extension.

```sh
python -m unittest discover -s tests
# Ran 397 tests ... FAILED (errors=1, skipped=6)  -> 390 passed, 6 skipped, 1 loader error
```

The single error is the known pre-existing environmental failure: `test_ui`
cannot import without Plotly (`ImportError` in `ui/figures.py`), so all 49 UI
tests collapse into one loader error (445 - 49 + 1 = 397). Skip breakdown:
2 need `jsonschema`, 1 needs OpenCV to be absent, 3 need the optional unbuilt
native extension.

## Experiment gate (separate; lives outside `tests/` by design)

```sh
python -m unittest benchmarks.experiments.test_study
# Ran 5 tests ... OK  -> 5 passed
python3 -m unittest benchmarks.experiments.test_study
# Ran 5 tests ... OK (skipped=1)  -> 4 passed, 1 skipped (needs OpenCV)
```

## Asset and secrets review

- `git ls-files` filtered for common binary extensions: zero matches; no
  datasets, images, fonts, weights, or compiled objects are tracked.
- Case-insensitive scan for password/secret/api-key/token/private-key hits
  only benign matches: agent-constitution policy text, orchestrator
  credential-filtering code, and test fixtures (path-traversal strings,
  truth-isolation names). No credentials or private paths are tracked.
