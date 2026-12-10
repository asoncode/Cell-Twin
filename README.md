# CellTwin — simulated battery-cell inspection station (Python-first)

A fully virtual industrial 3D vision project: synthetic multi-camera scenes
of cylindrical battery cells, OpenCV calibration, silhouette reconstruction,
uncertainty-aware metrology, a virtual reject controller, SQLite traceability,
and a read-only operator dashboard. CPU-only; no hardware required.

**Simulation only. Not a Tesla product; no affiliation with Tesla, Inc.**
Dimensions, tolerances, and benchmarks are illustrative synthetic values, not
manufacturer specifications or physical validation. Details:
[ATTRIBUTION](docs/release/ATTRIBUTION.md).

## What actually works

- Deterministic seeded scene generation with a strict public/truth split
  (analytic NumPy renderer; Blender path exists but is unvalidated).
- Calibration from rendered checkerboards, silhouette visual-hull
  reconstruction, cylinder metrology with uncertainty and coverage, and a
  conservative pass/fail/**inconclusive** policy that never silently passes.
- Virtual conveyor triggers with IDs and inclusive deadlines, exactly-once
  hold/reject actions, bounded-queue replay, and append-only SQLite records.
- Read-only Streamlit dashboard over real pipeline output.
- Measured CPU latency/throughput logs and a synthetic geometry study, all
  with stated conditions and limitations.

Honest headline result: every demo and study decision observed so far is
**inconclusive** under the conservative policy (nominal/dent cells
`UNCERTAIN`, bulge `SEGMENTATION_FAILED`, missing views safely rejected).
No pass/fail separation has been demonstrated. See
[limitations](#known-limitations).

## Quickstart

Prerequisites: Python 3.10+ (3.11+ recommended) with NumPy, SciPy,
OpenCV-Python, and Pillow. No compiler, GPU, Blender, or PLC needed.

```sh
pip install numpy scipy opencv-python-headless pillow
python scripts/demo/run_demo.py --check-only
python scripts/demo/run_demo.py --data-root artifacts/runs/release-demo
```

The demo generates a seed-7 scene, estimates calibration from public
checkerboard RGB, inspects three cells, and prints a per-cell summary from
SQLite. Use a fresh `--data-root` per run. Full walkthrough, dashboard,
benchmark, and study commands: [docs/demo/README.md](docs/demo/README.md).

## Tests

```sh
python -m unittest discover -s tests
python -m unittest benchmarks.experiments.test_study -v   # required separate gate
```

At release time, no single host interpreter has both the vision and UI
stacks, so results are per interpreter (see
[evidence](docs/release/EVIDENCE.md)): system `python3` ran 445 tests with
421 passed and 24 skipped (19 need OpenCV, 2 need SciPy, 3 need the unbuilt
optional extension); vision-stack `cvvenv` ran 397 with 390 passed, 6
skipped, and 1 pre-existing environmental loader error (`test_ui` needs
Plotly). The experiment gate passes 5/5 on OpenCV (4 passed + 1 explicit
skip without it). Skips mark missing optional dependencies; nothing passes
silently.

## Architecture

Python owns the entire core: simulation, calibration, reconstruction,
metrology, decisions, replay, controls, persistence, and APIs. The only
native code allowed is one small **optional** carving leaf under `native/`
with a Python reference, parity tests, and a compiler-free default
(`native_used=false`). Summary:
[docs/demo/ARCHITECTURE.md](docs/demo/ARCHITECTURE.md) |
contracts: [docs/contracts/](docs/contracts/README.md) |
full map: [docs/architecture/overview.md](docs/architecture/overview.md).

## Measured results (with conditions)

| Artifact | Finding | Source |
|---|---|---|
| Demo (3 cells, 320x240, 1 mm voxels) | 3 inconclusive, 3 held | `run_demo.py` output |
| Pipeline latency (15 replay records) | trigger-to-action p50/p95/p99: 230/262/270 ms; scheduled 0.704 cells/s | [docs/benchmarks/](docs/benchmarks/README.md) |
| Geometry study (84 attempts, 2 seeds) | all inconclusive; conditional diameter/height MAE 0.158/2.060 mm | [docs/research/](docs/research/README.md) |
| Optional leaf (576k points, 4 views) | NumPy ref vs C++ on one primitive only; not pipeline speedup | [native/](native/README.md) |

These are single-host simulation measurements, not ratings or guarantees.

## Known limitations

- Visual hulls cannot recover hidden concavities; dents are `NOT_OBSERVABLE`.
- Segmentation fails at low light (all study attempts at light 0.7).
- Blender rendering path is unvalidated; analytic renderer is validated.
- No real-time guarantees; cooperative cancellation in a replay harness.
- No `LICENSE` file yet (owner decision pending); see
  [docs/release/LICENSES.md](docs/release/LICENSES.md).

## Layout

| Path | Content |
|---|---|
| `scripts/demo/run_demo.py` | one-command reproducible demo |
| `docs/demo/` | demo guide and release architecture |
| `docs/release/` | release checklist, verification evidence, licenses, attribution, build-harness provenance |
| `simulation/`, `vision/`, `celltwin/`, `controls/`, `ui/` | Python implementation |
| `benchmarks/`, `native/` | measured harness and optional leaf |
| `docs/contracts/`, `docs/architecture/` | versioned interfaces and design |
| `orchestrator.py`, `orchestration/`, `agents/` | preserved agent build harness |

The repository was built by a multi-agent harness; its instructions are
preserved in [docs/release/agent-build.md](docs/release/agent-build.md).
Public release requires owner review; nothing here publishes automatically.
