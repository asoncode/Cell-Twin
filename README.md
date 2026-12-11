# CellTwin: a simulated battery-cell inspection station

**Website:** https://asoncode.github.io/Cell-Twin/ ·
**Interactive demo:** https://asoncode.github.io/Cell-Twin/demo.html

CellTwin is a fully virtual industrial 3D vision station written in Python. It
renders synthetic multi-camera images of cylindrical battery cells, calibrates
the cameras from rendered checkerboards, reconstructs each cell from
silhouettes, measures diameter, height, ovality and bulge with k=2 uncertainty,
decides pass / fail / inconclusive, and drives a virtual PLC that continues,
rejects or holds each cell. Every step is recorded in SQLite so a run can be
replayed and audited. It runs on a CPU; no cameras, PLC, GPU or compiler are
needed.

**Simulation only. Not a Tesla product; no affiliation with Tesla, Inc.**
Dimensions, tolerances and benchmarks are illustrative synthetic values, not
manufacturer specifications or physical validation. See
[ATTRIBUTION](docs/release/ATTRIBUTION.md).

![3D workcell replay: conveyor, four-camera gantry, PLC routing, and the selected cell's recorded measurements](docs/images/demo-workcell.png)

| Inspect a cell | Research page |
|---|---|
| ![Recorded captures, reconstructed surface with dimension lines, and the decision panel](docs/images/demo-inspect.png) | ![Research page header with the four camera views of one cell](docs/images/research.png) |

## The public website is a recorded replay

The GitHub Pages site is static. Its demo replays **three prerecorded runs**
of the real pipeline, all seed 7: two v2 runs (2 pass + 2 fail, and 2 pass +
1 inconclusive) and one v1 baseline run, which holds all three cells as
inconclusive. Images, masks, point clouds, measurements,
decisions, timestamps and PLC actions are the recorded values, exported by
[`web/export_static.py`](web/export_static.py). The Python backend does not
run on GitHub Pages, so starting new inspections is only possible locally (see
[Run the live demo locally](#run-the-live-demo-locally)). The page labels this
as **Prerecorded replay**.

## Results

All numbers come from checked-in logs; the research page renders its tables
from the same files.

**Protocol 2.0, v2 estimators, held-out seeds 303/404 (36 cells, 640×480,
±0.15 mm tolerance)** ([STUDY2](docs/research/STUDY2.md),
[results_v2.json](docs/research/results_v2.json)):

| Metric | Target | Achieved |
|---|---|---|
| Diameter / height MAE | ≤ 0.05 mm | 0.006 / 0.012 mm |
| Nominal cells accepted | ≥ 0.95 | 6/6 |
| Observable defects detected | ≥ 0.95 | 15/16 = 0.938 (one marginal bulge held at 0.146 mm vs 0.15) |
| Beyond-tolerance parts passed | minimal | 0 |

The detection target was missed by one cell. Dents of 0.4 mm are invisible to
any silhouette method; they are reported `NOT_OBSERVABLE` and never silently
passed.

**Protocol 1.0, frozen v1 baseline (84 attempts, 2 seeds, 320×240)**
([research README](docs/research/README.md)): every attempt is inconclusive
(conditional diameter/height MAE 0.158 / 2.060 mm). v1 is safe but cannot
separate pass from fail, which is what motivated v2. It stays fully
inconclusive under protocol 2.0 as well.

**Latency, 15 replayed records on one host**
([benchmarks](docs/benchmarks/README.md)): trigger-to-action p50 / p95 / p99
= 230 / 262 / 270 ms; scheduled throughput 0.704 cells/s. These are
single-host simulation measurements, not real-time guarantees.

**Optional C++ leaf** ([native](native/README.md)): one carving primitive
benchmarked against its NumPy reference. It is not used by the pipeline by
default (`native_used=false`) and is not a pipeline speedup claim.

## Architecture

```
simulation/   seeded analytic renderer -> public/ RGB + calibration boards
              (truth/ is written separately and never read by inference)
vision/       calibration -> segmentation + visual hull -> cylinder metrology
celltwin/     decision policy, virtual conveyor + PLC, replay pipeline,
              bounded queue, SQLite result store
web/          stdlib HTTP server + Three.js demo + research page; static export
ui/           read-only Streamlit dashboard (fallback)
benchmarks/   latency harness, studies; native/ optional C++ leaf
```

Python owns the whole core. Inconclusive results and every error path map to
**hold**, never to a silent pass. Details:
[docs/demo/ARCHITECTURE.md](docs/demo/ARCHITECTURE.md),
[docs/architecture/overview.md](docs/architecture/overview.md),
[contracts](docs/contracts/README.md),
[decisions](docs/architecture/decisions.md).

## Installation

Python 3.10+ (3.11+ recommended) with NumPy, SciPy, OpenCV and Pillow:

```sh
git clone https://github.com/asoncode/Cell-Twin.git
cd Cell-Twin
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/demo/run_demo.py --check-only     # reports what is missing
```

## Run the live demo locally

```sh
python web/serve.py --open
# demo:     http://127.0.0.1:8000/demo
# research: http://127.0.0.1:8000/research
```

On first launch with no runs, the server generates a seed-7 run (v2
estimators) in a fresh `artifacts/runs/web-<timestamp>/` directory. In the
local demo, **New inspection** runs the real pipeline with your choice of seed,
cell kinds, voxel size, material and estimator, then replays the result.
Options and API: [web/README.md](web/README.md).

Other entry points:

```sh
python scripts/demo/run_demo.py --data-root artifacts/runs/my-demo   # CLI demo, prints a per-cell summary
python -m celltwin.pipeline.run --demo --estimator v2 \
  --data-root artifacts/runs/manual-v2 --config docs/platform/demo_v2.json
streamlit run ui/app.py                                           # fallback dashboard (Streamlit/Plotly in requirements.txt)
```

Use a fresh `--data-root` per run; existing runs are never overwritten. The
full walkthrough, including the benchmark and study commands, is in
[docs/demo/README.md](docs/demo/README.md).

### Rebuild the static website

```sh
python web/export_static.py    # writes docs/index.html, docs/demo.html, docs/assets/, docs/data/
```

GitHub Pages serves `docs/` (branch `main`, folder `/docs`); `docs/.nojekyll`
disables Jekyll processing. All site URLs are relative, so it works under the
`/Cell-Twin/` base path.

## Tests

```sh
python -m unittest discover -s tests
python -m unittest benchmarks.experiments.test_study -v   # separate experiment gate
```

Last run for this release (Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1, OpenCV
5.1.0, Pillow 13.0.0, Streamlit 1.68.0, Plotly 7.2.0, macOS arm64): 371
tests, 367 passed, 4 skipped, 0 failures. The experiment gate passed 5/5.
Skips mark missing optional dependencies (3 need the unbuilt native
extension, 1 needs OpenCV absent); without Plotly, 16 UI checks skip with
`plotly not installed` instead of erroring.

## Known limitations

- Visual hulls cannot recover hidden concavities, so dents are `NOT_OBSERVABLE`.
- v1 segmentation fails at low light (all protocol-1.0 attempts at light 0.7).
- The Blender rendering path is unvalidated; the analytic renderer is the
  validated one.
- No real-time guarantees: cooperative cancellation in a replay harness.
- In the 3D demo, cell bodies are nominal 46 × 80 mm shapes and belt motion
  between recorded events is interpolated; measured values are shown
  separately.
- See [docs/release/LICENSES.md](docs/release/LICENSES.md) for the
  third-party dependency and asset inventory.

## Layout

| Path | Content |
|---|---|
| `simulation/`, `vision/`, `celltwin/`, `controls/` | Python implementation |
| `web/` | local website server, frontend sources, static exporter |
| `docs/index.html`, `docs/demo.html`, `docs/assets/`, `docs/data/` | generated static website (GitHub Pages) |
| `docs/` (Markdown) | design, contracts, per-subsystem notes, studies, release records |
| `benchmarks/`, `native/` | measurement harness, studies, optional C++ leaf |
| `scripts/demo/`, `scripts/qa/` | one-command demo, QA and fault-injection tools |
| `ui/` | Streamlit fallback dashboard |
| `tests/` | unit and integration tests |

## Provenance and attribution

CellTwin was conceived, designed, architected and substantially
implemented by its author (asoncode), including the scientific
methodology and reconstruction architecture. AI-assisted development
tools supported portions of software implementation, testing, debugging,
review and integration — an orchestrated multi-agent build harness for
the pipeline, then Claude Code for the website and release preparation —
under the author's direction and review.
Third-party code is limited to installed permissive-licensed
libraries plus vendored Three.js (MIT) and the Figtree and DM Mono fonts (SIL
OFL 1.1), each with its license text alongside. Full inventory:
[LICENSES.md](docs/release/LICENSES.md).

## License

CellTwin is released under the [MIT License](LICENSE).
Copyright (c) 2026 asoncode. Third-party libraries, vendored website
assets and fonts keep their own licenses and copyright notices; see
[docs/release/LICENSES.md](docs/release/LICENSES.md) and
[docs/release/ATTRIBUTION.md](docs/release/ATTRIBUTION.md).
