# CellTwin architecture overview (v1.0)

CellTwin is a simulated battery-cell inspection station. Synthetic cameras observe
cylindrical parts. A Python pipeline calibrates the cameras, reconstructs each part from
silhouettes, measures it, decides pass/fail/inconclusive, and drives a virtual reject
controller. Every step is persisted for traceability. No physical hardware is involved, and
no result is a claim about real parts or any manufacturer's tolerances.

Binding interface details are in [../contracts/](../contracts/README.md). This document
explains how the pieces fit together.

## 1. Data flow

```
 ┌──────────────── offline (once per run) ────────────────┐
 simulation.generate ──▶ public/ (RGB, background, manifest)     truth/ (eval only)
                                   │                                    │
                  vision.calibration.calibrate                          │
                                   ▼                                    │
                         derived/calibration.json                       │
 └────────────────────────────────────────────────────────┘             │
 ┌──────────────── online (replay loop, Python) ──────────┐             │
 controls.Conveyor ──Trigger(trigger_ns, deadline_ns)──▶ Controller      │
        │                                                   ▲           │
        ▼                                                   │ result    │
 ReplaySource ──FrameSet──▶ [bounded queue] ──▶ InspectionPipeline worker │
                                                ├ validate inputs        │
                                                ├ vision.reconstruction  │
                                                ├ vision.metrology       │
                                                ├ celltwin.metrology     │
                                                │   (decision)           │
                                                └ ResultStore (SQLite) ──┼──▶ ui (read-only)
 └────────────────────────────────────────────────────────┘             │
 benchmarks/experiments evaluator ◀── results/ + truth/ ◀───────────────┘
```

## 2. Module boundaries

| Layer | Path | Responsibility | Never does |
|---|---|---|---|
| Simulation | `simulation/` | Seeded scenes, analytic renderer (Blender optional), public/truth split, `PublicRun` | Measure or decide; put truth in `public/` |
| Calibration | `vision/calibration/` | Detect board corners, estimate K/dist/extrinsics with OpenCV, anchor the world frame from the reference capture, report RMS | Read `truth/rig.json` |
| Reconstruction | `vision/reconstruction/` | Background-subtraction silhouettes, voxel visual hull in the world frame | Read simulator masks or depth; claim recovered concavities |
| Metrology | `vision/metrology/`, `celltwin/metrology.py` | Axis/cylinder fit, diameter/height/ovality, uncertainty, coverage, decision policy | Know about deadlines or IDs beyond pass-through |
| Controls | `controls/`, `celltwin/controls.py` | Conveyor and photo-eye triggers, ID correlation, deadlines, action mapping | Inspect images; map timeout or error to `continue` |
| Platform | `celltwin/pipeline/`, `vision/runtime/` | Clock, replay, bounded queue, stage orchestration, timing, SQLite store, CLI | Implement vision math itself |
| UI | `ui/` | Streamlit dashboard over SQLite and public images | Write to the database; show invented numbers |
| Benchmarks / native | `benchmarks/`, `native/` | Measured latency and throughput; one optional leaf primitive | Become a runtime dependency |
| Evaluation | `benchmarks/experiments/` | Compare results with truth | Feed anything back into inference |

## 3. Runtime model

- **Single process, standard-library concurrency.** One producer thread (replay plus
  conveyor triggers) and one inspection worker thread, connected by a
  `queue.Queue(maxsize=queue_maxsize)`. The SQLite writer runs on the worker thread, so there
  is exactly one writer. This is simple to debug and explain. Parallel workers are a later
  optimization that needs measurement first.
- **Backpressure.** The producer uses `put_nowait`. If the queue is full, the cell is
  recorded as `inconclusive` / `QUEUE_OVERFLOW` and the controller is told so, which results in
  `hold`. The producer never blocks without a bound, and frames are never dropped silently.
- **Deadline enforcement** lives in the Controller and is driven by the shared `Clock`. The
  worker checks `clock.now_ns() > deadline_ns` between stages and abandons expired work
  (cooperative cancellation; Python cannot pre-empt a running NumPy call).
- **Determinism.** With `VirtualClock`, a fixed seed and the same inputs, results are
  bit-for-bit reproducible, except for floating-point differences across library versions,
  which the environment report must record. With `MonotonicClock`, decisions are reproducible
  but timing is not.
- **Calibration is offline** and done once per run before replay starts. The pipeline refuses
  to start without a calibration file (`status` must be `ok` and at least `min_views` cameras
  usable). If it is missing, every cell would be inconclusive, so the run fails fast and says so.

## 4. Failure modes and required behaviour

| Failure | Detection | Outcome |
|---|---|---|
| Camera frame missing | `FrameSet.missing` non-empty | Continue if ≥ `min_views` remain, with lower coverage. Otherwise `inconclusive` / `MISSING_VIEW` |
| Frames not synchronized | Spread > `sync_tolerance_ns` | `inconclusive` / `SYNC_VIOLATION` |
| Corrupt, wrong-size or unreadable image | Load and shape check | That view is unusable (`INVALID_IMAGE`), then as above |
| Calibration failed or poor | `status`, RMS, rotation check | Camera unusable. If the set fails, the run does not start |
| Silhouette empty, touches border, multi-blob | Segmentation checks | `SEGMENTATION_FAILED` for that view |
| Hull empty or degenerate | Point count, bounding box vs. inspection volume | `inconclusive` / `RECONSTRUCTION_FAILED` |
| Fit not converged or non-finite | SciPy status, `isfinite` | `inconclusive` / `FIT_FAILED` or `NON_FINITE` |
| Concave defect (dent) | Not observable by silhouettes | `observable: false`; never a pass on that criterion |
| Queue full | `queue.Full` | `inconclusive` / `QUEUE_OVERFLOW` → `hold` |
| Stage exceeds deadline | Clock check | `hold` / `DEADLINE_EXCEEDED` (exactly once) |
| Duplicate or unknown ID, mismatched pair | Controller bookkeeping | Rejected message logged; original cell unaffected |
| Unexpected exception | Per-cell `try/except` in worker | `inconclusive` / `INTERNAL_ERROR`, traceback in `events.jsonl` |
| Truth path requested by inference | `PublicRun.resolve` | `TruthAccessError` (a bug, so fail loudly) |
| SQLite write failure | Exception | Stop the run. Persistence is required for traceability, so the run does not continue without records |

## 5. Language boundary

All the layers above are Python. The only native code allowed is one optional, stateless
numeric leaf under `native/` (see python_interfaces.md §4). It is selected at runtime through
an `ImportError` fallback and `use_native=false` by default, and it has a Python reference
with parity tests. Reviewers must reject any change that moves decisions, ID handling,
timing, persistence or orchestration into native code, or that makes the demo require a
compiler.

## 6. Mapping to tasks

| Task | Builds | Key contract sections |
|---|---|---|
| 02-synthetic-line | `simulation/`, `PublicRun` | conventions §2–4, messages §1 and §9, data_layout §1–2 |
| 03-calibrate | `vision/calibration/` | conventions §2.3–2.7, messages §4 |
| 04-reconstruct | `vision/reconstruction/` | messages §3 and §5, python_interfaces §1 (FrameSetLike) |
| 05-metrology | `vision/metrology/`, `celltwin/metrology.py` | states_and_deadlines §1–2, messages §6 |
| 06-controls | `controls/`, `celltwin/controls.py` | states_and_deadlines §3–5, messages §2 and §8 |
| 07-platform | `celltwin/pipeline/`, `vision/runtime/` | everything, especially data_layout §3 and python_interfaces §2–3 |
| 08-ui | `ui/` | data_layout §3 (read-only) |
| 09-qa | `tests/` | data_layout §2 isolation tests; the exactly-once action invariant |
| 10-benchmark | `benchmarks/`, `native/` | conventions §3.3, python_interfaces §4 |
| 11-experiments | `benchmarks/experiments/` | messages §9 |
