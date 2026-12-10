# CellTwin release architecture

Public summary of how the simulated inspection station fits together. Binding
interface details are in [docs/contracts/](../contracts/README.md); the full
engineering map is in [docs/architecture/overview.md](../architecture/overview.md).
This page states the same design in release terms.

## Data flow

```
simulation.generate ──▶ public/ (RGB, background, manifest)    truth/ (eval only)
                              │                                       │
             vision.calibration.calibrate (OpenCV, once per run)      │
                              ▼                                       │
                    derived/calibration.json                          │
                                                                      │
controls.Conveyor ──Trigger(ids, deadlines)──▶ Controller ◀── results ──▶ hold
        │                                                ▲
        ▼                                                │ result
ReplaySource ──FrameSet──▶ [bounded Queue] ──▶ InspectionPipeline worker
                                                 ├ validate inputs
                                                 ├ vision.reconstruction
                                                 ├ vision.metrology + decision
                                                 └ ResultStore (SQLite) ──▶ ui (read-only)

benchmarks/experiments evaluator ◀── results/ + truth/
```

Inference consumes only `public/` RGB plus estimated calibration. Truth is
joined with frozen predictions by cell ID after inference completes. This is
API and execution-order separation, enforced by `PublicRun` access rules and
pinned by static and dynamic isolation tests.

## Module boundaries

| Layer | Path | Responsibility |
|---|---|---|
| Simulation | `simulation/` | Seeded scenes, analytic renderer (Blender optional and unvalidated), public/truth split |
| Calibration | `vision/calibration/` | Board detection, OpenCV intrinsics/extrinsics, world anchoring, RMS reporting |
| Reconstruction | `vision/reconstruction/` | Background-subtraction silhouettes, voxel visual hull in the world frame |
| Metrology | `vision/metrology/`, `celltwin/metrology.py` | Axis/cylinder fit, diameter/height/ovality, uncertainty, coverage, pass/fail/inconclusive policy |
| Controls | `controls/`, `celltwin/controls.py` | Conveyor triggers, ID correlation, inclusive deadlines, exactly-once actions |
| Platform | `celltwin/pipeline/`, `vision/runtime/` | Clock, replay, bounded queue, orchestration, timing, SQLite store, CLI |
| UI | `ui/` | Read-only Streamlit dashboard over SQLite and public images |
| Benchmarks | `benchmarks/` | Measured latency/throughput harness and synthetic study |
| Native leaf | `native/` | One optional standalone carving primitive; never a runtime dependency |

## Runtime model

- Single process: one producer thread (replay plus conveyor triggers) and one
  inspection worker thread holding the only SQLite writer, joined by a bounded
  FIFO. Full queues degrade to inconclusive `QUEUE_OVERFLOW` holds.
- Deadlines are inclusive absolute nanosecond timestamps on one injected
  clock. Expiry is checked between stages; a running NumPy/OpenCV call
  finishes first (cooperative cancellation, no hard real-time claim).
- With `VirtualClock` and a fixed seed, replay is bit-for-bit reproducible
  apart from cross-version floating-point differences. With the monotonic
  clock, decisions reproduce but timings vary.
- Calibration runs once per run before replay. The pipeline refuses to start
  without usable estimated calibration.
- Every cell ends in exactly one terminal controller action. Inconclusive
  results and all error paths map to hold, never to silent pass or continue.

## Coordinate and unit conventions

- Millimeters for lengths, integer nanoseconds for time, right-handed frames.
- World: Z up, X along conveyor travel, origin on the belt at station center.
- Cameras use the OpenCV convention. Full definitions are versioned in
  [docs/contracts/conventions.md](../contracts/conventions.md).

## Language boundary (Python-first)

Python owns calibration, reconstruction, metrology, decisions, replay,
scheduling, controls, persistence, and APIs. The only native code permitted
is one small optional stateless leaf under `native/`, selected at runtime
through an `ImportError` fallback with `use_native=false` by default, backed
by a Python reference with parity tests. The demo, tests, benchmarks, and UI
all run without a compiler. See
[docs/LANGUAGE_POLICY.md](../LANGUAGE_POLICY.md).

## Known structural limitations

- Visual hulls cannot recover hidden concavities: dents are reported
  `NOT_OBSERVABLE` by design, and the renderer documents this as a
  visual-hull limitation rather than a detection claim.
- Low-light segmentation is fragile: at light scale 0.7 every study attempt
  failed segmentation even in the simplified analytic domain.
- Calibration-board reprojection error is not independent 3D error at cell
  height; common-mode scale bias may evade consistency checks.
- All demo and study decisions observed to date are inconclusive under the
  conservative policy; no pass/fail separation has been demonstrated.
