# Python package and module contracts (v1.0)

Python 3.11+ is preferred, and 3.10 is the minimum. Core dependencies are NumPy, SciPy,
OpenCV-Python (`opencv-python-headless` is acceptable), Pillow (optional), and the
standard-library `sqlite3`. Optional: Open3D, Streamlit and Plotly (UI only), Blender
(simulation only), and asyncua (an optional, labeled-untested adapter). Every core module must
import and run without a C/C++ compiler.

## 1. Ownership rule: the producer owns the type

There is no shared, centrally owned types module in the task manifest. Each record type in
[messages.md](messages.md) is therefore defined **once, by the module that produces it**, as a
`@dataclass(frozen=True)` with `to_dict()` / `from_dict()`. Consumers import it from the
producer. Nobody duplicates or redefines it. This keeps the dependency graph acyclic and the
same direction as the task graph.

| Package / module | Owner task | Exports (minimum) | May import from |
|---|---|---|---|
| `simulation` (top-level package, `simulation/__init__.py`) | 02-synthetic-line | `generate_run(seed, out_dir, config) -> Path`; CLI `python -m simulation.generate`; `RunManifest`, `PublicRun`, `TruthAccessError` in `simulation/manifest.py` | numpy, opencv, stdlib, (bpy inside Blender only) |
| `vision.calibration` | 03-calibrate | `calibrate(run: PublicRun) -> CalibrationSet`; `CalibrationSet`, `CameraCalibration`; `load_calibration(path)`, `save_calibration(cal, path)` | `simulation.manifest` |
| `vision.reconstruction` | 04-reconstruct | `reconstruct(frames: FrameSet, cal: CalibrationSet, backgrounds: dict[str, ndarray], config) -> Reconstruction` | `vision.calibration`, `celltwin.pipeline.frames` (FrameSet only) |
| `vision.metrology` + `celltwin/metrology.py` | 05-metrology | `measure(rec: Reconstruction, cal: CalibrationSet, config) -> MeasurementResult`; existing `Decision`, `Measurement`, `inspect(...)` stay backward compatible | `vision.reconstruction`, `vision.calibration` |
| `celltwin/controls.py` + `controls` | 06-controls | `Controller` (extends the seed: `trigger`, `result`, `expire`, all on integer `_ns`); `ControllerAction`; `Trigger`; `Conveyor` (virtual photo-eye issuing triggers) | `celltwin.metrology` (Decision only) |
| `celltwin.pipeline` + `vision.runtime` | 07-platform | `Clock`, `MonotonicClock`, `VirtualClock`; `FrameSet` (`celltwin/pipeline/frames.py`); `ReplaySource`; `InspectionPipeline`; `ResultStore` (SQLite); `InspectionResult`; CLI `python -m celltwin.pipeline.run` | all of the above |
| `ui` | 08-ui | Streamlit app `ui/app.py` | `celltwin.pipeline.store` (read-only queries) |
| `benchmarks`, `native` | 10-benchmark | harness scripts; optional `native` leaf (§4) | everything, read-only |
| `benchmarks/experiments` | 11-experiments | evaluator comparing `results/` with `truth/` | everything; **only** truth reader |

Notes:
- `vision` is an **implicit namespace package**. Do not add `vision/__init__.py`, because no
  task owns it. Subpackages (`vision/calibration/__init__.py`, …) are regular packages.
- `FrameSet` is a platform type. It is a plain dataclass with no behaviour, so
  04-reconstruct, which runs before 07-platform, may need it before it exists. In that case
  reconstruction defines a structurally identical `Protocol` named `FrameSetLike` locally,
  with the fields from messages.md §3, and accepts any object that matches it. Platform's
  `FrameSet` must satisfy that protocol.
- Dependency direction: `ui → pipeline → {metrology, reconstruction, calibration, controls} → simulation.manifest`.
  Lower layers never import higher ones.
- `celltwin.metrology.inspect` and `celltwin.controls.Controller` keep their seed
  behaviour, and their tests must not be weakened. Extensions (ovality, reason codes, `_ns`
  deadlines) are additive, for example `inspect_detailed(...) -> (Decision, list[str])`.

## 2. Core signatures

```python
# simulation/manifest.py
class TruthAccessError(ValueError): ...

@dataclass(frozen=True)
class PublicRun:
    root: Path                     # <run_dir>/public, resolved absolute
    manifest: RunManifest
    @classmethod
    def open(cls, public_dir: Path) -> "PublicRun": ...   # validates schema_version & paths
    def resolve(self, rel_path: str) -> Path: ...          # raises TruthAccessError / ValueError
    def load_rgb(self, rel_path: str) -> np.ndarray: ...   # (H, W, 3) uint8 RGB

# celltwin/pipeline/clock.py
class Clock(Protocol):
    def now_ns(self) -> int: ...
class MonotonicClock:      # wraps time.monotonic_ns()
class VirtualClock:        # deterministic; advance(ns: int) / set(ns: int); never goes backwards

# celltwin/controls.py
class Controller:
    def __init__(self, clock: Clock | None = None, budget_ns: int = 1_000_000_000): ...
    def trigger(self, cell_id: str, deadline_ns: int) -> None: ...      # seed signature retained
    def result(self, cell_id: str, decision: Decision, now_ns: int) -> str: ...
    def expire(self, now_ns: int) -> list[str]: ...

# celltwin/pipeline/pipeline.py
class InspectionPipeline:
    def __init__(self, run: PublicRun, calibration: CalibrationSet, controller: Controller,
                 store: ResultStore, clock: Clock, config: PipelineConfig): ...
    def run(self, max_cells: int | None = None) -> RunSummary: ...
```

Rules for every stage function:
- **Pure with respect to inputs.** No global state and no hidden file reads. Anything a
  stage needs is passed in, and seeds are explicit.
- **Errors become data.** An expected failure (bad image, fit failure, and so on) returns a
  record with `status="failed"` and reason codes. Stages raise only for programming errors
  and for `TruthAccessError`. The pipeline catches every exception per cell and converts it
  to `inconclusive` / `INTERNAL_ERROR`, and the exception is logged with a traceback.
- **No truth parameters.** No inference signature accepts a truth path, truth object or
  simulator depth.
- Type hints on all public functions. Docstrings state units and frames, for example
  "points_mm: (N, 3) world frame".

## 3. Configuration

One TOML or JSON config per run, loaded by the pipeline CLI and stored verbatim in
`meta.config_json`. Defaults:

| Key | Default | Unit |
|---|---|---|
| `inspection_budget_ns` | 1_000_000_000 | ns |
| `sync_tolerance_ns` | 1_000_000 | ns |
| `queue_maxsize` | 8 | frame sets |
| `min_views` | 3 | cameras |
| `min_coverage` | 0.8 | fraction |
| `max_reprojection_rms_px` | 1.0 | px |
| `criteria.diameter_mm` | nominal 46.0, tol 0.15 | mm |
| `criteria.height_mm` | nominal 80.0, tol 0.15 | mm |
| `voxel_size_mm` | 0.5 | mm |
| `use_native` | false | — |

The config is validated at startup. An unknown key, a wrong type or a non-positive
tolerance or budget is a startup error (fail fast). A misconfigured line must not run.

## 4. Optional native leaf

- Location: `native/` only. The coordinator path gate already blocks native sources elsewhere.
- Shape: **one** stateless, side-effect-free numeric function over NumPy arrays. Candidate
  primitives, to be chosen by 10-benchmark **after** profiling:
  (a) batched projection of voxel centers into all silhouettes for visual-hull carving, or
  (b) batched cylinder residuals for the metrology fit.
- Contract:
  ```python
  # native/reference.py  — Python reference, always available, the ground truth for parity
  def carve_reference(points_mm: np.ndarray,          # (N, 3) float64, C-contiguous, world frame
                      P: np.ndarray,                  # (M, 3, 4) float64 projection matrices
                      masks: np.ndarray               # (M, H, W) bool
                      ) -> np.ndarray: ...            # (N,) bool occupancy
  ```
  The native version has the identical signature, dtypes and output. Selection works like this:
  ```python
  try:
      from celltwin_native import carve as _native_carve   # built only if a compiler exists
  except ImportError:
      _native_carve = None
  ```
  The core uses the native function only when `config.use_native` is true **and** the import
  succeeded. Otherwise it uses the Python implementation and logs which path ran
  (`software.native_used` in the result).
- Excluded from native code: business logic, decisions, I/O, IDs, timing, state, and
  reason codes.
- Parity tests (`tests/test_native.py`) must `skipTest` cleanly when the extension is not
  built, and must never fail the default gate because a compiler is missing.
- Parity tolerance: bit-exact for boolean outputs. For float outputs,
  `np.allclose(rtol=1e-12, atol=1e-9 mm)` unless documented otherwise.
- The primitive is a candidate only. 10-benchmark may conclude it does not help and keep it
  as a standalone benchmark.
