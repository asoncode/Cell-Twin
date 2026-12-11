# Python inspection runtime

`celltwin.pipeline` connects public RGB replay, estimated calibration, silhouette
reconstruction, metrology, conservative decisions, virtual controls and SQLite.
`vision.runtime` re-exports the runtime entry points. No custom native extension,
compiler, physical camera or PLC is required. All dimensions are in **mm**;
geometry uses the right-handed world frame (X conveyor travel, Z up). All station
timestamps are integer **ns** on one injected clock.

## Run a small end-to-end demo

Use Python 3.10+ with NumPy, SciPy and OpenCV-Python (headless is sufficient).
Pillow is an alternative PNG codec, but calibration estimation requires OpenCV.
Validation used an interpreter with those dependencies installed
(`pip install -r requirements.txt`); substitute your own equivalent
interpreter.

```sh
python -m celltwin.pipeline.run --demo --data-root artifacts/runs/platform-demo --config docs/platform/demo.json
```

Choose a fresh output directory for each invocation. The command generates a
seed-7 analytic scene with nominal, bulged and dented cells, estimates calibration
from RGB checkerboards, and inspects the public observations. The demo uses
320×240 images, 2 s trigger spacing, a 1 mm reconstruction grid and an explicit
10 s inspection budget in `demo.json`. This relaxed budget is for demonstration,
not a measured throughput guarantee. General runtime defaults remain 0.5 mm
voxels and a 1 s budget, as specified in the contracts. The larger 640×480 scene
tested here produced `RECONSTRUCTION_FAILED` with the current fixed search
volume; the demo retains the working 320×240 setup without changing vision code.

The verified demo completed three inspections and three holds: the nominal and
dent cases reached metrology with `UNCERTAIN`; the bulge case returned
`SEGMENTATION_FAILED`. Holds are expected safe outputs, never passes. Silhouettes
cannot measure hidden dents, and this simulation provides no physical accuracy
validation or manufacturer tolerances. Rendering and calibration occur before
the inspection clock starts; the per-cell timestamps do not include them.

Replay an existing public run, optionally using saved estimated calibration:

```sh
python -m celltwin.pipeline.run --public artifacts/runs/my-run/public --calibration artifacts/runs/my-run/derived/calibration.json --max-cells 3
```

If `--calibration` is omitted, calibration is estimated from the public targets.
Missing/failed calibration, poor reprojection quality, bad configuration,
duplicate IDs and invalid backgrounds fail before acquisition starts. Unknown
config keys, bad types and nonpositive tolerances/budgets are errors. The supplied
config object is preserved in `meta.config_json`; defaults merged with it are
stored separately in `meta.effective_config_json`.

## Scheduling, overload and shutdown

One producer thread decodes RGB through `PublicRun.load_rgb`; one worker thread
owns the controller and every SQLite write. The FIFO is `Queue(maxsize=8)` by
default. The producer first uses `put_nowait`. On a full queue it releases the
current frame arrays and waits to enqueue a small `QUEUE_OVERFLOW` record in that
same bounded FIFO. There is no unbounded overflow queue. At most eight queued
RGB sets, one worker set and one producer set are retained with default settings.
This is backpressure: later scheduled triggers may be acquired late. Their
original timestamps and absolute deadlines are retained, so delays never extend
an inspection budget. An overflow always produces an inconclusive result and a
hold, including when its deadline has also elapsed.

Replay constructs versioned controls `Trigger` records with stable sequential
IDs. The worker registers each trigger when dequeuing its observation, preserving
the original scheduled firing time. Queued triggers are therefore not live PLC
notifications; this is a virtual replay runtime. Expiry runs on worker iterations
and between stages. Queued expired cells skip vision and receive holds when
drained. Cancellation is cooperative: a running NumPy/OpenCV stage returns before
expiry/shutdown is recorded. This runtime makes no hard real-time guarantee.

`pipeline.stop()` interrupts scheduling waits, stops further acquisition and
drains already emitted records to holds (`DEADLINE_EXCEEDED` for cancellation).
Ctrl-C requests that same drain, joins both threads and then propagates the
interrupt. A SQLite/event-mirror failure is fatal and is surfaced to the caller; it is
never reported as a successful inspection. Per-cell vision exceptions are logged
with tracebacks and become `INTERNAL_ERROR` inconclusive results; subsequent
cells continue. Instances are single-use; databases are created exclusively and
existing records are never overwritten or resumed.

`MonotonicClock` uses `time.monotonic_ns()`. `VirtualClock` is a thread-safe manual
clock for tests; replay advances it to scheduled triggers without wall sleeping.
It does not simulate CPU stage durations automatically. Advancing it while work
is queued can expire earlier cells. Replay timestamps are reproducible with a
fixed virtual schedule; real clock timings and sampled queue occupancy naturally
vary with the host scheduler.

## Persistence and UI access

Use `ResultStore(<output-run>/results/celltwin.sqlite)`. The worker saves estimated
calibration to `<output-run>/derived/calibration.json` and successful
reconstructions to `derived/reconstruction/<cell_id>.npz`. Only public-relative
image references enter result records; no evaluation input enters inference.
Record IDs returned by each vision stage must match the trigger; mismatches hold.
The controller validates the versioned result envelope and enforces inclusive
deadlines and exactly one terminal action per accepted trigger.

The database follows `docs/contracts/data_layout.md`: WAL, foreign keys,
append-only triggers, complete inspection records, actions, state transitions
and rejected messages. Decision and terminal action are committed together.
An expired trigger goes directly from its last stage to `ACTIONED`; its aborted
inspection record is retained with timing for stages that ran. Normal results
include `DECIDED` before `ACTIONED`. `events.jsonl` mirrors terminal commits for
debugging; SQLite is authoritative if an interruption prevents the mirror write.
Uncomputed measurements/timestamps are null; JSON serialization rejects NaN.
`software.native_used` is false: runtime uses the available Python/NumPy path.

The UI can read complete recent records without a writer connection:

```python
from celltwin.pipeline.store import ResultStore
records = ResultStore.read_results("artifacts/runs/platform-demo/results/celltwin.sqlite", limit=100)
```

Each record includes `measurement`, `inputs`, `timing_ns`, criteria, decision and
reason codes. Join `controller_actions` on `(run_id, trigger_id)` for action
details, or use an independent SQLite `mode=ro` connection. Source image paths
are relative to the input public run. The saved calibration reference is relative
to the output run. SQLite writer connections must never be shared with the UI.

## Verification

```sh
python -m unittest discover -s tests -p test_pipeline.py -v
python -m unittest discover -s tests -v
```

Tests cover ID correlation, stage timestamps, SQLite traceability, duplicate
IDs, invalid configuration, corrupt/missing/skewed frames, wrong image sizes,
exceptions followed by recovery, inclusive deadlines, cancellation, bounded
overload, overwrite refusal and a real vision replay with evaluation files
removed. The real calibration test skips explicitly when OpenCV is unavailable;
the remaining runtime tests use labeled stage fixtures, not accuracy claims.
Validation environment: Python 3.14.4, NumPy 2.5.5, OpenCV 5.1.0 and SQLite 3.50.4.
Blender and physical equipment are not used or validated by this task.
