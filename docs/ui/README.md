# Operator dashboard (task 08-ui)

A restrained, Python-first operator UI over actual replay/inspection data.
Simulation-only: it monitors a virtual line, not production equipment.

## Start

Prerequisites: Python 3.10+, NumPy, Streamlit, Plotly, and Pillow or
OpenCV-Python for PNG decoding (the same codecs as `PublicRun.load_rgb`).

1. Produce a pipeline run (fresh output directory per invocation):

```sh
python -m celltwin.pipeline.run --demo --data-root artifacts/runs/platform-demo --config docs/platform/demo.json
```

The `--config docs/platform/demo.json` selects the documented demo settings
(10 s inspection budget, 1 mm voxels); without it the stricter runtime
defaults (1 s budget, 0.5 mm voxels) apply. See
[docs/platform/README.md](../platform/README.md).

2. From the repository root, launch the dashboard and open the printed
local URL in a browser:

```sh
streamlit run ui/app.py
```

`python -m streamlit run ui/app.py` works too. Either way the app inserts
the repository root on `sys.path` at startup, so the bare `streamlit`
console script — which otherwise exposes only the script's own directory
— resolves the `ui`, `celltwin` and `simulation` packages. Run from the
repository root so the default run directory below resolves.

The sidebar defaults to `artifacts/runs/platform-demo`; point it at any run
directory holding `results/celltwin.sqlite`. Press **Refresh** after the
pipeline writes more cells.

## Test

```sh
python -m unittest discover -s tests -p test_ui.py -v
```

The suite builds throwaway SQLite databases through the real `ResultStore`
writer, so it exercises the same schema the pipeline writes. It covers
history joins, alarms, read-only access, empty databases, rejection-only
runs, invalid timestamp ordering, missing files, invalid limits, NPZ
previews and every Plotly builder including empty input.
The `LaunchTests` class additionally executes `ui/app.py` headlessly: once
under emulated `streamlit`-console-script path conditions (proving the
documented launch resolves its imports from a clean environment), and once
via Streamlit's `AppTest` harness against a real database (proving the app
renders without a server). No browser or demo run is needed; the `AppTest`
cases skip when Streamlit is not installed.

## Data sources (all real, all read-only)

| Panel | Source |
|---|---|
| Status banner, overview, history | `results/celltwin.sqlite` via read-only queries (`mode=ro` + `PRAGMA query_only=ON`) |
| Camera views | `public/` frames through `PublicRun.load_rgb`, addressed by each record's stored `inputs.image_refs` |
| Geometry | `derived/calibration.json` and `derived/reconstruction/<cell_id>.npz` (`points_mm`, `allow_pickle=False`) |
| Alarms | Stored decisions, actions, reason codes and `rejected_messages` rows — derived, never invented |

The UI never shares the pipeline's writer connection, never writes to the
database, and never opens `truth/`. Nominal values, tolerances and coverage
thresholds are read from each record's stored `criteria`/`min_coverage`, not
hardcoded: the illustrative ±0.15 mm defaults appear only when the stored
config put them there.

## Empty and error states

- Missing database: an error naming the path plus the exact demo command.
- Zero records: guidance to run the pipeline, then Refresh. The dashboard
  still renders all tabs: per-cell panels show explicit empty states while
  the Alarms tab surfaces any stored rejections, so rejection-only runs
  never hide their alarms.
- Cell that never reached a stage: "not recorded" labels and info boxes naming
  the stored reason codes — never zeros or guessed values.
- Missing NPZ / calibration / public frames: per-panel notices; the rest of
  the dashboard keeps working.
- Charts with no plottable points render a labeled "no data" figure.

## Timing states

- Stored stage stamps are expected in `trigger <= acquired <= reconstructed
  <= measured <= decided <= actioned` order with `trigger <= deadline`
  (see `ui.data.timing_order_violation`). Null stamps are stages that did
  not run, not violations.
- When stored stamps are out of order, the dashboard reports `INVALID_TIMING`
  (error) with the first violation named, and the deadline margin reads
  "invalid timestamp order — deadline comparison not meaningful". Invalid
  ordering is never reported as `LATE_ACTION` or a missed deadline.
- A stage whose end stamp precedes its start stamp shows as "not recorded"
  (never a negative duration); latency charts leave a gap for it.

## Limitations (no pretend production numbers)

- Replay timestamps come from the run's station clock (real or virtual); the
  demo's relaxed 10 s budget, 1 mm voxels and 320×240 images (per
  `docs/platform/demo.json` and the `--demo` scene generator) are
  demonstration settings, not throughput claims. Latency charts show stored
  stage stamps only.
- The 3D view downsamples stored `points_mm` to 5000 points by deterministic
  stride for browser performance; the count shown is the count drawn.
- Exposure offsets in the camera panel are scheduled manifest offsets
  (`exposure_offset_ns`), not measured station times; the panel says so.
- Alarms reflect persisted history, not live PLC interlocks. There is no
  real conveyor, camera, or controller behind this UI.
