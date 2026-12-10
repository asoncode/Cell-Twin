# Data layout, truth isolation and persistence (v1.0)

## 1. Run directory

Generated data lives under `artifacts/`, which `.gitignore` already excludes. Never commit
generated datasets. The default data root is `artifacts/runs/`, and the CLI flag `--data-root`
overrides it.

```
artifacts/runs/<run_id>/
├── public/                         # inference inputs (written by simulation, read-only afterwards)
│   ├── manifest.json               # messages.md §1, the single entry point
│   ├── calibration/<capture_id>/<camera_id>.png
│   ├── background/<camera_id>.png  # empty-scene reference frame per camera
│   └── cells/<cell_id>/<camera_id>.png
├── truth/                          # EVALUATION ONLY: never opened by inference code
│   ├── manifest.json               # seed, generator config, defect plan
│   ├── rig.json                    # true intrinsics/extrinsics
│   ├── cells/<cell_id>.json
│   └── masks/<cell_id>/<camera_id>.png   (optional)
├── derived/                        # written by the inference pipeline
│   ├── calibration.json
│   └── reconstruction/<cell_id>.npz
├── results/
│   ├── celltwin.sqlite             # §3
│   └── events.jsonl                # one JSON object per line, append-only, for debugging
└── evaluation/                     # written by evaluation/research code only
```

PNG images are 8-bit RGB with no alpha. `.npz` files hold arrays named after the
Reconstruction fields (`points_mm`, plus `silhouette_<camera_id>`). They are written with
`np.savez_compressed`, and `allow_pickle=False` is used when loading.

## 2. Truth isolation (release gate 3)

The isolation is structural, so it does not depend on reviewers noticing a leak:

1. Inference entry points accept a `PublicRun` object (see python_interfaces.md). It is
   constructed from `<run_dir>/public/manifest.json` and resolves only paths inside `public/`.
   It is **not** constructed from the run root.
2. `PublicRun.resolve(rel_path)` rejects absolute paths, `..` components, symlinks that leave
   `public/`, and any path component equal to `truth`. A rejection raises `TruthAccessError`,
   which is a subclass of `ValueError`.
3. No module under `vision/`, `celltwin/pipeline/`, `celltwin/metrology.py` or
   `celltwin/controls.py` may contain the string literal `"truth"` as a path component.
   QA adds a static test for this.
4. QA adds a dynamic test: run the pipeline after replacing `truth/` with an unreadable or
   empty directory, and assert identical inference outputs.
5. Evaluation code (`benchmarks/experiments/`) takes both a run directory and pipeline results.
   It is the only reader of `truth/`.

## 3. SQLite schema (`results/celltwin.sqlite`)

- Standard-library `sqlite3`. Set `PRAGMA journal_mode=WAL` and `PRAGMA foreign_keys=ON`.
- A single writer, the pipeline. The UI opens the database read-only
  (`file:...?mode=ro`, `uri=True`).
- JSON columns are TEXT holding JSON produced by `json.dumps(..., sort_keys=True)`.
- Every row is append-only. Corrections are new rows, never `UPDATE`s of decisions or actions.

```sql
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
-- required keys: schema_version='1.0', run_id, seed, created_utc, config_json

CREATE TABLE triggers (
  run_id TEXT NOT NULL, trigger_id TEXT NOT NULL, cell_id TEXT NOT NULL,
  trigger_ns INTEGER NOT NULL, deadline_ns INTEGER NOT NULL,
  PRIMARY KEY (run_id, trigger_id), UNIQUE (run_id, cell_id));

CREATE TABLE inspection_results (
  run_id TEXT NOT NULL, result_id TEXT NOT NULL, trigger_id TEXT NOT NULL, cell_id TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('pass','fail','inconclusive')),
  reason_codes TEXT NOT NULL,          -- JSON array
  diameter_mm REAL, height_mm REAL, ovality_mm REAL, uncertainty_mm REAL, coverage REAL,
  decided_ns INTEGER NOT NULL,
  record_json TEXT NOT NULL,           -- full InspectionResult (messages.md §7)
  PRIMARY KEY (run_id, result_id),
  FOREIGN KEY (run_id, trigger_id) REFERENCES triggers(run_id, trigger_id));

CREATE TABLE controller_actions (
  run_id TEXT NOT NULL, trigger_id TEXT NOT NULL, cell_id TEXT NOT NULL,
  result_id TEXT,                      -- NULL when produced by expiry
  action TEXT NOT NULL CHECK (action IN ('continue','reject','hold')),
  on_time INTEGER NOT NULL CHECK (on_time IN (0,1)),
  reason_codes TEXT NOT NULL, actioned_ns INTEGER NOT NULL,
  PRIMARY KEY (run_id, trigger_id),    -- enforces exactly one terminal action per trigger
  FOREIGN KEY (run_id, trigger_id) REFERENCES triggers(run_id, trigger_id));

CREATE TABLE state_transitions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL, cell_id TEXT NOT NULL, trigger_id TEXT,
  from_state TEXT, to_state TEXT NOT NULL,
  at_ns INTEGER NOT NULL, at_utc TEXT NOT NULL, reason_codes TEXT NOT NULL);

CREATE TABLE rejected_messages (       -- duplicates, unknown IDs, late results, schema errors
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL, kind TEXT NOT NULL, payload_json TEXT NOT NULL,
  reason_codes TEXT NOT NULL, at_ns INTEGER NOT NULL);
```

Measurement columns are `NULL` when they were not computed (never NaN). The full measurement
is always inside `record_json`. Input references (image paths, calibration file, software
version) are inside `record_json.inputs` and `record_json.software`.
