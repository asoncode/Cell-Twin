# Simulation (task 02-synthetic-line)

Deterministic multi-camera synthetic runs for the CellTwin inspection line.
The default generator is a documented NumPy analytic renderer
(`simulation/`); a headless Blender path (`simulation/blender_generate.py`)
builds the same layout but its rendering validation is **pending** (see
`blender.md`).

## Quick start

```bash
# One deterministic demo run (analytic renderer, no Blender needed)
python -m simulation.generate --seed 7 --out-dir artifacts/runs/run-7-demo

# Smaller/faster, with unflagged fault injection
python -m simulation.generate --seed 7 --out-dir /tmp/run-7 --image-size 160 120 \
    --captures 2 --kinds nominal dent --faults

# Blender path (needs Blender; validation pending)
blender --background --python simulation/blender_generate.py -- \
    --seed 7 --out-dir artifacts/runs/run-7-blender --label blender
```

Run the tests with `python -m pytest tests/test_simulation.py -q` (or
`python -m unittest tests.test_simulation`).

## Layout of a run

```
<run_dir>/
├── public/                         # inference inputs (read via PublicRun)
│   ├── manifest.json               # the single entry point (messages.md §1)
│   ├── background/<cam>.png        # empty-scene reference frame per camera
│   ├── calibration/<cap>/<cam>.png # checkerboard captures
│   └── cells/<cell>/<cam>.png      # part observations
└── truth/                          # EVALUATION ONLY, never read by inference
    ├── manifest.json               # seed, config, appearance, render_ms, defect plan
    ├── rig.json                    # true intrinsics/extrinsics
    ├── cells/<cell>.json           # true pose, dimensions, defects
    └── masks/<cell>/<cam>.png     # simulator silhouettes (segmentation eval)
```

`public/manifest.json` conforms to
`docs/contracts/schemas/run_manifest.schema.json`. All lengths are mm, all
times integer ns, all paths POSIX relative to `public/`.

## What is generated

* **Rig:** 4 pinhole RGB cameras (`cam0..cam3`) on a 380 mm circle at 320 mm
  height, looking at (0, 0, 35) mm; OpenCV convention (+X right, +Y down,
  +Z forward). Focal length defaults to `2.2 * width` so the field of view is
  resolution-independent; principal point `((w-1)/2, (h-1)/2)`; zero
  distortion. True poses live only in `truth/rig.json`.
* **Board:** 9×6 inner corners, 10 mm squares. The first capture is the
  surveyed reference: the board lies flat on the belt, printed side up, with
  `T_world_from_board = {R: diag(1,-1,-1), t: [-40, 25, 0]}` — the only public
  pose. Later captures raise (55–85 mm) and tilt the board for viewpoint
  variety; every inner corner stays inside all four views (asserted by tests).
* **Parts:** nominal 46 mm × 80 mm cylinders; the default plan renders one
  nominal cell plus diameter (+0.30), height (−0.25), ovality (0.20), bulge
  and dent cells in seeded-shuffled order, so cell position never reveals the
  defect label (an explicit `--kinds` list stays positional for debugging).
  Poses carry small seeded jitter (±0.4 mm, ±2° yaw) as truth. Outward bulges
  expand the rendered silhouette (grazing-ray intersection); inward dents do
  not, which is the expected visual-hull limitation, not a renderer gap.
  Surface scratches are out of scope (spec: optional, separate from geometry).
* **Faults (opt-in):** `--faults` drops `cam3` from the last cell and skews
  one exposure by 5 ms (> 1 ms sync tolerance). The manifest does not flag
  them; the pipeline must detect `MISSING_VIEW` / `SYNC_VIOLATION` itself.
* **Appearance variation:** run-level `material` (standard/light/dark albedo),
  seeded per-cell brightness jitter (±4) and seeded light intensity
  [0.95, 1.05]. All recorded in `truth/manifest.json`.

## Determinism

A seed fixes geometry, poses and appearance. Rendering itself consumes no RNG:
re-running with the same seed and `--created-utc` reproduces every file
byte-for-byte (asserted by `test_deterministic_bytes`). Rendering time is
measured separately into `truth/manifest.json: render_ms` and is excluded
from that comparison.

## Conventions handled at this boundary

* Blender meters → mm (`mm = m * 1000.0`) and Blender cameras → OpenCV
  (`R_world_from_cv = R_world_from_blender @ diag(1,-1,-1)`); see `rig.py`.
* Key light: world-frame direction at 55° elevation, 20° azimuth from +X
  toward +Y (`LIGHT_DIR_WORLD`), shared by both renderers.
* Simulation writes relative times (`t_offset_ns`); replay converts them to
  station time. No other module handles Blender conventions.

## Module map

| Module | Owns |
|---|---|
| `simulation/__init__.py` | `generate_run`, `RunManifest`, `PublicRun`, `TruthAccessError` |
| `simulation/manifest.py` | Manifest validation, truth-isolating `PublicRun` reader |
| `simulation/rig.py` | Rig, board poses, Blender conversion, light direction |
| `simulation/parts.py` | Part geometry, defect plan, surface function |
| `simulation/renderer.py` | Analytic ray-casting renderer |
| `simulation/generate.py` | `generate_run` + `python -m simulation.generate` CLI |
| `simulation/blender_generate.py` | Headless Blender generator (validation pending) |

## Limitations (no unsupported claims)

* The analytic renderer is illustrative shading, not a material/light transport
  model; it is a stand-in for camera observations, not a photorealism claim.
* Blender output has never been rendered in this environment; see `blender.md`.
* No performance numbers are claimed; `render_ms` in each truth manifest is the
  only timing source, measured per run on the generating machine.
