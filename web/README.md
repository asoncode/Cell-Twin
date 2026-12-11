# CellTwin website — immersive demo + research microsite

Three demo experiences on top of the existing Python backend, plus the
publication-style research page. No build step, no CDN, no framework:
hand-written HTML/CSS/JS plus vendored Three.js (MIT, `web/static/vendor/`)
and vendored Figtree + DM Mono latin woff2 (OFL, `web/static/fonts/`),
served by a standard-library Python server.

## Launch (single command)

```sh
python3 web/serve.py
# demo:     http://127.0.0.1:8000/demo       (default: Simulation)
# research: http://127.0.0.1:8000/research
```

Options: `--port`, `--open`, `--no-auto-demo`, `--vision-python <path>`,
`--estimator v1|v2` (default v2).
On first launch with no completed runs, the server generates one seed-7 demo run
(nominal/bulge/dent, v2 estimators at 640×480 unless `--estimator v1`)
in a fresh `artifacts/runs/web-<timestamp>/` directory (needs an interpreter with
OpenCV+SciPy; auto-detected, else the site shows honest empty states).

## Static export (GitHub Pages)

```sh
python web/export_static.py            # needs NumPy + Pillow; writes into docs/
```

Writes `docs/index.html` (this research page), `docs/demo.html`, `docs/assets/`
(the files below) and `docs/data/` (every API response the pages request, for
three recorded runs in `artifacts/runs/`, produced by the same `server.py`
functions). The exported pages carry `<html data-static>`: `api.js` then maps
each `/api/...` request to its relative `data/` file, the demo is labeled
**Prerecorded replay**, and controls that need the backend (New inspection, Run
demonstration) are hidden. All URLs are relative, so the site works under any
base path (e.g. `/Cell-Twin/`). Re-run the export after changing `web/static/`
or to publish different runs (`--runs <id> ...`; the first is the default).

## Demo experiences (`/demo`)

**Workcell (default).** Immersive Three.js workcell: conveyor with rollers and
guides, nominal-geometry cells, gantry with enclosure panels, four cameras at the
*estimated* calibration poses on bracket arms, ring light, photoelectric trigger
gate, virtual PLC cabinet with LED stack, diverter arm, quarantine spur with floor
marking, and a reject chute. Real-time replay of recorded station timestamps:
cells travel, dwell stop-and-inspect style, capture flashes fire, recorded frames
appear, stored point clouds fade in, dimension/coverage overlays draw from recorded
measurements, decision badges follow cells, and the PLC routes each cell per its
*recorded* action (hold → quarantine diverter, reject → chute, pass →
downstream conveyor).

Controls (all functional): play/pause toggle, restart, step to previous/next recorded
event, jump-to dropdown, 0.25–4× speed, timeline scrub with clickable event ticks
(decisions colored pass/fail/hold), a live narration line for the latest event,
Overview / Follow / Cam 0–3 viewpoints (cameras sit on the estimated sight-lines), click-to-select cells,
cell selector, run selector, and **New inspection** (seed, positional cell-kind
plan, voxel size, material, estimator generation — all real backend knobs; the
backend executes with a Running banner and Live badge, then the replay loads). Deep links:
`?run=&t=&view=&play=1`.

**Inspect a cell.** Focused single-cell view with a 7-stage strip (cell → captures →
masks → reconstruction → measured → uncertainty → decision), recorded RGB/mask/
overlay grid, point cloud with recorded dimension lines and k=2 uncertainty
annotations, and decision/measurements panels. Failed stages render as explicit
gaps with reason codes.

**Diagnostics.** The previous dashboard, preserved in full: runs,
cells, camera views, 3D reconstruction, calibration rig, searchable history,
decisions, measurements, conveyor/PLC timelines, and stage-latency performance.

## API (all read-only except demo execution)

| Endpoint | Source |
|---|---|
| `GET /api/runs` | run summaries from each `results/celltwin.sqlite` |
| `POST /api/runs` → `GET /api/jobs/<id>` | fresh isolated run via `web/run_custom.py` (202 + poll) |
| `GET /api/options` | valid seeds/kinds/voxels/materials (backend knobs) |
| `GET /api/runs/<id>`, `/cells`, `/cells/<cell>` | `ui.data` history, latencies, transitions |
| `GET /api/runs/<id>/image?ref=...` | `public/` PNG only (truth/ refused) |
| `GET /api/runs/<id>/mask/<cell>/<cam>`, `/overlay/...` | stored `silhouette_*` from `derived/*.npz` |
| `GET /api/runs/<id>/points/<cell>?max=` | stride preview of stored `points_mm` |
| `GET /api/runs/<id>/calibration`, `/events`, `/stats` | `derived/calibration.json`, transitions/alarms, stage quantiles |
| `GET /api/search?q=` | substring search over cell/trigger/decision/reasons |
| `GET /api/research` | checked-in study + benchmark + protocol-2.0 logs (never modified) |

## Guarantees kept

- **Real data only.** Decisions, measurements, images, point clouds, timestamps,
  and PLC actions are recorded values. Conveyor motion between recorded events is
  illustrative interpolation (labeled in the UI); cell bodies are nominal dia46×h80
  representations (labeled); measured values are shown separately as annotations.
- **Replay vs live.** Simulation replays recorded runs (Replay badge) unless the
  backend is executing (Live badge + progress), after which the replay loads.
- **Honest holds.** The diverter, quarantine spur, PLC LEDs, and badges follow
  recorded actions only. v1 runs hold everything (frozen baseline); v2 runs show
  the measured pass/fail/hold mix — both are displayed exactly as recorded.
- **Truth isolation.** The server resolves only `public/`, `derived/`, `results/`;
  refs containing `truth` or `..` are rejected (400). No endpoint reads `truth/`.
- **Run isolation.** Each web-triggered run uses a fresh `artifacts/runs/web-*`
  directory; existing directories are never reused or overwritten.
- **History preserved.** Checked-in logs, baselines, and prior checkpoints are
  read-only inputs; the Streamlit dashboard (`ui/app.py`) is untouched as fallback.

## Layout

| Path | Content |
|---|---|
| `web/serve.py` | launcher (port, auto-demo, browser) |
| `web/server.py` | stdlib `ThreadingHTTPServer` + API |
| `web/run_custom.py` | parameterized demo runs (seed/kinds/voxel/material) |
| `web/export_static.py` | static GitHub Pages export into `docs/` |
| `web/static/demo.html` | three-experience shell |
| `web/static/sim.js` | Three.js workcell + replay engine (module) |
| `web/static/inspect.js` | focused inspection tab |
| `web/static/diag.js` | preserved diagnostics dashboard |
| `web/static/api.js` | shared fetch/format helpers |
| `web/static/vendor/three.module.min.js` | vendored Three.js r160 (MIT, `LICENSE-three.txt`) |

Python remains the authoritative backend; the frontend is presentation only.
