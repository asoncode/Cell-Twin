# Architecture decision record (v1.0)

These are conservative defaults chosen under the delegated authority in AGENTS.md. Each one
can be changed by a versioned contract revision.

| # | Decision | Rationale | Alternatives not chosen |
|---|---|---|---|
| D1 | Right-handed world frame: Z up, X = conveyor travel, origin on the belt at the station center | Matches gravity and travel intuitively, and the belt is `z = 0` | Y-up (Blender/graphics) creates confusion with metrology heights |
| D2 | Camera frames use OpenCV convention. Blender conversion is isolated in simulation | OpenCV-Python is the calibration and reconstruction toolkit | Carrying Blender conventions downstream |
| D3 | Lengths in mm (float64), times in integer ns | Avoids float time drift and unit mixing. The spec requires explicit mm | Seconds as float; meters |
| D4 | Deadlines are absolute on one injected monotonic `Clock`, and on time means `now <= deadline` | Deterministic tests via `VirtualClock`. Consistent with the seed controller (`now > deadline` → hold) | Wall-clock deadlines (not monotonic); relative budgets checked ad hoc |
| D5 | `inconclusive` → `hold`. Late or missing → `hold`. Exactly one action per trigger | Safety invariant from the spec: never silent pass | Retrying inspection after deadline |
| D6 | Validity checks run before tolerance checks. A confirmed out-of-tolerance criterion is `fail` even if another is indeterminate | No `fail` claims from invalid data, and no `pass` from partial data | — |
| D7 | `uncertainty_mm` is expanded uncertainty with k = 2 | A common metrology convention, stated explicitly so it can be discussed | Standard uncertainty (k = 1) |
| D8 | Truth isolation is structural (`PublicRun` resolves only inside `public/`) plus static and dynamic QA tests | Release gate 3 should not rely on review alone | Convention only |
| D9 | Silhouettes come from RGB plus a public empty-scene background, not simulator masks | Simulator masks are perfect segmentation, effectively truth | Publishing masks |
| D10 | The world frame is anchored by one public board fixture pose (reference capture) | Calibration needs a defined world origin. A surveyed fixture is realistic and not hidden truth | Using `truth/rig.json` to align |
| D11 | Producer module owns each record type. `vision` is a namespace package | The task manifest gives no task a shared types module, and this keeps ownership and imports acyclic | A central `celltwin/contracts.py` (would need a manifest change; see note) |
| D12 | One producer thread, one worker thread, a bounded `queue.Queue`, single SQLite writer | Simplest design that still exercises backpressure, and easy for the owner to explain | asyncio, multiprocessing, message brokers |
| D13 | Queue overflow is non-blocking and produces a recorded `QUEUE_OVERFLOW` → `hold` | Bounded latency, and no silent drops | Blocking producer; dropping frames |
| D14 | No HTTP API in the MVP. The UI reads SQLite read-only | Fewer moving parts, and Streamlit is Python | FastAPI service (possible later as a thin read-only layer) |
| D15 | Generated data lives under `artifacts/runs/` (already git-ignored) | No generated datasets in Git | `data/` (not ignored, and `.gitignore` is outside this task's paths) |
| D16 | Native leaf candidate: voxel-to-silhouette projection or cylinder residuals, chosen after profiling, opt-in only | A stateless numeric hot loop with an easy Python reference and parity tests | Native reconstruction or metrology modules |
| D17 | Defaults: budget 1 s, sync tolerance 1 ms, queue 8, min views 3, min coverage 0.8, voxel 0.5 mm, RMS limit 1 px | Illustrative and configurable. None is a measured or validated requirement | — |

## Notes for the orchestrator

- Choosing D11 avoids a manifest change. If the owner prefers a central types module, add
  `celltwin/contracts.py` to a future task's paths. Producers would then re-export from it,
  and no consumer would need to change.
- A 0.5 mm voxel cannot resolve ±0.15 mm on its own. Metrology must fit continuous geometry
  (for example sub-pixel silhouette edges back-projected to tangent lines or planes, or a
  cylinder fit over many hull boundary samples) and report the resulting uncertainty
  honestly. If the uncertainty exceeds the tolerance, the expected outcome is `inconclusive`,
  which is correct behaviour rather than a bug to hide.
