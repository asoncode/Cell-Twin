# Virtual controls (task 06-controls)

Deterministic, simulation-only conveyor/PLC state machine, trigger/result
correlation, reject deadlines and safe hold. Implementation: `celltwin/controls.py`
(`Controller`, `Trigger`, `ControllerAction`, `Conveyor`); optional OPC UA
adapter: `controls/opcua_adapter.py`. Tests: `tests/test_controls.py`.

Run: `python3 -m unittest tests.test_controls` (86 tests, stdlib only).

## Conventions

- Times are integer nanoseconds (`_ns`) on the station monotonic clock shared
  by every component in one run. Timestamps from different runs are not
  comparable. Belt positions are millimeters (mm).
- A result is on time iff `now_ns <= deadline_ns` (inclusive) at delivery
  **and** `decided_ns <= deadline_ns`. Impossible ordering
  (`trigger_ns <= decided_ns <= now_ns` violated) never continues.
- IDs follow `docs/contracts/conventions.md`. Default budget is
  `1_000_000_000` ns (1 s, illustrative and configurable).

## Controller

`Controller` keeps the seed API (`trigger`/`result`/`expire` keyed by plain
cell IDs, identical behavior for valid inputs) and adds a run-scoped extended API:

| Method | Purpose |
|---|---|
| `trigger_event(trigger, now_ns)` | Accept an external `Trigger`, or reject it |
| `issue_trigger(run_id, cell_id, trigger_ns, budget_ns)` | Issue with a generated collision-free ID |
| `submit_result(result, now_ns)` | Correlate one result, returning an action or rejection |
| `expire(now_ns)` | Hold every overdue trigger; call each loop iteration |
| `shutdown(now_ns)` | Expire, then hold all leftovers; nothing left pending |

Decisions: `pass` + on time -> `continue`; `fail` + on time -> `reject`;
everything else -> `hold` (manual-review lane, never passed).

### Result envelope validation

`submit_result` validates the envelope before actioning anything, so an
invalid record can never `continue`:

- A present `schema_version` must match `^1\.[0-9]+$` exactly (the
  `common.schema.json` rule): any `1.x` minor is compatible, while `"1"`,
  `"1."`, `"1.0rc1"`, `"2.0"`, padded variants and an explicit `null`
  are rejected with `SCHEMA_INVALID`. Only a missing key means the flat
  legacy `ResultLike` form; explicit `null` violates the contract
  (`type: string`) and never passes. `Trigger`/`ControllerAction` readers and
  constructors accept the same `1.x` range, so compatible records load;
  newly emitted records still carry `"1.0"`.
- `reason_codes` must be present and well-typed (missing/`null` no longer
  defaults to `[]`), and non-empty for `inconclusive` per the result schema.
- A versioned record (one carrying `schema_version`) must nest
  `decided_ns` under the contract `timing_ns` block, which the result
  schema requires: a missing or null block is rejected with
  `SCHEMA_INVALID` and never falls back to the flat field. Only
  version-less records read the flat legacy field. When both are present
  the nested value wins (extra contract keys are ignored); a
  present-but-malformed block (not a dict, or missing `decided_ns`)
  never falls back to the flat field: it is rejected with
  `SCHEMA_INVALID`.

Envelope rejections leave the cell pending, so a corrected result or expiry
still decides it exactly once.

### Exactly-once terminal action

Each accepted trigger completes with exactly one `ControllerAction`.
Timeout, late or impossible results, unknown state and queue overflow all
map to `hold`. Duplicate or mismatched IDs are returned as `RejectedMessage`
records (also appended to `controller.rejected`) and never modify the
original cell:

- Reused `(run_id, trigger_id)` or `(run_id, cell_id)` -> `DUPLICATE_ID`.
- Unknown or already-completed trigger -> `UNKNOWN_ID`.
- `(trigger_id, cell_id)` mismatch -> `ID_MISMATCH`.
- Reused `(run_id, result_id)` -> `DUPLICATE_ID` (matches the results-table
  primary key); the first action is untouched.
- Malformed record -> `SCHEMA_INVALID`, cell stays pending.
- Malformed IDs (wrong charset, bad length, leading/trailing whitespace or
  newlines) and non-integer timestamps are refused before any action:
  constructors and the seed API raise, `submit_result` returns
  `SCHEMA_INVALID` with the cell left pending. ID and version patterns use
  `\A`/`\Z` anchors because Python `$` would accept a trailing newline.
- Generated trigger IDs (`trg-000001`, ...) skip every already-accepted ID,
  so mixed external/generated ingress cannot collide or overwrite a mapping.
- At a full queue (`max_pending`), the arriving trigger is accepted and
  immediately completed as `hold` / `QUEUE_OVERFLOW` instead of being
  dropped silently.

`ControllerAction.on_time` is the pure timing predicate; `result_id` is null
only for expiry/shutdown holds, which are always `hold`.

### Conveyor (virtual photo-eye and belt)

`Conveyor` states: `IDLE -> RUNNING <-> HELD -> STOPPED` (terminal).
`schedule(cell_id, trigger_ns)` queues cells; `step(now_ns)` advances belt
position (`belt_speed_mm_per_s`, frozen while held), issues due triggers in
`(trigger_ns, sequence)` order (each stamped with its scheduled trigger
time; the step time stamps any overflow action), then
expires everything overdue at `now_ns`. Issuing first means a coarse step
that jumps past a new trigger's deadline holds it in the same call instead
of leaving it pending; `step` still returns the issued triggers. Time must
never move backwards (`ValueError`). `hold(reason)` freezes motion and
issuing while deadlines keep expiring; `stop(now_ns)` shuts the controller
down so no cell is left without an action. Duplicate schedule entries are
recorded as rejections and skipped, never fatal. No wall clock, no
randomness: a repeated script yields identical actions (see
`test_deterministic_replay`).

## OPC UA adapter (optional)

`controls/opcua_adapter.py` maps each terminal action onto flat node writes
(`<prefix>.<trigger_id>.{action,cell_id,result_id,on_time,reason_codes,actioned_ns,deadline_ns}`)
through an injected transport. Every field is validated before anything is
written: unknown actions, missing or mistyped fields, malformed IDs,
a present-but-unsupported `schema_version`, and impossible
combinations (`continue`/`reject` while late or without a result, `on_time`
with `actioned_ns` past `deadline_ns`) raise and write nothing. The same
timing invariant is enforced by `ControllerAction` itself.

- `InMemoryTransport`: unit-test transport; mapping logic is covered by
  `tests/test_controls.py`.
- `AsyncUaTransport`: prototype over the third-party `asyncua` package
  (lazy import; clear error when missing). **Live-server interop is
  UNTESTED** (`INTEROP_STATUS = "untested-live-interop"`): no exchange with
  a real server or PLC has been exercised. Do not treat it as validated
  line equipment.

## Conservative defaults (recorded)

- Shutdown holds pre-deadline leftovers with `DEADLINE_EXCEEDED`: a stopped
  line can no longer meet their deadlines.
- Impossible timestamp ordering holds the cell immediately with
  `SCHEMA_INVALID` (plus `DEADLINE_EXCEEDED` when also late) instead of
  leaving it pending.
- Structural result defects (bad IDs, types, decision, codes) reject the
  message and leave the cell pending, so a corrected result or expiry still
  decides it exactly once.
- The seed API raises (`ValueError` for bad IDs/deadlines, `TypeError` for
  a bad `now`) instead of queuing malformed inputs: that path has no
  rejection channel, so raising is the only way to keep malformed data
  from reaching an action.
- `submit_result` accepts any `ResultLike` object (or equivalent dict); the
  pipeline owns the concrete `InspectionResult` type when task 07 lands.
- Version-less records stay on the flat legacy path; only records that
  carry `schema_version` are version-checked, against the strict `1.x`
  pattern, and an explicit `null` counts as carried (invalid).
  Versioned records must carry the contract `timing_ns` block: a missing
  or null block is rejected rather than resolved from the flat field.
  When both a flat `decided_ns` and `timing_ns.decided_ns` are present,
  the contract block wins; when the block itself is malformed, the
  record is rejected rather than resolved from the flat field.

## Limitations

- No physical I/O, no real PLC timing, no measured latency: all behavior is
  virtual and driven by the injected station time.
- Persistence (SQLite store, event log) belongs to task 07-platform; this
  task keeps actions and rejections in memory with `to_dict()` records.
