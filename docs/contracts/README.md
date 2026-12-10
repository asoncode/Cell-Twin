# CellTwin contracts — v1.0

These documents are the binding interface between CellTwin modules. Each producer implements
its output contract, and each consumer validates its inputs against it. When these documents
conflict with code, the documents decide until a versioned revision changes them.

Everything here describes a **simulation-only** system. The dimensions, tolerances and budgets
are illustrative defaults. They are not manufacturer specifications or validated requirements.

| Document | Content |
|---|---|
| [conventions.md](conventions.md) | Units, coordinate frames and handedness, timestamps and clocks, identifiers |
| [messages.md](messages.md) | Message and record schemas: run manifest, trigger, frame set, calibration, reconstruction, measurement, inspection result, controller action |
| [states_and_deadlines.md](states_and_deadlines.md) | Decision states, reason codes, cell lifecycle, deadline and late/missing-result semantics |
| [data_layout.md](data_layout.md) | On-disk run layout, truth isolation, SQLite schema |
| [python_interfaces.md](python_interfaces.md) | Python package/module ownership, function signatures, the optional native leaf interface |
| [schemas/](schemas/) | JSON Schema (draft 2020-12) for the JSON documents that cross module boundaries |

Design rationale, the module map and failure modes are in [../architecture/](../architecture/).

## Versioning

- Contract version: `1.0`. Every persisted JSON document and the SQLite `meta` table carry
  `"schema_version": "1.0"`.
- Format `MAJOR.MINOR`. A MINOR bump only adds optional fields; readers must ignore unknown
  fields. A MAJOR bump may rename, remove or change the meaning of fields. Readers must reject
  documents whose MAJOR version they do not support, and treat them as invalid input.
- A document with no `schema_version`, or one that is not a string, is invalid input.
  It is not assumed to be `1.0`.
- Any change to these files must update this table of changes and the `schema_version` constant.

| Version | Change |
|---|---|
| 1.0 | Initial contracts (task 01-contracts). |

## Non-negotiable rules (summary)

1. All lengths are **millimeters** (`_mm` suffix) and all durations and timestamps are integer
   **nanoseconds** (`_ns` suffix), unless a field name says otherwise.
2. World, cell, camera and board frames are **right-handed**. Camera frames use the OpenCV
   convention (+X right, +Y down, +Z forward).
3. The inference path (calibration, reconstruction, metrology, decision, controls) never reads
   `truth/`. Only evaluation code may.
4. Invalid, missing, stale, unsynchronized or non-finite inputs produce `inconclusive`, and
   `inconclusive` always produces controller action `hold`. Nothing passes silently.
5. A result counts only if it is decided at or before the cell's absolute deadline
   (`decided_ns <= deadline_ns`). Otherwise the action is `hold`.
6. Python owns every core module. C++ is allowed only as one optional, stateless leaf
   primitive under `native/`, with a Python reference implementation (see
   [python_interfaces.md](python_interfaces.md#optional-native-leaf)).
