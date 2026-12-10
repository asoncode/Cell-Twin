"""Read-only data access for the operator dashboard.

Every function opens SQLite with ``mode=ro`` plus ``PRAGMA query_only=ON``,
so the dashboard can run while the pipeline writes. The dashboard never
shares the pipeline writer connection and never opens ``truth/``.

Errors become :class:`DatabaseError` with operator-friendly guidance.
Missing derived files return ``(None, reason)`` instead of raising, so the
app can show an honest empty state rather than crashing.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from celltwin.pipeline.store import ResultStore


class DatabaseError(Exception):
    """The results database is missing, unreadable, or not a CellTwin database."""


#: Demo invocation matching the documented demo settings (10 s inspection
#: budget, 1 mm voxels, 320x240 images). The ``--config`` flag is required:
#: without it the stricter runtime defaults (1 s budget, 0.5 mm voxels)
#: apply. Docs and UI messages must quote this constant, not a retyped copy.
DEMO_COMMAND = (
    "python -m celltwin.pipeline.run --demo "
    "--data-root artifacts/runs/platform-demo "
    "--config docs/platform/demo.json"
)


def _check_limit(limit: int) -> None:
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer")


@contextlib.contextmanager
def _readonly(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Yield a read-only SQLite connection, or raise DatabaseError."""
    path = Path(db_path)
    if not path.is_file():
        raise DatabaseError(
            f"No results database at {path}. Run the pipeline first, e.g. {DEMO_COMMAND}"
        )
    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Could not open {path} read-only: {exc}") from exc
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        yield connection
    except DatabaseError:
        raise
    except sqlite3.Error as exc:
        raise DatabaseError(f"Could not read {path}: {exc}") from exc
    finally:
        connection.close()


def read_meta(db_path: str | Path) -> dict[str, str]:
    """Return the ``meta`` key/value table (may be empty for foreign databases)."""
    with _readonly(db_path) as connection:
        try:
            rows = connection.execute("SELECT key, value FROM meta").fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"{db_path} has no CellTwin meta table: {exc}"
            ) from exc
    return {row["key"]: row["value"] for row in rows}


def read_results(db_path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
    """Return recent full inspection records, newest first.

    Delegates to :meth:`ResultStore.read_results` (read-only) and wraps
    access failures in :class:`DatabaseError`.
    """
    _check_limit(limit)
    path = Path(db_path)
    if not path.is_file():
        raise DatabaseError(
            f"No results database at {path}. Run the pipeline first, e.g. {DEMO_COMMAND}"
        )
    try:
        return ResultStore.read_results(path, limit=limit)
    except ValueError:
        raise
    except (sqlite3.Error, OSError) as exc:
        raise DatabaseError(f"Could not read results from {path}: {exc}") from exc


def _action_from_row(row: sqlite3.Row) -> dict[str, Any]:
    """Map one ``controller_actions`` row to a plain dict."""
    return {
        "run_id": row["run_id"],
        "trigger_id": row["trigger_id"],
        "cell_id": row["cell_id"],
        "result_id": row["result_id"],
        "action": row["action"],
        "on_time": bool(row["on_time"]),
        "reason_codes": json.loads(row["reason_codes"]),
        "actioned_ns": row["actioned_ns"],
    }


def read_actions(db_path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
    """Return recent controller actions, newest first."""
    _check_limit(limit)
    with _readonly(db_path) as connection:
        rows = connection.execute(
            "SELECT run_id, trigger_id, cell_id, result_id, action, on_time,"
            " reason_codes, actioned_ns FROM controller_actions"
            " ORDER BY actioned_ns DESC, trigger_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_action_from_row(row) for row in rows]


def read_history(db_path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
    """Join recent results with their terminal action, newest first.

    Each entry is ``{"result": <record>, "action": <action or None>}``.
    Actions are fetched by the exact ``(run_id, trigger_id)`` keys on the
    results page — never by a parallel newest-N query, whose different
    ordering (``actioned_ns`` vs ``decided_ns``) could omit a stored action.
    A missing action means the trigger has no terminal action row yet; the
    app must show that explicitly instead of guessing one.
    """
    _check_limit(limit)
    results = read_results(db_path, limit=limit)
    keys = {
        (record.get("run_id"), record.get("trigger_id")) for record in results
    }
    keys = {
        (run_id, trigger_id)
        for run_id, trigger_id in keys
        if isinstance(run_id, str) and isinstance(trigger_id, str)
    }
    actions: dict[tuple[str, str], dict[str, Any]] = {}
    if keys:
        by_run: dict[str, list[str]] = {}
        for run_id, trigger_id in keys:
            by_run.setdefault(run_id, []).append(trigger_id)
        with _readonly(db_path) as connection:
            for run_id, trigger_ids in by_run.items():
                placeholders = ",".join("?" * len(trigger_ids))
                rows = connection.execute(
                    "SELECT run_id, trigger_id, cell_id, result_id, action,"
                    " on_time, reason_codes, actioned_ns FROM controller_actions"
                    " WHERE run_id = ? AND trigger_id IN (" + placeholders + ")",
                    (run_id, *trigger_ids),
                ).fetchall()
                for row in rows:
                    action = _action_from_row(row)
                    actions[(action["run_id"], action["trigger_id"])] = action
    return [
        {
            "result": record,
            "action": actions.get((record.get("run_id"), record.get("trigger_id"))),
        }
        for record in results
    ]


def read_transitions(
    db_path: str | Path, cell_id: str | None = None, limit: int = 200
) -> list[dict[str, Any]]:
    """Return lifecycle transitions, oldest first (optionally for one cell)."""
    _check_limit(limit)
    with _readonly(db_path) as connection:
        if cell_id is None:
            rows = connection.execute(
                "SELECT run_id, cell_id, trigger_id, from_state, to_state, at_ns,"
                " at_utc, reason_codes FROM state_transitions"
                " ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT run_id, cell_id, trigger_id, from_state, to_state, at_ns,"
                " at_utc, reason_codes FROM state_transitions WHERE cell_id = ?"
                " ORDER BY id ASC LIMIT ?",
                (cell_id, limit),
            ).fetchall()
    return [
        {
            "run_id": row["run_id"],
            "cell_id": row["cell_id"],
            "trigger_id": row["trigger_id"],
            "from_state": row["from_state"],
            "to_state": row["to_state"],
            "at_ns": row["at_ns"],
            "at_utc": row["at_utc"],
            "reason_codes": json.loads(row["reason_codes"]),
        }
        for row in rows
    ]


def read_rejections(db_path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
    """Return rejected messages (duplicates, unknown IDs, schema errors)."""
    _check_limit(limit)
    with _readonly(db_path) as connection:
        rows = connection.execute(
            "SELECT run_id, kind, payload_json, reason_codes, at_ns"
            " FROM rejected_messages ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "run_id": row["run_id"],
            "kind": row["kind"],
            "payload": json.loads(row["payload_json"]),
            "reason_codes": json.loads(row["reason_codes"]),
            "at_ns": row["at_ns"],
        }
        for row in rows
    ]


def collect_alarms(db_path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
    """Derive operator alarms from stored records only — nothing is invented.

    Sources: ``fail`` decisions (error), ``inconclusive`` decisions
    (warning), invalid timestamp ordering (error, never reported as late),
    late actions (error, only when ordering is plausible), queue overflows
    (warning) and rejected messages (warning). Rejection-only runs (no
    inspection results) still surface their rejection alarms. Newest first,
    capped at ``limit``.
    """
    _check_limit(limit)
    alarms: list[dict[str, Any]] = []
    for entry in read_history(db_path, limit=limit):
        record = entry["result"]
        action = entry["action"]
        timing = record.get("timing_ns") or {}
        decided_ns = timing.get("decided_ns")
        codes = list(record.get("reason_codes") or [])
        cell_id = record.get("cell_id")
        trigger_id = record.get("trigger_id")
        if record.get("decision") == "fail":
            alarms.append(
                {
                    "severity": "error",
                    "cell_id": cell_id,
                    "trigger_id": trigger_id,
                    "code": "FAIL",
                    "detail": f"Out of tolerance ({', '.join(codes) or 'no reason code'}).",
                    "at_ns": decided_ns,
                }
            )
        elif record.get("decision") == "inconclusive":
            alarms.append(
                {
                    "severity": "warning",
                    "cell_id": cell_id,
                    "trigger_id": trigger_id,
                    "code": codes[0] if codes else "INCONCLUSIVE",
                    "detail": f"Inconclusive: {', '.join(codes) or 'no reason code'}.",
                    "at_ns": decided_ns,
                }
            )
        violation = timing_order_violation(record, action)
        if violation is not None:
            # Invalid stored ordering: the deadline comparison is not
            # meaningful, so never report this as a missed deadline.
            alarms.append(
                {
                    "severity": "error",
                    "cell_id": cell_id,
                    "trigger_id": trigger_id,
                    "code": "INVALID_TIMING",
                    "detail": (
                        f"Invalid timestamp order ({violation}); "
                        "deadline comparison not meaningful."
                    ),
                    "at_ns": decided_ns,
                }
            )
        elif action is not None and not action["on_time"]:
            alarms.append(
                {
                    "severity": "error",
                    "cell_id": cell_id,
                    "trigger_id": trigger_id,
                    "code": "LATE_ACTION",
                    "detail": "Result decided or delivered past its deadline; part held.",
                    "at_ns": action["actioned_ns"],
                }
            )
        action_codes = list((action or {}).get("reason_codes") or [])
        if "QUEUE_OVERFLOW" in action_codes and "QUEUE_OVERFLOW" not in codes:
            alarms.append(
                {
                    "severity": "warning",
                    "cell_id": cell_id,
                    "trigger_id": trigger_id,
                    "code": "QUEUE_OVERFLOW",
                    "detail": "Bounded queue was full; part held with no vision result.",
                    "at_ns": action["actioned_ns"] if action else decided_ns,
                }
            )
    for rejected in read_rejections(db_path, limit=limit):
        alarms.append(
            {
                "severity": "warning",
                "cell_id": (rejected["payload"] or {}).get("cell_id"),
                "trigger_id": (rejected["payload"] or {}).get("trigger_id"),
                "code": rejected["reason_codes"][0] if rejected["reason_codes"] else "REJECTED",
                "detail": f"{rejected['kind']} rejected: "
                f"{', '.join(rejected['reason_codes'])}.",
                "at_ns": rejected["at_ns"],
            }
        )
    alarms.sort(key=lambda alarm: -(alarm["at_ns"] or 0))
    return alarms[:limit]


def load_points_preview(
    npz_path: str | Path, max_points: int = 5000
) -> tuple[np.ndarray | None, str | None]:
    """Load ``points_mm`` from a derived reconstruction ``.npz``.

    Returns ``(points, None)`` on success with at most ``max_points`` rows
    (deterministic stride downsampling), or ``(None, reason)`` when the file
    is missing or unreadable. Pickle loading stays disabled.
    """
    if type(max_points) is not int or max_points <= 0:
        raise ValueError("max_points must be a positive integer")
    path = Path(npz_path)
    if not path.is_file():
        return None, f"No reconstruction file at {path} (stage did not reach reconstruction)."
    try:
        with np.load(path, allow_pickle=False) as data:
            if "points_mm" not in data:
                return None, f"{path} has no points_mm array."
            points = np.asarray(data["points_mm"], dtype=np.float64)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        return None, f"Could not read {path}: {exc}"
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        return None, f"{path} holds invalid points_mm (shape {points.shape})."
    if len(points) > max_points:
        stride = -(-len(points) // max_points)  # ceil division, stride >= 1
        points = points[::stride]
    return np.ascontiguousarray(points), None


def summarize_points(points: np.ndarray | None) -> dict[str, Any] | None:
    """Return count and world-frame bounding box in mm, or None when empty."""
    if points is None or len(points) == 0:
        return None
    lo = points.min(axis=0).tolist()
    hi = points.max(axis=0).tolist()
    return {
        "n_points": int(len(points)),
        "min_mm": [float(v) for v in lo],
        "max_mm": [float(v) for v in hi],
        "extent_mm": [float(h - low) for h, low in zip(hi, lo)],
    }


def _is_int_ns(value: Any) -> bool:
    """Return True for genuine integer-ns stamps (bool excluded)."""
    return isinstance(value, int) and not isinstance(value, bool)


#: Stored stage stamps in expected monotonic order.
STAGE_ORDER = (
    "trigger_ns",
    "acquired_ns",
    "reconstructed_ns",
    "measured_ns",
    "decided_ns",
)


def timing_order_violation(
    record: dict[str, Any], action: dict[str, Any] | None = None
) -> str | None:
    """Return the first timestamp-ordering violation, or None when plausible.

    Checks the stored ``timing_ns`` stage stamps in :data:`STAGE_ORDER`
    (null stamps are skipped as stages that did not run), then
    ``decided_ns <= actioned_ns`` when both are recorded, and finally
    ``trigger_ns <= deadline_ns``. A non-integer present stamp (including
    bool) is also a violation. Any violation means a deadline comparison
    is not meaningful: callers must report invalid timing, never lateness.
    """
    timing = record.get("timing_ns") or {}
    if not isinstance(timing, dict):
        return "timing_ns is not an object"
    previous_key: str | None = None
    previous_value: int | None = None
    for key in STAGE_ORDER:
        if key not in timing or timing.get(key) is None:
            continue
        value = timing.get(key)
        if not _is_int_ns(value):
            return f"{key} is not an integer ns timestamp ({value!r})"
        assert isinstance(value, int)
        if previous_value is not None and value < previous_value:
            assert previous_key is not None
            return (
                f"{key} ({value}) precedes {previous_key} ({previous_value})"
            )
        previous_key, previous_value = key, value
    decided = timing.get("decided_ns")
    actioned = (action or {}).get("actioned_ns") if action is not None else None
    if (
        action is not None
        and actioned is not None
        and _is_int_ns(decided)
        and _is_int_ns(actioned)
        and actioned < decided
    ):
        return f"actioned_ns ({actioned}) precedes decided_ns ({decided})"
    trigger = timing.get("trigger_ns")
    deadline = record.get("deadline_ns")
    if (
        _is_int_ns(trigger)
        and _is_int_ns(deadline)
        and deadline < trigger
    ):
        return f"deadline_ns ({deadline}) precedes trigger_ns ({trigger})"
    return None


def stage_latencies_ms(record: dict[str, Any]) -> dict[str, float | None]:
    """Per-stage durations in ms from stored integer-ns stamps.

    A stage that did not run (null stamp) yields None; the app must show
    that as "not recorded", never as zero. A stage whose end stamp precedes
    its start stamp (invalid ordering) also yields None: a negative duration
    is not a measurement. Use :func:`timing_order_violation` to explain why.
    """
    timing = record.get("timing_ns") or {}
    stages = (
        ("acquire_ms", "trigger_ns", "acquired_ns"),
        ("reconstruct_ms", "acquired_ns", "reconstructed_ns"),
        ("measure_ms", "reconstructed_ns", "measured_ns"),
        ("decide_ms", "measured_ns", "decided_ns"),
    )
    latencies: dict[str, float | None] = {}
    for name, start_key, end_key in stages:
        start, end = timing.get(start_key), timing.get(end_key)
        if isinstance(start, int) and isinstance(end, int):
            if end < start:
                latencies[name] = None
            else:
                latencies[name] = (end - start) / 1e6
        else:
            latencies[name] = None
    return latencies


def format_duration_ms(value_ms: float | None) -> str:
    """Format a latency for display; None stays visibly unrecorded."""
    if value_ms is None:
        return "not recorded"
    return f"{value_ms:.3f} ms"
