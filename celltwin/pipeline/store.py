"""Append-only SQLite traceability. One worker owns the write connection.

UI clients use ResultStore.read_results(), which opens SQLite in read-only mode.
The database is authoritative; events.jsonl mirrors committed terminal records.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import get_ident
from typing import Any

from celltwin.controls import ControllerAction, RejectedMessage, Trigger
from .result import InspectionResult


SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE triggers (
 run_id TEXT NOT NULL, trigger_id TEXT NOT NULL, cell_id TEXT NOT NULL,
 trigger_ns INTEGER NOT NULL, deadline_ns INTEGER NOT NULL,
 PRIMARY KEY (run_id, trigger_id), UNIQUE (run_id, cell_id));
CREATE TABLE inspection_results (
 run_id TEXT NOT NULL, result_id TEXT NOT NULL, trigger_id TEXT NOT NULL, cell_id TEXT NOT NULL,
 decision TEXT NOT NULL CHECK (decision IN ('pass','fail','inconclusive')),
 reason_codes TEXT NOT NULL, diameter_mm REAL, height_mm REAL, ovality_mm REAL,
 uncertainty_mm REAL, coverage REAL, decided_ns INTEGER NOT NULL, record_json TEXT NOT NULL,
 PRIMARY KEY (run_id, result_id),
 FOREIGN KEY (run_id, trigger_id) REFERENCES triggers(run_id, trigger_id));
CREATE TABLE controller_actions (
 run_id TEXT NOT NULL, trigger_id TEXT NOT NULL, cell_id TEXT NOT NULL, result_id TEXT,
 action TEXT NOT NULL CHECK (action IN ('continue','reject','hold')),
 on_time INTEGER NOT NULL CHECK (on_time IN (0,1)), reason_codes TEXT NOT NULL,
 actioned_ns INTEGER NOT NULL, PRIMARY KEY (run_id, trigger_id),
 FOREIGN KEY (run_id, trigger_id) REFERENCES triggers(run_id, trigger_id));
CREATE TABLE state_transitions (
 id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, cell_id TEXT NOT NULL,
 trigger_id TEXT, from_state TEXT, to_state TEXT NOT NULL, at_ns INTEGER NOT NULL,
 at_utc TEXT NOT NULL, reason_codes TEXT NOT NULL);
CREATE TABLE rejected_messages (
 id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, kind TEXT NOT NULL,
 payload_json TEXT NOT NULL, reason_codes TEXT NOT NULL, at_ns INTEGER NOT NULL);
"""


def json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


class ResultStore:
    """Fresh-run writer: refuse to overwrite or resume an existing database."""
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self._connection: sqlite3.Connection | None = None
        self._owner: int | None = None

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None or self._owner != get_ident():
            raise RuntimeError('SQLite writes belong to the inspection worker')
        return self._connection

    def open(self, metadata: dict[str, str]) -> None:
        if self._connection is not None:
            raise RuntimeError('store already open')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents a second replay from altering prior decisions.
        with self.path.open('xb'):
            pass
        self._owner = get_ident()
        self._connection = sqlite3.connect(self.path)
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA foreign_keys=ON')
        self.connection.executescript(SCHEMA)
        with self.connection:
            self.connection.executemany('INSERT INTO meta VALUES (?, ?)', metadata.items())

    def transition(self, trigger: Trigger, previous: str | None, state: str,
                   at_ns: int, codes: list[str] | tuple[str, ...] = ()) -> None:
        self.connection.execute('INSERT INTO state_transitions '
            '(run_id,cell_id,trigger_id,from_state,to_state,at_ns,at_utc,reason_codes) '
            'VALUES (?,?,?,?,?,?,?,?)', (trigger.run_id, trigger.cell_id,
            trigger.trigger_id, previous, state, at_ns,
            datetime.now(timezone.utc).isoformat(), json_text(list(codes))))

    def add_trigger(self, trigger: Trigger) -> None:
        with self.connection:
            self.connection.execute('INSERT INTO triggers VALUES (?,?,?,?,?)',
                (trigger.run_id, trigger.trigger_id, trigger.cell_id,
                 trigger.trigger_ns, trigger.deadline_ns))
            self.transition(trigger, None, 'TRIGGERED', trigger.trigger_ns)

    def add_rejection(self, rejected: RejectedMessage) -> None:
        with self.connection:
            self.connection.execute('INSERT INTO rejected_messages '
                '(run_id,kind,payload_json,reason_codes,at_ns) VALUES (?,?,?,?,?)',
                (rejected.run_id, rejected.kind, json_text(rejected.payload),
                 json_text(list(rejected.reason_codes)), rejected.at_ns))

    def finish(self, trigger: Trigger, result: InspectionResult,
               action: ControllerAction, previous: str) -> None:
        """Commit the decision and exactly one terminal action together."""
        record = result.to_dict()
        measurement = record['measurement'] or {}
        with self.connection:
            self.connection.execute('INSERT INTO inspection_results VALUES '
                '(?,?,?,?,?,?,?,?,?,?,?,?,?)', (result.run_id, result.result_id,
                result.trigger_id, result.cell_id, result.decision,
                json_text(result.reason_codes), *(measurement.get(k) for k in
                    ('diameter_mm', 'height_mm', 'ovality_mm', 'uncertainty_mm', 'coverage')),
                result.timing_ns['decided_ns'], json_text(record)))
            self.connection.execute('INSERT INTO controller_actions VALUES (?,?,?,?,?,?,?,?)',
                (action.run_id, action.trigger_id, action.cell_id, action.result_id,
                 action.action, int(action.on_time), json_text(list(action.reason_codes)),
                 action.actioned_ns))
            if action.result_id is not None:
                self.transition(trigger, previous, 'DECIDED',
                                result.timing_ns['decided_ns'], result.reason_codes)
                previous = 'DECIDED'
            self.transition(trigger, previous, 'ACTIONED', action.actioned_ns, action.reason_codes)
        with self.path.with_name('events.jsonl').open('a', encoding='utf-8') as events:
            events.write(json_text({'result': record, 'action': action.to_dict()}) + '\n')

    def close(self) -> None:
        if self._connection is not None:
            self.connection.close()
            self._connection = None
            self._owner = None

    @staticmethod
    def read_results(path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent full records through a separate read-only connection."""
        if type(limit) is not int or limit <= 0:
            raise ValueError('limit must be positive')
        connection = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
        try:
            return [json.loads(row[0]) for row in connection.execute(
                'SELECT record_json FROM inspection_results ORDER BY decided_ns DESC, result_id DESC LIMIT ?',
                (limit,))]
        finally:
            connection.close()
