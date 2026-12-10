"""Deterministic virtual conveyor/PLC controller (simulation only).

This module owns the ``Trigger`` and ``ControllerAction`` records from
``docs/contracts/messages.md`` and correlates pipeline results with pending
triggers. Lengths are millimeters; all timestamps and deadlines are integer
nanoseconds (``_ns``) on the station monotonic clock shared by every component
in one run. The seed ``Controller`` API (``trigger``/``result``/``expire``) is
retained and keeps its behavior for valid inputs; malformed IDs and
non-integer timestamps raise instead of reaching an action.

Safety rules (see ``docs/contracts/states_and_deadlines.md``):

* A result is on time iff ``now_ns <= deadline_ns`` (inclusive) at delivery,
  and only if ``decided_ns <= deadline_ns`` as well.
* Every trigger gets exactly one terminal action: ``continue`` (pass, on time),
  ``reject`` (fail, on time) or ``hold`` (anything else).
* Timeout, late results, unknown state, queue overflow, duplicate or mismatched
  IDs, and impossible timestamp ordering all map to ``hold`` or to a rejection
  that leaves the original cell untouched. Nothing passes silently.
* Rejected messages are recorded in ``Controller.rejected`` with reason codes
  instead of raising, so one bad message cannot crash the line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Optional, Protocol, Union

from .metrology import Decision

SCHEMA_VERSION = "1.0"
DEFAULT_BUDGET_NS = 1_000_000_000

CONTINUE = "continue"
REJECT = "reject"
HOLD = "hold"
ACTIONS = (CONTINUE, REJECT, HOLD)

# ``\A``/``\Z`` (not ``^``/``$``) so a trailing newline cannot sneak
# through: unlike the JSON Schema patterns these mirror, Python ``$`` also
# matches just before a trailing newline, which let IDs like
# ``"cell-000001\n"`` validate and reach ``continue``.
_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SCHEMA_VERSION_RE = re.compile(r"\A1\.[0-9]+\Z")


def _is_int_ns(value: Any) -> bool:
    """Return True for genuine integer nanosecond values (bool excluded)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_id(value: Any) -> bool:
    """Return True when ``value`` matches the contract ID format."""
    return isinstance(value, str) and _ID_RE.match(value) is not None


def _valid_schema_version(value: Any) -> bool:
    """Return True for a compatible controller schema version.

    Matches ``docs/contracts/schemas/common.schema.json`` exactly
    (``^1\\.[0-9]+$``): any ``1.x`` minor is compatible, while ``"1"``,
    ``"1."``, ``"1.0rc1"``, ``"2.0"`` and padded variants are not.
    """
    return isinstance(value, str) and _SCHEMA_VERSION_RE.match(value) is not None


def _valid_reason_codes(value: Any) -> bool:
    """Return True for a list/tuple of reason-code strings."""
    if not isinstance(value, (list, tuple)):
        return False
    return all(isinstance(code, str) and code for code in value)


def _dedup(codes: list[str]) -> list[str]:
    """Order-preserving deduplication of reason codes."""
    return list(dict.fromkeys(codes))


def _coerce_decision(value: Any) -> Optional[Decision]:
    """Map a Decision (or its exact string value) to a Decision, else None."""
    if isinstance(value, Decision):
        return value
    if isinstance(value, str):
        try:
            return Decision(value)
        except ValueError:
            return None
    return None


class ClockLike(Protocol):
    """Structural clock: anything with ``now_ns() -> int`` qualifies."""

    def now_ns(self) -> int: ...


class ResultLike(Protocol):
    """Structural pipeline result accepted by ``submit_result``.

    The pipeline (task 07-platform) owns the concrete ``InspectionResult``
    type. Until it exists, any object with these attributes is accepted, the
    same pattern the contracts prescribe for ``FrameSetLike``.

    The versioned contract JSON form is accepted as well: a record carrying
    ``schema_version`` (matching ``^1\\.[0-9]+$``) must nest the decision time
    under ``timing_ns["decided_ns"]``, which takes precedence over a flat
    ``decided_ns`` when both are present. A versioned record with a missing
    or null ``timing_ns`` block is a malformed envelope (``SCHEMA_INVALID``):
    it must never fall back to the flat field. Records without
    ``schema_version`` are read as the flat legacy form; an explicitly present
    but null or otherwise invalid ``schema_version`` is a malformed envelope
    (``SCHEMA_INVALID``), never the legacy form. A ``timing_ns`` value that is
    present and not None must be a dict carrying ``decided_ns``; anything else
    is a malformed envelope (``SCHEMA_INVALID``), never silently resolved from
    the flat field.
    """

    run_id: str
    result_id: str
    trigger_id: str
    cell_id: str
    decision: Union[Decision, str]
    decided_ns: int
    reason_codes: Union[list[str], tuple[str, ...]]


@dataclass(frozen=True)
class Trigger:
    """Virtual photo-eye trigger (producer: controls).

    ``trigger_ns`` is the station-clock firing time and ``deadline_ns`` the
    absolute station-clock deadline, both integer ns.
    """

    run_id: str
    trigger_id: str
    cell_id: str
    trigger_ns: int
    deadline_ns: int
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not _valid_id(self.run_id):
            raise ValueError(f"invalid run_id: {self.run_id!r}")
        if not _valid_id(self.trigger_id):
            raise ValueError(f"invalid trigger_id: {self.trigger_id!r}")
        if not _valid_id(self.cell_id):
            raise ValueError(f"invalid cell_id: {self.cell_id!r}")
        if not _is_int_ns(self.trigger_ns):
            raise ValueError(f"trigger_ns must be int ns, got {self.trigger_ns!r}")
        if not _is_int_ns(self.deadline_ns):
            raise ValueError(f"deadline_ns must be int ns, got {self.deadline_ns!r}")
        if self.deadline_ns < self.trigger_ns:
            raise ValueError("deadline_ns must be >= trigger_ns")
        if not _valid_schema_version(self.schema_version):
            raise ValueError(f"unsupported schema_version: {self.schema_version!r}")

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "trigger_id": self.trigger_id,
            "cell_id": self.cell_id,
            "trigger_ns": self.trigger_ns,
            "deadline_ns": self.deadline_ns,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Trigger":
        if not isinstance(data, dict):
            raise ValueError("trigger record must be a dict")
        try:
            version = data["schema_version"]
        except KeyError:
            raise ValueError("trigger record misses schema_version")
        if not _valid_schema_version(version):
            raise ValueError(f"unsupported trigger schema_version: {version!r}")
        try:
            return cls(
                run_id=data["run_id"],
                trigger_id=data["trigger_id"],
                cell_id=data["cell_id"],
                trigger_ns=data["trigger_ns"],
                deadline_ns=data["deadline_ns"],
                schema_version=version,
            )
        except KeyError as exc:
            raise ValueError(f"trigger record misses field: {exc}") from exc


@dataclass(frozen=True)
class ControllerAction:
    """Terminal controller action for one trigger (producer: controls).

    ``action`` is ``continue``, ``reject`` or ``hold``. ``on_time`` is the
    pure timing predicate (delivered on time, decided on time, plausible
    ordering); it is False for every late or impossible result. ``result_id``
    is None only for expiry/shutdown actions, which are always ``hold``.
    An on-time action must satisfy ``actioned_ns <= deadline_ns``.
    """

    run_id: str
    trigger_id: str
    cell_id: str
    result_id: Optional[str]
    action: str
    on_time: bool
    reason_codes: tuple = ()
    actioned_ns: int = 0
    deadline_ns: int = 0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not _valid_id(self.run_id):
            raise ValueError(f"invalid run_id: {self.run_id!r}")
        if not _valid_id(self.trigger_id):
            raise ValueError(f"invalid trigger_id: {self.trigger_id!r}")
        if not _valid_id(self.cell_id):
            raise ValueError(f"invalid cell_id: {self.cell_id!r}")
        if self.result_id is not None and not _valid_id(self.result_id):
            raise ValueError(f"invalid result_id: {self.result_id!r}")
        if self.action not in ACTIONS:
            raise ValueError(f"invalid action: {self.action!r}")
        if not isinstance(self.on_time, bool):
            raise ValueError(f"on_time must be bool, got {self.on_time!r}")
        if not _valid_reason_codes(self.reason_codes):
            raise ValueError(f"invalid reason_codes: {self.reason_codes!r}")
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))
        if not _is_int_ns(self.actioned_ns):
            raise ValueError(f"actioned_ns must be int ns, got {self.actioned_ns!r}")
        if not _is_int_ns(self.deadline_ns):
            raise ValueError(f"deadline_ns must be int ns, got {self.deadline_ns!r}")
        if not _valid_schema_version(self.schema_version):
            raise ValueError(f"unsupported schema_version: {self.schema_version!r}")
        if self.result_id is None and self.action != HOLD:
            raise ValueError("action without a result must be hold")
        if not self.on_time and self.action != HOLD:
            raise ValueError("late action must be hold")
        if self.on_time and self.actioned_ns > self.deadline_ns:
            raise ValueError("on-time action cannot be actioned past its deadline")

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "trigger_id": self.trigger_id,
            "cell_id": self.cell_id,
            "result_id": self.result_id,
            "action": self.action,
            "on_time": self.on_time,
            "reason_codes": list(self.reason_codes),
            "actioned_ns": self.actioned_ns,
            "deadline_ns": self.deadline_ns,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ControllerAction":
        if not isinstance(data, dict):
            raise ValueError("action record must be a dict")
        try:
            version = data["schema_version"]
        except KeyError:
            raise ValueError("action record misses schema_version")
        if not _valid_schema_version(version):
            raise ValueError(f"unsupported action schema_version: {version!r}")
        try:
            codes = data["reason_codes"]
            record = cls(
                run_id=data["run_id"],
                trigger_id=data["trigger_id"],
                cell_id=data["cell_id"],
                result_id=data["result_id"],
                action=data["action"],
                on_time=data["on_time"],
                reason_codes=codes,
                actioned_ns=data["actioned_ns"],
                deadline_ns=data["deadline_ns"],
                schema_version=version,
            )
        except KeyError as exc:
            raise ValueError(f"action record misses field: {exc}") from exc
        if not isinstance(codes, (list, tuple)):
            raise ValueError("action record has invalid reason_codes")
        return record


@dataclass(frozen=True)
class RejectedMessage:
    """A trigger or result the controller refused without touching any cell.

    ``kind`` is ``"trigger"`` or ``"result"``. ``payload`` is a
    JSON-serializable snapshot of the offending message. Rejections are also
    appended to ``Controller.rejected`` for traceability.
    """

    run_id: str
    kind: str
    payload: dict = field(default_factory=dict)
    reason_codes: tuple = ()
    at_ns: int = 0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError(f"invalid run_id: {self.run_id!r}")
        if self.kind not in ("trigger", "result"):
            raise ValueError(f"invalid kind: {self.kind!r}")
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be a dict")
        if not _valid_reason_codes(self.reason_codes):
            raise ValueError(f"invalid reason_codes: {self.reason_codes!r}")
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))
        if not _valid_reason_codes(self.reason_codes) or not self.reason_codes:
            raise ValueError("rejection needs at least one reason code")
        if not _is_int_ns(self.at_ns):
            raise ValueError(f"at_ns must be int ns, got {self.at_ns!r}")

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "kind": self.kind,
            "payload_json": dict(self.payload),
            "reason_codes": list(self.reason_codes),
            "at_ns": self.at_ns,
        }


class Controller:
    """Virtual PLC: trigger registry, result correlation, deadline guard.

    The seed interface (``trigger``/``result``/``expire`` keyed by plain
    cell IDs) is kept with identical behavior for valid inputs; malformed
    IDs and non-integer timestamps raise. The extended interface adds
    run-scoped triggers (``trigger_event``/``issue_trigger``), correlated
    results (``submit_result``) with inclusive deadlines and exactly-once
    terminal actions, plus ``shutdown`` to drain the line safely.

    ``max_pending`` bounds the extended pending queue: a trigger arriving at
    a full queue is accepted and immediately completed as ``hold`` with
    ``QUEUE_OVERFLOW``, so overflow diverts the part instead of dropping it.

    The stored ``clock`` is never read implicitly: every method takes its
    station time (``now_ns``/``trigger_ns``) explicitly, so replays are
    deterministic.
    """

    def __init__(
        self,
        clock: Optional[ClockLike] = None,
        budget_ns: int = DEFAULT_BUDGET_NS,
        max_pending: Optional[int] = None,
    ) -> None:
        if not _is_int_ns(budget_ns) or budget_ns <= 0:
            raise ValueError(f"budget_ns must be a positive int, got {budget_ns!r}")
        if max_pending is not None and (
            not _is_int_ns(max_pending) or max_pending <= 0
        ):
            raise ValueError(f"max_pending must be a positive int, got {max_pending!r}")
        self.clock = clock
        self.budget_ns = budget_ns
        self.max_pending = max_pending
        # Seed state: cell_id -> deadline_ns / cell_id -> action str.
        self.pending: dict = {}
        self.completed: dict = {}
        # Extended state, keyed by (run_id, trigger_id) unless noted.
        self._pending: dict = {}
        self._actions: dict = {}
        self._used_trigger_ids: set = set()
        self._used_cells: set = set()
        self._used_result_ids: set = set()
        self._seq: dict = {}
        self.rejected: list = []

    # -- seed interface (validated; behavior unchanged for valid inputs) --

    def trigger(self, cell_id, deadline):
        """Register a seed cell. Malformed IDs/deadlines raise, never queue."""
        if not _valid_id(cell_id):
            raise ValueError(f"invalid cell_id: {cell_id!r}")
        if not _is_int_ns(deadline):
            raise ValueError(f"deadline must be int ns, got {deadline!r}")
        if cell_id in self.pending or cell_id in self.completed:
            raise ValueError('duplicate cell ID')
        self.pending[cell_id] = deadline

    def result(self, cell_id, decision, now):
        """Decide a seed cell. Malformed IDs/times raise, never continue."""
        if not _valid_id(cell_id):
            raise ValueError(f"invalid cell_id: {cell_id!r}")
        if not _is_int_ns(now):
            raise TypeError(f"now must be int ns, got {now!r}")
        if cell_id not in self.pending:
            raise ValueError('unknown or completed cell ID')
        deadline = self.pending.pop(cell_id)
        action = 'hold' if now > deadline or decision not in (Decision.PASS,Decision.FAIL) else ('continue' if decision == Decision.PASS else 'reject')
        self.completed[cell_id] = action
        return action

    # -- extended interface ------------------------------------------------

    def trigger_event(
        self, trigger: Trigger, now_ns: Optional[int] = None
    ) -> Union[Trigger, RejectedMessage]:
        """Accept an external trigger, or reject it without side effects.

        Rejections (duplicate trigger ID, duplicate cell, full queue
        accounting) are recorded in ``self.rejected`` and returned; the
        original cell is never modified. ``now_ns`` stamps the rejection or
        overflow action; it defaults to ``trigger_ns`` when omitted.
        """
        if not isinstance(trigger, Trigger):
            raise TypeError(f"trigger_event needs a Trigger, got {type(trigger).__name__}")
        if now_ns is None:
            now_ns = trigger.trigger_ns
        if not _is_int_ns(now_ns):
            raise TypeError(f"now_ns must be int ns, got {now_ns!r}")
        key = (trigger.run_id, trigger.trigger_id)
        cell_key = (trigger.run_id, trigger.cell_id)
        if key in self._used_trigger_ids:
            return self._reject(
                trigger.run_id, "trigger", trigger.to_dict(), ("DUPLICATE_ID",), now_ns
            )
        if cell_key in self._used_cells:
            return self._reject(
                trigger.run_id, "trigger", trigger.to_dict(), ("DUPLICATE_ID",), now_ns
            )
        self._used_trigger_ids.add(key)
        self._used_cells.add(cell_key)
        if self.max_pending is not None and len(self._pending) >= self.max_pending:
            self._complete_hold(trigger, None, now_ns, ("QUEUE_OVERFLOW",), False)
            return trigger
        self._pending[key] = trigger
        return trigger

    def issue_trigger(
        self,
        run_id: str,
        cell_id: str,
        trigger_ns: int,
        budget_ns: Optional[int] = None,
        now_ns: Optional[int] = None,
    ) -> Union[Trigger, RejectedMessage]:
        """Create and accept a trigger with a generated collision-free ID.

        Generated IDs (``trg-000001``, ...) skip every trigger ID already
        accepted on this controller, so internally issued triggers can never
        collide with externally supplied ones (mixed ingress). The per-run
        sequence only moves forward. Duplicate cells are rejected with
        ``DUPLICATE_ID``; malformed arguments raise ``ValueError`` before any
        sequence number is consumed.
        """
        if budget_ns is None:
            budget_ns = self.budget_ns
        if not _is_int_ns(budget_ns) or budget_ns <= 0:
            raise ValueError(f"budget_ns must be a positive int, got {budget_ns!r}")
        if not _is_int_ns(trigger_ns):
            raise ValueError(f"trigger_ns must be int ns, got {trigger_ns!r}")
        if not _valid_id(run_id):
            raise ValueError(f"invalid run_id: {run_id!r}")
        if not _valid_id(cell_id):
            raise ValueError(f"invalid cell_id: {cell_id!r}")
        seq = self._seq.get(run_id, 0) + 1
        trigger_id = f"trg-{seq:06d}"
        while (run_id, trigger_id) in self._used_trigger_ids:
            seq += 1
            trigger_id = f"trg-{seq:06d}"
        self._seq[run_id] = seq
        trigger = Trigger(
            run_id=run_id,
            trigger_id=trigger_id,
            cell_id=cell_id,
            trigger_ns=trigger_ns,
            deadline_ns=trigger_ns + budget_ns,
        )
        return self.trigger_event(trigger, now_ns)

    def submit_result(
        self, result: ResultLike, now_ns: int
    ) -> Union[ControllerAction, RejectedMessage]:
        """Correlate one pipeline result with its pending trigger.

        Accepted results complete the cell with exactly one terminal action.
        Rejected results (unknown/completed trigger, cell mismatch, reused
        result ID, malformed record) are recorded in ``self.rejected`` and
        returned; the original action is never modified. Late delivery, late
        decisions and impossible timestamp ordering
        (``trigger_ns <= decided_ns <= now_ns`` violated) always produce
        ``hold`` and never ``continue``.

        The envelope is validated before anything is actioned: a present
        ``schema_version`` must match ``^1\\.[0-9]+$`` (an explicitly present
        null counts as present and is rejected; only a missing key means the
        flat legacy form), ``reason_codes`` must be
        present and well-typed (and non-empty for ``inconclusive``, per the
        result schema), and a versioned record must carry the contract
        ``timing_ns`` block with ``decided_ns`` (the result schema requires
        it): a missing or null block on a versioned record is rejected with
        ``SCHEMA_INVALID`` and must never fall back to the flat field.
        Legacy records read ``decided_ns`` from the contract block when it is
        present and well-formed, else from the flat field; a
        present-but-malformed block (not a dict, or missing ``decided_ns``)
        never falls back to the flat field. An invalid envelope is rejected
        with ``SCHEMA_INVALID`` and the cell stays pending, so it can never
        ``continue``.
        """
        if not _is_int_ns(now_ns):
            raise TypeError(f"now_ns must be int ns, got {now_ns!r}")
        fields = self._snapshot_result(result)
        if fields is None:
            return self._reject(
                "unknown", "result", {"repr": repr(result)[:200]},
                ("SCHEMA_INVALID",), now_ns,
            )
        timing_ok = fields.pop("timing_ok", True)
        version_present = fields.pop("schema_version_present", False)
        timing_absent = fields.pop("timing_absent", True)
        run_id = fields["run_id"]
        for name in ("run_id", "result_id", "trigger_id", "cell_id"):
            if not _valid_id(fields[name]):
                return self._reject(
                    run_id if isinstance(run_id, str) and run_id else "unknown",
                    "result", fields, ("SCHEMA_INVALID",), now_ns,
                )
        version = fields["schema_version"]
        if version_present and not _valid_schema_version(version):
            return self._reject(run_id, "result", fields, ("SCHEMA_INVALID",), now_ns)
        if version_present and timing_absent:
            # Versioned records must nest decided_ns under timing_ns (the
            # result schema requires the block); a missing or null block must
            # not fall back to the flat legacy field.
            return self._reject(run_id, "result", fields, ("SCHEMA_INVALID",), now_ns)
        if not timing_ok:
            return self._reject(run_id, "result", fields, ("SCHEMA_INVALID",), now_ns)
        if not _is_int_ns(fields["decided_ns"]):
            return self._reject(run_id, "result", fields, ("SCHEMA_INVALID",), now_ns)
        decision = _coerce_decision(fields["decision"])
        if decision is None:
            return self._reject(run_id, "result", fields, ("SCHEMA_INVALID",), now_ns)
        if not _valid_reason_codes(fields["reason_codes"]):
            return self._reject(run_id, "result", fields, ("SCHEMA_INVALID",), now_ns)
        result_codes = list(fields["reason_codes"])
        if decision is Decision.INCONCLUSIVE and not result_codes:
            return self._reject(run_id, "result", fields, ("SCHEMA_INVALID",), now_ns)
        decided_ns = fields["decided_ns"]

        key = (run_id, fields["trigger_id"])
        trigger = self._pending.get(key)
        if trigger is None:
            return self._reject(run_id, "result", fields, ("UNKNOWN_ID",), now_ns)
        if fields["cell_id"] != trigger.cell_id:
            return self._reject(run_id, "result", fields, ("ID_MISMATCH",), now_ns)
        result_key = (run_id, fields["result_id"])
        if result_key in self._used_result_ids:
            return self._reject(run_id, "result", fields, ("DUPLICATE_ID",), now_ns)

        ordering_ok = trigger.trigger_ns <= decided_ns <= now_ns
        delivered_on_time = now_ns <= trigger.deadline_ns
        decided_on_time = decided_ns <= trigger.deadline_ns
        on_time = ordering_ok and delivered_on_time and decided_on_time
        if not ordering_ok:
            codes = ["SCHEMA_INVALID"]
            if not (delivered_on_time and decided_on_time):
                codes.append("DEADLINE_EXCEEDED")
            action = HOLD
        elif not (delivered_on_time and decided_on_time):
            codes = ["DEADLINE_EXCEEDED"]
            action = HOLD
        elif decision is Decision.INCONCLUSIVE:
            codes = []
            action = HOLD
        elif decision is Decision.PASS:
            codes = []
            action = CONTINUE
        else:
            codes = []
            action = REJECT
        codes = _dedup(codes + result_codes)
        self._used_result_ids.add(result_key)
        return self._complete(
            trigger, fields["result_id"], action, now_ns, tuple(codes), on_time
        )

    def expire(self, now_ns: int) -> list:
        """Complete every overdue trigger as ``hold`` / ``DEADLINE_EXCEEDED``.

        Covers both the seed queue (plain cell IDs) and the extended queue.
        Returns the expired cell IDs: seed cells first, then extended cells
        in trigger-acceptance order. Call on every loop iteration.
        """
        if not _is_int_ns(now_ns):
            raise TypeError(f"now_ns must be int ns, got {now_ns!r}")
        expired = [key for key, deadline in self.pending.items() if now_ns > deadline]
        for key in expired:
            self.result(key, Decision.INCONCLUSIVE, now_ns)
        for key, trigger in list(self._pending.items()):
            if now_ns > trigger.deadline_ns:
                self._complete_hold(
                    trigger, None, now_ns, ("DEADLINE_EXCEEDED",), False
                )
                expired.append(trigger.cell_id)
        return expired

    def shutdown(self, now_ns: int) -> list:
        """Drain the line: expire, then hold every still-pending trigger.

        After shutdown no trigger is left without exactly one terminal
        action. Pre-deadline leftovers are held with ``DEADLINE_EXCEEDED``
        because the stopped line can no longer meet their deadlines. Returns
        the actioned cell IDs in deterministic order.
        """
        if not _is_int_ns(now_ns):
            raise TypeError(f"now_ns must be int ns, got {now_ns!r}")
        actioned = self.expire(now_ns)
        for key in list(self.pending):
            self.result(key, Decision.INCONCLUSIVE, now_ns)
            actioned.append(key)
        for key, trigger in list(self._pending.items()):
            self._complete_hold(trigger, None, now_ns, ("DEADLINE_EXCEEDED",), False)
            actioned.append(trigger.cell_id)
        return actioned

    # -- queries ---------------------------------------------------------

    def get_action(self, run_id: str, trigger_id: str) -> Optional[ControllerAction]:
        """Return the terminal action for a trigger, or None if pending."""
        return self._actions.get((run_id, trigger_id))

    def pending_triggers(self) -> list:
        """Pending extended triggers in acceptance order."""
        return list(self._pending.values())

    def actions(self) -> list:
        """Terminal extended actions in completion order."""
        return list(self._actions.values())

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _snapshot_result(result: Any) -> Optional[dict]:
        if result is None or isinstance(result, (str, bytes, int, float, bool)):
            return None
        if isinstance(result, dict):
            get = result.get
            version_present = "schema_version" in result
        else:
            get = lambda name: getattr(result, name, None)  # noqa: E731
            try:
                version_present = hasattr(result, "schema_version")
            except Exception:
                version_present = True
        try:
            timing = get("timing_ns")
            if timing is None:
                # Missing or null block: the flat legacy field applies, but a
                # versioned record must carry the contract timing block, so
                # submit_result rejects that combination (no silent fallback).
                decided_ns = get("decided_ns")
                timing_ok = True
                timing_absent = True
            elif isinstance(timing, dict) and "decided_ns" in timing:
                decided_ns = timing["decided_ns"]
                timing_ok = True
                timing_absent = False
            else:
                # Present-but-malformed block: never fall back to flat.
                decided_ns = None
                timing_ok = False
                timing_absent = False
            fields = {
                "run_id": get("run_id"),
                "result_id": get("result_id"),
                "trigger_id": get("trigger_id"),
                "cell_id": get("cell_id"),
                "decision": get("decision"),
                "decided_ns": decided_ns,
                "reason_codes": get("reason_codes"),
                "schema_version": get("schema_version"),
                "schema_version_present": version_present,
                "timing_ok": timing_ok,
                "timing_absent": timing_absent,
            }
        except Exception:
            return None
        return fields

    def _reject(
        self,
        run_id: str,
        kind: str,
        payload: dict,
        reason_codes: tuple,
        at_ns: int,
    ) -> RejectedMessage:
        safe = {}
        for name, value in payload.items():
            if isinstance(value, Decision):
                safe[name] = value.value
            elif isinstance(value, (str, int, bool)) or value is None:
                safe[name] = value
            elif isinstance(value, (list, tuple)) and all(
                isinstance(item, str) for item in value
            ):
                safe[name] = list(value)
            else:
                safe[name] = repr(value)[:200]
        rejection = RejectedMessage(
            run_id=run_id, kind=kind, payload=safe,
            reason_codes=reason_codes, at_ns=at_ns,
        )
        self.rejected.append(rejection)
        return rejection

    def _complete(
        self,
        trigger: Trigger,
        result_id: Optional[str],
        action: str,
        actioned_ns: int,
        reason_codes: tuple,
        on_time: bool,
    ) -> ControllerAction:
        key = (trigger.run_id, trigger.trigger_id)
        record = ControllerAction(
            run_id=trigger.run_id,
            trigger_id=trigger.trigger_id,
            cell_id=trigger.cell_id,
            result_id=result_id,
            action=action,
            on_time=on_time,
            reason_codes=reason_codes,
            actioned_ns=actioned_ns,
            deadline_ns=trigger.deadline_ns,
        )
        self._pending.pop(key, None)
        self._actions[key] = record
        return record

    def _complete_hold(
        self,
        trigger: Trigger,
        result_id: Optional[str],
        actioned_ns: int,
        reason_codes: tuple,
        on_time: bool,
    ) -> ControllerAction:
        return self._complete(trigger, result_id, HOLD, actioned_ns, reason_codes, on_time)


class ConveyorState(str, Enum):
    """Virtual belt/PLC states. STOPPED is terminal."""

    IDLE = "idle"
    RUNNING = "running"
    HELD = "held"
    STOPPED = "stopped"


class Conveyor:
    """Deterministic virtual conveyor and photo-eye scheduler.

    The conveyor advances an explicit station time (``step(now_ns)``), tracks
    belt position in millimeters, issues due triggers through its controller
    and expires overdue cells. Time must never move backwards. ``hold()``
    freezes motion and issuing while deadlines keep expiring (safe hold);
    ``stop()`` shuts the controller down so no cell is left without action.
    """

    def __init__(
        self,
        controller: Controller,
        run_id: str,
        budget_ns: int = DEFAULT_BUDGET_NS,
        belt_speed_mm_per_s: float = 100.0,
    ) -> None:
        if not isinstance(controller, Controller):
            raise TypeError("conveyor needs a Controller instance")
        if not _valid_id(run_id):
            raise ValueError(f"invalid run_id: {run_id!r}")
        if not _is_int_ns(budget_ns) or budget_ns <= 0:
            raise ValueError(f"budget_ns must be a positive int, got {budget_ns!r}")
        if (
            not isinstance(belt_speed_mm_per_s, (int, float))
            or isinstance(belt_speed_mm_per_s, bool)
            or belt_speed_mm_per_s < 0
        ):
            raise ValueError(
                f"belt_speed_mm_per_s must be >= 0, got {belt_speed_mm_per_s!r}"
            )
        self.controller = controller
        self.run_id = run_id
        self.budget_ns = budget_ns
        self.belt_speed_mm_per_s = float(belt_speed_mm_per_s)
        self._state = ConveyorState.IDLE
        self._position_mm = 0.0
        self._last_ns: Optional[int] = None
        self._schedule: list = []
        self._seq = 0
        self.hold_reason: str = ""

    @property
    def state(self) -> ConveyorState:
        return self._state

    @property
    def position_mm(self) -> float:
        """Belt travel in mm since ``start`` (frozen while held)."""
        return self._position_mm

    def start(self, now_ns: int) -> None:
        """Move from IDLE to RUNNING at station time ``now_ns``."""
        if not _is_int_ns(now_ns):
            raise TypeError(f"now_ns must be int ns, got {now_ns!r}")
        if self._state is not ConveyorState.IDLE:
            raise ValueError(f"cannot start from {self._state.value}")
        self._state = ConveyorState.RUNNING
        self._last_ns = now_ns

    def schedule(self, cell_id: str, trigger_ns: int) -> None:
        """Queue one cell to trigger at station time ``trigger_ns`` (int ns)."""
        if self._state is ConveyorState.STOPPED:
            raise ValueError("cannot schedule on a stopped conveyor")
        if not _valid_id(cell_id):
            raise ValueError(f"invalid cell_id: {cell_id!r}")
        if not _is_int_ns(trigger_ns):
            raise ValueError(f"trigger_ns must be int ns, got {trigger_ns!r}")
        self._seq += 1
        self._schedule.append((trigger_ns, self._seq, cell_id))

    def queued(self) -> list:
        """Scheduled ``(cell_id, trigger_ns)`` pairs in firing order."""
        return [
            (cell_id, trigger_ns)
            for trigger_ns, _, cell_id in sorted(self._schedule)
        ]

    def step(self, now_ns: int) -> list:
        """Advance to ``now_ns``: move the belt, issue due triggers, expire.

        Due triggers are issued first (each stamped with its scheduled
        trigger time; the step time stamps any overflow action or rejection),
        then everything overdue at ``now_ns`` is expired, so a coarse step
        that jumps past a new trigger's deadline holds it in the same call
        instead of leaving it pending. Returns the triggers issued on this
        step; some may already be expired when the step is coarse. Duplicate
        schedule entries are recorded in ``controller.rejected`` and skipped,
        never fatal.
        """
        if not _is_int_ns(now_ns):
            raise TypeError(f"now_ns must be int ns, got {now_ns!r}")
        if self._last_ns is not None and now_ns < self._last_ns:
            raise ValueError("station time must never move backwards")
        if self._last_ns is not None and self._state is ConveyorState.RUNNING:
            self._position_mm += (
                self.belt_speed_mm_per_s * (now_ns - self._last_ns) / 1e9
            )
        self._last_ns = now_ns
        issued = []
        if self._state is ConveyorState.RUNNING:
            self._schedule.sort()
            while self._schedule and self._schedule[0][0] <= now_ns:
                due_ns, _, cell_id = self._schedule.pop(0)
                accepted = self.controller.issue_trigger(
                    self.run_id, cell_id, due_ns, self.budget_ns,
                    now_ns=now_ns,
                )
                if isinstance(accepted, Trigger):
                    issued.append(accepted)
        self.controller.expire(now_ns)
        return issued

    def hold(self, reason: str = "") -> None:
        """Enter safe hold: freeze motion and issuing, keep expiring."""
        if self._state not in (ConveyorState.IDLE, ConveyorState.RUNNING):
            raise ValueError(f"cannot hold from {self._state.value}")
        if not isinstance(reason, str):
            raise TypeError("hold reason must be a string")
        self._state = ConveyorState.HELD
        self.hold_reason = reason

    def resume(self) -> None:
        """Return from HELD to RUNNING."""
        if self._state is not ConveyorState.HELD:
            raise ValueError(f"cannot resume from {self._state.value}")
        self._state = ConveyorState.RUNNING
        self.hold_reason = ""

    def stop(self, now_ns: int) -> list:
        """Enter terminal STOPPED state and shut the controller down."""
        if not _is_int_ns(now_ns):
            raise TypeError(f"now_ns must be int ns, got {now_ns!r}")
        if self._state is ConveyorState.STOPPED:
            raise ValueError("conveyor already stopped")
        if self._last_ns is not None and now_ns < self._last_ns:
            raise ValueError("station time must never move backwards")
        self._last_ns = now_ns
        self._state = ConveyorState.STOPPED
        return self.controller.shutdown(now_ns)
