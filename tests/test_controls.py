"""Tests for the virtual controller, conveyor and OPC UA adapter.

Covers the seed Controller behavior, extended trigger/result correlation,
inclusive deadlines, duplicate and out-of-order messages, safe hold, exactly-
once terminal actions, deterministic conveyor motion, record serialization
and the OPC UA node mapping (in-memory transport; live-server interop is
labeled untested).
"""
import unittest
from dataclasses import dataclass, field

from celltwin.controls import (
    CONTINUE,
    HOLD,
    REJECT,
    Controller,
    ControllerAction,
    Conveyor,
    ConveyorState,
    RejectedMessage,
    Trigger,
)
from celltwin.metrology import Decision
from controls.opcua_adapter import (
    AdapterUnavailableError,
    AsyncUaTransport,
    InMemoryTransport,
    OpcUaAdapter,
)


@dataclass(frozen=True)
class TestResult:
    """Minimal pipeline-result stand-in satisfying the ResultLike protocol."""

    run_id: str = "run-1"
    result_id: str = "res-000001"
    trigger_id: str = "trg-000001"
    cell_id: str = "cell-000001"
    decision: object = Decision.PASS
    decided_ns: int = 150
    reason_codes: tuple = ()


@dataclass(frozen=True)
class VersionedResult(TestResult):
    """Versioned result stand-in with a contract timing block.

    The nested ``timing_ns["decided_ns"]`` (150) takes precedence over the
    flat field, mirroring the contract JSON form.
    """

    schema_version: str = "1.0"
    timing_ns: dict = field(default_factory=lambda: {"decided_ns": 150})


def make_trigger(run="run-1", trigger_id="trg-000001", cell="cell-000001",
                 trigger_ns=100, deadline_ns=200):
    return Trigger(run, trigger_id, cell, trigger_ns, deadline_ns)


class SeedCompatTests(unittest.TestCase):
    def test_seed_behavior_unchanged(self):
        c = Controller()
        c.trigger('a', 10)
        c.trigger('b', 10)
        c.trigger('c', 10)
        self.assertEqual(c.result('a', Decision.PASS, 9), 'continue')
        self.assertEqual(c.result('b', Decision.FAIL, 9), 'reject')
        self.assertEqual(c.expire(11), ['c'])
        self.assertEqual(c.completed['c'], 'hold')
        with self.assertRaises(ValueError):
            c.trigger('c', 20)

    def test_seed_and_extended_queues_coexist(self):
        c = Controller()
        c.trigger('seed-cell', 10)
        trig = c.issue_trigger('run-1', 'cell-000001', 0, budget_ns=100)
        self.assertIsInstance(trig, Trigger)
        expired = c.expire(50)
        self.assertEqual(expired, ['seed-cell'])
        self.assertEqual(len(c.pending_triggers()), 1)

    def test_constructor_validates_budget(self):
        with self.assertRaises(ValueError):
            Controller(budget_ns=0)
        with self.assertRaises(ValueError):
            Controller(budget_ns=-5)
        with self.assertRaises(ValueError):
            Controller(max_pending=0)


class SeedValidationTests(unittest.TestCase):
    """Regression: malformed seed inputs raise and never reach continue."""

    def test_trigger_rejects_malformed_ids(self):
        bad_ids = ["bad id!", "", "cell-000001\n", "-lead", "_lead",
                   ".lead", "a" * 65, None, 123, b"cell-1"]
        for bad in bad_ids:
            with self.subTest(cell_id=repr(bad)[:30]):
                c = Controller()
                with self.assertRaises(ValueError):
                    c.trigger(bad, 10)
                self.assertEqual(c.pending, {})
                self.assertEqual(c.completed, {})

    def test_trigger_rejects_non_integer_deadlines(self):
        for bad in (10.5, True, False, "10", None):
            with self.subTest(deadline=repr(bad)):
                c = Controller()
                with self.assertRaises(ValueError):
                    c.trigger("cell-000001", bad)
                self.assertEqual(c.pending, {})
        # A valid trigger still queues afterwards.
        c = Controller()
        c.trigger("cell-000001", 10)
        self.assertEqual(c.result("cell-000001", Decision.PASS, 9), "continue")

    def test_result_rejects_malformed_times_cell_stays_pending(self):
        for bad in (9.0, True, "9", None):
            with self.subTest(now=repr(bad)):
                c = Controller()
                c.trigger("cell-000001", 10)
                with self.assertRaises(TypeError):
                    c.result("cell-000001", Decision.PASS, bad)
                self.assertIn("cell-000001", c.pending)
                self.assertEqual(
                    c.result("cell-000001", Decision.PASS, 9), "continue")

    def test_result_rejects_malformed_ids(self):
        c = Controller()
        c.trigger("cell-000001", 10)
        for bad in ("bad id!", "cell-000001\n", "", None, 123):
            with self.subTest(cell_id=repr(bad)[:30]):
                with self.assertRaises(ValueError):
                    c.result(bad, Decision.PASS, 9)
        self.assertIn("cell-000001", c.pending)
        self.assertEqual(c.result("cell-000001", Decision.PASS, 9), "continue")


class TriggerEventTests(unittest.TestCase):
    def test_accept_external_trigger(self):
        c = Controller()
        trig = make_trigger()
        accepted = c.trigger_event(trig)
        self.assertIs(accepted, trig)
        self.assertEqual(c.pending_triggers(), [trig])

    def test_duplicate_trigger_id_rejected_original_preserved(self):
        c = Controller()
        first = c.trigger_event(make_trigger(cell="cell-a"))
        self.assertIsInstance(first, Trigger)
        dup = c.trigger_event(make_trigger(cell="cell-b"))
        self.assertIsInstance(dup, RejectedMessage)
        self.assertEqual(dup.reason_codes, ("DUPLICATE_ID",))
        self.assertEqual(dup.kind, "trigger")
        # Original mapping untouched: a valid result for cell-a still works.
        res = TestResult(trigger_id="trg-000001", cell_id="cell-a",
                         result_id="res-000001")
        action = c.submit_result(res, 150)
        self.assertIsInstance(action, ControllerAction)
        self.assertEqual(action.action, CONTINUE)
        self.assertEqual(action.cell_id, "cell-a")

    def test_second_trigger_for_same_cell_rejected(self):
        c = Controller()
        self.assertIsInstance(c.trigger_event(make_trigger()), Trigger)
        dup = c.trigger_event(make_trigger(trigger_id="trg-000002"))
        self.assertIsInstance(dup, RejectedMessage)
        self.assertEqual(dup.reason_codes, ("DUPLICATE_ID",))

    def test_completed_cell_id_cannot_retrigger(self):
        c = Controller()
        c.trigger_event(make_trigger())
        c.submit_result(TestResult(), 150)
        dup = c.trigger_event(make_trigger(trigger_id="trg-000002"))
        self.assertIsInstance(dup, RejectedMessage)
        self.assertEqual(dup.reason_codes, ("DUPLICATE_ID",))

    def test_malformed_triggers_raise(self):
        with self.assertRaises(ValueError):
            Trigger("run-1", "bad id!", "cell-000001", 0, 100)
        with self.assertRaises(ValueError):
            Trigger("run-1", "trg-000001", "cell-000001", 200, 100)
        with self.assertRaises(ValueError):
            Trigger("run-1", "trg-000001", "cell-000001", 0.5, 100)
        with self.assertRaises(ValueError):
            Trigger("run-1", "trg-000001", "cell-000001", 0, True)
        with self.assertRaises(TypeError):
            Controller().trigger_event({"run_id": "run-1"})

    def test_queue_overflow_holds_instead_of_dropping(self):
        c = Controller(max_pending=1)
        first = c.trigger_event(make_trigger())
        self.assertIsInstance(first, Trigger)
        overflow = c.trigger_event(make_trigger(trigger_id="trg-000002",
                                                cell="cell-000002"))
        self.assertIsInstance(overflow, Trigger)
        action = c.get_action("run-1", "trg-000002")
        self.assertIsNotNone(action)
        self.assertEqual(action.action, HOLD)
        self.assertEqual(action.reason_codes, ("QUEUE_OVERFLOW",))
        self.assertFalse(action.on_time)
        # The first cell is unaffected and still pending.
        self.assertEqual([t.cell_id for t in c.pending_triggers()], ["cell-000001"])


class IssueTriggerTests(unittest.TestCase):
    def test_generated_sequence(self):
        c = Controller()
        first = c.issue_trigger("run-1", "cell-000001", 0, budget_ns=100)
        second = c.issue_trigger("run-1", "cell-000002", 10, budget_ns=100)
        self.assertEqual(first.trigger_id, "trg-000001")
        self.assertEqual(second.trigger_id, "trg-000002")
        self.assertEqual(first.deadline_ns, 100)
        self.assertEqual(second.deadline_ns, 110)

    def test_mixed_ingress_never_collides(self):
        """Regression: generated IDs must skip accepted external IDs."""
        c = Controller()
        external = c.trigger_event(Trigger("run-1", "trg-000001", "cell-a", 0, 100))
        self.assertIsInstance(external, Trigger)
        generated = c.issue_trigger("run-1", "cell-b", 0, budget_ns=100)
        self.assertIsInstance(generated, Trigger)
        self.assertEqual(generated.trigger_id, "trg-000002")
        # Existing mapping preserved: a valid result for cell-a correlates.
        res = TestResult(trigger_id="trg-000001", cell_id="cell-a",
                         result_id="res-000001", decided_ns=50)
        action = c.submit_result(res, 60)
        self.assertIsInstance(action, ControllerAction)
        self.assertEqual(action.action, CONTINUE)
        self.assertEqual(action.cell_id, "cell-a")
        # And cell-b is independently actionable under its own ID.
        res_b = TestResult(trigger_id="trg-000002", cell_id="cell-b",
                           result_id="res-000002", decided_ns=50,
                           decision=Decision.FAIL)
        action_b = c.submit_result(res_b, 60)
        self.assertEqual(action_b.action, REJECT)

    def test_generated_ids_skip_many_external_ids(self):
        c = Controller()
        c.trigger_event(Trigger("run-1", "trg-000001", "cell-a", 0, 100))
        c.trigger_event(Trigger("run-1", "trg-000002", "cell-b", 0, 100))
        c.trigger_event(Trigger("run-1", "trg-000003", "cell-c", 0, 100))
        generated = c.issue_trigger("run-1", "cell-d", 0, budget_ns=100)
        self.assertEqual(generated.trigger_id, "trg-000004")

    def test_rejected_issue_consumes_no_sequence_number(self):
        c = Controller()
        first = c.issue_trigger("run-1", "cell-000001", 0, budget_ns=100)
        self.assertEqual(first.trigger_id, "trg-000001")
        with self.assertRaises(ValueError):
            c.issue_trigger("run-1", "bad id!", 10)
        with self.assertRaises(ValueError):
            c.issue_trigger("bad run!", "cell-000002", 10)
        second = c.issue_trigger("run-1", "cell-000002", 10, budget_ns=100)
        self.assertEqual(second.trigger_id, "trg-000002")

    def test_issue_validates_arguments(self):
        c = Controller()
        with self.assertRaises(ValueError):
            c.issue_trigger("run-1", "cell-000001", 0, budget_ns=0)
        with self.assertRaises(ValueError):
            c.issue_trigger("run-1", "cell-000001", 1.5)
        with self.assertRaises(ValueError):
            c.issue_trigger("run-1", "bad id!", 0)
        dup = c.issue_trigger("run-1", "cell-000001", 0)
        self.assertIsInstance(dup, Trigger)
        again = c.issue_trigger("run-1", "cell-000001", 10)
        self.assertIsInstance(again, RejectedMessage)
        self.assertEqual(again.reason_codes, ("DUPLICATE_ID",))


class SubmitResultTests(unittest.TestCase):
    def test_pass_fail_inconclusive_on_time(self):
        c = Controller()
        c.trigger_event(make_trigger(trigger_id="trg-000001", cell="cell-a"))
        c.trigger_event(make_trigger(trigger_id="trg-000002", cell="cell-b"))
        c.trigger_event(make_trigger(trigger_id="trg-000003", cell="cell-c"))
        actions = [
            c.submit_result(TestResult(trigger_id="trg-000001", cell_id="cell-a",
                                       result_id="res-000001"), 150),
            c.submit_result(TestResult(trigger_id="trg-000002", cell_id="cell-b",
                                       result_id="res-000002",
                                       decision=Decision.FAIL), 150),
            c.submit_result(TestResult(trigger_id="trg-000003", cell_id="cell-c",
                                       result_id="res-000003",
                                       decision=Decision.INCONCLUSIVE,
                                       reason_codes=("UNCERTAIN",)), 150),
        ]
        self.assertEqual([a.action for a in actions], [CONTINUE, REJECT, HOLD])
        self.assertTrue(all(a.on_time for a in actions))
        self.assertEqual(actions[2].reason_codes, ("UNCERTAIN",))
        self.assertEqual(actions[0].actioned_ns, 150)

    def test_inclusive_deadline_boundaries(self):
        c = Controller()
        c.trigger_event(make_trigger())  # trigger 100, deadline 200
        action = c.submit_result(
            TestResult(decided_ns=200), 200)  # decided and delivered at deadline
        self.assertEqual(action.action, CONTINUE)
        self.assertTrue(action.on_time)

    def test_string_decision_accepted(self):
        c = Controller()
        c.trigger_event(make_trigger())
        action = c.submit_result(TestResult(decision="pass"), 150)
        self.assertEqual(action.action, CONTINUE)

    def test_late_delivery_holds(self):
        c = Controller()
        c.trigger_event(make_trigger())
        action = c.submit_result(TestResult(decided_ns=150), 201)
        self.assertEqual(action.action, HOLD)
        self.assertFalse(action.on_time)
        self.assertIn("DEADLINE_EXCEEDED", action.reason_codes)

    def test_late_decision_holds(self):
        c = Controller()
        c.trigger_event(make_trigger(trigger_ns=0, deadline_ns=100))
        held = c.submit_result(TestResult(decided_ns=101), 101)
        self.assertEqual(held.action, HOLD)
        self.assertFalse(held.on_time)
        self.assertIn("DEADLINE_EXCEEDED", held.reason_codes)

    def test_unknown_trigger_rejected(self):
        c = Controller()
        rejected = c.submit_result(TestResult(), 150)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("UNKNOWN_ID",))

    def test_cell_mismatch_rejected_cell_stays_pending(self):
        c = Controller()
        c.trigger_event(make_trigger())
        rejected = c.submit_result(TestResult(cell_id="cell-999999"), 150)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("ID_MISMATCH",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(TestResult(), 150)
        self.assertEqual(action.action, CONTINUE)

    def test_result_after_completion_rejected_action_unchanged(self):
        c = Controller()
        c.trigger_event(make_trigger())
        first = c.submit_result(TestResult(), 150)
        self.assertEqual(first.action, CONTINUE)
        replay = c.submit_result(TestResult(result_id="res-000002"), 160)
        self.assertIsInstance(replay, RejectedMessage)
        self.assertEqual(replay.reason_codes, ("UNKNOWN_ID",))
        self.assertEqual(c.get_action("run-1", "trg-000001"), first)

    def test_result_after_expiry_rejected(self):
        c = Controller()
        c.trigger_event(make_trigger())
        c.expire(201)
        late = c.submit_result(TestResult(), 250)
        self.assertIsInstance(late, RejectedMessage)
        self.assertEqual(late.reason_codes, ("UNKNOWN_ID",))
        self.assertEqual(c.get_action("run-1", "trg-000001").action, HOLD)

    def test_malformed_results_rejected_cell_untouched(self):
        bad_records = [
            TestResult(decided_ns="50"),
            TestResult(decided_ns=True),
            TestResult(decision="maybe"),
            TestResult(decision=None),
            TestResult(result_id="bad id!"),
            TestResult(reason_codes=("OK", 42)),
            TestResult(reason_codes=None),
            TestResult(decision=Decision.INCONCLUSIVE),
            VersionedResult(schema_version="2.0"),
            {"run_id": "run-1"},
            None,
            "res-000001",
        ]
        for bad in bad_records:
            with self.subTest(bad=repr(bad)[:60]):
                c = Controller()
                c.trigger_event(make_trigger())
                rejected = c.submit_result(bad, 150)
                self.assertIsInstance(rejected, RejectedMessage)
                self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
                self.assertEqual(len(c.pending_triggers()), 1)

    def test_out_of_order_results_across_cells(self):
        c = Controller()
        c.trigger_event(make_trigger(trigger_id="trg-000001", cell="cell-a"))
        c.trigger_event(make_trigger(trigger_id="trg-000002", cell="cell-b"))
        c.trigger_event(make_trigger(trigger_id="trg-000003", cell="cell-c"))
        # Deliver in reverse order; each correlates with its own trigger.
        last = c.submit_result(TestResult(trigger_id="trg-000003", cell_id="cell-c",
                                          result_id="res-000003"), 150)
        first = c.submit_result(TestResult(trigger_id="trg-000001", cell_id="cell-a",
                                           result_id="res-000001",
                                           decision=Decision.FAIL), 150)
        middle = c.submit_result(TestResult(trigger_id="trg-000002", cell_id="cell-b",
                                            result_id="res-000002"), 150)
        self.assertEqual(
            [(a.trigger_id, a.action) for a in (last, first, middle)],
            [("trg-000003", CONTINUE), ("trg-000001", REJECT),
             ("trg-000002", CONTINUE)],
        )
        self.assertEqual(len(c.pending_triggers()), 0)

    def test_dict_result_accepted(self):
        c = Controller()
        c.trigger_event(make_trigger())
        action = c.submit_result({
            "run_id": "run-1", "result_id": "res-000001",
            "trigger_id": "trg-000001", "cell_id": "cell-000001",
            "decision": "fail", "decided_ns": 150, "reason_codes": [],
        }, 160)
        self.assertEqual(action.action, REJECT)

    def test_deterministic_replay(self):
        def run_script():
            c = Controller()
            c.trigger_event(make_trigger(trigger_id="trg-000001", cell="cell-a"))
            c.trigger_event(make_trigger(trigger_id="trg-000002", cell="cell-b"))
            c.submit_result(TestResult(trigger_id="trg-000002", cell_id="cell-b",
                                       result_id="res-000002",
                                       decision=Decision.FAIL), 150)
            c.submit_result(TestResult(trigger_id="trg-000001", cell_id="cell-a",
                                       result_id="res-000001"), 160)
            return [a.to_dict() for a in c.actions()]
        self.assertEqual(run_script(), run_script())


class ResultIdReuseTests(unittest.TestCase):
    def test_reused_result_id_rejected_original_action_untouched(self):
        """Regression: result IDs are single-use per run."""
        c = Controller()
        c.trigger_event(make_trigger(trigger_id="trg-000001", cell="cell-a"))
        c.trigger_event(make_trigger(trigger_id="trg-000002", cell="cell-b"))
        first = c.submit_result(TestResult(trigger_id="trg-000001", cell_id="cell-a",
                                           result_id="res-same"), 150)
        self.assertEqual(first.action, CONTINUE)
        reuse = c.submit_result(TestResult(trigger_id="trg-000002", cell_id="cell-b",
                                           result_id="res-same"), 150)
        self.assertIsInstance(reuse, RejectedMessage)
        self.assertEqual(reuse.reason_codes, ("DUPLICATE_ID",))
        # Original action intact; second cell still pending and actionable.
        self.assertEqual(c.get_action("run-1", "trg-000001"), first)
        self.assertEqual([t.cell_id for t in c.pending_triggers()], ["cell-b"])
        second = c.submit_result(TestResult(trigger_id="trg-000002", cell_id="cell-b",
                                            result_id="res-fresh",
                                            decision=Decision.FAIL), 150)
        self.assertEqual(second.action, REJECT)

    def test_result_id_scoped_per_run(self):
        c = Controller()
        c.trigger_event(make_trigger(run="run-1"))
        c.trigger_event(make_trigger(run="run-2"))
        first = c.submit_result(TestResult(run_id="run-1"), 150)
        second = c.submit_result(TestResult(run_id="run-2"), 150)
        self.assertEqual(first.action, CONTINUE)
        self.assertEqual(second.action, CONTINUE)


class TimestampOrderTests(unittest.TestCase):
    def test_impossible_ordering_never_continues(self):
        """Regression: decided_ns outside [trigger_ns, now_ns] must hold."""
        c = Controller()
        c.trigger_event(make_trigger(trigger_ns=100, deadline_ns=200))
        # Decided in the future relative to delivery, past the deadline.
        action = c.submit_result(TestResult(decided_ns=500), 50)
        self.assertIsInstance(action, ControllerAction)
        self.assertEqual(action.action, HOLD)
        self.assertFalse(action.on_time)
        self.assertIn("SCHEMA_INVALID", action.reason_codes)
        self.assertIn("DEADLINE_EXCEEDED", action.reason_codes)

    def test_decided_before_trigger_holds(self):
        c = Controller()
        c.trigger_event(make_trigger(trigger_ns=100, deadline_ns=1000))
        action = c.submit_result(TestResult(decided_ns=99), 150)
        self.assertEqual(action.action, HOLD)
        self.assertFalse(action.on_time)
        self.assertIn("SCHEMA_INVALID", action.reason_codes)

    def test_decided_after_delivery_holds(self):
        c = Controller()
        c.trigger_event(make_trigger(trigger_ns=100, deadline_ns=1000))
        action = c.submit_result(TestResult(decided_ns=500), 400)
        self.assertEqual(action.action, HOLD)
        self.assertFalse(action.on_time)
        self.assertIn("SCHEMA_INVALID", action.reason_codes)

    def test_ordering_boundaries_accepted(self):
        c = Controller()
        c.trigger_event(make_trigger(trigger_ns=100, deadline_ns=1000))
        action = c.submit_result(TestResult(decided_ns=100), 100)
        self.assertEqual(action.action, CONTINUE)
        self.assertTrue(action.on_time)


class ResultEnvelopeTests(unittest.TestCase):
    def contract_result(self, **overrides):
        """Contract-shaped result: versioned, nested timing, extra keys."""
        record = {
            "schema_version": "1.0",
            "run_id": "run-1",
            "result_id": "res-000001",
            "trigger_id": "trg-000001",
            "cell_id": "cell-000001",
            "decision": "pass",
            "reason_codes": [],
            "criteria": {},
            "min_coverage": 1.0,
            "measurement": None,
            "inputs": {"image_refs": {}, "calibration_ref": None},
            "timing_ns": {
                "trigger_ns": 100, "acquired_ns": 110,
                "reconstructed_ns": 130, "measured_ns": 140,
                "decided_ns": 150, "actioned_ns": None,
            },
            "deadline_ns": 200,
            "software": {"celltwin_version": "0.0", "native_used": False},
        }
        record.update(overrides)
        return record

    def test_contract_json_form_correlates(self):
        """Regression: nested timing_ns.decided_ns must be read."""
        c = Controller()
        c.trigger_event(make_trigger())  # trigger 100, deadline 200
        action = c.submit_result(self.contract_result(), 160)
        self.assertIsInstance(action, ControllerAction)
        self.assertEqual(action.action, CONTINUE)
        self.assertTrue(action.on_time)
        self.assertEqual(action.result_id, "res-000001")

        c2 = Controller()
        c2.trigger_event(make_trigger())
        rejected = c2.submit_result(
            self.contract_result(decision="fail", result_id="res-000002"), 160)
        self.assertEqual(rejected.action, REJECT)

    def test_nested_timing_takes_precedence_over_flat(self):
        c = Controller()
        c.trigger_event(make_trigger())
        action = c.submit_result(
            self.contract_result(decided_ns=500), 160)  # stale flat field
        self.assertEqual(action.action, CONTINUE)  # nested 150 wins

    def test_malformed_timing_block_cannot_continue(self):
        """Regression: a malformed timing_ns must not fall back to flat."""
        bad_blocks = ("garbage", 150, 150.5, True, [], {},
                      {"acquired_ns": 110}, {"decided_ns": None},
                      {"decided_ns": "150"})
        for bad in bad_blocks:
            with self.subTest(timing=bad):
                c = Controller()
                c.trigger_event(make_trigger())
                rejected = c.submit_result(
                    self.contract_result(timing_ns=bad, decided_ns=150), 160)
                self.assertIsInstance(rejected, RejectedMessage)
                self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
                self.assertEqual(len(c.pending_triggers()), 1)
                action = c.submit_result(self.contract_result(), 160)
                self.assertEqual(action.action, CONTINUE)

    def test_malformed_timing_block_on_object_rejected(self):
        from types import SimpleNamespace
        c = Controller()
        c.trigger_event(make_trigger())
        bad = SimpleNamespace(
            run_id="run-1", result_id="res-000001",
            trigger_id="trg-000001", cell_id="cell-000001",
            decision="pass", decided_ns=150, reason_codes=[],
            timing_ns="garbage")
        rejected = c.submit_result(bad, 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)

    def test_null_timing_block_on_versioned_rejected(self):
        """Regression: a versioned record needs timing_ns; no flat fallback.

        The result schema requires the timing_ns block with decided_ns, so a
        versioned record with a null (or missing) block is SCHEMA_INVALID
        and must never continue via the flat legacy field.
        """
        c = Controller()
        c.trigger_event(make_trigger())
        rejected = c.submit_result(
            self.contract_result(timing_ns=None, decided_ns=150), 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(self.contract_result(), 160)
        self.assertEqual(action.action, CONTINUE)

    def test_missing_timing_block_on_versioned_rejected(self):
        """A versioned dict without any timing_ns key is rejected as well."""
        c = Controller()
        c.trigger_event(make_trigger())
        record = self.contract_result(decided_ns=150)
        del record["timing_ns"]
        rejected = c.submit_result(record, 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(self.contract_result(), 160)
        self.assertEqual(action.action, CONTINUE)

    def test_versioned_object_without_timing_block_rejected(self):
        """A versioned object with only a flat decided_ns cannot continue."""
        from types import SimpleNamespace
        c = Controller()
        c.trigger_event(make_trigger())
        bad = SimpleNamespace(
            run_id="run-1", result_id="res-000001",
            trigger_id="trg-000001", cell_id="cell-000001",
            decision="pass", decided_ns=150, reason_codes=[],
            schema_version="1.0")
        rejected = c.submit_result(bad, 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(VersionedResult(), 160)
        self.assertIsInstance(action, ControllerAction)
        self.assertEqual(action.action, CONTINUE)

    def test_unsupported_schema_version_cannot_continue(self):
        """Regression: an unsupported major version must never continue."""
        for bad in ("2.0", "0.9", "", 2):
            with self.subTest(version=bad):
                c = Controller()
                c.trigger_event(make_trigger())
                rejected = c.submit_result(
                    self.contract_result(schema_version=bad), 160)
                self.assertIsInstance(rejected, RejectedMessage)
                self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
                self.assertEqual(len(c.pending_triggers()), 1)
                action = c.submit_result(self.contract_result(), 160)
                self.assertEqual(action.action, CONTINUE)

    def test_unsupported_schema_version_on_object_rejected(self):
        c = Controller()
        c.trigger_event(make_trigger())
        rejected = c.submit_result(VersionedResult(schema_version="2.0"), 150)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(VersionedResult(), 150)
        self.assertEqual(action.action, CONTINUE)

    def test_explicit_null_schema_version_cannot_continue(self):
        """Regression: explicit null is present-but-invalid, not legacy.

        Only a missing schema_version key means the flat legacy form; an
        explicit null violates the contract (type: string) and must be
        rejected with SCHEMA_INVALID.
        """
        c = Controller()
        c.trigger_event(make_trigger())
        rejected = c.submit_result(
            self.contract_result(schema_version=None), 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(self.contract_result(), 160)
        self.assertEqual(action.action, CONTINUE)

    def test_explicit_null_schema_version_on_object_rejected(self):
        c = Controller()
        c.trigger_event(make_trigger())
        rejected = c.submit_result(
            VersionedResult(schema_version=None), 150)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(VersionedResult(), 150)
        self.assertEqual(action.action, CONTINUE)

    def test_missing_schema_version_stays_on_legacy_path(self):
        """A missing key (not explicit null) still reads the flat form."""
        c = Controller()
        c.trigger_event(make_trigger())
        record = self.contract_result(timing_ns=None, decided_ns=150)
        del record["schema_version"]
        action = c.submit_result(record, 160)
        self.assertEqual(action.action, CONTINUE)

    def test_minor_schema_version_accepted(self):
        c = Controller()
        c.trigger_event(make_trigger())
        action = c.submit_result(
            self.contract_result(schema_version="1.7"), 160)
        self.assertEqual(action.action, CONTINUE)

    def test_malformed_schema_version_cannot_continue(self):
        """Regression: near-valid versions must not continue either."""
        for bad in ("1", "1.", "1.0.0", "1.0rc1", "1.0 ", "1.0\n",
                    "01.0", "v1.0"):
            with self.subTest(version=bad):
                c = Controller()
                c.trigger_event(make_trigger())
                rejected = c.submit_result(
                    self.contract_result(schema_version=bad), 160)
                self.assertIsInstance(rejected, RejectedMessage)
                self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
                self.assertEqual(len(c.pending_triggers()), 1)
                action = c.submit_result(self.contract_result(), 160)
                self.assertEqual(action.action, CONTINUE)

    def test_malformed_schema_version_on_object_rejected(self):
        c = Controller()
        c.trigger_event(make_trigger())
        rejected = c.submit_result(VersionedResult(schema_version="1"), 150)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        action = c.submit_result(VersionedResult(), 150)
        self.assertEqual(action.action, CONTINUE)

    def test_missing_or_null_reason_codes_cannot_continue(self):
        """Regression: reason_codes is required; missing/null never passes."""
        c = Controller()
        c.trigger_event(make_trigger())
        record = self.contract_result()
        del record["reason_codes"]
        rejected = c.submit_result(record, 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)

        c2 = Controller()
        c2.trigger_event(make_trigger())
        rejected = c2.submit_result(
            self.contract_result(reason_codes=None), 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c2.pending_triggers()), 1)
        # A corrected record (empty codes are fine for pass) continues.
        action = c2.submit_result(self.contract_result(), 160)
        self.assertEqual(action.action, CONTINUE)

    def test_inconclusive_requires_reason_codes(self):
        c = Controller()
        c.trigger_event(make_trigger())
        rejected = c.submit_result(
            self.contract_result(decision="inconclusive"), 160)
        self.assertIsInstance(rejected, RejectedMessage)
        self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
        self.assertEqual(len(c.pending_triggers()), 1)
        held = c.submit_result(
            self.contract_result(decision="inconclusive",
                                 reason_codes=["UNCERTAIN"],
                                 result_id="res-000002"), 160)
        self.assertEqual(held.action, HOLD)
        self.assertEqual(held.reason_codes, ("UNCERTAIN",))


class ExpireShutdownTests(unittest.TestCase):
    def test_expire_holds_only_overdue(self):
        c = Controller()
        c.trigger_event(make_trigger(trigger_id="trg-000001", cell="cell-a",
                                     trigger_ns=0, deadline_ns=100))
        c.trigger_event(make_trigger(trigger_id="trg-000002", cell="cell-b",
                                     trigger_ns=0, deadline_ns=1000))
        expired = c.expire(100)
        self.assertEqual(expired, [])  # inclusive: now == deadline is on time
        expired = c.expire(101)
        self.assertEqual(expired, ["cell-a"])
        action = c.get_action("run-1", "trg-000001")
        self.assertEqual(action.action, HOLD)
        self.assertEqual(action.reason_codes, ("DEADLINE_EXCEEDED",))
        self.assertIsNone(action.result_id)
        self.assertIsNone(c.get_action("run-1", "trg-000002"))

    def test_shutdown_drains_everything(self):
        c = Controller()
        c.trigger("seed-cell", 10**12)
        c.trigger_event(make_trigger(trigger_id="trg-000001", cell="cell-a",
                                     trigger_ns=0, deadline_ns=10**12))
        c.trigger_event(make_trigger(trigger_id="trg-000002", cell="cell-b",
                                     trigger_ns=0, deadline_ns=10))
        actioned = c.shutdown(50)
        self.assertEqual(actioned, ["cell-b", "seed-cell", "cell-a"])
        self.assertEqual(c.completed["seed-cell"], "hold")
        self.assertEqual(len(c.pending_triggers()), 0)
        self.assertEqual(len(c.pending), 0)
        for trigger_id in ("trg-000001", "trg-000002"):
            action = c.get_action("run-1", trigger_id)
            self.assertEqual(action.action, HOLD)
            self.assertIn("DEADLINE_EXCEEDED", action.reason_codes)
        self.assertEqual(c.shutdown(60), [])

    def test_exactly_one_action_per_trigger(self):
        c = Controller()
        c.trigger_event(make_trigger())
        first = c.submit_result(TestResult(), 150)
        self.assertEqual(len(c.actions()), 1)
        c.expire(10**12)
        self.assertEqual(len(c.actions()), 1)
        self.assertEqual(c.get_action("run-1", "trg-000001"), first)


class ConveyorTests(unittest.TestCase):
    def make_line(self, **kwargs):
        controller = Controller()
        line = Conveyor(controller, "run-1", budget_ns=100, **kwargs)
        return controller, line

    def test_issue_schedule_in_order_with_due_times(self):
        _, line = self.make_line()
        line.schedule("cell-b", 200)
        line.schedule("cell-a", 100)
        line.start(0)
        self.assertEqual(line.step(50), [])
        issued = line.step(100)
        self.assertEqual([(t.cell_id, t.trigger_ns) for t in issued],
                         [("cell-a", 100)])
        issued = line.step(250)
        self.assertEqual([(t.cell_id, t.trigger_ns) for t in issued],
                         [("cell-b", 200)])
        self.assertEqual(issued[0].deadline_ns, 300)
        self.assertEqual(line.queued(), [])

    def test_position_advances_only_while_running(self):
        _, line = self.make_line(belt_speed_mm_per_s=100.0)
        line.start(0)
        line.step(1_000_000_000)
        self.assertAlmostEqual(line.position_mm, 100.0)
        line.hold("operator stop")
        line.step(2_000_000_000)
        self.assertAlmostEqual(line.position_mm, 100.0)
        line.resume()
        line.step(3_000_000_000)
        self.assertAlmostEqual(line.position_mm, 200.0)

    def test_hold_freezes_issuing_but_keeps_expiring(self):
        controller, line = self.make_line()
        line.schedule("cell-a", 100)
        line.start(0)
        line.step(100)
        self.assertEqual(len(controller.pending_triggers()), 1)
        line.hold("jam")
        self.assertEqual(line.state, ConveyorState.HELD)
        self.assertEqual(line.hold_reason, "jam")
        line.schedule("cell-b", 150)
        self.assertEqual(line.step(160), [])  # held: nothing issued
        line.step(250)  # cell-a deadline (200) passes while held
        action = controller.get_action("run-1", "trg-000001")
        self.assertEqual(action.action, HOLD)
        line.resume()
        issued = line.step(260)
        self.assertEqual([t.cell_id for t in issued], ["cell-b"])

    def test_duplicate_schedule_skipped_not_fatal(self):
        controller, line = self.make_line()
        line.schedule("cell-a", 100)
        line.schedule("cell-a", 150)
        line.start(0)
        issued = line.step(200)
        self.assertEqual(len(issued), 1)
        self.assertEqual(len(controller.rejected), 1)
        self.assertEqual(controller.rejected[0].reason_codes, ("DUPLICATE_ID",))

    def test_backwards_time_rejected(self):
        _, line = self.make_line()
        line.start(100)
        with self.assertRaises(ValueError):
            line.step(99)

    def test_stop_is_terminal_and_drains(self):
        controller, line = self.make_line()
        line.schedule("cell-a", 100)
        line.start(0)
        line.step(100)
        actioned = line.stop(150)
        self.assertEqual(actioned, ["cell-a"])
        self.assertEqual(line.state, ConveyorState.STOPPED)
        with self.assertRaises(ValueError):
            line.schedule("cell-b", 200)
        with self.assertRaises(ValueError):
            line.stop(160)
        with self.assertRaises(ValueError):
            line.resume()

    def test_state_transitions_validated(self):
        _, line = self.make_line()
        with self.assertRaises(ValueError):
            line.resume()
        line.start(0)
        with self.assertRaises(ValueError):
            line.start(1)
        line.hold()
        with self.assertRaises(ValueError):
            line.hold()
        with self.assertRaises(ValueError):
            Conveyor(Controller(), "bad id!")
        with self.assertRaises(ValueError):
            Conveyor(Controller(), "run-1", belt_speed_mm_per_s=-1)

    def test_coarse_step_holds_new_trigger_same_step(self):
        """Regression: a step past a new trigger's deadline holds at once."""
        controller, line = self.make_line()  # budget_ns=100
        line.schedule("cell-a", 100)
        line.start(0)
        issued = line.step(300)
        self.assertEqual([t.trigger_id for t in issued], ["trg-000001"])
        self.assertEqual(issued[0].deadline_ns, 200)
        action = controller.get_action("run-1", "trg-000001")
        self.assertIsNotNone(action)
        self.assertEqual(action.action, HOLD)
        self.assertEqual(action.reason_codes, ("DEADLINE_EXCEEDED",))
        self.assertEqual(action.actioned_ns, 300)
        self.assertEqual(controller.pending_triggers(), [])

    def test_resume_after_long_hold_holds_overdue_same_step(self):
        controller, line = self.make_line()
        line.schedule("cell-a", 100)
        line.start(0)
        line.hold("jam")
        self.assertEqual(line.step(500), [])
        self.assertIsNone(controller.get_action("run-1", "trg-000001"))
        line.resume()
        issued = line.step(500)
        self.assertEqual([t.cell_id for t in issued], ["cell-a"])
        action = controller.get_action("run-1", issued[0].trigger_id)
        self.assertEqual(action.action, HOLD)
        self.assertEqual(action.reason_codes, ("DEADLINE_EXCEEDED",))
        self.assertEqual(action.actioned_ns, 500)
        self.assertEqual(controller.pending_triggers(), [])

    def test_overflow_action_stamped_with_step_time(self):
        controller = Controller(max_pending=1)
        line = Conveyor(controller, "run-1", budget_ns=100)
        line.schedule("cell-a", 100)
        line.schedule("cell-b", 150)
        line.start(0)
        line.step(100)
        self.assertEqual(len(controller.pending_triggers()), 1)
        line.step(160)
        action = controller.get_action("run-1", "trg-000002")
        self.assertEqual(action.action, HOLD)
        self.assertEqual(action.reason_codes, ("QUEUE_OVERFLOW",))
        self.assertEqual(action.actioned_ns, 160)


class StrictIdTests(unittest.TestCase):
    """Regression: malformed IDs are rejected before any action is reached.

    In particular, IDs with a trailing newline must not validate: Python
    ``$`` matches before a trailing newline, unlike the JSON Schema
    patterns the contract mirrors.
    """

    def test_newline_ids_rejected_in_constructors(self):
        with self.assertRaises(ValueError):
            Trigger("run-1\n", "trg-000001", "cell-000001", 100, 200)
        with self.assertRaises(ValueError):
            Trigger("run-1", "trg-000001\n", "cell-000001", 100, 200)
        with self.assertRaises(ValueError):
            Trigger("run-1", "trg-000001", "cell-000001\n", 100, 200)
        with self.assertRaises(ValueError):
            ControllerAction("run-1", "trg-000001\n", "cell-000001",
                             "res-000001", CONTINUE, True, (), 150, 200)
        with self.assertRaises(ValueError):
            ControllerAction("run-1", "trg-000001", "cell-000001",
                             "res-000001\n", CONTINUE, True, (), 150, 200)

    def test_newline_result_ids_cannot_continue(self):
        cases = [
            {"run_id": "run-1\n"},
            {"result_id": "res-000001\n"},
            {"trigger_id": "trg-000001\n"},
            {"cell_id": "cell-000001\n"},
        ]
        for kwargs in cases:
            with self.subTest(field=next(iter(kwargs))):
                c = Controller()
                c.trigger_event(make_trigger())
                rejected = c.submit_result(TestResult(**kwargs), 150)
                self.assertIsInstance(rejected, RejectedMessage)
                self.assertEqual(rejected.reason_codes, ("SCHEMA_INVALID",))
                self.assertEqual(len(c.pending_triggers()), 1)
        # The pending cell is still actionable with a corrected result.
        action = c.submit_result(TestResult(), 150)
        self.assertEqual(action.action, CONTINUE)

    def test_newline_ids_rejected_at_ingress(self):
        c = Controller()
        with self.assertRaises(ValueError):
            c.issue_trigger("run-1\n", "cell-000001", 0)
        with self.assertRaises(ValueError):
            c.issue_trigger("run-1", "cell-000001\n", 0)
        # Rejected issues consume no sequence numbers.
        first = c.issue_trigger("run-1", "cell-000001", 0, budget_ns=100)
        self.assertEqual(first.trigger_id, "trg-000001")
        with self.assertRaises(ValueError):
            Conveyor(Controller(), "run-1\n")
        with self.assertRaises(ValueError):
            Conveyor(Controller(), "run-1").schedule("cell-a\n", 100)

    def test_id_format_boundaries(self):
        ok_64 = "a" * 64
        trig = Trigger("run-1", ok_64, "cell-000001", 100, 200)
        self.assertEqual(trig.trigger_id, ok_64)
        dotted = Trigger("run-1", "trg-000001", "a._-b", 100, 200)
        self.assertEqual(dotted.cell_id, "a._-b")
        for bad in ("a" * 65, "-lead", "_lead", ".lead", "has space",
                    "trail\n", "tab\there"):
            with self.subTest(cell_id=repr(bad)[:20]):
                with self.assertRaises(ValueError):
                    Trigger("run-1", "trg-000001", bad, 100, 200)


class SerializationTests(unittest.TestCase):
    def test_trigger_roundtrip(self):
        trig = make_trigger()
        clone = Trigger.from_dict(trig.to_dict())
        self.assertEqual(clone, trig)
        self.assertEqual(clone.to_dict()["schema_version"], "1.0")
        with self.assertRaises(ValueError):
            Trigger.from_dict({"schema_version": "2.0"})
        with self.assertRaises(ValueError):
            Trigger.from_dict({"schema_version": "1.0"})
        with self.assertRaises(ValueError):
            Trigger.from_dict({"run_id": "run-1"})

    def test_action_roundtrip(self):
        c = Controller()
        c.trigger_event(make_trigger())
        action = c.submit_result(TestResult(), 150)
        clone = ControllerAction.from_dict(action.to_dict())
        self.assertEqual(clone, action)
        with self.assertRaises(ValueError):
            ControllerAction.from_dict({"schema_version": "2.0"})
        # Schema invariants enforced: result-less or late actions hold.
        with self.assertRaises(ValueError):
            ControllerAction("run-1", "trg-000001", "cell-000001", None,
                             CONTINUE, True, (), 150, 200)
        with self.assertRaises(ValueError):
            ControllerAction("run-1", "trg-000001", "cell-000001", "res-000001",
                             CONTINUE, False, (), 150, 200)
        # On-time actions cannot be actioned past their deadline.
        with self.assertRaises(ValueError):
            ControllerAction("run-1", "trg-000001", "cell-000001", "res-000001",
                             CONTINUE, True, (), 250, 200)
        boundary = ControllerAction("run-1", "trg-000001", "cell-000001",
                                    "res-000001", CONTINUE, True, (), 200, 200)
        self.assertTrue(boundary.on_time)

    def test_compatible_minor_versions_accepted(self):
        """Regression: 1.x controller records must load, not raise."""
        trig = Trigger.from_dict(
            {**make_trigger().to_dict(), "schema_version": "1.7"})
        self.assertEqual(trig.schema_version, "1.7")
        self.assertEqual(Trigger.from_dict(trig.to_dict()), trig)
        made = Trigger("run-1", "trg-000001", "cell-000001", 100, 200,
                       schema_version="1.10")
        self.assertEqual(made.schema_version, "1.10")
        c = Controller()
        c.trigger_event(make_trigger())
        action = c.submit_result(TestResult(), 150)
        clone = ControllerAction.from_dict(
            {**action.to_dict(), "schema_version": "1.7"})
        self.assertEqual(clone.schema_version, "1.7")
        self.assertEqual(ControllerAction.from_dict(clone.to_dict()), clone)

    def test_malformed_schema_versions_rejected(self):
        """Constructors and readers share one strict version rule."""
        base_trigger = make_trigger().to_dict()
        c = Controller()
        c.trigger_event(make_trigger())
        base_action = c.submit_result(TestResult(), 150).to_dict()
        for bad in ("1", "1.", "1.0rc1", "1.0 ", "01.0", "2.0"):
            with self.subTest(version=bad):
                with self.assertRaises(ValueError):
                    Trigger.from_dict({**base_trigger, "schema_version": bad})
                with self.assertRaises(ValueError):
                    Trigger("run-1", "trg-000001", "cell-000001", 100, 200,
                            schema_version=bad)
                with self.assertRaises(ValueError):
                    ControllerAction.from_dict(
                        {**base_action, "schema_version": bad})

    def test_emitted_records_default_to_current_schema(self):
        c = Controller()
        issued = c.issue_trigger("run-1", "cell-000001", 0, budget_ns=100)
        self.assertEqual(issued.schema_version, "1.0")
        c.trigger_event(make_trigger(trigger_id="trg-000002",
                                     cell="cell-000002"))
        action = c.submit_result(TestResult(
            trigger_id="trg-000002", cell_id="cell-000002",
            result_id="res-000002"), 150)
        self.assertEqual(action.schema_version, "1.0")

    def test_rejection_record(self):
        c = Controller()
        rejected = c.submit_result(TestResult(), 150)
        self.assertEqual(c.rejected, [rejected])
        record = rejected.to_dict()
        self.assertEqual(record["reason_codes"], ["UNKNOWN_ID"])
        self.assertEqual(record["at_ns"], 150)
        with self.assertRaises(ValueError):
            RejectedMessage("run-1", "result", {}, (), 0)


class OpcUaAdapterTests(unittest.TestCase):
    def publish_action(self, decision=Decision.PASS, now=150):
        c = Controller()
        c.trigger_event(make_trigger())
        return c.submit_result(TestResult(decision=decision), now)

    def test_publish_mapping(self):
        transport = InMemoryTransport()
        adapter = OpcUaAdapter(transport)
        mapping = adapter.publish(self.publish_action())
        base = "CellTwin.trg-000001"
        self.assertEqual(mapping[f"{base}.action"], "continue")
        self.assertEqual(mapping[f"{base}.cell_id"], "cell-000001")
        self.assertEqual(mapping[f"{base}.result_id"], "res-000001")
        self.assertTrue(mapping[f"{base}.on_time"])
        self.assertEqual(mapping[f"{base}.reason_codes"], "")
        self.assertEqual(mapping[f"{base}.actioned_ns"], 150)
        self.assertEqual(mapping[f"{base}.deadline_ns"], 200)
        self.assertEqual(transport.nodes, mapping)
        self.assertEqual(adapter.published, ["trg-000001"])

    def test_publish_expiry_hold(self):
        c = Controller()
        c.trigger_event(make_trigger())
        c.expire(201)
        adapter = OpcUaAdapter(InMemoryTransport(), node_prefix="Line1")
        mapping = adapter.publish(c.get_action("run-1", "trg-000001"))
        base = "Line1.trg-000001"
        self.assertEqual(mapping[f"{base}.action"], "hold")
        self.assertEqual(mapping[f"{base}.result_id"], "")
        self.assertFalse(mapping[f"{base}.on_time"])
        self.assertEqual(mapping[f"{base}.reason_codes"], "DEADLINE_EXCEEDED")

    def test_publish_refuses_unknown_action_and_writes_nothing(self):
        class Bogus:
            def to_dict(self):
                return {"action": "launch", "trigger_id": "trg-000001"}

        transport = InMemoryTransport()
        with self.assertRaises(ValueError):
            OpcUaAdapter(transport).publish(Bogus())
        self.assertEqual(transport.nodes, {})
        with self.assertRaises(TypeError):
            OpcUaAdapter(transport).publish(object())
        with self.assertRaises(TypeError):
            OpcUaAdapter(object())

    def test_publish_refuses_corrupt_records_and_writes_nothing(self):
        """Impossible combinations and mistyped fields never reach the PLC."""
        base = {
            "trigger_id": "trg-000001", "cell_id": "cell-000001",
            "result_id": "res-000001", "action": "continue", "on_time": True,
            "reason_codes": [], "actioned_ns": 150, "deadline_ns": 200,
        }
        corrupt = [
            {"on_time": False},              # late result must be hold
            {"action": "reject", "on_time": False},
            {"result_id": None},             # result-less action must be hold
            {"reason_codes": "ABC"},         # must be a list/tuple of codes
            {"reason_codes": ["OK", 42]},
            {"reason_codes": [""]},
            {"on_time": 1},                  # strict bool, no truthy ints
            {"cell_id": ""},
            {"result_id": ""},
            {"actioned_ns": 150.0},
            {"deadline_ns": True},
            {"actioned_ns": None},
        ]
        for mutation in corrupt:
            with self.subTest(mutation=mutation):
                record = dict(base)
                record.update(mutation)

                class Forged:
                    def to_dict(self, _record=record):
                        return dict(_record)

                transport = InMemoryTransport()
                adapter = OpcUaAdapter(transport)
                with self.assertRaises(ValueError):
                    adapter.publish(Forged())
                self.assertEqual(transport.nodes, {})
                self.assertEqual(adapter.published, [])

    def test_publish_refuses_missing_fields_and_non_dict(self):
        base = {
            "trigger_id": "trg-000001", "cell_id": "cell-000001",
            "result_id": "res-000001", "action": "continue", "on_time": True,
            "reason_codes": [], "actioned_ns": 150, "deadline_ns": 200,
        }
        for missing in base:
            with self.subTest(missing=missing):
                record = {k: v for k, v in base.items() if k != missing}

                class Partial:
                    def to_dict(self, _record=record):
                        return dict(_record)

                transport = InMemoryTransport()
                with self.assertRaises(ValueError):
                    OpcUaAdapter(transport).publish(Partial())
                self.assertEqual(transport.nodes, {})

        class NotADict:
            def to_dict(self):
                return ["continue"]

        with self.assertRaises(TypeError):
            OpcUaAdapter(InMemoryTransport()).publish(NotADict())

    def test_publish_refuses_on_time_past_deadline_and_writes_nothing(self):
        """Regression: on_time with actioned_ns past deadline is corrupt."""
        record = {
            "trigger_id": "trg-000001", "cell_id": "cell-000001",
            "result_id": "res-000001", "action": "continue", "on_time": True,
            "reason_codes": [], "actioned_ns": 250, "deadline_ns": 200,
        }

        class Skewed:
            def to_dict(self, _record=record):
                return dict(_record)

        transport = InMemoryTransport()
        adapter = OpcUaAdapter(transport)
        with self.assertRaises(ValueError):
            adapter.publish(Skewed())
        self.assertEqual(transport.nodes, {})
        self.assertEqual(adapter.published, [])
        # The inclusive boundary still publishes: actioned == deadline.
        record["actioned_ns"] = 200
        mapping = adapter.publish(Skewed())
        self.assertEqual(mapping["CellTwin.trg-000001.action"], "continue")
        self.assertEqual(adapter.published, ["trg-000001"])

    def test_asyncua_transport_labeled_untested(self):
        from controls import opcua_adapter

        self.assertEqual(opcua_adapter.INTEROP_STATUS, "untested-live-interop")
        try:
            import asyncua  # noqa: F401
        except ImportError:
            transport = AsyncUaTransport("opc.tcp://localhost:4840")
            with self.assertRaises(AdapterUnavailableError):
                transport.connect()
        else:
            self.skipTest("asyncua installed; live interop still untested here")
        with self.assertRaises(AdapterUnavailableError):
            AsyncUaTransport("opc.tcp://localhost:4840").write_node("n", 1)


class OpcUaStrictValidationTests(unittest.TestCase):
    """Regression: malformed IDs/versions never reach OPC UA node writes."""

    def base_record(self, **overrides):
        record = {
            "trigger_id": "trg-000001", "cell_id": "cell-000001",
            "result_id": "res-000001", "action": "continue", "on_time": True,
            "reason_codes": [], "actioned_ns": 150, "deadline_ns": 200,
        }
        record.update(overrides)
        return record

    def publish_record(self, record):
        class Forged:
            def to_dict(self, _record=record):
                return dict(_record)

        transport = InMemoryTransport()
        adapter = OpcUaAdapter(transport)
        return transport, adapter, Forged()

    def test_publish_refuses_malformed_ids(self):
        bad_ids = ["bad id!", "trg-000001\n", "-lead", "a" * 65, "", 123,
                   None]
        for field in ("trigger_id", "cell_id", "result_id"):
            for bad in bad_ids:
                with self.subTest(field=field, value=repr(bad)[:20]):
                    transport, adapter, forged = self.publish_record(
                        self.base_record(**{field: bad}))
                    with self.assertRaises(ValueError):
                        adapter.publish(forged)
                    self.assertEqual(transport.nodes, {})
                    self.assertEqual(adapter.published, [])
        # Null result_id still means an expiry hold, which publishes.
        transport, adapter, forged = self.publish_record(self.base_record(
            result_id=None, action="hold", on_time=False,
            reason_codes=["DEADLINE_EXCEEDED"]))
        mapping = adapter.publish(forged)
        self.assertEqual(mapping["CellTwin.trg-000001.result_id"], "")

    def test_publish_checks_present_schema_version(self):
        for bad in ("2.0", "1", "1.", "1.0rc1", "1.0\n", 2, "", None):
            with self.subTest(version=repr(bad)[:20]):
                transport, adapter, forged = self.publish_record(
                    self.base_record(schema_version=bad))
                with self.assertRaises(ValueError):
                    adapter.publish(forged)
                self.assertEqual(transport.nodes, {})
                self.assertEqual(adapter.published, [])
        for good in ("1.0", "1.7"):
            with self.subTest(version=good):
                transport, adapter, forged = self.publish_record(
                    self.base_record(schema_version=good))
                mapping = adapter.publish(forged)
                self.assertEqual(
                    mapping["CellTwin.trg-000001.action"], "continue")


if __name__ == "__main__":
    unittest.main()
