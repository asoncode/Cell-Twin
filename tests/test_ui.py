"""Operator dashboard tests: read-only data access and Plotly builders.

No Streamlit runtime, browser, or demo run is needed. Databases are built
through the real ResultStore writer, so the suite exercises the exact schema
the pipeline persists.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from celltwin.controls import ControllerAction, RejectedMessage, Trigger
from celltwin.pipeline import InspectionResult, ResultStore
from ui import data as ui_data

try:
    from ui import figures as ui_figures

    _HAS_PLOTLY = True
except ImportError:  # plotly absent: figure and app-render checks skip
    ui_figures = None  # type: ignore[assignment]
    _HAS_PLOTLY = False

try:
    from streamlit.testing.v1 import AppTest

    _HAS_APPTEST = True
except ImportError:  # streamlit absent: headless AppTest checks skip
    AppTest = None  # type: ignore[assignment]
    _HAS_APPTEST = False

needs_plotly = unittest.skipUnless(_HAS_PLOTLY, "plotly not installed")

#: Absolute path to the dashboard entry point. Newer Streamlit resolves
#: AppTest.from_file() relatives against the calling file, not the cwd.
_APP_PATH = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")

RUN_ID = "run-9-ui"
CRITERIA = {
    "diameter_mm": {"nominal": 46.0, "tolerance": 0.15},
    "height_mm": {"nominal": 80.0, "tolerance": 0.15},
}


def _measurement(
    diameter: float | None = 46.02,
    height: float | None = 79.97,
    ovality: float | None = 0.04,
) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": RUN_ID,
        "status": "ok",
        "reason_codes": [],
        "diameter_mm": diameter,
        "height_mm": height,
        "ovality_mm": ovality,
        "uncertainty_mm": 0.05,
        "per_quantity_uncertainty_mm": {
            "diameter_mm": 0.05,
            "height_mm": 0.04,
            "ovality_mm": 0.06,
        },
        "coverage": 0.94,
        "features": [
            {
                "name": "dent_depth_mm",
                "value": None,
                "observable": False,
                "reason_codes": ["NOT_OBSERVABLE"],
            }
        ],
    }


def _timing(base_ns: int, decided_ns: int) -> dict:
    return {
        "trigger_ns": base_ns,
        "acquired_ns": base_ns + 10_000_000,
        "reconstructed_ns": base_ns + 100_000_000,
        "measured_ns": base_ns + 110_000_000,
        "decided_ns": decided_ns,
        "actioned_ns": None,
    }


def build_database(path: Path) -> Path:
    """Write a 4-cell database: pass, inconclusive, fail, late hold."""
    db_path = path / "results" / "celltwin.sqlite"
    store = ResultStore(db_path)
    store.open({"schema_version": "1.0", "run_id": RUN_ID, "seed": "9"})
    cells = [
        # (cell, decision, result codes, measurement, action, on_time, decided_ns)
        ("cell-000001", "pass", [], _measurement(), "continue", True, 1_200_000_000),
        ("cell-000002", "inconclusive", ["UNCERTAIN"], _measurement(ovality=None),
         "hold", True, 2_200_000_000),
        ("cell-000003", "fail", [], _measurement(diameter=46.40), "reject", True,
         3_200_000_000),
        ("cell-000004", "inconclusive", ["DEADLINE_EXCEEDED"], None, "hold", False,
         5_500_000_000),
    ]
    for index, (cell_id, decision, codes, measurement, action, on_time, decided) in enumerate(cells):
        trigger_id = f"trg-{index + 1:06d}"
        trigger_ns = (index + 1) * 1_000_000_000
        trigger = Trigger(RUN_ID, trigger_id, cell_id, trigger_ns, trigger_ns + 1_000_000_000)
        store.add_trigger(trigger)
        timing = _timing(trigger_ns, decided)
        if measurement is None:
            timing["reconstructed_ns"] = None
            timing["measured_ns"] = None
        result = InspectionResult(
            RUN_ID, f"res-{index + 1:06d}", trigger_id, cell_id, decision, codes,
            dict(CRITERIA), 0.8, measurement,
            {"image_refs": {"cam0": f"cells/{cell_id}/cam0.png"},
             "calibration_ref": "derived/calibration.json"},
            timing, trigger_ns + 1_000_000_000,
            {"celltwin_version": "0.1.0", "git_commit": None, "native_used": False},
        )
        store.finish(
            trigger, result,
            ControllerAction(RUN_ID, trigger_id, cell_id, result.result_id, action,
                             on_time, tuple(codes), decided + 1_000_000,
                             trigger_ns + 1_000_000_000),
            "MEASURED",
        )
    store.add_rejection(
        RejectedMessage(RUN_ID, "trigger", {"cell_id": "cell-000002"},
                        ("DUPLICATE_ID",), 2_500_000_000)
    )
    store.close()
    return db_path


class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = build_database(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_meta(self) -> None:
        meta = ui_data.read_meta(self.db)
        self.assertEqual(meta["run_id"], RUN_ID)
        self.assertEqual(meta["seed"], "9")

    def test_read_results_newest_first(self) -> None:
        records = ui_data.read_results(self.db)
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["cell_id"], "cell-000004")
        self.assertEqual(records[-1]["cell_id"], "cell-000001")
        self.assertEqual(len(ui_data.read_results(self.db, limit=2)), 2)

    def test_read_results_invalid_limit(self) -> None:
        for bad in (0, -1, "10", 2.5, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ui_data.read_results(self.db, limit=bad)

    def test_read_results_missing_database(self) -> None:
        with self.assertRaises(ui_data.DatabaseError) as ctx:
            ui_data.read_results(Path(self.tmp.name) / "absent.sqlite")
        self.assertIn("No results database", str(ctx.exception))

    def test_read_actions(self) -> None:
        actions = ui_data.read_actions(self.db)
        self.assertEqual([a["cell_id"] for a in actions],
                         ["cell-000004", "cell-000003", "cell-000002", "cell-000001"])
        self.assertEqual(actions[0]["action"], "hold")
        self.assertIs(actions[0]["on_time"], False)
        self.assertEqual(actions[1]["action"], "reject")
        self.assertIs(actions[1]["on_time"], True)

    def test_read_history_joins_actions(self) -> None:
        history = ui_data.read_history(self.db)
        self.assertEqual(len(history), 4)
        for entry in history:
            self.assertIsNotNone(entry["action"])
            self.assertEqual(entry["action"]["cell_id"], entry["result"]["cell_id"])
            self.assertEqual(entry["action"]["trigger_id"], entry["result"]["trigger_id"])

    def test_read_history_missing_action_row(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            db_path = build_database(Path(name))
            connection = sqlite3.connect(db_path)
            try:
                connection.execute(
                    "DELETE FROM controller_actions WHERE cell_id = 'cell-000001'")
                connection.commit()
            finally:
                connection.close()
            history = ui_data.read_history(db_path)
            oldest = [e for e in history if e["result"]["cell_id"] == "cell-000001"][0]
            self.assertIsNone(oldest["action"])

    def test_read_history_joins_actions_outside_newest_action_window(self) -> None:
        # decided_ns order (newest first): cell-new, cell-old. actioned_ns
        # order (newest first): cell-old, cell-new — an older held cell
        # actioned during a late drain. A parallel newest-N action query
        # would miss cell-new's stored action; the key-based join must not.
        with tempfile.TemporaryDirectory() as name:
            db_path = Path(name) / "results" / "celltwin.sqlite"
            store = ResultStore(db_path)
            store.open({"schema_version": "1.0", "run_id": RUN_ID})
            old_trigger = Trigger(RUN_ID, "trg-000001", "cell-old", 0, 10_000_000_000)
            new_trigger = Trigger(
                RUN_ID, "trg-000002", "cell-new", 1_000_000_000, 11_000_000_000)
            store.add_trigger(old_trigger)
            store.add_trigger(new_trigger)
            store.finish(
                old_trigger,
                InspectionResult(
                    RUN_ID, "res-000001", "trg-000001", "cell-old", "inconclusive",
                    ["UNCERTAIN"], dict(CRITERIA), 0.8, _measurement(),
                    {"image_refs": {}, "calibration_ref": "derived/calibration.json"},
                    _timing(0, 1_000_000_000), 10_000_000_000,
                    {"celltwin_version": "0.1.0", "git_commit": None,
                     "native_used": False},
                ),
                ControllerAction(RUN_ID, "trg-000001", "cell-old", "res-000001",
                                 "hold", True, ("UNCERTAIN",), 9_000_000_000,
                                 10_000_000_000),
                "MEASURED",
            )
            store.finish(
                new_trigger,
                InspectionResult(
                    RUN_ID, "res-000002", "trg-000002", "cell-new", "pass", [],
                    dict(CRITERIA), 0.8, _measurement(),
                    {"image_refs": {}, "calibration_ref": "derived/calibration.json"},
                    _timing(1_000_000_000, 2_000_000_000), 11_000_000_000,
                    {"celltwin_version": "0.1.0", "git_commit": None,
                     "native_used": False},
                ),
                ControllerAction(RUN_ID, "trg-000002", "cell-new", "res-000002",
                                 "continue", True, (), 2_001_000_000,
                                 11_000_000_000),
                "MEASURED",
            )
            store.close()
            # Sanity: the two newest-1 windows genuinely diverge here.
            self.assertEqual(ui_data.read_results(db_path, limit=1)[0]["cell_id"],
                             "cell-new")
            self.assertEqual(ui_data.read_actions(db_path, limit=1)[0]["cell_id"],
                             "cell-old")
            history = ui_data.read_history(db_path, limit=1)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["result"]["cell_id"], "cell-new")
        self.assertIsNotNone(history[0]["action"])
        assert history[0]["action"] is not None
        self.assertEqual(history[0]["action"]["cell_id"], "cell-new")
        self.assertEqual(history[0]["action"]["action"], "continue")

    def test_read_transitions_oldest_first(self) -> None:
        transitions = ui_data.read_transitions(self.db, cell_id="cell-000001")
        states = [t["to_state"] for t in transitions]
        self.assertEqual(states, ["TRIGGERED", "DECIDED", "ACTIONED"])
        self.assertTrue(all(t["cell_id"] == "cell-000001" for t in transitions))
        self.assertEqual(len(ui_data.read_transitions(self.db)), 12)

    def test_read_rejections(self) -> None:
        rejections = ui_data.read_rejections(self.db)
        self.assertEqual(len(rejections), 1)
        self.assertEqual(rejections[0]["kind"], "trigger")
        self.assertEqual(rejections[0]["reason_codes"], ["DUPLICATE_ID"])

    def test_collect_alarms_from_real_records(self) -> None:
        alarms = ui_data.collect_alarms(self.db)
        by_cell = {}
        for alarm in alarms:
            by_cell.setdefault(alarm["cell_id"], []).append(alarm)
        # Passing on-time cell raises nothing.
        self.assertNotIn("cell-000001", by_cell)
        # Inconclusive, fail, late hold and the duplicate trigger all alarm.
        self.assertEqual(
            {(a["severity"], a["code"]) for a in by_cell["cell-000002"]},
            {("warning", "UNCERTAIN"), ("warning", "DUPLICATE_ID")},
        )
        self.assertIn(("error", "FAIL"),
                      {(a["severity"], a["code"]) for a in by_cell["cell-000003"]})
        late = {(a["severity"], a["code"]) for a in by_cell["cell-000004"]}
        self.assertIn(("warning", "DEADLINE_EXCEEDED"), late)
        self.assertIn(("error", "LATE_ACTION"), late)
        # Newest first.
        stamps = [a["at_ns"] or 0 for a in alarms]
        self.assertEqual(stamps, sorted(stamps, reverse=True))

    def test_reads_do_not_modify_database(self) -> None:
        before = hashlib.sha256(self.db.read_bytes()).hexdigest()
        ui_data.read_meta(self.db)
        ui_data.read_results(self.db)
        ui_data.read_actions(self.db)
        ui_data.read_history(self.db)
        ui_data.read_transitions(self.db)
        ui_data.read_rejections(self.db)
        ui_data.collect_alarms(self.db)
        self.assertEqual(hashlib.sha256(self.db.read_bytes()).hexdigest(), before)

    def test_read_connection_rejects_writes(self) -> None:
        with ui_data._readonly(self.db) as connection:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("CREATE TABLE probe_write (x INTEGER)")

    def test_empty_database_returns_empty_lists(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            db_path = Path(name) / "empty.sqlite"
            store = ResultStore(db_path)
            store.open({"schema_version": "1.0", "run_id": RUN_ID})
            store.close()
            self.assertEqual(ui_data.read_results(db_path), [])
            self.assertEqual(ui_data.read_history(db_path), [])
            self.assertEqual(ui_data.collect_alarms(db_path), [])
            self.assertEqual(ui_data.read_rejections(db_path), [])

    def test_foreign_database_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            db_path = Path(name) / "foreign.sqlite"
            connection = sqlite3.connect(db_path)
            try:
                connection.execute("CREATE TABLE other (x INTEGER)")
                connection.commit()
            finally:
                connection.close()
            with self.assertRaises(ui_data.DatabaseError):
                ui_data.read_results(db_path)
            with self.assertRaises(ui_data.DatabaseError):
                ui_data.read_meta(db_path)


class PointsTests(unittest.TestCase):
    def test_load_points_preview_caps_and_repeats(self) -> None:
        points = np.random.default_rng(9).uniform(-40, 90, size=(10000, 3))
        with tempfile.TemporaryDirectory() as name:
            npz = Path(name) / "cell-000001.npz"
            np.savez_compressed(npz, points_mm=points)
            first, error = ui_data.load_points_preview(npz, max_points=5000)
            second, _ = ui_data.load_points_preview(npz, max_points=5000)
        self.assertIsNone(error)
        assert first is not None and second is not None
        self.assertEqual(first.dtype, np.float64)
        self.assertLessEqual(len(first), 5000)
        np.testing.assert_array_equal(first, second)  # deterministic stride

    def test_load_points_preview_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            points, reason = ui_data.load_points_preview(Path(name) / "absent.npz")
        self.assertIsNone(points)
        self.assertIn("No reconstruction file", reason or "")

    def test_load_points_preview_invalid_files(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            junk = root / "junk.npz"
            junk.write_text("not a zip")
            points, reason = ui_data.load_points_preview(junk)
            self.assertIsNone(points)
            self.assertIn("Could not read", reason or "")
            nokey = root / "nokey.npz"
            np.savez_compressed(nokey, other=np.zeros((4, 3)))
            points, reason = ui_data.load_points_preview(nokey)
            self.assertIsNone(points)
            self.assertIn("no points_mm", reason or "")
            bad = root / "bad.npz"
            np.savez_compressed(bad, points_mm=np.full((4, 3), np.inf))
            points, reason = ui_data.load_points_preview(bad)
            self.assertIsNone(points)
            self.assertIn("invalid points_mm", reason or "")

    def test_load_points_preview_bad_max(self) -> None:
        with self.assertRaises(ValueError):
            ui_data.load_points_preview("x.npz", max_points=0)

    def test_summarize_points(self) -> None:
        summary = ui_data.summarize_points(np.array([[0.0, 1.0, 2.0], [3.0, 5.0, 9.0]]))
        assert summary is not None
        self.assertEqual(summary["n_points"], 2)
        self.assertEqual(summary["min_mm"], [0.0, 1.0, 2.0])
        self.assertEqual(summary["max_mm"], [3.0, 5.0, 9.0])
        self.assertEqual(summary["extent_mm"], [3.0, 4.0, 7.0])
        self.assertIsNone(ui_data.summarize_points(None))
        self.assertIsNone(ui_data.summarize_points(np.zeros((0, 3))))


class LatencyTests(unittest.TestCase):
    def test_stage_latencies_ms(self) -> None:
        record = {"timing_ns": _timing(1_000_000_000, 1_200_000_000)}
        self.assertEqual(
            ui_data.stage_latencies_ms(record),
            {"acquire_ms": 10.0, "reconstruct_ms": 90.0,
             "measure_ms": 10.0, "decide_ms": 90.0},
        )

    def test_stage_latencies_missing_stages(self) -> None:
        record = {"timing_ns": {"trigger_ns": 5, "acquired_ns": None,
                                "reconstructed_ns": None, "measured_ns": None,
                                "decided_ns": 9}}
        latencies = ui_data.stage_latencies_ms(record)
        self.assertEqual(set(latencies), {"acquire_ms", "reconstruct_ms",
                                          "measure_ms", "decide_ms"})
        self.assertTrue(all(value is None for value in latencies.values()))
        self.assertEqual(ui_data.format_duration_ms(None), "not recorded")
        self.assertEqual(ui_data.format_duration_ms(1.23456), "1.235 ms")


def _history_entry(cell_id: str, decision: str,
                   measurement: dict | None = None,
                   action: str | None = "hold") -> dict:
    record = {
        "run_id": RUN_ID, "result_id": "res-000001", "trigger_id": "trg-000001",
        "cell_id": cell_id, "decision": decision, "reason_codes": [],
        "criteria": dict(CRITERIA), "min_coverage": 0.8, "measurement": measurement,
        "inputs": {}, "timing_ns": _timing(1_000_000_000, 1_200_000_000),
        "deadline_ns": 2_000_000_000, "software": {}, "schema_version": "1.0",
    }
    action_row = None
    if action is not None:
        action_row = {"run_id": RUN_ID, "trigger_id": "trg-000001", "cell_id": cell_id,
                      "result_id": "res-000001", "action": action, "on_time": True,
                      "reason_codes": [], "actioned_ns": 1_201_000_000}
    return {"result": record, "action": action_row}


@needs_plotly
class FigureTests(unittest.TestCase):
    def test_measurement_history_with_criteria_band(self) -> None:
        history = [
            _history_entry("cell-000002", "pass", _measurement(diameter=46.05)),
            _history_entry("cell-000001", "pass", _measurement(diameter=46.02)),
        ]
        figure = ui_figures.measurement_history_figure(history, "diameter_mm")
        names = [trace.name for trace in figure.data]
        self.assertIn("measured ± expanded uncertainty (k=2)", names)
        self.assertTrue(any("nominal 46.0" in (name or "") for name in names))
        self.assertIn("nominal 46.0", figure.layout.title.text)

    def test_measurement_history_empty(self) -> None:
        figure = ui_figures.measurement_history_figure(
            [_history_entry("cell-000001", "inconclusive", None)], "diameter_mm")
        self.assertEqual(len(figure.data), 0)
        self.assertIn("No stored diameter", figure.layout.annotations[0].text)

    def test_measurement_history_unknown_quantity(self) -> None:
        figure = ui_figures.measurement_history_figure([], "dent_depth_mm")
        self.assertIn("Unknown quantity", figure.layout.annotations[0].text)

    def test_measurement_history_missing_uncertainty(self) -> None:
        measurement = _measurement()
        measurement["uncertainty_mm"] = None
        measurement["per_quantity_uncertainty_mm"] = {}
        figure = ui_figures.measurement_history_figure(
            [_history_entry("cell-000001", "pass", measurement)], "diameter_mm")
        names = [trace.name for trace in figure.data]
        self.assertIn("measured (uncertainty not recorded)", names)
        self.assertNotIn("measured ± expanded uncertainty (k=2)", names)

    def test_decision_counts(self) -> None:
        history = [
            _history_entry("cell-000003", "fail", _measurement(), "reject"),
            _history_entry("cell-000002", "inconclusive", _measurement(), "hold"),
            _history_entry("cell-000001", "pass", _measurement(), None),
        ]
        figure = ui_figures.decision_counts_figure(history)
        decisions = {x: y for x, y in zip(figure.data[0].x, figure.data[0].y)}
        actions = {x: y for x, y in zip(figure.data[1].x, figure.data[1].y)}
        self.assertEqual(decisions, {"pass": 1, "fail": 1, "inconclusive": 1})
        self.assertEqual(actions["reject"], 1)
        self.assertEqual(actions["hold"], 1)
        self.assertEqual(actions["no action row"], 1)

    def test_decision_counts_empty(self) -> None:
        figure = ui_figures.decision_counts_figure([])
        self.assertIn("No inspection records", figure.layout.annotations[0].text)

    def test_latency_figure_and_empty(self) -> None:
        history = [_history_entry("cell-000001", "pass", _measurement())]
        figure = ui_figures.latency_figure(history)
        self.assertEqual(len(figure.data), 4)  # one trace per stage
        empty = ui_figures.latency_figure([])
        self.assertIn("No stored stage timestamps", empty.layout.annotations[0].text)

    def test_points_figure(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 80.0]])
        figure = ui_figures.points_figure(points, "cell-000001")
        self.assertEqual(figure.data[0].type, "scatter3d")
        self.assertIn("world X (mm", figure.layout.scene.xaxis.title.text)
        missing = ui_figures.points_figure(None, "cell-000009")
        self.assertIn("No reconstructed points", missing.layout.annotations[0].text)


class AppTests(unittest.TestCase):
    def test_app_compiles_without_running_streamlit(self) -> None:
        source = Path("ui/app.py").read_text()
        compile(source, "ui/app.py", "exec")
        self.assertIn("streamlit run ui/app.py", source)

    def test_data_layer_has_no_streamlit_dependency(self) -> None:
        for name in ("ui/data.py", "ui/figures.py"):
            self.assertNotIn("streamlit", Path(name).read_text())

    def test_read_failures_have_no_false_empty_state(self) -> None:
        # Alarm, rejection and transition reads must degrade to "unknown"
        # (None), never to an empty list that would render a false all-clear
        # or "no records" note next to the error.
        source = Path("ui/app.py").read_text()
        for variable in ("active", "rejections", "transitions"):
            self.assertIn(f"{variable} = None", source, msg=variable)
            self.assertIn(f"elif {variable} is not None:", source, msg=variable)

    def test_demo_command_matches_documented_settings(self) -> None:
        # The UI's demo guidance must quote the documented demo invocation,
        # including the --config that selects the 10 s budget / 1 mm voxels.
        command = ui_data.DEMO_COMMAND
        self.assertIn("--demo", command)
        self.assertIn("--config docs/platform/demo.json", command)
        demo_config = json.loads(Path("docs/platform/demo.json").read_text())
        self.assertEqual(demo_config["inspection_budget_ns"], 10_000_000_000)
        self.assertEqual(demo_config["voxel_size_mm"], 1.0)
        for doc in ("docs/ui/README.md", "ui/README.md"):
            self.assertIn(command, Path(doc).read_text(), msg=doc)
        self.assertIn("ui_data.DEMO_COMMAND", Path("ui/app.py").read_text())
        with self.assertRaises(ui_data.DatabaseError) as ctx:
            ui_data.read_results(Path("absent-dir/absent.sqlite"))
        self.assertIn(command, str(ctx.exception))


#: Headless app runner for the import-path regression test. It emulates
#: `streamlit run ui/app.py` as a console script (cwd absent from sys.path,
#: only the script directory added) with streamlit itself stubbed out, so no
#: server or browser is needed. The app path arrives as argv[1]; the sidebar
#: run directory arrives via CELLTWIN_UI_TEST_RUNDIR.
_STUB_CHILD = textwrap.dedent(
    """\
    import os
    import runpy
    import sys
    import types

    APP = os.path.abspath(sys.argv[1])
    ROOT = os.path.dirname(os.path.dirname(APP))
    RUNDIR = os.environ["CELLTWIN_UI_TEST_RUNDIR"]
    # Console-script conditions: drop the cwd entry and anything under the
    # repo root, then add only the script directory (streamlit._fix_sys_path).
    sys.path = [
        entry for entry in sys.path
        if entry not in ("", ROOT) and not entry.startswith(ROOT + os.sep)
    ]
    sys.path.insert(0, os.path.dirname(APP))

    class _Stop(Exception):
        pass

    _errors: list = []
    _counts = {"dataframe": 0, "plotly_chart": 0, "image": 0}

    class _Block:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __getattr__(self, name):
            return getattr(_impl, name)

    class _Sidebar:
        def header(self, *args, **kwargs):
            return None

        def text_input(self, label, value="", **kwargs):
            return RUNDIR

        def slider(self, label, min_value=None, max_value=None, value=None,
                   **kwargs):
            return value

        def button(self, *args, **kwargs):
            return False

    class _Impl:
        def __init__(self):
            self.sidebar = _Sidebar()

        def set_page_config(self, *args, **kwargs):
            return None

        def title(self, *args, **kwargs):
            return None

        def caption(self, *args, **kwargs):
            return None

        def error(self, message, **kwargs):
            _errors.append(str(message))
            return None

        def stop(self):
            raise _Stop()

        def info(self, *args, **kwargs):
            return None

        def success(self, *args, **kwargs):
            return None

        def warning(self, *args, **kwargs):
            return None

        def write(self, *args, **kwargs):
            return None

        def dataframe(self, *args, **kwargs):
            _counts["dataframe"] += 1
            return None

        def plotly_chart(self, *args, **kwargs):
            _counts["plotly_chart"] += 1
            return None

        def image(self, *args, **kwargs):
            _counts["image"] += 1
            return None

        def subheader(self, *args, **kwargs):
            return None

        def header(self, *args, **kwargs):
            return None

        def selectbox(self, label, options, **kwargs):
            return list(options)[0]

        def tabs(self, names):
            return tuple(_Block() for _ in names)

        def columns(self, count):
            count = count if isinstance(count, int) else len(count)
            return [_Block() for _ in range(count)]

        def rerun(self):
            return None

    _impl = _Impl()
    _stub = types.ModuleType("streamlit")
    for _name in ("set_page_config", "title", "caption", "error", "stop",
                  "info", "success", "warning", "write", "dataframe",
                  "plotly_chart", "image", "subheader", "header", "selectbox",
                  "tabs", "columns", "rerun", "sidebar"):
        setattr(_stub, _name, getattr(_impl, _name))
    sys.modules["streamlit"] = _stub

    try:
        runpy.run_path(APP, run_name="__main__")
    except _Stop:
        print("STUB_STOPPED")
    print("STUB_ERRORS:", len(_errors))
    for _message in _errors:
        print("STUB_ERROR:", _message[:200])
    print("STUB_COUNTS:", _counts)
    """
)


def _run_app_stubbed(run_dir: str) -> "subprocess.CompletedProcess[str]":
    """Execute ui/app.py in a subprocess under console-script path rules."""
    app = str(Path("ui/app.py").resolve())
    with tempfile.TemporaryDirectory() as name:
        child = Path(name) / "stub_child.py"
        child.write_text(_STUB_CHILD)
        env = dict(os.environ, CELLTWIN_UI_TEST_RUNDIR=run_dir)
        return subprocess.run(
            [sys.executable, str(child), app],
            cwd=name,  # empty cwd: relative defaults resolve to nothing real
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )


class LaunchTests(unittest.TestCase):
    def test_app_bootstraps_repo_root_before_package_imports(self) -> None:
        lines = Path("ui/app.py").read_text().splitlines()
        boot = next(
            index for index, line in enumerate(lines)
            if "_ROOT" in line and "parent.parent" in line
        )
        package_imports = [
            index for index, line in enumerate(lines)
            if re.match(r"(from (ui|celltwin|simulation)\b"
                        r"|import (celltwin|simulation)\b)",
                        line.strip())
        ]
        self.assertTrue(package_imports)
        self.assertLess(boot, min(package_imports))
        self.assertIn("sys.path.insert(0, str(_ROOT))", "\n".join(lines))

    @needs_plotly
    def test_app_full_render_under_console_script_path(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            run_dir = str(Path(name) / "run")
            build_database(Path(run_dir))
            completed = _run_app_stubbed(run_dir)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr[-2000:])
        self.assertNotIn("Traceback", completed.stderr)
        self.assertNotIn("ModuleNotFoundError", completed.stderr)
        # Full render: no early stop; the banner names the newest cell
        # (cell-000004, a late hold, renders as an error banner); and the
        # panels actually drew tables and charts.
        self.assertNotIn("STUB_STOPPED", completed.stdout)
        self.assertIn("cell-000004", completed.stdout)
        counts = completed.stdout.split("STUB_COUNTS: ")[1]
        self.assertNotIn("'dataframe': 0", counts)
        self.assertNotIn("'plotly_chart': 0", counts)

    @needs_plotly
    def test_app_missing_db_error_under_console_script_path(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            completed = _run_app_stubbed(str(Path(name) / "no-such-run"))
        self.assertEqual(completed.returncode, 0, msg=completed.stderr[-2000:])
        self.assertNotIn("ModuleNotFoundError", completed.stderr)
        self.assertIn("STUB_STOPPED", completed.stdout)
        self.assertIn("No results database", completed.stdout)

    @unittest.skipUnless(_HAS_APPTEST, "streamlit.testing.v1 not installed")
    @needs_plotly
    def test_apptest_missing_db_error_state(self) -> None:
        assert AppTest is not None
        with tempfile.TemporaryDirectory() as name:
            app = AppTest.from_file(_APP_PATH, default_timeout=60)
            app.run()
            self.assertFalse(app.exception)
            # Hermetic even if an ambient demo database exists.
            app.sidebar.text_input[0].set_value(
                str(Path(name) / "no-such-run")).run()
        self.assertFalse(app.exception)
        self.assertTrue(
            any("No results database" in error.value for error in app.error))

    @unittest.skipUnless(_HAS_APPTEST, "streamlit.testing.v1 not installed")
    @needs_plotly
    def test_apptest_full_render_with_real_database(self) -> None:
        assert AppTest is not None
        with tempfile.TemporaryDirectory() as name:
            run_dir = Path(name) / "run"
            build_database(run_dir)
            app = AppTest.from_file(_APP_PATH, default_timeout=120)
            app.run()
            self.assertFalse(app.exception)
            app.sidebar.text_input[0].set_value(str(run_dir)).run()
        self.assertFalse(app.exception)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Overview", "Camera views", "Geometry", "Measurements",
             "History", "Alarms"],
        )


def build_rejection_only_database(path: Path) -> Path:
    """Write a database with rejections but zero inspection results."""
    db_path = path / "results" / "celltwin.sqlite"
    store = ResultStore(db_path)
    store.open({"schema_version": "1.0", "run_id": RUN_ID, "seed": "9"})
    store.add_rejection(
        RejectedMessage(RUN_ID, "trigger", {"cell_id": "cell-000001"},
                        ("DUPLICATE_ID",), 1_000_000_000)
    )
    store.close()
    return db_path


def build_invalid_timing_database(path: Path) -> Path:
    """Write a 1-cell database with decided_ns before trigger_ns.

    The stored action is late (on_time False), but the deadline comparison
    is meaningless because the timestamps are out of order. The UI must
    report INVALID_TIMING, never LATE_ACTION.
    """
    db_path = path / "results" / "celltwin.sqlite"
    store = ResultStore(db_path)
    store.open({"schema_version": "1.0", "run_id": RUN_ID, "seed": "9"})
    trigger = Trigger(RUN_ID, "trg-000001", "cell-000001",
                      1_000_000_000, 2_000_000_000)
    store.add_trigger(trigger)
    timing = {
        "trigger_ns": 1_000_000_000,
        "acquired_ns": 1_010_000_000,
        "reconstructed_ns": 1_100_000_000,
        "measured_ns": 1_110_000_000,
        "decided_ns": 500_000_000,  # before the trigger: invalid order
        "actioned_ns": None,
    }
    result = InspectionResult(
        RUN_ID, "res-000001", "trg-000001", "cell-000001", "inconclusive",
        ["SCHEMA_INVALID"], dict(CRITERIA), 0.8, _measurement(),
        {"image_refs": {}, "calibration_ref": "derived/calibration.json"},
        timing, 2_000_000_000,
        {"celltwin_version": "0.1.0", "git_commit": None, "native_used": False},
    )
    store.finish(
        trigger, result,
        ControllerAction(RUN_ID, "trg-000001", "cell-000001", "res-000001",
                         "hold", False, ("SCHEMA_INVALID",), 1_111_000_000,
                         2_000_000_000),
        "MEASURED",
    )
    store.close()
    return db_path


class RejectionOnlyTests(unittest.TestCase):
    def test_collect_alarms_rejection_only_run(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            db_path = build_rejection_only_database(Path(name))
            self.assertEqual(ui_data.read_history(db_path), [])
            self.assertEqual(ui_data.read_results(db_path), [])
            alarms = ui_data.collect_alarms(db_path)
        self.assertEqual(len(alarms), 1)
        self.assertEqual(alarms[0]["code"], "DUPLICATE_ID")
        self.assertEqual(alarms[0]["severity"], "warning")

    @needs_plotly
    def test_app_rejection_only_run_shows_alarms(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            run_dir = str(Path(name) / "run")
            build_rejection_only_database(Path(run_dir))
            completed = _run_app_stubbed(run_dir)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr[-2000:])
        self.assertNotIn("Traceback", completed.stderr)
        # The dashboard must not stop before the alarms tab: rejection-only
        # runs still draw alarm/rejection tables and empty-figure charts.
        self.assertNotIn("STUB_STOPPED", completed.stdout)
        counts = completed.stdout.split("STUB_COUNTS: ")[1]
        self.assertNotIn("'dataframe': 0", counts)
        self.assertNotIn("'plotly_chart': 0", counts)

    @unittest.skipUnless(_HAS_APPTEST, "streamlit.testing.v1 not installed")
    @needs_plotly
    def test_apptest_rejection_only_run_keeps_tabs(self) -> None:
        assert AppTest is not None
        with tempfile.TemporaryDirectory() as name:
            run_dir = Path(name) / "run"
            build_rejection_only_database(run_dir)
            app = AppTest.from_file(_APP_PATH, default_timeout=120)
            app.run()
            self.assertFalse(app.exception)
            app.sidebar.text_input[0].set_value(str(run_dir)).run()
        self.assertFalse(app.exception)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Overview", "Camera views", "Geometry", "Measurements",
             "History", "Alarms"],
        )


class InvalidTimingTests(unittest.TestCase):
    def test_timing_order_violation_valid(self) -> None:
        record = {"timing_ns": _timing(1_000_000_000, 1_200_000_000),
                  "deadline_ns": 2_000_000_000}
        action = {"actioned_ns": 1_201_000_000}
        self.assertIsNone(ui_data.timing_order_violation(record, action))
        # Null stage stamps are skipped, not violations.
        gapped = {"timing_ns": {"trigger_ns": 5, "acquired_ns": None,
                                "reconstructed_ns": None, "measured_ns": None,
                                "decided_ns": 9},
                  "deadline_ns": 10}
        self.assertIsNone(ui_data.timing_order_violation(gapped, None))

    def test_timing_order_violation_detects_inversions(self) -> None:
        base = {"deadline_ns": 2_000_000_000}
        # Decided before the trigger.
        record = dict(base, timing_ns=_timing(1_000_000_000, 500_000_000))
        violation = ui_data.timing_order_violation(record, None)
        self.assertIsNotNone(violation)
        assert violation is not None
        self.assertIn("decided_ns", violation)
        self.assertIn("precedes", violation)
        # One inverted stage pair.
        record = dict(base, timing_ns={"trigger_ns": 100, "acquired_ns": 50,
                                       "reconstructed_ns": None,
                                       "measured_ns": None,
                                       "decided_ns": 200})
        self.assertIn("acquired_ns",
                      ui_data.timing_order_violation(record, None) or "")
        # Actioned before decided.
        record = {"timing_ns": _timing(1_000_000_000, 1_200_000_000),
                  "deadline_ns": 2_000_000_000}
        self.assertIn(
            "actioned_ns",
            ui_data.timing_order_violation(record, {"actioned_ns": 100}) or "",
        )
        # Deadline before the trigger.
        record = {"timing_ns": _timing(1_000_000_000, 1_200_000_000),
                  "deadline_ns": 500_000_000}
        self.assertIn(
            "deadline_ns",
            ui_data.timing_order_violation(record, None) or "",
        )

    def test_stage_latencies_invalid_order_returns_none(self) -> None:
        record = {"timing_ns": {"trigger_ns": 100, "acquired_ns": 50,
                                "reconstructed_ns": 150, "measured_ns": 160,
                                "decided_ns": 170}}
        latencies = ui_data.stage_latencies_ms(record)
        self.assertIsNone(latencies["acquire_ms"])
        # No negative durations leak into charts or tables.
        self.assertTrue(all(v is None or v >= 0 for v in latencies.values()))

    def test_collect_alarms_invalid_timing_not_late(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            db_path = build_invalid_timing_database(Path(name))
            alarms = ui_data.collect_alarms(db_path)
        codes = {(a["severity"], a["code"]) for a in alarms}
        self.assertIn(("error", "INVALID_TIMING"), codes)
        self.assertNotIn(("error", "LATE_ACTION"), codes)
        detail = next(a["detail"] for a in alarms if a["code"] == "INVALID_TIMING")
        self.assertIn("Invalid timestamp order", detail)
        self.assertIn("deadline comparison not meaningful", detail)

    def test_collect_alarms_genuinely_late_still_late(self) -> None:
        # Valid ordering with decided past the deadline stays LATE_ACTION.
        with tempfile.TemporaryDirectory() as name:
            db_path = build_database(Path(name))
            alarms = ui_data.collect_alarms(db_path)
        late = [a for a in alarms if a["cell_id"] == "cell-000004"]
        codes = {a["code"] for a in late}
        self.assertIn("LATE_ACTION", codes)
        self.assertNotIn("INVALID_TIMING", codes)

    @needs_plotly
    def test_latency_figure_has_no_negative_bars(self) -> None:
        entry = _history_entry("cell-000001", "inconclusive", _measurement())
        entry["result"]["timing_ns"] = {
            "trigger_ns": 100, "acquired_ns": 50, "reconstructed_ns": 150,
            "measured_ns": 160, "decided_ns": 170, "actioned_ns": None,
        }
        figure = ui_figures.latency_figure([entry])
        for trace in figure.data:
            for value in trace.y:
                self.assertTrue(value is None or value >= 0)

    @needs_plotly
    def test_app_invalid_timing_banner(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            run_dir = str(Path(name) / "run")
            build_invalid_timing_database(Path(run_dir))
            completed = _run_app_stubbed(run_dir)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr[-2000:])
        self.assertNotIn("Traceback", completed.stderr)
        self.assertNotIn("STUB_STOPPED", completed.stdout)
        self.assertIn("INVALID TIMING", completed.stdout)
        errors = "\n".join(
            line for line in completed.stdout.splitlines()
            if line.startswith("STUB_ERROR:")
        )
        self.assertIn("INVALID TIMING", errors)
        self.assertNotIn("LATE", errors)


if __name__ == "__main__":
    unittest.main()
