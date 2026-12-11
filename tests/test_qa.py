"""Adversarial QA: dropped frames, calibration drift, invalid IDs, ambiguity.

Covers late decisions, reproducibility, exactly-once actions and contract
acceptance. Gating tests are deterministic on every supported interpreter:
no test here needs OpenCV, SciPy, jsonschema, plotly or streamlit to pass;
schema validation uses jsonschema only when it is importable. Vision stages
are either labeled mocks (decision-path tests) or the real reconstruction on
analytic fixtures (observation-path tests). Dynamic truth-isolation runs the
full pipeline with both vision stages real on a self-contained synthetic run
(see fault_injection.build_real_vision_run). The real calibration estimator
is exercised by test_calibration.py, not here.

Conventions: lengths in mm, timestamps integer ns, world frame right-handed
(X conveyor travel, Z up). See docs/qa/ for the failure-injection catalog,
the acceptance mapping and filed defects (docs/qa/defects.md).
"""

import ast
import copy
import json
import random
import re
import sqlite3
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "qa"))

import fault_injection as fi  # noqa: E402
from celltwin.controls import Controller, ControllerAction, RejectedMessage, Trigger  # noqa: E402
from celltwin.metrology import Criterion, Decision, inspect_detailed  # noqa: E402
from celltwin.pipeline import (  # noqa: E402
    InspectionPipeline,
    PipelineConfig,
    ResultStore,
    VirtualClock,
)
from simulation.generate import generate_run  # noqa: E402
from simulation.manifest import PublicRun, RunManifest, TruthAccessError  # noqa: E402
from vision.calibration import CalibrationSet, CameraCalibration  # noqa: E402
from vision.metrology import MeasurementResult, MetrologyConfig, measure  # noqa: E402
from vision.reconstruction import ReconstructionConfig, reconstruct  # noqa: E402

CREATED_UTC = "2026-01-01T00:00:00Z"
ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
GENEROUS = PipelineConfig(inspection_budget_ns=10_000_000_000)
#: Real-vision isolation config: 1 mm voxels keep the full-volume carve
#: fast; criteria match the 12×14 mm QA cylinder in fault_injection.
REAL_VISION_CONFIG = PipelineConfig(
    inspection_budget_ns=10_000_000_000, voxel_size_mm=1.0,
    criteria={"diameter_mm": Criterion(12.0, 1.0),
              "height_mm": Criterion(14.0, 1.0)})


def hand_calibration(public: PublicRun) -> CalibrationSet:
    """Well-formed identity-rig calibration matching generated image sizes."""
    camera = CameraCalibration(
        "ok", [320, 240],
        [[500., 0., 160.], [0., 500., 120.], [0., 0., 1.]], [0.] * 5,
        {"R": np.eye(3).tolist(), "t_mm": [0., 0., 300.]}, .2, 6)
    return CalibrationSet(public.manifest.run_id, "ok",
                          {f"cam{i}": camera for i in range(4)})


def analytic_fixture(n_cams=4, size=81, focal=200.):
    """Analytic cylinder observations without OpenCV (test-only renderer).

    Four (or ``n_cams``) ring cameras at 60 mm radius look at a 12 mm
    diameter, 14 mm tall cylinder centered at z=7 mm. Mirrors the geometry
    approach of test_reconstruction.fixture at a smaller size for speed.
    """
    cameras, images, backgrounds = {}, {}, {}
    center_px = (size - 1) / 2
    grid = np.indices((size, size))
    rays = np.stack(((grid[1] - center_px) / focal, (grid[0] - center_px) / focal,
                     np.ones((size, size))), axis=-1)
    for i, angle in enumerate((np.arange(n_cams) + .25) * 2 * np.pi / n_cams):
        center = np.array([60 * np.cos(angle), 60 * np.sin(angle), 7.])
        forward = (np.array([0., 0., 7.]) - center) / 60
        right = np.cross([0., 0., 1.], forward)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rot = np.stack((right, down, forward))
        cam = CameraCalibration(
            "ok", [size, size],
            [[focal, 0., center_px], [0., focal, center_px], [0., 0., 1.]],
            [0.] * 5, {"R": rot.tolist(), "t_mm": (-rot @ center).tolist()},
            0., 6)
        direction = rays @ rot
        quad_a = np.sum(direction[..., :2] ** 2, axis=-1)
        quad_b = 2 * np.sum(direction[..., :2] * center[:2], axis=-1)
        disc = quad_b ** 2 - 4 * quad_a * (np.sum(center[:2] ** 2) - 36.)
        arrival = (-quad_b - np.sqrt(np.maximum(disc, 0))) / (2 * quad_a)
        height = center[2] + arrival * direction[..., 2]
        mask = (disc >= 0) & (arrival > 0) & (height >= 0) & (height <= 14)
        cid = f"cam{i}"
        cameras[cid] = cam
        backgrounds[cid] = np.zeros((size, size, 3), np.uint8)
        images[cid] = np.repeat((mask * 140).astype(np.uint8)[..., None], 3, axis=2)
    frames = SimpleNamespace(
        run_id="run-test", trigger_id="trg-000001", cell_id="cell-000001",
        camera_ids=list(cameras), images=images, image_refs={},
        exposure_mid_ns={c: 0 for c in cameras}, acquired_ns=0, missing=[])
    config = ReconstructionConfig(
        voxel_size_mm=.5, bounds_mm=((-10., 10.), (-10., 10.), (-3., 19.)))
    return frames, CalibrationSet("run-test", "ok", cameras), backgrounds, config


class QABase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = tempfile.TemporaryDirectory(prefix="celltwin_qa_")
        cls.root = generate_run(7, Path(cls.data.name) / "source",
                                {"kinds": ["nominal"], "image_size_px": [320, 240],
                                 "with_masks": False, "created_utc": CREATED_UTC})
        cls.public = PublicRun.open(cls.root / "public")
        cls.calibration = hand_calibration(cls.public)
        cls.template = copy.deepcopy(cls.public.manifest.cells[0])

    @classmethod
    def tearDownClass(cls):
        cls.data.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="celltwin_qa_case_")
        self.addCleanup(self.temp.cleanup)

    def out(self, name="run"):
        return Path(self.temp.name) / name

    def run_cells(self, cells, **kwargs):
        """Replay ``cells`` through the shared QA harness in a fresh dir."""
        kwargs.setdefault("config", GENEROUS)
        return fi.run_qa_cells(self.public, list(cells), self.calibration,
                               self.out(), **kwargs)

    def make_pipeline(self, cells, config=None):
        """Build a real pipeline + clock over in-memory cells (no run)."""
        from simulation.manifest import PublicRun as PR  # noqa: F401
        run = replace(self.public,
                      manifest=replace(self.public.manifest, cells=list(cells)))
        clock = VirtualClock()
        store = ResultStore(self.out() / "results/celltwin.sqlite")
        pipeline = InspectionPipeline(run, self.calibration,
                                      Controller(clock=clock), store, clock,
                                      config or GENEROUS)
        return pipeline, clock


class StaticIsolationTests(QABase):
    """Inference code must not name truth as a path; layers must hold."""

    INFERENCE_FILES = [
        "vision/calibration/__init__.py", "vision/metrology/__init__.py",
        "vision/reconstruction/__init__.py", "vision/runtime/__init__.py",
        "vision/calibration_v2.py", "vision/reconstruction_v2.py",
        "vision/metrology_v2.py",
        "celltwin/__init__.py", "celltwin/controls.py", "celltwin/metrology.py",
        "celltwin/pipeline/__init__.py", "celltwin/pipeline/clock.py",
        "celltwin/pipeline/config.py", "celltwin/pipeline/frames.py",
        "celltwin/pipeline/pipeline.py", "celltwin/pipeline/replay.py",
        "celltwin/pipeline/result.py", "celltwin/pipeline/store.py",
        "celltwin/pipeline/run.py", "controls/__init__.py",
        "controls/opcua_adapter.py",
    ]

    @staticmethod
    def truth_hits(source: str):
        """String literals (minus docstrings) and imports naming 'truth'."""
        tree = ast.parse(source)
        doc_lines: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if (isinstance(first, ast.Expr)
                        and isinstance(first.value, ast.Constant)
                        and isinstance(first.value.value, str)):
                    doc_lines.update(range(first.lineno, first.end_lineno + 1))
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(
                    node.value, (str, bytes)):
                if node.lineno in doc_lines:
                    continue
                text = (node.value.decode("ascii", "ignore")
                        if isinstance(node.value, bytes) else node.value)
                if "truth" in text.replace("\\", "/").split("/"):
                    hits.append((node.lineno, text[:80]))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "truth" in alias.name.split(".") or alias.name == "truth":
                        hits.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if "truth" in module.split("."):
                    hits.append((node.lineno, module))
                for alias in node.names:
                    if alias.name == "truth":
                        hits.append((node.lineno, alias.name))
        return hits

    def test_detector_flags_literals_but_not_prose(self):
        flagged = self.truth_hits('x = open("truth/rig.json")\n')
        self.assertEqual(len(flagged), 1)
        clean = self.truth_hits('"""Never opens truth/."""\n# truth comment\n'
                                'x = "truism"\n')
        self.assertEqual(clean, [])

    def test_no_truth_path_literal_in_inference_modules(self):
        checked = 0
        for rel in self.INFERENCE_FILES:
            path = REPO_ROOT / rel
            self.assertTrue(path.is_file(), rel)
            hits = self.truth_hits(path.read_text())
            self.assertEqual(hits, [], f"{rel}: {hits}")
            checked += 1
        self.assertGreater(checked, 10)

    def test_no_vision_package_init(self):
        self.assertFalse((REPO_ROOT / "vision" / "__init__.py").exists())

    def test_inference_import_layering(self):
        """First-party imports stay inside the producer-owned dependency cone."""
        allowed = {
            "vision/calibration/__init__.py": {"simulation.manifest"},
            "vision/reconstruction/__init__.py": {"vision.calibration"},
            "vision/metrology/__init__.py": {"vision.calibration",
                                             "vision.reconstruction"},
            "vision/calibration_v2.py": {"vision.calibration"},
            "vision/reconstruction_v2.py": {"vision.calibration",
                                            "vision.reconstruction"},
            "vision/metrology_v2.py": {"vision.calibration",
                                       "vision.reconstruction",
                                       "vision.reconstruction_v2",
                                       "vision.metrology"},
            "vision/runtime/__init__.py": {"celltwin.pipeline"},
            "celltwin/controls.py": {"celltwin.metrology"},
            "celltwin/metrology.py": set(),
            "celltwin/__init__.py": set(),
            "controls/__init__.py": set(),
            "controls/opcua_adapter.py": set(),
        }
        pipeline_allowed = {"celltwin.controls", "celltwin.metrology",
                            "celltwin.pipeline", "simulation.manifest",
                            "vision.calibration", "vision.metrology",
                            "vision.reconstruction", "vision.calibration_v2",
                            "vision.metrology_v2", "vision.reconstruction_v2"}
        roots = ("simulation", "vision", "celltwin", "controls", "benchmarks",
                 "ui", "tests", "scripts", "native", "orchestration")
        for rel in self.INFERENCE_FILES:
            tree = ast.parse((REPO_ROOT / rel).read_text())
            modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules.extend(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules.append(node.module or "")
            for module in modules:
                if not module.startswith(roots):
                    continue
                if rel.startswith("celltwin/pipeline/"):
                    ok = any(module == a or module.startswith(a + ".")
                             for a in pipeline_allowed)
                    if rel == "celltwin/pipeline/run.py" and module.startswith(
                            "simulation.generate"):
                        ok = True  # documented --demo entry; inference uses PublicRun
                    self.assertTrue(ok, f"{rel} imports {module}")
                else:
                    ok = any(module == a or module.startswith(a + ".")
                             for a in allowed[rel])
                    self.assertTrue(ok, f"{rel} imports {module}")

    def test_config_defaults_match_contracts(self):
        config = PipelineConfig()
        self.assertEqual(config.inspection_budget_ns, 1_000_000_000)
        self.assertEqual(config.sync_tolerance_ns, 1_000_000)
        self.assertEqual(config.queue_maxsize, 8)
        self.assertEqual(config.min_views, 3)
        self.assertEqual(config.min_coverage, 0.8)
        self.assertEqual(config.max_reprojection_rms_px, 1.0)
        self.assertEqual(config.voxel_size_mm, 0.5)
        self.assertIs(config.use_native, False)
        self.assertEqual(config.criteria["diameter_mm"], Criterion(46., .15))
        self.assertEqual(config.criteria["height_mm"], Criterion(80., .15))
        recon = config.reconstruction_config()
        self.assertEqual((recon.min_views, recon.sync_tolerance_ns,
                          recon.voxel_size_mm), (3, 1_000_000, 0.5))
        self.assertEqual(MetrologyConfig().min_coverage, 0.8)


class DynamicIsolationTests(QABase):
    def test_pipeline_identical_without_truth(self):
        cells = fi.renumber_cells(self.template, 1)
        before = self.run_cells(cells)["records"]
        (self.root / "truth").rename(self.root / "truth-hidden")
        try:
            after = fi.run_qa_cells(
                self.public, cells, self.calibration,
                Path(self.temp.name) / "without", config=GENEROUS)["records"]
        finally:
            (self.root / "truth-hidden").rename(self.root / "truth")
        self.assertEqual(before, after)

    def test_pipeline_identical_with_corrupted_truth(self):
        import shutil
        replica = Path(self.temp.name) / "replica"
        shutil.copytree(self.root, replica)
        public = PublicRun.open(replica / "public")
        run = replace(public, manifest=replace(
            public.manifest, cells=fi.renumber_cells(self.template, 1)))
        first = fi.run_qa_cells(public, list(run.manifest.cells),
                                hand_calibration(public),
                                replica / "out-first", config=GENEROUS)["records"]
        fi.corrupt_truth(replica)
        second = fi.run_qa_cells(public, list(run.manifest.cells),
                                 hand_calibration(public),
                                 replica / "out-second", config=GENEROUS)["records"]
        self.assertEqual(first, second)

    def _run_real_vision(self, public, calibration, out_dir):
        """Full pipeline with both vision stages real (call-through counted).

        Returns (evidence, calls). The counting wrappers call the genuine
        :func:`vision.reconstruction.reconstruct` and
        :func:`vision.metrology.measure`; they only record that each stage
        executed, so a future revert to mocks fails the guards below.
        """
        from vision.metrology import measure as real_measure
        from vision.reconstruction import reconstruct as real_reconstruct
        calls = {"reconstruct": 0, "measure": 0}

        def counting_reconstruct(*args, **kwargs):
            calls["reconstruct"] += 1
            return real_reconstruct(*args, **kwargs)

        def counting_measure(*args, **kwargs):
            calls["measure"] += 1
            return real_measure(*args, **kwargs)

        evidence = fi.run_qa_cells(
            public, list(public.manifest.cells), calibration, out_dir,
            config=REAL_VISION_CONFIG, real_reconstruct=True,
            real_measure=True, patch_hooks={"reconstruct": counting_reconstruct,
                                            "measure": counting_measure})
        return evidence, calls

    def _assert_real_vision_evidence(self, evidence, calls, out_dir):
        """Guards: both stages ran for real and measured the QA cylinder."""
        self.assertEqual(calls, {"reconstruct": 1, "measure": 1})
        self.assertEqual(evidence["summary"].inspected, 1)
        self.assertEqual(len(evidence["records"]), 1)
        record = evidence["records"][0]
        measurement = record["measurement"]
        self.assertIsNotNone(measurement)
        self.assertEqual(measurement["status"], "ok")
        self.assertTrue(11.0 < measurement["diameter_mm"] < 13.0,
                        measurement["diameter_mm"])
        self.assertTrue(13.0 < measurement["height_mm"] < 15.0,
                        measurement["height_mm"])
        # The truth decoy claims 999 mm; it must never leak into results.
        self.assertNotIn("999", json.dumps(evidence["records"]))
        npz = Path(out_dir) / "derived" / "reconstruction" / "cell-000001.npz"
        self.assertTrue(npz.is_file())
        self.assertEqual(len(evidence["actions"]), 1)

    def test_pipeline_identical_without_truth_real_vision(self):
        """Release-gate isolation: full real vision, truth/ removed."""
        run_dir = Path(self.temp.name) / "real-vision"
        public, calibration = fi.build_real_vision_run(run_dir)
        before, before_calls = self._run_real_vision(
            public, calibration, run_dir / "out-first")
        self._assert_real_vision_evidence(before, before_calls,
                                          run_dir / "out-first")
        (run_dir / "truth").rename(run_dir / "truth-hidden")
        try:
            after, after_calls = self._run_real_vision(
                public, calibration, run_dir / "out-second")
        finally:
            (run_dir / "truth-hidden").rename(run_dir / "truth")
        self._assert_real_vision_evidence(after, after_calls,
                                          run_dir / "out-second")
        for key in ("records", "actions", "triggers", "rejected"):
            self.assertEqual(before[key], after[key])
        # Transitions carry a wall-clock at_utc column; compare the rest.
        strip = lambda rows: [{k: v for k, v in r.items() if k != "at_utc"}
                             for r in rows]
        self.assertEqual(strip(before["transitions"]), strip(after["transitions"]))
        self.assertEqual(before["summary"], after["summary"])

    def test_pipeline_identical_with_corrupted_truth_real_vision(self):
        """Release-gate isolation: full real vision, truth/ corrupted."""
        run_dir = Path(self.temp.name) / "real-vision-corrupt"
        public, calibration = fi.build_real_vision_run(run_dir)
        truth_files = sorted((run_dir / "truth").rglob("*"))
        self.assertTrue(any(p.is_file() for p in truth_files))
        first, first_calls = self._run_real_vision(
            public, calibration, run_dir / "out-first")
        self._assert_real_vision_evidence(first, first_calls,
                                          run_dir / "out-first")
        fi.corrupt_truth(run_dir)
        second, second_calls = self._run_real_vision(
            public, calibration, run_dir / "out-second")
        self._assert_real_vision_evidence(second, second_calls,
                                          run_dir / "out-second")
        for key in ("records", "actions", "triggers", "rejected"):
            self.assertEqual(first[key], second[key])
        # Transitions carry a wall-clock at_utc column; compare the rest.
        strip = lambda rows: [{k: v for k, v in r.items() if k != "at_utc"}
                             for r in rows]
        self.assertEqual(strip(first["transitions"]), strip(second["transitions"]))
        self.assertEqual(first["summary"], second["summary"])

    def test_truth_paths_rejected_in_manifest(self):
        cell = copy.deepcopy(self.template)
        for bad in ("truth/rig.json", "cells/cell-000001/../../truth/x",
                    "/abs/truth.png", "cells/../truth/x"):
            cell["frames"]["cam0"]["path"] = bad
            manifest = copy.deepcopy(self.public.manifest.to_dict())
            manifest["cells"] = [cell]
            with self.subTest(path=bad), self.assertRaises(TruthAccessError):
                RunManifest.from_dict(manifest)

    def test_generated_ids_never_encode_truth(self):
        root = generate_run(11, Path(self.temp.name) / "kinds",
                            {"created_utc": CREATED_UTC})
        manifest = json.loads((root / "public" / "manifest.json").read_text())
        kinds = ("nominal", "diameter", "height", "ovality", "bulge", "dent")
        for cell in manifest["cells"]:
            self.assertRegex(cell["cell_id"], r"^cell-\d{6}$")
            lowered = json.dumps(cell).lower()
            for kind in kinds:
                self.assertNotIn(kind, lowered)


class DroppedFrameTests(QABase):
    def test_exactly_min_views_reconstructs(self):
        frames, cal, bg, config = analytic_fixture(n_cams=3)
        self.assertEqual(config.min_views, 3)
        rec = reconstruct(frames, cal, bg, config)
        self.assertEqual(rec.status, "ok", rec.reason_codes)

    def test_below_min_views_is_missing(self):
        frames, cal, bg, config = analytic_fixture(n_cams=2)
        rec = reconstruct(frames, cal, bg, config)
        self.assertEqual(rec.status, "failed")
        self.assertEqual(rec.reason_codes, ["MISSING_VIEW"])
        self.assertEqual(rec.points_mm.shape, (0, 3))

    def test_missing_flag_with_images_present(self):
        frames, cal, bg, config = analytic_fixture()
        frames.missing = ["cam0"]
        rec = reconstruct(frames, cal, bg, config)
        self.assertEqual(rec.reason_codes, ["MISSING_VIEW"])

    def test_pipeline_fault_isolation_across_cells(self):
        """One skewed and one dropped frame hold only their own cells."""
        cells = fi.inject_sync_skew(
            fi.renumber_cells(self.template, 3), 1, "cam1", 5_000_000)
        cells = fi.inject_missing_view(cells, 2, "cam2")
        evidence = self.run_cells(cells, real_reconstruct=True)
        by_cell = {r["cell_id"]: r for r in evidence["records"]}
        self.assertEqual(evidence["summary"].inspected, 3)
        self.assertIn("SYNC_VIOLATION", by_cell["cell-000002"]["reason_codes"])
        self.assertIn("MISSING_VIEW", by_cell["cell-000003"]["reason_codes"])
        for cid, record in by_cell.items():
            self.assertEqual(record["decision"], "inconclusive", cid)
        self.assertNotIn("SYNC_VIOLATION", by_cell["cell-000001"]["reason_codes"])
        self.assertNotIn("SYNC_VIOLATION", by_cell["cell-000003"]["reason_codes"])
        self.assertNotIn("MISSING_VIEW", by_cell["cell-000001"]["reason_codes"])
        self.assertNotIn("MISSING_VIEW", by_cell["cell-000002"]["reason_codes"])
        actions = {a["cell_id"]: a["action"] for a in evidence["actions"]}
        self.assertEqual(actions, {f"cell-{i:06d}": "hold" for i in (1, 2, 3)})


class CalibrationDriftTests(QABase):
    def _drift(self, delta_mm):
        frames, cal, bg, config = analytic_fixture()
        base = reconstruct(frames, cal, bg, config)
        self.assertEqual(base.status, "ok", base.reason_codes)
        drifted = fi.inject_calibration_drift(cal, (delta_mm, 0., 0.))
        return base, reconstruct(frames, drifted, bg, config), config

    def test_small_translation_drift_shifts_hull_rigidly(self):
        for delta in (0.5, 2.0):
            base, rec, config = self._drift(delta)
            self.assertEqual(rec.status, "ok", (delta, rec.reason_codes))
            shift = rec.points_mm.mean(axis=0) - base.points_mm.mean(axis=0)
            np.testing.assert_allclose(shift, [delta, 0., 0.],
                                       atol=config.voxel_size_mm)

    def test_large_translation_drift_fails_safe(self):
        _, rec, _ = self._drift(15.0)
        self.assertEqual(rec.status, "failed")
        self.assertEqual(rec.reason_codes, ["RECONSTRUCTION_FAILED"])
        self.assertEqual(rec.points_mm.shape, (0, 3))

    def test_drift_keeps_records_structurally_valid(self):
        _, cal, _, _ = analytic_fixture()
        drifted = fi.inject_calibration_drift(cal, (2., -1., 0.5), focal_scale=1.1)
        CalibrationSet.from_dict(drifted.to_dict())  # must not raise
        with self.assertRaises(ValueError):
            fi.inject_calibration_drift(cal, (float("nan"), 0., 0.))

    def test_rms_equal_to_limit_passes(self):
        frames, cal, bg, config = analytic_fixture()
        equal = replace(cal, cameras={
            cid: replace(cam, reprojection_rms_px=cal.max_reprojection_rms_px)
            for cid, cam in cal.cameras.items()})
        rec = reconstruct(frames, equal, bg, config)
        self.assertEqual(rec.status, "ok", rec.reason_codes)

    def test_rms_over_limit_rejected(self):
        frames, cal, bg, config = analytic_fixture()
        over = replace(cal, cameras={
            cid: replace(cam, reprojection_rms_px=cal.max_reprojection_rms_px + 1e-9)
            for cid, cam in cal.cameras.items()})
        rec = reconstruct(frames, over, bg, config)
        self.assertEqual(rec.status, "failed")
        self.assertEqual(rec.reason_codes, ["CALIBRATION_INVALID"])

    def test_per_view_rms_over_limit_rejected(self):
        frames, cal, bg, config = analytic_fixture()
        cams = dict(cal.cameras)
        cams["cam0"] = replace(
            cams["cam0"],
            per_view_rms_px={"cap-000001": cal.max_reprojection_rms_px + 0.5})
        rec = reconstruct(frames, replace(cal, cameras=cams), bg, config)
        self.assertEqual(rec.reason_codes, ["CALIBRATION_INVALID"])


class InvalidIdTests(QABase):
    MALFORMED = ["", "bad id!", "-lead", "_lead", ".lead", "a" * 65,
                 "cells/../x", "cell-000001\n"]

    def _build(self, cells, manifest=None):
        manifest = replace(manifest or self.public.manifest, cells=list(cells))
        run = replace(self.public, manifest=manifest)
        clock = VirtualClock()
        db = self.out() / "rejected/results/celltwin.sqlite"
        pipeline = InspectionPipeline(run, self.calibration,
                                      Controller(clock=clock), ResultStore(db),
                                      clock, GENEROUS)
        return pipeline, db

    def test_malformed_ids_rejected_before_acquisition(self):
        for bad in self.MALFORMED:
            with self.subTest(bad=repr(bad)[:20]):
                cells = fi.inject_bad_cell_id([self.template], 0, bad)
                with self.assertRaises(ValueError):
                    self._build(cells)
                self.assertFalse(
                    (self.out() / "rejected/results/celltwin.sqlite").exists())

    def test_newline_id_passes_manifest_but_fails_replay(self):
        """QA-002 layer gap: manifest regex allows a trailing newline.

        The outcome stays safe (replay rejects before acquisition), but the
        manifest layer should have rejected it like every other bad ID.
        """
        import shutil
        pubcopy = Path(self.temp.name) / "public-newline"
        shutil.copytree(self.root / "public", pubcopy)
        manifest = json.loads((pubcopy / "manifest.json").read_text())
        manifest["cells"][0]["cell_id"] = "cell-000001\n"
        (pubcopy / "manifest.json").write_text(json.dumps(manifest))
        opened = PublicRun.open(pubcopy)  # gap: accepted here ...
        with self.assertRaises(ValueError):  # ... but rejected here, pre-run.
            self._build(list(opened.manifest.cells))

    def test_file_manifest_rejects_malformed_ids(self):
        import shutil
        for bad in [b for b in self.MALFORMED if b != "cell-000001\n"]:
            with self.subTest(bad=repr(bad)[:20]):
                pubcopy = Path(self.temp.name) / f"public-{abs(hash(bad))}"
                shutil.copytree(self.root / "public", pubcopy)
                manifest = json.loads((pubcopy / "manifest.json").read_text())
                manifest["cells"][0]["cell_id"] = bad
                (pubcopy / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    PublicRun.open(pubcopy)

    def test_duplicate_and_unknown_cameras_rejected(self):
        cams = list(self.public.manifest.cameras)
        dup = replace(self.public.manifest, cameras=(cams[0], cams[0]))
        with self.assertRaisesRegex(ValueError, "DUPLICATE_ID"):
            self._build(list(dup.cells), manifest=dup)
        cell = copy.deepcopy(self.template)
        cell["frames"]["cam9"] = dict(cell["frames"]["cam0"])
        with self.assertRaisesRegex(ValueError, "SCHEMA_INVALID"):
            self._build([cell])

    def test_duplicate_cell_ids_rejected(self):
        cells = fi.inject_duplicate_cell_id(
            fi.renumber_cells(self.template, 2), 0, 1)
        with self.assertRaisesRegex(ValueError, "DUPLICATE_ID"):
            self._build(cells)

    def test_ids_are_case_sensitive(self):
        controller = Controller()
        first = controller.issue_trigger("run-1", "cell-000001", 0, budget_ns=100)
        second = controller.issue_trigger("run-1", "CELL-000001", 0, budget_ns=100)
        self.assertIsInstance(first, Trigger)
        self.assertIsInstance(second, Trigger)
        self.assertNotEqual(first.trigger_id, second.trigger_id)

    def test_result_ids_unique_across_run(self):
        cells = fi.renumber_cells(self.template, 4)
        evidence = self.run_cells(cells)
        result_ids = [r["result_id"] for r in evidence["records"]]
        self.assertEqual(len(set(result_ids)), 4)
        for record in evidence["records"]:
            self.assertRegex(record["result_id"], r"^res-\d{6}$")
            self.assertEqual(record["result_id"],
                             record["trigger_id"].replace("trg-", "res-", 1))


def decision_fixture(run_id="run-test", diameter=46., height=80., ovality=.01,
                     uncertainties=(.01, .01, .01), coverage=1., reasons=None):
    """Validated MeasurementResult for decision-boundary tests (mm, k=2)."""
    from vision.metrology import Feature
    per = dict(zip(("diameter_mm", "height_mm", "ovality_mm"), uncertainties))
    present = [u for u in per.values() if u is not None]
    candidate = MeasurementResult(
        run_id, "trg-000001", "cell-000001", "ok", list(reasons or []),
        {"R": np.eye(3).tolist(), "t_mm": [0., 0., 0.]},
        diameter, height, ovality, max(present), per, coverage,
        [Feature("dent_depth_mm", None, False, ["NOT_OBSERVABLE"]),
         Feature("bulge_max_mm", 0., True, [], 0.01)])
    return MeasurementResult.from_dict(candidate.to_dict())


class AmbiguousGeometryTests(QABase):
    NARROW = {"diameter_mm": Criterion(46.0, 0.125)}  # exact binary fractions

    def test_straddling_tolerance_never_passes(self):
        measurement = decision_fixture(diameter=46.10, uncertainties=(.10, .10, .01))
        decision, codes = inspect_detailed(measurement)
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertEqual(codes, ["UNCERTAIN"])

    def test_pass_boundary_is_inclusive(self):
        # deviation + U == tol exactly (0.0625 + 0.0625 == 0.125).
        measurement = decision_fixture(diameter=46.0625, uncertainties=(.0625, .01, .01))
        decision, codes = inspect_detailed(measurement, self.NARROW)
        self.assertEqual((decision, codes), (Decision.PASS, []))
        just_over = decision_fixture(diameter=46.0626, uncertainties=(.0625, .01, .01))
        decision, codes = inspect_detailed(just_over, self.NARROW)
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertEqual(codes, ["UNCERTAIN"])

    def test_fail_boundary_is_exclusive(self):
        # deviation - U == tol exactly: indeterminate, NOT a fail.
        measurement = decision_fixture(diameter=46.1875, uncertainties=(.0625, .01, .01))
        decision, codes = inspect_detailed(measurement, self.NARROW)
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertEqual(codes, ["UNCERTAIN"])
        just_fail = decision_fixture(diameter=46.1876, uncertainties=(.0625, .01, .01))
        decision, _ = inspect_detailed(just_fail, self.NARROW)
        self.assertEqual(decision, Decision.FAIL)

    def test_ovality_configured_but_uncomputed(self):
        criteria = {"diameter_mm": Criterion(46., .15),
                    "height_mm": Criterion(80., .15),
                    "ovality_mm": Criterion(0., .15)}
        measurement = decision_fixture(ovality=None, uncertainties=(.01, .01, None),
                                       reasons=["NOT_OBSERVABLE"])
        decision, codes = inspect_detailed(measurement, criteria)
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertIn("NOT_OBSERVABLE", codes)
        computed = decision_fixture(ovality=.01)
        self.assertEqual(inspect_detailed(computed, criteria)[0], Decision.PASS)

    def test_unobservable_feature_criterion_never_passes(self):
        measurement = decision_fixture()
        decision, codes = inspect_detailed(
            measurement, {"dent_depth_mm": Criterion(0., .5)})
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertEqual(codes, ["NOT_OBSERVABLE"])

    def test_coverage_boundary(self):
        passing = decision_fixture(coverage=0.8)
        self.assertEqual(inspect_detailed(passing)[0], Decision.PASS)
        low = decision_fixture(coverage=0.7999)
        decision, codes = inspect_detailed(low)
        self.assertEqual(decision, Decision.INCONCLUSIVE)
        self.assertEqual(codes, ["LOW_COVERAGE"])

    def test_dent_feature_always_unobservable(self):
        from vision.metrology import Feature
        with self.assertRaises(ValueError):
            Feature.from_dict({"name": "dent_depth_mm", "value": 0.1,
                               "observable": True, "reason_codes": [],
                               "uncertainty_mm": 0.01})
        measurement = decision_fixture()
        dent = next(f for f in measurement.features if f.name == "dent_depth_mm")
        self.assertFalse(dent.observable)

    def test_nan_measurement_holds_and_run_continues(self):
        cells = fi.renumber_cells(self.template, 2)
        measure = fi.dispatching_measure({"cell-000001": "nan",
                                          "cell-000002": "pass"})
        with self.assertLogs(level="ERROR"):
            evidence = self.run_cells(cells, measure=measure)
        by_cell = {r["cell_id"]: r for r in evidence["records"]}
        self.assertEqual(by_cell["cell-000001"]["decision"], "inconclusive")
        self.assertIn("INTERNAL_ERROR", by_cell["cell-000001"]["reason_codes"])
        self.assertIsNone(by_cell["cell-000001"]["measurement"])
        self.assertEqual(by_cell["cell-000002"]["decision"], "pass")
        actions = {a["cell_id"]: a["action"] for a in evidence["actions"]}
        self.assertEqual(actions, {"cell-000001": "hold", "cell-000002": "continue"})

    def test_failed_fit_holds_with_propagated_code(self):
        cells = fi.renumber_cells(self.template, 1)
        evidence = self.run_cells(
            cells, measure=fi.dispatching_measure({"cell-000001": "failed_fit"}))
        record = evidence["records"][0]
        self.assertEqual(record["decision"], "inconclusive")
        self.assertIn("FIT_FAILED", record["reason_codes"])
        self.assertEqual(evidence["actions"][0]["action"], "hold")


class LateDecisionTests(QABase):
    def _submit(self, controller, decided_ns, now_ns, deadline_ns=200,
                decision=Decision.PASS):
        controller.trigger_event(Trigger("run-1", "trg-000001", "cell-000001",
                                         100, deadline_ns), 100)
        return controller.submit_result(
            {"run_id": "run-1", "result_id": "res-000001",
             "trigger_id": "trg-000001", "cell_id": "cell-000001",
             "decision": decision, "decided_ns": decided_ns, "reason_codes": []},
            now_ns)

    def test_decided_one_ns_after_deadline_holds(self):
        action = self._submit(Controller(), 201, 201)
        self.assertIsInstance(action, ControllerAction)
        self.assertEqual(action.action, "hold")
        self.assertFalse(action.on_time)
        self.assertIn("DEADLINE_EXCEEDED", action.reason_codes)
        on_time = self._submit(Controller(), 200, 200)
        self.assertEqual(on_time.action, "continue")
        self.assertTrue(on_time.on_time)

    def test_late_result_persisted_but_action_unchanged(self):
        """Expiry holds the cell; the late record is kept for traceability."""
        pipeline, clock = self.make_pipeline(
            fi.renumber_cells(self.template, 1),
            config=PipelineConfig(inspection_budget_ns=100))

        def delayed(frames, cal, backgrounds, config):
            clock.advance(101)
            return fi.fake_reconstruction_ok(frames, cal, backgrounds, config)

        with patch("celltwin.pipeline.pipeline.reconstruct", delayed), \
                patch("celltwin.pipeline.pipeline.measure",
                      fi.dispatching_measure({})):
            pipeline.run()
        evidence = self._evidence(pipeline)
        record = evidence["records"][0]
        self.assertIn("DEADLINE_EXCEEDED", record["reason_codes"])
        self.assertGreater(record["timing_ns"]["decided_ns"], record["deadline_ns"])
        self.assertEqual(len(evidence["actions"]), 1)
        self.assertEqual(evidence["actions"][0]["action"], "hold")
        self.assertIsNone(evidence["actions"][0]["result_id"])  # expiry hold

    def _evidence(self, pipeline):
        connection = sqlite3.connect(pipeline.store.path)
        connection.row_factory = sqlite3.Row
        try:
            records = [json.loads(r[0]) for r in connection.execute(
                "SELECT record_json FROM inspection_results")]
            actions = [dict(r) for r in connection.execute(
                "SELECT * FROM controller_actions")]
            return {"records": records, "actions": actions}
        finally:
            connection.close()

    def test_pre_expired_cell_skips_vision(self):
        """A cell already past deadline at dequeue never runs vision."""
        pipeline, clock = self.make_pipeline(fi.renumber_cells(self.template, 1))
        original = pipeline.controller.trigger_event

        def expire_first(trigger, now_ns=None):
            clock.advance(pipeline.config.inspection_budget_ns + 1)
            return original(trigger, now_ns)

        reconstruct_mock = MagicMock(side_effect=fi.fake_reconstruction_ok)
        measure_mock = MagicMock(side_effect=fi.dispatching_measure({}))
        with patch.object(pipeline.controller, "trigger_event",
                          side_effect=expire_first), \
                patch("celltwin.pipeline.pipeline.reconstruct", reconstruct_mock), \
                patch("celltwin.pipeline.pipeline.measure", measure_mock):
            pipeline.run()
        reconstruct_mock.assert_not_called()
        measure_mock.assert_not_called()
        evidence = self._evidence(pipeline)
        self.assertEqual(evidence["records"][0]["decision"], "inconclusive")
        self.assertIn("DEADLINE_EXCEEDED", evidence["records"][0]["reason_codes"])
        self.assertEqual(evidence["actions"][0]["action"], "hold")

    def test_shutdown_completes_every_trigger_exactly_once(self):
        controller = Controller()
        for i in range(5):
            controller.issue_trigger("run-1", f"cell-{i:06d}", i * 100,
                                     budget_ns=10_000)
        actioned = controller.shutdown(500)
        self.assertEqual(len(actioned), 5)
        self.assertEqual(controller.pending_triggers(), [])
        self.assertEqual(len(controller.actions()), 5)
        self.assertTrue(all(a.action == "hold" for a in controller.actions()))
        self.assertEqual(controller.shutdown(600), [])


class ReproducibilityTests(QABase):
    @staticmethod
    def _tree_files(root):
        return {p.relative_to(root): p.read_bytes()
                for p in sorted(root.rglob("*")) if p.is_file()}

    def test_public_tree_byte_identical_same_seed(self):
        cfg = {"kinds": ["nominal", "bulge", "dent"], "image_size_px": [320, 240],
               "with_masks": True, "created_utc": CREATED_UTC}
        first = generate_run(7, Path(self.temp.name) / "det-a", cfg)
        second = generate_run(7, Path(self.temp.name) / "det-b", cfg)
        public_a = self._tree_files(first / "public")
        public_b = self._tree_files(second / "public")
        self.assertEqual(public_a, public_b)
        for rel in ("rig.json",):
            self.assertEqual((first / "truth" / rel).read_bytes(),
                             (second / "truth" / rel).read_bytes())
        self.assertEqual(self._tree_files(first / "truth" / "cells"),
                         self._tree_files(second / "truth" / "cells"))
        self.assertEqual(self._tree_files(first / "truth" / "masks"),
                         self._tree_files(second / "truth" / "masks"))
        # Only measured render timings may differ (QA-003 documents the scope).
        manifest_a = json.loads((first / "truth" / "manifest.json").read_text())
        manifest_b = json.loads((second / "truth" / "manifest.json").read_text())
        self.assertEqual({k: v for k, v in manifest_a.items() if k != "render_ms"},
                         {k: v for k, v in manifest_b.items() if k != "render_ms"})

    def test_different_seeds_differ(self):
        cfg = {"image_size_px": [320, 240], "created_utc": CREATED_UTC}
        first = generate_run(7, Path(self.temp.name) / "seed-a", cfg)
        second = generate_run(8, Path(self.temp.name) / "seed-b", cfg)
        self.assertNotEqual(
            self._tree_files(first / "truth" / "cells"),
            self._tree_files(second / "truth" / "cells"))

    def test_single_cell_records_identical(self):
        cells = fi.renumber_cells(self.template, 1)
        runs = [fi.run_qa_cells(self.public, copy.deepcopy(cells),
                                self.calibration,
                                Path(self.temp.name) / f"rep-{i}", config=GENEROUS
                                )["records"] for i in range(3)]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[0], runs[2])

    def test_multicell_decisions_stable_with_generous_budget(self):
        """Decisions/actions/codes are stable; timestamps are not (QA-001).

        With a budget far beyond the schedule, the VirtualClock race cannot
        reach any deadline, so the safety-relevant outcome is deterministic
        even though stage timestamps vary run to run.
        """
        cells = fi.renumber_cells(self.template, 3)
        outcomes = set()
        for i in range(5):
            evidence = fi.run_qa_cells(
                self.public, copy.deepcopy(cells), self.calibration,
                Path(self.temp.name) / f"stable-{i}", config=GENEROUS)
            key = json.dumps([(r["cell_id"], r["decision"], r["reason_codes"])
                              for r in evidence["records"]]
                             + [(a["cell_id"], a["action"]) for a in evidence["actions"]],
                             sort_keys=True)
            outcomes.add(key)
        self.assertEqual(len(outcomes), 1)

    def test_reconstruct_deterministic(self):
        frames, cal, bg, config = analytic_fixture()
        first = reconstruct(frames, cal, bg, config)
        second = reconstruct(frames, cal, bg, config)
        self.assertEqual(first.status, "ok")
        np.testing.assert_array_equal(first.points_mm, second.points_mm)
        self.assertEqual(first.coverage, second.coverage)
        self.assertEqual(set(first.silhouettes), set(second.silhouettes))
        for cid in first.silhouettes:
            np.testing.assert_array_equal(first.silhouettes[cid],
                                          second.silhouettes[cid])

    def test_meta_records_provenance(self):
        evidence = self.run_cells(fi.renumber_cells(self.template, 1))
        meta = evidence["meta"]
        self.assertEqual(meta["schema_version"], "1.0")
        self.assertEqual(meta["run_id"], self.public.manifest.run_id)
        self.assertEqual(meta["seed"], str(self.public.manifest.seed))
        config = json.loads(meta["config_json"])
        self.assertEqual(config["inspection_budget_ns"], 10_000_000_000)
        effective = json.loads(meta["effective_config_json"])
        self.assertEqual(effective["criteria"]["diameter_mm"]["nominal"], 46.0)


class ExactlyOnceTests(QABase):
    def _fuzz_run(self, seed):
        """Adversarial controller script; returns (controller, accepted, sent)."""
        rng = random.Random(seed)
        controller = Controller()
        run = "run-fuzz"
        accepted = {}
        sent = {}
        cells = [f"cell-{i:06d}" for i in range(12)]
        now = 0
        for _ in range(400):
            now += rng.choice([0, 100, 500, 2000])
            op = rng.random()
            if op < 0.30 and len(accepted) < 14:
                reply = controller.issue_trigger(
                    run, rng.choice(cells), now, budget_ns=5000, now_ns=now)
                if isinstance(reply, Trigger):
                    accepted[(run, reply.trigger_id)] = reply
            elif op < 0.62:
                pending = controller.pending_triggers()
                style = rng.random()
                if style < 0.55 and pending:
                    target = rng.choice(pending)
                    trigger_id, cell_id = target.trigger_id, target.cell_id
                elif style < 0.70 and pending:
                    target = rng.choice(pending)
                    trigger_id = target.trigger_id
                    cell_id = rng.choice([c for c in cells
                                          if c != target.cell_id])
                else:
                    trigger_id = f"trg-{rng.randrange(100, 200):06d}"
                    cell_id = rng.choice(cells)
                target = next((t for t in pending
                               if t.trigger_id == trigger_id), None)
                base = target.trigger_ns if target else now
                deadline = target.deadline_ns if target else now + 5000
                decided = rng.choice([base, base + 100, deadline,
                                      deadline + 1, now + 500, base - 1])
                decision = rng.choice(["pass", "fail", "inconclusive"])
                record = {"run_id": run, "result_id": f"res-{rng.randrange(30):06d}",
                          "trigger_id": trigger_id, "cell_id": cell_id,
                          "decision": decision, "decided_ns": max(0, decided),
                          "reason_codes": ["UNCERTAIN"] if decision == "inconclusive" else []}
                if rng.random() < 0.5:
                    record["schema_version"] = "1.0"
                    record["timing_ns"] = {"decided_ns": record["decided_ns"]}
                reply = controller.submit_result(record, now)
                if isinstance(reply, ControllerAction):
                    sent[(run, trigger_id)] = decision
            elif op < 0.75:
                controller.expire(now)
            else:
                trigger = Trigger(run, f"trg-ext-{rng.randrange(4):06d}",
                                  rng.choice(cells), now, now + 5000)
                reply = controller.trigger_event(trigger, now)
                if isinstance(reply, Trigger):
                    accepted[(run, reply.trigger_id)] = reply
        controller.shutdown(now + 100_000)
        return controller, accepted, sent

    def _check_fuzz(self, controller, accepted, sent):
        keys = [(a.run_id, a.trigger_id) for a in controller.actions()]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), set(accepted))
        self.assertEqual(controller.pending_triggers(), [])
        for action in controller.actions():
            if action.result_id is None:
                self.assertEqual(action.action, "hold")
                self.assertIn("DEADLINE_EXCEEDED", action.reason_codes)
            elif action.on_time:
                expected = {"pass": "continue", "fail": "reject",
                            "inconclusive": "hold"}[sent[(action.run_id, action.trigger_id)]]
                self.assertEqual(action.action, expected)
            else:
                self.assertEqual(action.action, "hold")
        self.assertGreater(len(controller.rejected), 0)

    def test_controller_fuzz_exactly_once(self):
        controller, accepted, sent = self._fuzz_run(20261210)
        self._check_fuzz(controller, accepted, sent)
        self.assertGreaterEqual(len(accepted), 10)

    def test_controller_fuzz_deterministic(self):
        first = self._fuzz_run(99)
        second = self._fuzz_run(99)
        self.assertEqual([a.to_dict() for a in first[0].actions()],
                         [a.to_dict() for a in second[0].actions()])
        self.assertEqual([r.to_dict() for r in first[0].rejected],
                         [r.to_dict() for r in second[0].rejected])

    def _mixed_cells(self):
        cells = fi.inject_missing_view(fi.renumber_cells(self.template, 6), 1, "cam0")
        cells = fi.inject_corrupt_path(cells, 2, "cam0")
        variants = {"cell-000004": "fail", "cell-000005": "uncertain",
                    "cell-000006": "low_coverage"}
        return cells, variants

    def test_mixed_run_exactly_once(self):
        cells, variants = self._mixed_cells()
        evidence = self.run_cells(cells, measure=fi.dispatching_measure(variants))
        self.assertEqual(evidence["summary"].inspected, 6)
        self.assertEqual(len(evidence["triggers"]), 6)
        self.assertEqual(len(evidence["records"]), 6)
        self.assertEqual(len(evidence["actions"]), 6)
        trigger_ids = {t["trigger_id"] for t in evidence["triggers"]}
        self.assertEqual({a["trigger_id"] for a in evidence["actions"]}, trigger_ids)
        self.assertEqual({r["trigger_id"] for r in evidence["records"]}, trigger_ids)
        by_cell = {}
        for row in evidence["transitions"]:
            by_cell.setdefault(row["cell_id"], []).append(row["to_state"])
        for cid, states in by_cell.items():
            self.assertEqual(states[0], "TRIGGERED", cid)
            self.assertEqual(states[-1], "ACTIONED", cid)


def assert_envelope(case: unittest.TestCase, record: dict):
    """Hand-rolled structural check for InspectionResult (schema always on)."""
    required = ("schema_version", "run_id", "result_id", "trigger_id", "cell_id",
                "decision", "reason_codes", "criteria", "min_coverage",
                "measurement", "inputs", "timing_ns", "deadline_ns", "software")
    for key in required:
        case.assertIn(key, record)
    case.assertEqual(record["schema_version"], "1.0")
    for key in ("run_id", "result_id", "trigger_id", "cell_id"):
        case.assertRegex(record[key], ID_RE)
    case.assertIn(record["decision"], ("pass", "fail", "inconclusive"))
    case.assertIsInstance(record["reason_codes"], list)
    case.assertTrue(all(isinstance(c, str) and c for c in record["reason_codes"]))
    if record["decision"] == "inconclusive":
        case.assertGreater(len(record["reason_codes"]), 0)
    for name, criterion in record["criteria"].items():
        case.assertIsInstance(name, str)
        for field in ("nominal", "tolerance"):
            value = criterion[field]
            case.assertIsInstance(value, (int, float))
            case.assertNotIsInstance(value, bool)
        case.assertGreater(criterion["tolerance"], 0)
    case.assertIsInstance(record["min_coverage"], (int, float))
    case.assertTrue(0 <= record["min_coverage"] <= 1)
    case.assertTrue(record["measurement"] is None
                    or isinstance(record["measurement"], dict))
    case.assertIsInstance(record["inputs"]["image_refs"], dict)
    case.assertIsInstance(record["inputs"]["calibration_ref"], str)
    timing = record["timing_ns"]
    for key in ("trigger_ns", "acquired_ns", "reconstructed_ns", "measured_ns",
                "decided_ns", "actioned_ns"):
        case.assertIn(key, timing)
    for key in ("trigger_ns", "decided_ns"):
        case.assertIsInstance(timing[key], int)
        case.assertNotIsInstance(timing[key], bool)
        case.assertGreaterEqual(timing[key], 0)
    for key in ("acquired_ns", "reconstructed_ns", "measured_ns", "actioned_ns"):
        value = timing[key]
        case.assertTrue(value is None or (isinstance(value, int)
                                          and not isinstance(value, bool)
                                          and value >= 0), key)
    case.assertIsInstance(record["deadline_ns"], int)
    case.assertNotIsInstance(record["deadline_ns"], bool)
    case.assertIsInstance(record["software"]["celltwin_version"], str)
    case.assertIsInstance(record["software"]["native_used"], bool)
    case.assertNotIn("NaN", json.dumps(record))
    case.assertNotIn("Infinity", json.dumps(record))


class ContractAcceptanceTests(QABase):
    def _mixed(self):
        cells = fi.inject_missing_view(fi.renumber_cells(self.template, 6), 1, "cam0")
        cells = fi.inject_corrupt_path(cells, 2, "cam0")
        variants = {"cell-000004": "fail", "cell-000005": "uncertain",
                    "cell-000006": "low_coverage"}
        return self.run_cells(cells, measure=fi.dispatching_measure(variants))

    def test_decision_action_mapping(self):
        evidence = self._mixed()
        actions = {a["trigger_id"]: a for a in evidence["actions"]}
        mapping = {"pass": "continue", "fail": "reject", "inconclusive": "hold"}
        seen = set()
        for record in evidence["records"]:
            action = actions[record["trigger_id"]]
            self.assertEqual(action["action"], mapping[record["decision"]],
                             record["cell_id"])
            seen.add(record["decision"])
        self.assertEqual(seen, {"pass", "fail", "inconclusive"})

    def test_reason_code_vocabulary(self):
        evidence = self._mixed()
        codes = set()
        for record in evidence["records"]:
            codes.update(record["reason_codes"])
        for action in evidence["actions"]:
            codes.update(json.loads(action["reason_codes"]))
        for rejected in evidence["rejected"]:
            codes.update(json.loads(rejected["reason_codes"]))
        unknown = codes - set(fi.CONTRACT_REASON_CODES)
        self.assertEqual(unknown, set())
        self.assertIn("MISSING_VIEW", codes)

    def test_record_envelope_structure(self):
        for record in self._mixed()["records"]:
            assert_envelope(self, record)

    def test_timing_monotonic_per_cell(self):
        stages = ("trigger_ns", "acquired_ns", "reconstructed_ns", "measured_ns",
                  "decided_ns", "actioned_ns")
        for record in self._mixed()["records"]:
            stamps = [record["timing_ns"][s] for s in stages
                      if record["timing_ns"][s] is not None]
            self.assertEqual(stamps, sorted(stamps), record["cell_id"])

    def test_no_nonfinite_tokens_in_persistence(self):
        evidence = self._mixed()
        connection = sqlite3.connect(evidence["db_path"])
        try:
            blobs = [r[0] for r in connection.execute(
                "SELECT record_json FROM inspection_results")]
        finally:
            connection.close()
        events = (evidence["db_path"].with_name("events.jsonl").read_text())
        for blob in blobs + events.splitlines():
            self.assertNotIn("NaN", blob)
            self.assertNotIn("Infinity", blob)
            self.assertNotIn("-Infinity", blob)

    def test_inspection_result_json_schema(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema not installed")

        def resolve(node, common):
            if isinstance(node, dict):
                if (set(node) == {"$ref"} and node["$ref"].startswith(
                        "common.schema.json#/$defs/")):
                    return common["$defs"][node["$ref"].rsplit("/", 1)[-1]]
                return {key: resolve(value, common) for key, value in node.items()}
            if isinstance(node, list):
                return [resolve(value, common) for value in node]
            return node

        schema_dir = REPO_ROOT / "docs" / "contracts" / "schemas"
        schema = json.loads((schema_dir / "inspection_result.schema.json").read_text())
        common = json.loads((schema_dir / "common.schema.json").read_text())
        validator = jsonschema.Draft202012Validator(resolve(schema, common))
        for record in self._mixed()["records"]:
            validator.validate(record)

    def test_ui_data_reads_qa_database(self):
        from ui import data as ui_data
        evidence = self._mixed()
        db = evidence["db_path"]
        history = ui_data.read_history(db, limit=100)
        self.assertEqual(len(history), 6)
        for entry in history:
            self.assertIsNotNone(entry["action"], entry["result"]["cell_id"])
        alarms = ui_data.collect_alarms(db, limit=100)
        self.assertTrue(any(a["code"] == "FAIL" and a["severity"] == "error"
                            for a in alarms))
        self.assertTrue(any(a["cell_id"] == "cell-000002" for a in alarms))
        for alarm in alarms:
            self.assertIn(alarm["severity"], ("error", "warning"))
        self.assertEqual(ui_data.read_meta(db)["run_id"],
                         self.public.manifest.run_id)
        transitions = ui_data.read_transitions(db, cell_id="cell-000001")
        self.assertEqual(transitions[-1]["to_state"], "ACTIONED")


if __name__ == "__main__":
    unittest.main()
