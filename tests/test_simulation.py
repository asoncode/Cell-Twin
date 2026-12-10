"""Tests for task 02-synthetic-line (simulation package).

Covers: run-manifest schema conformance, PublicRun truth isolation, rig
geometry and Blender conversion, the deterministic defect plan, renderer
sanity, public/truth separation (no leakage), determinism, and the Blender
script's static presence (Blender itself is unavailable here, so Blender
rendering validation stays pending and is documented, not claimed).
"""

import copy
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from simulation.generate import generate_run  # noqa: E402
from simulation.manifest import (  # noqa: E402
    PublicRun,
    RunManifest,
    TruthAccessError,
)
from simulation.parts import NOMINAL_DIAMETER_MM, NOMINAL_HEIGHT_MM, plan_cells  # noqa: E402
from simulation.renderer import Appearance, render_background, render_cell_image  # noqa: E402
from simulation.rig import (  # noqa: E402
    LIGHT_DIR_WORLD,
    board_inner_corners,
    blender_to_cv_rotation,
    build_rig,
    capture_poses,
    cv_to_blender_rotation,
    rotation_is_valid,
)

CREATED_UTC = "2026-12-09T14:00:00Z"


def make_run(seed=7, config=None, prefix="celltwin_sim_"):
    tmp = tempfile.mkdtemp(prefix=prefix)
    cfg = {"created_utc": CREATED_UTC}
    if config:
        cfg.update(config)
    return generate_run(seed, Path(tmp) / f"run-{seed}", cfg)


class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_dir = make_run()

    def test_open_valid_run(self):
        run = PublicRun.open(self.run_dir / "public")
        self.assertEqual(run.manifest.run_id, "run-7-demo")
        self.assertEqual(run.manifest.seed, 7)
        self.assertEqual(run.camera_ids, ["cam0", "cam1", "cam2", "cam3"])
        self.assertEqual(len(run.cell_ids), 6)

    def test_manifest_matches_json_schema(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema not installed")
        schema_dir = REPO_ROOT / "docs" / "contracts" / "schemas"
        schema = json.loads((schema_dir / "run_manifest.schema.json").read_text())
        common = json.loads((schema_dir / "common.schema.json").read_text())

        def resolve(node):  # inline schema $refs (no extra deps)
            if isinstance(node, dict):
                ref = node.get("$ref")
                if isinstance(ref, str) and ref.endswith("/$defs/rotation"):
                    return resolve(common["$defs"]["rotation"])
                if isinstance(ref, str) and ref.startswith("common.schema.json#/$defs/"):
                    return resolve(common["$defs"][ref.rsplit("/", 1)[-1]])
                return {k: resolve(v) for k, v in node.items()}
            if isinstance(node, list):
                return [resolve(v) for v in node]
            return node

        manifest = json.loads((self.run_dir / "public" / "manifest.json").read_text())
        jsonschema.Draft202012Validator(resolve(schema)).validate(manifest)

    def test_bad_schema_version_rejected(self):
        d = RunManifest.from_dict(
            json.loads((self.run_dir / "public" / "manifest.json").read_text())
        ).to_dict()
        for bad in ("2.0", "0.9", "", None, 1.0):
            with self.subTest(version=bad):
                mutated = dict(d, schema_version=bad)
                with self.assertRaises(ValueError):
                    RunManifest.from_dict(mutated)

    def test_reference_capture_count_enforced(self):
        d = RunManifest.from_dict(
            json.loads((self.run_dir / "public" / "manifest.json").read_text())
        ).to_dict()
        no_ref = copy.deepcopy(d)
        for cap in no_ref["calibration_captures"]:
            cap.pop("T_world_from_board", None)
        with self.assertRaises(ValueError):
            RunManifest.from_dict(no_ref)
        two_ref = copy.deepcopy(d)
        two_ref["calibration_captures"][1]["T_world_from_board"] = two_ref[
            "calibration_captures"
        ][0]["T_world_from_board"]
        with self.assertRaises(ValueError):
            RunManifest.from_dict(two_ref)

    def test_missing_referenced_file_rejected(self):
        with tempfile.TemporaryDirectory(prefix="celltwin_sim_missing_") as tmp:
            run_dir = generate_run(
                7, Path(tmp) / "run", {"created_utc": CREATED_UTC, "kinds": ["nominal"],
                                      "n_calibration_captures": 1, "image_size_px": [64, 48]}
            )
            (run_dir / "public" / "background" / "cam0.png").unlink()
            with self.assertRaises(ValueError):
                PublicRun.open(run_dir / "public")

    def test_resolve_rejects_escapes(self):
        run = PublicRun.open(self.run_dir / "public")
        for bad in ("../truth/rig.json", "/etc/passwd", "truth/rig.json",
                    "cells/../truth/x", "a/../../b", "", "cells\\cell-000001",
                    "cells/truth/cam0.png"):
            with self.subTest(path=bad):
                with self.assertRaises((TruthAccessError, ValueError)):
                    run.resolve(bad)

    def test_resolve_rejects_symlink_escape(self):
        run = PublicRun.open(self.run_dir / "public")
        with tempfile.TemporaryDirectory(prefix="celltwin_sim_link_") as tmp:
            outside = Path(tmp) / "outside.txt"
            outside.write_text("secret")
            link = self.run_dir / "public" / "sneaky.txt"
            try:
                link.symlink_to(outside)
                with self.assertRaises(TruthAccessError):
                    run.resolve("sneaky.txt")
            finally:
                if link.is_symlink():
                    link.unlink()

    def test_truth_access_error_is_value_error(self):
        self.assertTrue(issubclass(TruthAccessError, ValueError))

    def test_load_rgb_shape_and_dtype(self):
        run = PublicRun.open(self.run_dir / "public")
        img = run.load_rgb("cells/cell-000001/cam0.png")
        self.assertEqual(img.shape, (240, 320, 3))
        self.assertEqual(img.dtype, np.uint8)
        with self.assertRaises(FileNotFoundError):
            run.load_rgb("cells/cell-000001/cam9.png")


class GenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_dir = make_run()

    def test_run_id_format(self):
        run_id = PublicRun.open(self.run_dir / "public").manifest.run_id
        self.assertRegex(run_id, r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
        self.assertEqual(run_id, "run-7-demo")

    def test_all_manifest_references_exist(self):
        run = PublicRun.open(self.run_dir / "public")  # open() already requires files
        n_files = sum(1 for _ in (self.run_dir / "public").rglob("*.png"))
        n_refs = (
            len(run.manifest.backgrounds)
            + sum(len(c["images"]) for c in run.manifest.calibration_captures)
            + sum(len(c["frames"]) for c in run.manifest.cells)
        )
        self.assertEqual(n_files, n_refs)
        self.assertGreater(n_files, 0)

    def test_relative_time_offsets(self):
        run = PublicRun.open(self.run_dir / "public")
        offsets = [c["t_offset_ns"] for c in run.manifest.cells]
        self.assertEqual(offsets[0], 0)
        self.assertEqual(offsets, sorted(offsets))
        self.assertTrue(all(isinstance(t, int) for t in offsets))

    def test_default_exposures_synchronized(self):
        run = PublicRun.open(self.run_dir / "public")
        for cell in run.manifest.cells:
            exposures = {f["exposure_offset_ns"] for f in cell["frames"].values()}
            self.assertEqual(exposures, {0})

    def test_fault_injection_unflagged(self):
        run_dir = make_run(9, {"include_faults": True, "kinds": ["nominal"] * 3,
                               "n_calibration_captures": 2, "image_size_px": [64, 48]})
        run = PublicRun.open(run_dir / "public")
        last = run.manifest.cells[-1]
        self.assertNotIn("cam3", last["frames"])  # missing view, no flag in manifest
        prev = run.manifest.cells[-2]
        self.assertEqual(prev["frames"]["cam1"]["exposure_offset_ns"], 5_000_000)
        text = (run_dir / "public" / "manifest.json").read_text()
        self.assertNotIn("fault", text)

    def test_deterministic_bytes(self):
        cfg = {"created_utc": CREATED_UTC, "kinds": ["nominal", "dent"],
               "n_calibration_captures": 1, "image_size_px": [96, 72]}
        a = make_run(11, cfg)
        b = make_run(11, cfg)
        files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
        files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
        self.assertEqual(files_a, files_b)
        for rel in files_a:
            if rel.suffix == ".json" and rel.name == "manifest.json" and rel.parts[0] == "truth":
                continue  # render_ms timing is measured, not deterministic
            self.assertEqual((a / rel).read_bytes(), (b / rel).read_bytes(), rel)

    def test_seed_changes_pixels(self):
        cfg = {"created_utc": CREATED_UTC, "kinds": ["dent"],
               "n_calibration_captures": 1, "image_size_px": [96, 72]}
        a = PublicRun.open(make_run(11, cfg) / "public")
        b = PublicRun.open(make_run(12, cfg) / "public")
        img_a = a.load_rgb("cells/cell-000001/cam0.png")
        img_b = b.load_rgb("cells/cell-000001/cam0.png")
        self.assertFalse(np.array_equal(img_a, img_b))

    def test_config_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            generate_run(7, Path(tempfile.mkdtemp()) / "r", {"nope": 1})

    def test_config_rejects_bad_values(self):
        for bad in ({"image_size_px": [8, 8]}, {"n_calibration_captures": 0},
                    {"n_calibration_captures": 99}, {"kinds": []}, {"kinds": ["wat"]},
                    {"cell_spacing_ns": -1}, {"material": "gold"}, {"label": "has space"}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    generate_run(7, Path(tempfile.mkdtemp()) / "r", bad)

    def test_render_time_recorded_separately(self):
        truth = json.loads((self.run_dir / "truth" / "manifest.json").read_text())
        self.assertIn("render_ms", truth)
        for key in ("backgrounds_ms", "calibration_ms", "cells_ms", "total_ms"):
            self.assertGreaterEqual(truth["render_ms"][key], 0.0)

    def test_truth_cells_match_plan(self):
        truth = json.loads((self.run_dir / "truth" / "manifest.json").read_text())
        kinds = sorted(c["kind"] for c in truth["defect_plan"])
        self.assertEqual(kinds, ["bulge", "dent", "diameter", "height", "nominal", "ovality"])
        for entry in truth["defect_plan"]:
            cell = json.loads((self.run_dir / "truth" / "cells" / f"{entry['cell_id']}.json").read_text())
            self.assertEqual(cell["cell_id"], entry["cell_id"])
            self.assertIn("T_world_from_cell", cell)

    def test_cli_generates_run(self):
        with tempfile.TemporaryDirectory(prefix="celltwin_sim_cli_") as tmp:
            out = Path(tmp) / "run-3-cli"
            proc = subprocess.run(
                [sys.executable, "-m", "simulation.generate", "--seed", "3",
                 "--out-dir", str(out), "--label", "cli", "--image-size", "64", "48",
                 "--captures", "1", "--kinds", "nominal", "--created-utc", CREATED_UTC],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            run = PublicRun.open(out / "public")
            self.assertEqual(run.manifest.run_id, "run-3-cli")


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = build_rig((320, 240))

    def test_rotations_valid(self):
        for cam in self.rig:
            self.assertTrue(rotation_is_valid(cam.R_world_from_camera))
            self.assertTrue(rotation_is_valid(cam.R_camera_from_world))
            # Extrinsics invert the pose: R_cw @ C + t == 0.
            np.testing.assert_allclose(
                cam.R_camera_from_world @ cam.center_world_mm + cam.t_camera_from_world_mm,
                np.zeros(3), atol=1e-9,
            )

    def test_cameras_frame_station(self):
        for cam in self.rig:
            uv, depth = cam.project(np.array([[0.0, 0.0, 40.0]]))
            self.assertTrue(0.0 < uv[0, 0] < cam.width_px)
            self.assertTrue(0.0 < uv[0, 1] < cam.height_px)
            self.assertGreater(depth[0], 0.0)

    def test_cell_bbox_inside_all_cameras(self):
        corners = np.array(
            [[x, y, z] for x in (-24.0, 24.0) for y in (-24.0, 24.0) for z in (0.0, 81.0)]
        )
        for cam in self.rig:
            uv, _ = cam.project(corners)
            margin = min(uv[:, 0].min(), uv[:, 1].min(),
                         cam.width_px - 1 - uv[:, 0].max(),
                         cam.height_px - 1 - uv[:, 1].max())
            self.assertGreaterEqual(margin, 5.0, cam.camera_id)

    def test_board_visible_all_cameras(self):
        for i, (R, t) in enumerate(capture_poses(7)):
            corners = board_inner_corners(R, t)
            for cam in self.rig:
                uv, _ = cam.project(corners)
                margin = min(uv[:, 0].min(), uv[:, 1].min(),
                             cam.width_px - 1 - uv[:, 0].max(),
                             cam.height_px - 1 - uv[:, 1].max())
                self.assertGreaterEqual(margin, 5.0, f"cap-{i + 1:06d}/{cam.camera_id}")

    def test_reference_pose_exact(self):
        R, t = capture_poses(1)[0]
        np.testing.assert_array_equal(R, np.diag([1.0, -1.0, -1.0]))
        np.testing.assert_array_equal(t, np.array([-40.0, 25.0, 0.0]))
        corners = board_inner_corners(R, t)
        self.assertEqual(corners.shape, (54, 3))
        np.testing.assert_allclose(corners[:, 2], 0.0, atol=1e-9)
        self.assertAlmostEqual(corners[:, 0].min(), -40.0)
        self.assertAlmostEqual(corners[:, 0].max(), 40.0)

    def test_blender_conversion_roundtrip(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q) < 0:
                q[:, 0] = -q[:, 0]
            blender = cv_to_blender_rotation(q)
            np.testing.assert_allclose(blender, q @ np.diag([1.0, -1.0, -1.0]), atol=1e-12)
            np.testing.assert_allclose(blender_to_cv_rotation(blender), q, atol=1e-12)
        # Identity camera: Blender looks down -Z with +Y up.
        np.testing.assert_array_equal(
            cv_to_blender_rotation(np.eye(3)), np.diag([1.0, -1.0, -1.0])
        )

    def test_light_direction_documented(self):
        self.assertAlmostEqual(float(np.linalg.norm(LIGHT_DIR_WORLD)), 1.0)
        el = np.rad2deg(np.arcsin(LIGHT_DIR_WORLD[2]))
        az = np.rad2deg(np.arctan2(LIGHT_DIR_WORLD[1], LIGHT_DIR_WORLD[0]))
        self.assertAlmostEqual(el, 55.0)
        self.assertAlmostEqual(az, 20.0)

    def test_focal_scales_with_resolution(self):
        small = build_rig((160, 120))
        big = build_rig((320, 240))
        self.assertAlmostEqual(small[0].K[0, 0] / 160.0, big[0].K[0, 0] / 320.0)

    def test_behind_camera_projects_nonfinite(self):
        cam = self.rig[0]
        behind = cam.center_world_mm - cam.R_world_from_camera[:, 2] * 10.0
        uv, _ = cam.project(behind.reshape(1, 3))
        self.assertTrue(np.isnan(uv).all())


class PartsTest(unittest.TestCase):
    def test_default_plan_covers_all_defect_kinds(self):
        plans = plan_cells(7)
        by_kind = {p.kind: p.spec for p in plans}
        self.assertEqual(sorted(by_kind),
                         ["bulge", "dent", "diameter", "height", "nominal", "ovality"])
        nominal, dia, hei, ov, bu, de = (
            by_kind[k] for k in ("nominal", "diameter", "height", "ovality", "bulge", "dent")
        )
        self.assertEqual((nominal.diameter_mm, nominal.height_mm),
                         (NOMINAL_DIAMETER_MM, NOMINAL_HEIGHT_MM))
        self.assertAlmostEqual(dia.diameter_mm, NOMINAL_DIAMETER_MM + 0.30)
        self.assertAlmostEqual(hei.height_mm, NOMINAL_HEIGHT_MM - 0.25)
        self.assertAlmostEqual(ov.ovality_mm, 0.20)
        self.assertIsNotNone(bu.bulge)
        self.assertIsNotNone(de.dent)

    def test_ids_sequential_and_kind_free(self):
        plans = plan_cells(7)
        self.assertEqual([p.cell_id for p in plans],
                         [f"cell-{i + 1:06d}" for i in range(6)])
        for p in plans:
            for kind in ("nominal", "diameter", "height", "ovality", "bulge", "dent"):
                self.assertNotIn(kind, p.cell_id)

    def test_plan_deterministic_and_jitter_bounded(self):
        a, b = plan_cells(7), plan_cells(7)
        for pa, pb in zip(a, b):
            self.assertEqual((pa.jx_mm, pa.jy_mm, pa.yaw_rad), (pb.jx_mm, pb.jy_mm, pb.yaw_rad))
            self.assertLessEqual(abs(pa.jx_mm), 0.4)
            self.assertLessEqual(abs(pa.jy_mm), 0.4)
            self.assertLessEqual(abs(pa.yaw_rad), np.deg2rad(2.0) + 1e-12)

    def test_surface_target_nominal_is_one(self):
        from simulation.parts import PartSpec, surface_target_q

        q = surface_target_q(np.linspace(-np.pi, np.pi, 8), np.linspace(0, 80, 5)[:, None],
                             PartSpec())
        np.testing.assert_array_equal(q, np.ones((5, 8)))

    def test_surface_target_bulge_and_dent(self):
        from simulation.parts import Bulge, Dent, PartSpec, surface_target_q

        b = surface_target_q(0.0, 45.0, PartSpec(bulge=Bulge(0.35, 45.0, 12.0)))
        self.assertGreater(float(b), 1.0)
        d = surface_target_q(1.0, 50.0, PartSpec(dent=Dent(0.4, 1.0, 50.0, 6.0, 8.0)))
        self.assertLess(float(d), 1.0)

    def test_default_kind_order_shuffled_not_fixed(self):
        from simulation.parts import default_kind_order

        # Cell position must not reveal the label: the order varies by seed.
        orders = {default_kind_order(seed) for seed in range(10)}
        self.assertGreater(len(orders), 1)
        for order in orders:
            self.assertEqual(
                sorted(order),
                ["bulge", "dent", "diameter", "height", "nominal", "ovality"],
            )
        self.assertEqual(default_kind_order(7), default_kind_order(7))
        self.assertEqual(
            [p.kind for p in plan_cells(7)], list(default_kind_order(7))
        )

    def test_explicit_kinds_are_positional(self):
        plans = plan_cells(7, ["dent", "nominal"])
        self.assertEqual([p.kind for p in plans], ["dent", "nominal"])


class RendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_dir = make_run(7, {"kinds": ["nominal", "dent"], "n_calibration_captures": 2,
                                   "image_size_px": [160, 120]})
        cls.pub = PublicRun.open(cls.run_dir / "public")

    def test_cell_differs_from_background_only_on_mask(self):
        rig = build_rig((160, 120))
        plans = plan_cells(7, ["nominal"])
        light = Appearance(light_scale=1.0)
        bg = render_background(rig[0], light)
        img, mask = render_cell_image(rig[0], plans[0], light)
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(img[~mask], bg[~mask])
        diff = np.abs(img.astype(float) - bg.astype(float)).sum(-1)
        self.assertGreater(diff[mask].mean(), 20.0)

    def test_truth_masks_binary_and_nontrivial(self):
        for cell in ("cell-000001", "cell-000002"):
            for cam in ("cam0", "cam1", "cam2", "cam3"):
                path = self.run_dir / "truth" / "masks" / cell / f"{cam}.png"
                from PIL import Image

                arr = np.asarray(Image.open(path))
                self.assertEqual(arr.shape, (120, 160))
                self.assertEqual(set(np.unique(arr).tolist()), {0, 255})
                self.assertGreater((arr > 0).mean(), 0.02)
                self.assertLess((arr > 0).mean(), 0.9)

    def test_board_capture_has_black_and_white(self):
        img = self.pub.load_rgb("calibration/cap-000001/cam0.png").astype(float).mean(-1)
        self.assertGreater((img > 150).mean(), 0.01)  # white squares
        self.assertGreater((img < 40).mean(), 0.01)  # black squares

    def test_bulge_expands_silhouette(self):
        from simulation.parts import Bulge, CellPlan, PartSpec

        rig = build_rig((640, 480))
        light = Appearance(light_scale=1.0)

        def make_plan(spec):
            return CellPlan(
                cell_id="cell-000001", spec=spec, kind="probe",
                jx_mm=0.1, jy_mm=-0.2, yaw_rad=0.01, albedo_delta=0.0,
            )

        nominal = make_plan(PartSpec())
        small = make_plan(PartSpec(bulge=Bulge(0.35, 45.0, 12.0)))
        large = make_plan(PartSpec(bulge=Bulge(3.0, 45.0, 12.0)))
        for cam in rig:
            _, m0 = render_cell_image(cam, nominal, light)
            _, ms = render_cell_image(cam, small, light)
            _, ml = render_cell_image(cam, large, light)
            # Same pose, so any outline pixel outside nominal is the bulge.
            # (Measured ~110 / ~1030 at 640x480; thresholds hold margin.)
            self.assertGreater(int((ms & ~m0).sum()), 20, cam.camera_id)
            self.assertGreater(int((ml & ~m0).sum()), 500, cam.camera_id)

    def test_dent_does_not_expand_silhouette(self):
        from simulation.parts import CellPlan, Dent, PartSpec

        rig = build_rig((640, 480))
        light = Appearance(light_scale=1.0)

        def make_plan(spec):
            return CellPlan(
                cell_id="cell-000001", spec=spec, kind="probe",
                jx_mm=0.1, jy_mm=-0.2, yaw_rad=0.01, albedo_delta=0.0,
            )

        nominal = make_plan(PartSpec())
        dent = make_plan(PartSpec(dent=Dent(0.4, 1.0, 50.0, 6.0, 8.0)))
        for cam in rig:
            _, m0 = render_cell_image(cam, nominal, light)
            _, md = render_cell_image(cam, dent, light)
            # Concavities hide from silhouettes (visual-hull limitation): a dent
            # must never add outline pixels outside the nominal mask.
            self.assertEqual(int((md & ~m0).sum()), 0, cam.camera_id)


class LeakageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_dir = make_run()

    def test_no_truth_component_under_public(self):
        for path in (self.run_dir / "public").rglob("*"):
            self.assertNotIn("truth", path.relative_to(self.run_dir / "public").parts)

    def test_manifest_text_clean(self):
        text = (self.run_dir / "public" / "manifest.json").read_text()
        self.assertNotIn("truth", text)
        for secret in ("T_camera_from_world", '"K"', '"dist"', "T_world_from_cell",
                       "diameter_offset", "ovality", "bulge", "dent"):
            self.assertNotIn(secret, text)
        self.assertEqual(text.count("T_world_from_board"), 1)

    def test_no_masks_or_depth_in_public(self):
        names = {p.name for p in (self.run_dir / "public").rglob("*")}
        self.assertNotIn("masks", names)
        self.assertNotIn("depth", names)
        text = (self.run_dir / "public" / "manifest.json").read_text()
        self.assertNotIn("mask", text.lower())
        self.assertNotIn("depth", text.lower())


class BlenderScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = REPO_ROOT / "simulation" / "blender_generate.py"

    def test_script_compiles(self):
        py_compile.compile(str(self.script), doraise=True)

    def test_script_markers(self):
        text = self.script.read_text()
        for marker in ("cv_to_blender_rotation", "MM_TO_M", "matrix_world",
                       "from_pydata", "surface_target_q", "T_world_from_board",
                       "--background", "masks_written", "SUN", "hide_render"):
            self.assertIn(marker, text)

    def test_blender_docs_mark_validation_pending(self):
        doc = REPO_ROOT / "docs" / "simulation" / "blender.md"
        self.assertTrue(doc.is_file(), "docs/simulation/blender.md missing")
        text = doc.read_text().lower()
        self.assertIn("pending", text)
        self.assertIn("blender --background", doc.read_text())


if __name__ == "__main__":
    unittest.main()
