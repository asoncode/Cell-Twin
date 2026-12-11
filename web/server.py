"""CellTwin website backend: stdlib HTTP server over real pipeline outputs.

Serves the /demo console and /research microsite plus JSON APIs backed by
the existing read-only data layer (ui.data, ResultStore, PublicRun). The
server never writes to run databases, never opens truth/, and never invents
values: missing data is reported as explicit empty states.

Run via web/serve.py (single launch command). Requires only the standard
library plus NumPy/Pillow for mask overlays and point previews; demo
execution shells out to a vision-capable interpreter (see serve.py).
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui import data as ui_data  # noqa: E402  (needs repo root on sys.path)

try:
    import numpy as np  # noqa: E402
except ImportError:  # pragma: no cover - server still serves pages + JSON
    np = None  # type: ignore[assignment]

try:
    from PIL import Image  # noqa: E402
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = REPO_ROOT / "artifacts" / "runs"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")
IMAGE_REF_RE = re.compile(r"^[A-Za-z0-9_./-]{1,200}$")

# Background demo jobs: job_id -> dict(status, run_dir, returncode, log lines).
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Run helpers (read-only; truth/ is never touched)
# ---------------------------------------------------------------------------

def _run_dir(run_id: str) -> Path:
    if not RUN_ID_RE.match(run_id or ""):
        raise ValueError(f"invalid run id: {run_id!r}")
    path = (RUNS_DIR / run_id).resolve()
    if RUNS_DIR.resolve() not in path.parents and path != RUNS_DIR.resolve():
        raise ValueError(f"invalid run id: {run_id!r}")
    return path


def _db_path(run_id: str) -> Path:
    db = _run_dir(run_id) / "results" / "celltwin.sqlite"
    if not db.is_file():
        raise FileNotFoundError(f"no results database for run {run_id!r}")
    return db


def list_runs() -> list[dict]:
    """Newest-first run summaries for completed pipeline runs only."""
    runs: list[dict] = []
    if not RUNS_DIR.is_dir():
        return runs

    def _order(path):
        try:
            return (path.stat().st_mtime, path.name)
        except OSError:
            return (0.0, path.name)

    for child in sorted(RUNS_DIR.iterdir(), key=_order, reverse=True):
        db = child / "results" / "celltwin.sqlite"
        if not db.is_file():
            continue
        try:
            meta = ui_data.read_meta(db)
            history = ui_data.read_history(db, limit=500)
        except (ui_data.DatabaseError, sqlite3.Error, OSError, ValueError):
            continue
        decisions = {"pass": 0, "fail": 0, "inconclusive": 0}
        for entry in history:
            decision = (entry.get("result") or {}).get("decision")
            if decision in decisions:
                decisions[decision] += 1
        runs.append({
            "id": child.name,
            "run_id": meta.get("run_id", child.name),
            "seed": meta.get("seed"),
            "created_utc": meta.get("created_utc"),
            "n_cells": len(history),
            "decisions": decisions,
        })
    return runs


def _check_image_ref(ref: str) -> str:
    """Validate a public-relative image reference; rejects truth/ escapes."""
    if not ref or not IMAGE_REF_RE.match(ref):
        raise ValueError(f"invalid image ref: {ref!r}")
    parts = Path(ref).parts
    if ".." in parts or "truth" in parts or Path(ref).is_absolute():
        raise ValueError(f"forbidden image ref: {ref!r}")
    if not ref.lower().endswith(".png"):
        raise ValueError(f"only PNG refs are served: {ref!r}")
    return ref


def public_image_bytes(run_id: str, ref: str) -> bytes:
    ref = _check_image_ref(ref)
    path = (_run_dir(run_id) / "public" / ref).resolve()
    public_root = (_run_dir(run_id) / "public").resolve()
    if public_root not in path.parents:
        raise ValueError(f"forbidden image ref: {ref!r}")
    if not path.is_file():
        raise FileNotFoundError(f"no such frame: {ref!r}")
    return path.read_bytes()


def cell_detail(run_id: str, cell_id: str) -> dict:
    db = _db_path(run_id)
    history = ui_data.read_history(db, limit=500)
    for entry in history:
        record = entry.get("result") or {}
        if record.get("cell_id") == cell_id:
            action = entry.get("action")
            return {
                "result": record,
                "action": action,
                "latencies_ms": ui_data.stage_latencies_ms(record),
                "timing_violation": ui_data.timing_order_violation(record, action),
                "transitions": ui_data.read_transitions(db, cell_id=cell_id),
            }
    raise FileNotFoundError(f"no cell {cell_id!r} in run {run_id!r}")


def run_events(run_id: str, limit: int = 500) -> dict:
    db = _db_path(run_id)
    history = ui_data.read_history(db, limit=limit)
    return {
        "transitions": ui_data.read_transitions(db, limit=limit),
        "rejections": ui_data.read_rejections(db, limit=limit),
        "alarms": ui_data.collect_alarms(db, limit=limit),
        "actions": [
            {"cell_id": e["result"].get("cell_id"), **(e["action"] or {})}
            for e in history if e.get("action")
        ],
    }


def run_stats(run_id: str) -> dict:
    db = _db_path(run_id)
    meta = ui_data.read_meta(db)
    history = ui_data.read_history(db, limit=500)
    stages: dict[str, list[float]] = {}
    decisions = {"pass": 0, "fail": 0, "inconclusive": 0}
    actions = {"continue": 0, "reject": 0, "hold": 0, "no action row": 0}
    cells = []
    for entry in reversed(history):  # chronological
        record = entry.get("result") or {}
        action = (entry.get("action") or {}).get("action", "no action row")
        decision = record.get("decision")
        if decision in decisions:
            decisions[decision] += 1
        actions[action if action in actions else "no action row"] += 1
        latencies = ui_data.stage_latencies_ms(record)
        for stage, value in latencies.items():
            if value is not None:
                stages.setdefault(stage, []).append(value)
        measurement = record.get("measurement") or {}
        cells.append({
            "cell_id": record.get("cell_id"),
            "decision": decision,
            "reason_codes": record.get("reason_codes") or [],
            "action": action,
            "diameter_mm": measurement.get("diameter_mm"),
            "height_mm": measurement.get("height_mm"),
            "ovality_mm": measurement.get("ovality_mm"),
            "uncertainty_mm": measurement.get("uncertainty_mm"),
            "coverage": measurement.get("coverage"),
            "latencies_ms": latencies,
        })
    stage_summary = {}
    for stage, values in stages.items():
        ordered = sorted(values)
        stage_summary[stage] = {
            "n": len(ordered),
            "min_ms": ordered[0],
            "p50_ms": _quantile(ordered, 0.50),
            "p95_ms": _quantile(ordered, 0.95),
            "max_ms": ordered[-1],
        }
    effective = {}
    try:
        effective = json.loads(meta.get("effective_config_json", "{}"))
    except ValueError:
        pass
    return {
        "meta": {k: meta.get(k) for k in ("run_id", "seed", "created_utc", "schema_version")},
        "config": effective,
        "decisions": decisions,
        "actions": actions,
        "stages": stage_summary,
        "cells": cells,
    }


def _quantile(ordered: list[float], q: float) -> float:
    if not ordered:
        raise ValueError("empty sample")
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def run_calibration(run_id: str) -> dict:
    path = _run_dir(run_id) / "derived" / "calibration.json"
    if not path.is_file():
        raise FileNotFoundError(f"no estimated calibration for run {run_id!r}")
    calibration = json.loads(path.read_text())
    # Derive camera centers in world mm for the rig visualization.
    centers = {}
    if np is not None:
        for cid, camera in (calibration.get("cameras") or {}).items():
            transform = camera.get("T_camera_from_world") or {}
            try:
                r = np.asarray(transform["R"], float)
                t = np.asarray(transform["t_mm"], float)
                center = (-r.T @ t).tolist()
                forward = (r.T @ np.array([0.0, 0.0, 1.0])).tolist()
                centers[cid] = {"center_mm": center, "forward": forward}
            except (KeyError, ValueError, TypeError):
                continue
    calibration["_centers"] = centers
    return calibration


def run_points(run_id: str, cell_id: str, max_points: int = 4000) -> dict:
    if np is None:
        raise RuntimeError("NumPy is required for point previews")
    if type(max_points) is not int or not 100 <= max_points <= 20000:
        raise ValueError("max_points must be an integer in [100, 20000]")
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$", cell_id or ""):
        raise ValueError(f"invalid cell id: {cell_id!r}")
    path = _run_dir(run_id) / "derived" / "reconstruction" / f"{cell_id}.npz"
    points, error = ui_data.load_points_preview(path, max_points=max_points)
    if error is not None:
        return {"cell_id": cell_id, "available": False, "reason": error}
    summary = ui_data.summarize_points(points)
    assert points is not None and summary is not None
    return {
        "cell_id": cell_id,
        "available": True,
        "points": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)]
                   for x, y, z in points.tolist()],
        "summary": summary,
    }


def mask_png(run_id: str, cell_id: str, camera_id: str, overlay: bool) -> bytes:
    """Render a stored vision-derived silhouette as PNG (mask or RGB overlay)."""
    if np is None or Image is None:
        raise RuntimeError("NumPy and Pillow are required for mask rendering")
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$", cell_id or ""):
        raise ValueError(f"invalid cell id: {cell_id!r}")
    if camera_id not in ("cam0", "cam1", "cam2", "cam3"):
        raise ValueError(f"invalid camera id: {camera_id!r}")
    path = _run_dir(run_id) / "derived" / "reconstruction" / f"{cell_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no reconstruction for cell {cell_id!r}")
    with np.load(path, allow_pickle=False) as data:
        key = f"silhouette_{camera_id}"
        if key not in data:
            raise FileNotFoundError(f"no stored mask for {camera_id}")
        mask = np.asarray(data[key], dtype=bool)
    if overlay:
        rgb = np.asarray(Image.open(
            io.BytesIO(public_image_bytes(run_id, f"cells/{cell_id}/{camera_id}.png"))
        ).convert("RGB"))
        if rgb.shape[:2] != mask.shape:
            raise ValueError("stored mask does not match frame size")
        tint = rgb.copy()
        tint[mask] = (0.55 * tint[mask] + 0.45 * np.array([255, 64, 64])).astype("uint8")
        # One-pixel contour: masked pixels touching an unmasked neighbour.
        padded = np.pad(mask, 1, constant_values=False)
        edge = mask & ~(padded[:-2, 1:-1] & padded[2:, 1:-1]
                        & padded[1:-1, :-2] & padded[1:-1, 2:])
        tint[edge] = (255, 220, 40)
        image = Image.fromarray(tint)
    else:
        image = Image.fromarray((mask.astype("uint8")) * 255, mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def search_records(query: str, limit: int = 50) -> list[dict]:
    """Case-insensitive substring search over cell ids, decisions, reasons."""
    needle = (query or "").strip().lower()
    if not needle:
        return []
    hits: list[dict] = []
    for run in list_runs():
        db = _run_dir(run["id"]) / "results" / "celltwin.sqlite"
        try:
            history = ui_data.read_history(db, limit=500)
        except (ui_data.DatabaseError, sqlite3.Error, OSError, ValueError):
            continue
        for entry in history:
            record = entry.get("result") or {}
            haystack = " ".join([
                str(record.get("cell_id", "")),
                str(record.get("trigger_id", "")),
                str(record.get("decision", "")),
                " ".join(record.get("reason_codes") or []),
            ]).lower()
            if needle in haystack:
                hits.append({
                    "run": run["id"],
                    "cell_id": record.get("cell_id"),
                    "trigger_id": record.get("trigger_id"),
                    "decision": record.get("decision"),
                    "reason_codes": record.get("reason_codes") or [],
                })
                if len(hits) >= limit:
                    return hits
    return hits


def research_bundle() -> dict:
    """Checked-in study + benchmark results with provenance (never modified)."""
    research_path = REPO_ROOT / "docs" / "research" / "results.json"
    baseline_path = REPO_ROOT / "docs" / "benchmarks" / "baseline.json"
    leaf_path = REPO_ROOT / "docs" / "benchmarks" / "leaf.json"
    protocol_path = REPO_ROOT / "benchmarks" / "experiments" / "protocol.json"
    results2_path = REPO_ROOT / "docs" / "research" / "results_v2.json"
    protocol2_path = REPO_ROOT / "benchmarks" / "experiments" / "protocol2.json"
    bundle: dict = {"provenance": {
        "results": "docs/research/results.json",
        "baseline": "docs/benchmarks/baseline.json",
        "leaf": "docs/benchmarks/leaf.json",
        "protocol": "benchmarks/experiments/protocol.json",
        "results_v2": "docs/research/results_v2.json",
        "protocol2": "benchmarks/experiments/protocol2.json",
    }}
    bundle["study"] = json.loads(research_path.read_text())
    bundle["study2"] = json.loads(results2_path.read_text())
    bundle["protocol2"] = json.loads(protocol2_path.read_text())
    baseline = json.loads(baseline_path.read_text())
    bundle["baseline"] = {
        "metadata": baseline.get("metadata"),
        "seed": baseline.get("seed"),
        "simulation_config": baseline.get("simulation_config"),
        "pipeline_config": baseline.get("pipeline_config"),
        "stage_distributions": baseline.get("stage_distributions"),
        "missing_stage_samples": baseline.get("missing_stage_samples"),
        "render_distributions": baseline.get("render_distributions"),
        "calibration_ns": baseline.get("calibration_ns"),
        "throughput_cells_per_s": baseline.get("throughput_cells_per_s"),
        "peak_process_rss_bytes": baseline.get("peak_process_rss_bytes"),
        "records": baseline.get("records"),
    }
    bundle["leaf"] = json.loads(leaf_path.read_text())
    bundle["protocol"] = json.loads(protocol_path.read_text())
    # Default run for research figures: newest run with a reconstruction.
    bundle["figure_run"] = None
    for run in list_runs():
        recon = _run_dir(run["id"]) / "derived" / "reconstruction"
        if recon.is_dir() and any(recon.glob("*.npz")):
            bundle["figure_run"] = run["id"]
            break
    return bundle


# ---------------------------------------------------------------------------
# Demo execution (isolated fresh directories, background jobs)
# ---------------------------------------------------------------------------

VISION_PYTHON: str | None = None


def find_vision_python() -> str | None:
    """Interpreter able to run the vision pipeline (needs cv2 + scipy).

    Probes this interpreter; use --vision-python (or set VISION_PYTHON) to
    point at a different one.
    """
    global VISION_PYTHON
    if VISION_PYTHON is not None:
        return VISION_PYTHON
    candidates = [sys.executable]
    for candidate in candidates:
        try:
            completed = subprocess.run(
                [candidate, "-c", "import cv2, scipy, numpy, PIL"],
                capture_output=True, timeout=30)
        except OSError:
            continue
        if completed.returncode == 0:
            VISION_PYTHON = candidate
            return candidate
    return None


RUN_OPTIONS = {
    "kinds": ["nominal", "diameter", "height", "ovality", "bulge", "dent"],
    "voxel_sizes_mm": [0.5, 1.0, 2.0],
    "materials": ["standard", "light", "dark"],
    "estimators": ["v1", "v2"],
    "seed_min": 1,
    "seed_max": 999999,
    "max_cells": 6,
    "defaults": {"seed": 7, "kinds": ["nominal", "bulge", "dent"],
                 "voxel_size_mm": 1.0, "material": "standard",
                 "estimator": "v2"},
}


def _validate_run_options(options: object) -> dict:
    """Validate website run options against real backend knobs."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("run options must be a JSON object")
    unknown = sorted(set(options) - {"seed", "kinds", "voxel_size_mm", "material",
                                      "estimator"})
    if unknown:
        raise ValueError(f"unknown run options: {unknown}")
    seed = options.get("seed", 7)
    if type(seed) is not int or not 1 <= seed <= 999999:
        raise ValueError("seed must be an integer in [1, 999999]")
    kinds = options.get("kinds", ["nominal", "bulge", "dent"])
    if (not isinstance(kinds, list) or not 1 <= len(kinds) <= 6
            or any(k not in RUN_OPTIONS["kinds"] for k in kinds)):
        raise ValueError(f"kinds must be 1..6 of: {','.join(RUN_OPTIONS['kinds'])}")
    voxel = options.get("voxel_size_mm", 1.0)
    if voxel not in (0.5, 1.0, 2.0):
        raise ValueError("voxel_size_mm must be one of 0.5, 1.0, 2.0")
    material = options.get("material", "standard")
    if material not in RUN_OPTIONS["materials"]:
        raise ValueError(f"material must be one of {RUN_OPTIONS['materials']}")
    estimator = options.get("estimator", "v2")
    if estimator not in RUN_OPTIONS["estimators"]:
        raise ValueError(f"estimator must be one of {RUN_OPTIONS['estimators']}")
    return {"seed": seed, "kinds": list(kinds), "voxel_size_mm": voxel,
            "material": material, "estimator": estimator}


def start_demo_job(options: object = None) -> dict:
    python = find_vision_python()
    if python is None:
        raise RuntimeError(
            "no interpreter with OpenCV+SciPy found; install them and retry")
    params = _validate_run_options(options)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / f"web-{stamp}"
    suffix = 0
    while run_dir.exists():  # never reuse an existing directory
        suffix += 1
        run_dir = RUNS_DIR / f"web-{stamp}-{suffix}"
    job_id = run_dir.name
    with JOBS_LOCK:
        JOBS[job_id] = {"job_id": job_id, "status": "running",
                        "run_dir": run_dir.name, "log": [],
                        "params": params,
                        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                     time.gmtime())}

    def _run() -> None:
        command = [python, str(REPO_ROOT / "web" / "run_custom.py"),
                   "--data-root", str(run_dir),
                   "--seed", str(params["seed"]),
                   "--kinds", ",".join(params["kinds"]),
                   "--voxel-size", str(params["voxel_size_mm"]),
                   "--material", params["material"],
                   "--estimator", params["estimator"]]
        try:
            completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True,
                                       text=True, timeout=1200)
            with JOBS_LOCK:
                job = JOBS[job_id]
                job["log"] = (completed.stdout + completed.stderr).splitlines()[-40:]
                job["returncode"] = completed.returncode
                job["status"] = "done" if completed.returncode == 0 else "failed"
        except Exception as exc:  # never leave a job stuck in "running"
            with JOBS_LOCK:
                job = JOBS[job_id]
                job["log"] = [f"{type(exc).__name__}: {exc}"]
                job["returncode"] = 1
                job["status"] = "failed"

    threading.Thread(target=_run, name=f"demo-{job_id}", daemon=True).start()
    with JOBS_LOCK:
        return dict(JOBS[job_id])


def job_status(job_id: str) -> dict:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise FileNotFoundError(f"unknown job: {job_id!r}")
        return dict(job)


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "CellTwinWeb/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quieter than default
        sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

    # -- helpers ---------------------------------------------------------
    def _send_json(self, value: object, status: int = 200) -> None:
        body = json.dumps(value, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status=status)

    def _send_file(self, path: Path) -> None:
        try:
            body = path.read_bytes()
        except OSError:
            self._send_error_json(404, f"not found: {path.name}")
            return
        self.send_response(200)
        self.send_header("Content-Type",
                         CONTENT_TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # -- routing ---------------------------------------------------------
    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route, query = parsed.path, urllib.parse.parse_qs(parsed.query)
        try:
            if route == "/":
                self._send_file(STATIC_DIR / "index.html")
            elif route == "/demo":
                self._send_file(STATIC_DIR / "demo.html")
            elif route == "/research":
                self._send_file(STATIC_DIR / "research.html")
            elif route.startswith("/static/"):
                name = route[len("/static/"):]
                if (not re.match(r"^[A-Za-z0-9_.-]+$", name)
                        and not re.match(r"^(vendor|fonts)/[A-Za-z0-9_.-]+$", name)):
                    self._send_error_json(400, "invalid static path")
                else:
                    self._send_file(STATIC_DIR / name)
            elif route == "/api/runs":
                self._send_json({"runs": list_runs()})
            elif route == "/api/search":
                self._send_json({"hits": search_records(query.get("q", [""])[0])})
            elif route == "/api/options":
                self._send_json(RUN_OPTIONS)
            elif route == "/api/research":
                self._send_json(research_bundle())
            elif route.startswith("/api/jobs/"):
                self._send_json(job_status(route[len("/api/jobs/"):]))
            elif route.startswith("/api/runs/"):
                self._handle_run_api(route[len("/api/runs/"):], query)
            else:
                self._send_error_json(404, f"unknown route: {route}")
        except FileNotFoundError as exc:
            self._send_error_json(404, str(exc))
        except ValueError as exc:
            self._send_error_json(400, str(exc))
        except RuntimeError as exc:
            self._send_error_json(503, str(exc))
        except (sqlite3.Error, OSError) as exc:
            self._send_error_json(500, f"storage error: {exc}")
        except Exception:  # pragma: no cover - defensive; log full trace
            traceback.print_exc()
            self._send_error_json(500, "internal error")

    def _handle_run_api(self, rest: str, query: dict[str, list[str]]) -> None:
        parts = [p for p in rest.split("/") if p]
        if not parts:
            self._send_error_json(400, "missing run id")
            return
        run_id = parts[0]
        if len(parts) == 1:
            db = _db_path(run_id)
            self._send_json({
                "meta": ui_data.read_meta(db),
                "history": ui_data.read_history(db, limit=self._limit(query, 500)),
            })
            return
        action = parts[1]
        if action == "cells" and len(parts) == 2:
            db = _db_path(run_id)
            self._send_json(
                {"history": ui_data.read_history(db, limit=self._limit(query, 500))})
        elif action == "cells" and len(parts) == 3:
            self._send_json(cell_detail(run_id, parts[2]))
        elif action == "image":
            ref = query.get("ref", [""])[0]
            self._send_bytes(public_image_bytes(run_id, ref), "image/png")
        elif action == "mask" and len(parts) == 4:
            self._send_bytes(mask_png(run_id, parts[2], parts[3], overlay=False),
                             "image/png")
        elif action == "overlay" and len(parts) == 4:
            self._send_bytes(mask_png(run_id, parts[2], parts[3], overlay=True),
                             "image/png")
        elif action == "points" and len(parts) == 3:
            try:
                max_points = int(query.get("max", ["4000"])[0])
            except ValueError:
                raise ValueError("max must be an integer")
            self._send_json(run_points(run_id, parts[2], max_points=max_points))
        elif action == "calibration":
            self._send_json(run_calibration(run_id))
        elif action == "events":
            self._send_json(run_events(run_id))
        elif action == "stats":
            self._send_json(run_stats(run_id))
        else:
            self._send_error_json(404, f"unknown run route: {'/'.join(parts)}")

    @staticmethod
    def _limit(query: dict[str, list[str]], default: int) -> int:
        try:
            limit = int(query.get("limit", [str(default)])[0])
        except ValueError:
            raise ValueError("limit must be an integer")
        if not 1 <= limit <= 500:
            raise ValueError("limit must be in [1, 500]")
        return limit

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/api/runs":
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 4096:
                    self._send_error_json(400, "request body too large")
                    return
                options = None
                if length:
                    try:
                        options = json.loads(self.rfile.read(length).decode("utf-8"))
                    except (ValueError, UnicodeDecodeError) as exc:
                        self._send_error_json(400, f"invalid JSON body: {exc}")
                        return
                try:
                    self._send_json(start_demo_job(options), status=202)
                except ValueError as exc:
                    self._send_error_json(400, str(exc))
            else:
                self._send_error_json(404, f"unknown route: {parsed.path}")
        except RuntimeError as exc:
            self._send_error_json(503, str(exc))
        except (OSError, ValueError) as exc:
            self._send_error_json(400, str(exc))
        except Exception:  # pragma: no cover
            traceback.print_exc()
            self._send_error_json(500, "internal error")


def serve(port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return server
