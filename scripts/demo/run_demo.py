#!/usr/bin/env python3
"""Reproducible end-to-end CellTwin demo (simulation only, no hardware).

Runs the documented platform demo: generate a seed-7 analytic scene, estimate
calibration from rendered checkerboards, inspect the public observations with
the Python pipeline, then print an honest per-cell summary from SQLite.

Expected honest outcome (see docs/platform/README.md): nominal and dent cells
reach metrology as inconclusive/UNCERTAIN; the bulge case returns
SEGMENTATION_FAILED. Holds are safe outputs, never passes.

Requires: Python 3.10+ with NumPy, SciPy, OpenCV-Python (headless is fine)
and Pillow. Scene generation writes PNGs via Pillow and calibration estimation
needs OpenCV; without any required module this script exits 2 and says so.

Usage:
    python scripts/demo/run_demo.py [--data-root artifacts/runs/release-demo]
    python scripts/demo/run_demo.py --check-only   # environment report, no run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG = REPO_ROOT / "docs" / "platform" / "demo.json"

REQUIRED_MODULES = ("numpy", "scipy", "cv2", "PIL")
OPTIONAL_MODULES = ("streamlit", "plotly")


def module_version(name: str) -> str | None:
    try:
        module = __import__(name)
    except ImportError:
        return None
    return getattr(module, "__version__", "installed (version unknown)")


def check_environment() -> tuple[bool, list[str]]:
    """Return (demo_can_run, report_lines). Never raises on missing modules."""
    lines = [f"interpreter: {sys.version.split()[0]} ({sys.executable})"]
    ok = True
    for name in REQUIRED_MODULES:
        version = module_version(name)
        if version is None:
            lines.append(f"missing required module: {name}")
            ok = False
        else:
            lines.append(f"{name}: {version}")
    for name in OPTIONAL_MODULES:
        version = module_version(name)
        lines.append(f"{name}: {version if version else 'not installed (optional)'}")
    if not CONFIG.is_file():
        lines.append(f"missing demo config: {CONFIG}")
        ok = False
    return ok, lines


def summarize_results(data_root: Path) -> list[str]:
    """Read inspection records via the documented read-only API."""
    sys.path.insert(0, str(REPO_ROOT))
    from celltwin.pipeline.store import ResultStore

    db = data_root / "results" / "celltwin.sqlite"
    records = ResultStore.read_results(db, limit=100)
    lines = [f"database: {db}", f"terminal records: {len(records)}"]
    for record in sorted(records, key=lambda r: str(r.get("trigger_id", ""))):
        measurement = record.get("measurement") or {}
        reasons = ",".join(record.get("reason_codes") or [])
        lines.append(
            f"  {record.get('trigger_id')} ({record.get('cell_id')}): "
            f"decision={record.get('decision')} reasons={reasons} "
            f"diameter_mm={measurement.get('diameter_mm')} "
            f"height_mm={measurement.get('height_mm')}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="report the environment without running the demo")
    parser.add_argument("--data-root", type=Path,
                        default=Path("artifacts/runs/release-demo"),
                        help="fresh output directory (must not exist yet)")
    parser.add_argument("--config", type=Path, default=CONFIG,
                        help="runtime config JSON (default: docs/platform/demo.json)")
    args = parser.parse_args(argv)

    ok, report = check_environment()
    print("\n".join(report))
    if args.check_only:
        return 0 if ok else 2
    if not ok:
        print("demo cannot run: install NumPy, SciPy, OpenCV-Python and Pillow, "
              "then retry. See docs/demo/README.md.", file=sys.stderr)
        return 2

    data_root = args.data_root
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    if data_root.exists():
        print(f"refusing to reuse existing directory: {data_root}\n"
              "Choose a fresh --data-root for each invocation.", file=sys.stderr)
        return 2

    command = [sys.executable, "-m", "celltwin.pipeline.run", "--demo",
               "--data-root", str(data_root), "--config", str(args.config)]
    print(f"running: {' '.join(command)}")
    sys.stdout.flush()  # keep wrapper lines ahead of the child output in logs
    completed = subprocess.run(command, cwd=REPO_ROOT)
    if completed.returncode != 0:
        print(f"pipeline demo failed with exit code {completed.returncode}.",
              file=sys.stderr)
        return completed.returncode

    print()
    print("\n".join(summarize_results(data_root)))
    print()
    print("Demo complete. Holds above are expected safe outputs, never passes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
