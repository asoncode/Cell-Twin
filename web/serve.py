#!/usr/bin/env python3
"""Launch the CellTwin website (demo console + research microsite).

Usage:
    python3 web/serve.py [--port 8000] [--no-auto-demo]

On first launch with no completed runs, the server generates one seed-7
demonstration run in a fresh artifacts/runs/ directory (requires an
interpreter with OpenCV+SciPy; see --vision-python). Pass --no-auto-demo
to skip that step and start with explicit empty states instead.

Then open:
    http://127.0.0.1:8000/demo       interactive engineering console
    http://127.0.0.1:8000/research   publication-style microsite
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from web import server  # noqa: E402


def _has_completed_run() -> bool:
    return any(
        (child / "results" / "celltwin.sqlite").is_file()
        for child in server.RUNS_DIR.iterdir()
    ) if server.RUNS_DIR.is_dir() else False


def ensure_demo_run(vision_python: str | None, estimator: str = "v2") -> None:
    """Generate one isolated demo run when no completed run exists."""
    if _has_completed_run():
        return
    python = vision_python or server.find_vision_python()
    if python is None:
        print("No vision-capable interpreter found (needs OpenCV+SciPy).")
        print("The site will start with empty states; run this later:")
        print("  python3 web/serve.py   # after: pip install opencv-python-headless scipy")
        return
    stamp = __import__("time").strftime("%Y%m%d-%H%M%S")
    data_root = server.RUNS_DIR / f"web-{stamp}"
    config = "demo_v2.json" if estimator == "v2" else "demo.json"
    print(f"No completed runs found; generating one {estimator} demo run at {data_root} ...")
    command = [python, "-m", "celltwin.pipeline.run", "--demo",
               "--estimator", estimator,
               "--data-root", str(data_root),
               "--config", str(REPO_ROOT / "docs" / "platform" / config)]
    completed = subprocess.run(command, cwd=REPO_ROOT)
    if completed.returncode != 0:
        print("Demo generation failed; the site will show empty states.",
              file=sys.stderr)
    else:
        print("Demo run complete.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-auto-demo", action="store_true",
                        help="do not generate a demo run when none exists")
    parser.add_argument("--vision-python", default=None,
                        help="interpreter with OpenCV+SciPy for demo runs")
    parser.add_argument("--estimator", choices=("v1", "v2"), default="v2",
                        help="estimators for the auto-generated demo run")
    parser.add_argument("--open", action="store_true",
                        help="open the demo page in the default browser")
    args = parser.parse_args(argv)
    if args.vision_python:
        server.VISION_PYTHON = args.vision_python
    if not args.no_auto_demo:
        ensure_demo_run(args.vision_python, args.estimator)
    httpd = server.serve(args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"CellTwin website serving at {url}")
    print(f"  demo:     {url}/demo")
    print(f"  research: {url}/research")
    print("Press Ctrl-C to stop.")
    if args.open:
        webbrowser.open(f"{url}/demo")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
