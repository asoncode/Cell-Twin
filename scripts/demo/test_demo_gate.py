#!/usr/bin/env python3
"""Regression tests for the demo environment gate (Pillow is required).

Scene generation (``simulation/generate.py::_save_png``) writes PNGs via an
unconditional ``from PIL import Image``, so a demo environment without Pillow
cannot run. These tests pin the gate contract: ``PIL`` must be a required
module and ``check_environment()`` must report "not runnable" when it is
missing.

Run directly (this file lives in the release write scope, outside ``tests/``)::

    python scripts/demo/test_demo_gate.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_demo


class DemoGateTest(unittest.TestCase):
    def test_pil_is_required_not_optional(self) -> None:
        self.assertIn("PIL", run_demo.REQUIRED_MODULES)
        self.assertNotIn("PIL", run_demo.OPTIONAL_MODULES)

    def test_missing_pil_is_not_runnable(self) -> None:
        """Simulate Pillow absent: gate must fail with an explicit PIL line."""
        saved = {
            name: sys.modules.get(name)
            for name in list(sys.modules)
            if name == "PIL" or name.startswith("PIL.")
        }
        sys.modules["PIL"] = None  # type: ignore[assignment]
        try:
            ok, lines = run_demo.check_environment()
        finally:
            del sys.modules["PIL"]
            for name, module in saved.items():
                if module is not None:
                    sys.modules[name] = module
        self.assertFalse(ok, f"gate must fail without PIL: {lines!r}")
        self.assertIn("missing required module: PIL", lines)

    def test_pil_present_reports_no_missing_pil_line(self) -> None:
        """When Pillow is installed, the gate must not blame PIL."""
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed on this interpreter")
        _ok, lines = run_demo.check_environment()
        self.assertNotIn("missing required module: PIL", lines)


if __name__ == "__main__":
    unittest.main()
