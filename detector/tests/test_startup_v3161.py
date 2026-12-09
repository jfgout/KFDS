# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Regression check for the v3.16 startup exception (runs without Qt)."""
from pathlib import Path
import ast
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "lunar_viewer.py"

class StartupOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(SOURCE.read_text())
        cls.cls = next(n for n in cls.tree.body if isinstance(n, ast.ClassDef) and n.name == "MainWindow")
        cls.init = next(n for n in cls.cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        cls.mount_change = next(n for n in cls.cls.body if isinstance(n, ast.FunctionDef) and n.name == "mount_backend_changed")

    def test_mount_backend_initialization_after_detector_creation(self):
        detector_assignments = [n.lineno for n in ast.walk(self.init)
                                if isinstance(n, ast.Assign)
                                and any(isinstance(t, ast.Attribute) and t.attr == 'detector' for t in n.targets)]
        mount_calls = [n.lineno for n in ast.walk(self.init)
                       if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and n.func.attr == "mount_backend_changed"]
        self.assertEqual(len(detector_assignments), 1)
        self.assertEqual(len(mount_calls), 1)
        self.assertLess(detector_assignments[0], mount_calls[0])

    def test_threads_start_after_mount_is_initialized(self):
        mount_line = next(n.lineno for n in ast.walk(self.init)
                          if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                          and n.func.attr == 'mount_backend_changed')
        for n in ast.walk(self.init):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == 'start'
                    and isinstance(n.func.value, ast.Attribute)
                    and n.func.value.attr in ('flash_worker','detector','geometry_probe','camera_thread')):
                self.assertLess(mount_line, n.lineno, n.func.value.attr)

    def test_early_backend_signal_does_not_require_detector(self):
        # Verify mount_backend_changed uses an existence guard before resetting
        # the detector (instead of directly dereferencing self.detector).
        source = ast.get_source_segment(SOURCE.read_text(), self.mount_change)
        self.assertIn('getattr(self, "detector", None)', source)
        self.assertIn('if detector is not None:', source)

if __name__ == '__main__':
    unittest.main()
