import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.compat import (
    ORIGINAL_AVAILABLE,
    ORIGINAL_ROOT,
    REPRO_ROOT,
    load_module,
    optional_import_stub,
)


class CommandInferenceCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repro = load_module(REPRO_ROOT, "utils/command_inference.py", "commands_repro")
        cls.original = (
            load_module(ORIGINAL_ROOT, "utils/command_inference.py", "commands_original")
            if ORIGINAL_AVAILABLE
            else None
        )

    def test_command_object_location_cases_match_original(self):
        cases = {
            "Please PICK UP the Blue Cube from the box": ("pick_up", "blue cube", "box"),
            "move the battery to the bin": ("move_object", "battery", "bin"),
            "go to home": ("go_home", None, None),
            "turn the white ball": ("rotate_clockwise", "white ball", None),
            "unrecognized": (None, None, None),
            None: (None, None, None),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.repro.infer_triplet(text), expected)
                if self.original:
                    self.assertEqual(
                        self.repro.infer_triplet(text), self.original.infer_triplet(text)
                    )

    def test_keyword_order_is_stable_for_ambiguous_text(self):
        # Detection is substring-based and insertion-order-sensitive by design.
        text = "move then grab the mouse"
        self.assertEqual(self.repro.detect_command(text), "move_object")
        if self.original:
            self.assertEqual(self.repro.detect_command(text), self.original.detect_command(text))

    def test_triplet_format(self):
        self.assertEqual(
            self.repro.format_triplet(None, "mouse", "bin"),
            "cmd=none, obj=mouse, loc=bin",
        )


if __name__ == "__main__":
    unittest.main()
