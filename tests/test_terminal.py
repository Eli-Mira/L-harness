"""Terminal helpers: TTY detection, color roles, spinner (UX-1)."""

import io
import os
import time
import unittest
from unittest import mock

from lean.terminal import Spinner, color_enabled, paint


class FakeTTY:
    def __init__(self) -> None:
        self.data: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> None:
        self.data.append(text)

    def flush(self) -> None:
        pass


class TestColorEnabled(unittest.TestCase):
    def test_false_without_tty(self):
        self.assertFalse(color_enabled(stream=io.StringIO()))

    def test_true_on_tty(self):
        with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False):
            os.environ.pop("NO_COLOR", None)
            self.assertTrue(color_enabled(stream=FakeTTY()))

    def test_no_color_wins(self):
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            self.assertFalse(color_enabled(stream=FakeTTY()))

    def test_dumb_term(self):
        with mock.patch.dict(os.environ, {"TERM": "dumb"}, clear=False):
            os.environ.pop("NO_COLOR", None)
            self.assertFalse(color_enabled(stream=FakeTTY()))

    def test_explicit_no_color_argument(self):
        self.assertFalse(color_enabled(stream=FakeTTY(), no_color=True))


class TestPaint(unittest.TestCase):
    def test_disabled_is_identity(self):
        self.assertEqual(paint("x", "ok", False), "x")

    def test_enabled_wraps_and_resets(self):
        painted = paint("x", "ok", True)
        self.assertIn("x", painted)
        self.assertTrue(painted.endswith("\x1b[0m"))

    def test_unknown_role_is_identity(self):
        self.assertEqual(paint("x", "nope", True), "x")


class TestSpinner(unittest.TestCase):
    def test_disabled_writes_nothing(self):
        stream = io.StringIO()
        spinner = Spinner(stream, enabled=True)  # StringIO is not a TTY
        spinner.start("working")
        spinner.stop("done")
        self.assertEqual(stream.getvalue(), "")

    def test_enabled_renders_label_and_clears(self):
        stream = FakeTTY()
        spinner = Spinner(stream, enabled=True, interval=0.01)
        spinner.start("working")
        time.sleep(0.05)
        spinner.stop("done")
        joined = "".join(stream.data)
        self.assertIn("working", joined)
        self.assertIn("done", joined)
        self.assertIn("\r", joined)
        self.assertFalse(spinner.running)


if __name__ == "__main__":
    unittest.main()
