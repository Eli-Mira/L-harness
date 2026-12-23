"""Renderers: plain vs live output (UX-1)."""

import io
import unittest

from lean.render import LiveRenderer, PlainRenderer
from lean.terminal import RESET


class FakeTTY:
    def __init__(self) -> None:
        self.data: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> None:
        self.data.append(text)

    def flush(self) -> None:
        pass

    def text(self) -> str:
        return "".join(self.data)


class TestPlainRenderer(unittest.TestCase):
    def test_streams_text_deltas(self):
        out = io.StringIO()
        renderer = PlainRenderer(out)
        renderer.text_delta("hel")
        renderer.text_delta("lo")
        self.assertEqual(out.getvalue(), "hello")

    def test_final_does_not_duplicate_streamed_text(self):
        out = io.StringIO()
        renderer = PlainRenderer(out)
        renderer.text_delta("hello")
        renderer.final("hello")
        self.assertEqual(out.getvalue(), "hello\n")

    def test_final_prints_when_nothing_streamed(self):
        out = io.StringIO()
        PlainRenderer(out).final("done")
        self.assertEqual(out.getvalue(), "done\n")

    def test_tool_lines_only_when_verbose(self):
        out = io.StringIO()
        renderer = PlainRenderer(out)
        renderer.tool_start("read", {"path": "a.py"})
        self.assertEqual(out.getvalue(), "")
        PlainRenderer(out, verbose=True).tool_start("read", {"path": "a.py"})
        self.assertIn("read", out.getvalue())
        self.assertIn("a.py", out.getvalue())

    def test_tool_failure_always_reported(self):
        out = io.StringIO()
        PlainRenderer(out).tool_end({"name": "bash", "ok": False, "exit": 1})
        self.assertIn("bash failed exit 1", out.getvalue())


class TestLiveRenderer(unittest.TestCase):
    def test_tool_card_and_success_line(self):
        out, err = FakeTTY(), FakeTTY()
        renderer = LiveRenderer(out, err, color=False)
        renderer.tool_start("read", {"path": "a.py"})
        renderer.tool_end({"name": "read", "ok": True, "elapsed_ms": 5})
        self.assertIn("→ read a.py", out.text())
        self.assertIn("✓ read 5ms", out.text())

    def test_failed_tool_shows_exit(self):
        out, err = FakeTTY(), FakeTTY()
        renderer = LiveRenderer(out, err, color=False)
        renderer.tool_end({"name": "bash", "ok": False, "exit": 2})
        self.assertIn("✗ bash exit 2", out.text())

    def test_reasoning_hidden_by_default(self):
        out, err = FakeTTY(), FakeTTY()
        renderer = LiveRenderer(out, err, color=False)
        renderer.reasoning("secret thoughts")
        self.assertNotIn("secret thoughts", err.text())

    def test_reasoning_shown_when_enabled(self):
        out, err = FakeTTY(), FakeTTY()
        renderer = LiveRenderer(out, err, color=False, show_reasoning=True)
        renderer.reasoning("visible thoughts")
        self.assertIn("visible thoughts", err.text())

    def test_color_codes_only_when_enabled(self):
        out = FakeTTY()
        LiveRenderer(out, FakeTTY(), color=False).tool_end({"name": "read", "ok": True})
        self.assertNotIn(RESET, out.text())
        out2 = FakeTTY()
        LiveRenderer(out2, FakeTTY(), color=True).tool_end({"name": "read", "ok": True})
        self.assertIn(RESET, out2.text())


if __name__ == "__main__":
    unittest.main()
