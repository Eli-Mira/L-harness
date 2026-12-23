"""Diff previews in write/edit approval prompts + approver gate (M5)."""

import tempfile
import unittest
from pathlib import Path

from lean.tools import (
    ToolContext,
    diff_preview,
    execute_tool,
    format_tool_approval_prompt,
)


class TestDiffPreview(unittest.TestCase):
    def test_preview_shows_removed_and_added_lines(self):
        preview = diff_preview("alpha\nbeta\ngamma\n", "alpha\nBETA\ngamma\n", "a.txt")
        self.assertIn("-beta", preview)
        self.assertIn("+BETA", preview)
        self.assertIn("a.txt", preview)

    def test_preview_is_bounded(self):
        old = "\n".join(f"line{i}" for i in range(200))
        new = old.replace("line100", "changed") + "\n" + "\n".join(f"new{i}" for i in range(200))
        preview = diff_preview(old, new, "big.txt")
        self.assertIn("+changed", preview)
        self.assertIn("truncated", preview)
        self.assertLessEqual(len(preview), 2600)


class TestWriteEditApprovalGate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.captured = []

    def tearDown(self):
        self._tmp.cleanup()

    def _approver(self, verdict):
        def approve(name, args):
            self.captured.append((name, dict(args)))
            return verdict

        return approve

    def test_write_denied_by_approver_with_preview(self):
        ctx = ToolContext(workspace=self.ws, approver=self._approver(False))
        result = execute_tool("write", {"path": "new.txt", "content": "fresh line\n"}, ctx)
        self.assertFalse(result.ok)
        self.assertIn("permission denied", result.output.lower())
        self.assertFalse((self.ws / "new.txt").exists())
        self.assertEqual(self.captured[0][0], "write")
        self.assertIn("+fresh line", self.captured[0][1]["_preview"])

    def test_write_allowed_by_approver(self):
        ctx = ToolContext(workspace=self.ws, approver=self._approver(True))
        result = execute_tool("write", {"path": "new.txt", "content": "fresh line\n"}, ctx)
        self.assertTrue(result.ok, result.error)
        self.assertEqual((self.ws / "new.txt").read_text(encoding="utf-8"), "fresh line\n")

    def test_edit_denied_by_approver_with_preview(self):
        (self.ws / "a.txt").write_text("before\n", encoding="utf-8")
        ctx = ToolContext(workspace=self.ws, approver=self._approver(False))
        self.assertTrue(execute_tool("read", {"path": "a.txt"}, ctx).ok)
        result = execute_tool("edit", {"path": "a.txt", "old": "before", "new": "after"}, ctx)
        self.assertFalse(result.ok)
        self.assertIn("permission denied", result.output.lower())
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "before\n")
        preview = self.captured[-1][1]["_preview"]
        self.assertIn("-before", preview)
        self.assertIn("+after", preview)

    def test_no_approver_means_no_gate_for_write_edit(self):
        ctx = ToolContext(workspace=self.ws)
        result = execute_tool("write", {"path": "plain.txt", "content": "x\n"}, ctx)
        self.assertTrue(result.ok, result.error)

    def test_approval_prompt_includes_preview(self):
        prompt = format_tool_approval_prompt("edit", {"path": "a.txt", "_preview": "-old\n+new"})
        self.assertIn("-old", prompt)
        self.assertIn("[E]", prompt)


if __name__ == "__main__":
    unittest.main()
