"""bash/read tools: caps, elision, timeout, permission gate (M1)."""

import tempfile
import unittest
from pathlib import Path

from lean.tools import ToolContext, execute_tool


class TestReadTool(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.ctx = ToolContext(workspace=self.ws)

    def tearDown(self):
        self._tmp.cleanup()

    def test_read_basic(self):
        (self.ws / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
        result = execute_tool("read", {"path": "a.txt"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("two", result.output)

    def test_read_line_cap_and_paging(self):
        (self.ws / "big.txt").write_text("\n".join(f"line{i}" for i in range(500)), encoding="utf-8")
        result = execute_tool("read", {"path": "big.txt"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual(len(result.output.splitlines()), 200)
        page = execute_tool("read", {"path": "big.txt", "offset": 201, "limit": 5}, self.ctx)
        self.assertEqual(page.output.splitlines()[0], "line200")

    def test_read_char_cap_elides(self):
        (self.ws / "huge.txt").write_text("x" * 30000, encoding="utf-8")
        result = execute_tool("read", {"path": "huge.txt"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertTrue(result.truncated)
        self.assertIn("elided", result.output)

    def test_read_missing_file(self):
        result = execute_tool("read", {"path": "nope.txt"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("nope.txt", result.output + (result.error or ""))

    def test_read_directory_rejected(self):
        result = execute_tool("read", {"path": "."}, self.ctx)
        self.assertFalse(result.ok)

    def test_read_escape_refused(self):
        outside = self.ws.parent / "outside.txt"
        outside.write_text("TOPSECRET_TOKEN_42", encoding="utf-8")
        self.addCleanup(outside.unlink, missing_ok=True)
        result = execute_tool("read", {"path": "../outside.txt"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertNotIn("TOPSECRET_TOKEN_42", result.output)

    def test_read_missing_path_arg(self):
        result = execute_tool("read", {}, self.ctx)
        self.assertFalse(result.ok)


class TestBashTool(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_bash_denied_by_default(self):
        ctx = ToolContext(workspace=self.ws)
        result = execute_tool("bash", {"command": "touch marker.txt"}, ctx)
        self.assertFalse(result.ok)
        self.assertIn("permission denied", (result.error or result.output).lower())
        self.assertFalse((self.ws / "marker.txt").exists())

    def test_bash_allowed_with_approve_all(self):
        ctx = ToolContext(workspace=self.ws, approve_all=True)
        result = execute_tool("bash", {"command": "echo hello-bash"}, ctx)
        self.assertTrue(result.ok)
        self.assertEqual(result.exit_code, 0)
        self.assertIn("hello-bash", result.output)

    def test_bash_approver_callback(self):
        allow = ToolContext(workspace=self.ws, approver=lambda name, args: True)
        self.assertTrue(execute_tool("bash", {"command": "echo yes"}, allow).ok)
        deny = ToolContext(workspace=self.ws, approver=lambda name, args: False)
        self.assertFalse(execute_tool("bash", {"command": "echo no"}, deny).ok)

    def test_bash_output_elision(self):
        ctx = ToolContext(workspace=self.ws, approve_all=True)
        result = execute_tool("bash", {"command": "python3 -c \"print('x' * 30000)\""}, ctx)
        self.assertTrue(result.ok)
        self.assertTrue(result.truncated)
        self.assertIn("chars elided", result.output)
        self.assertLessEqual(len(result.output), 10100)

    def test_bash_timeout(self):
        ctx = ToolContext(workspace=self.ws, approve_all=True)
        result = execute_tool("bash", {"command": "sleep 5", "timeout": 0.3}, ctx)
        self.assertFalse(result.ok)
        self.assertIn("timed out", (result.error or "").lower())

    def test_bash_nonzero_exit(self):
        ctx = ToolContext(workspace=self.ws, approve_all=True)
        result = execute_tool("bash", {"command": "python3 -c \"import sys; sys.exit(3)\""}, ctx)
        self.assertFalse(result.ok)
        self.assertEqual(result.exit_code, 3)

    def test_bash_missing_command_arg(self):
        ctx = ToolContext(workspace=self.ws, approve_all=True)
        result = execute_tool("bash", {}, ctx)
        self.assertFalse(result.ok)

    def test_unknown_tool(self):
        ctx = ToolContext(workspace=self.ws, approve_all=True)
        result = execute_tool("teleport", {}, ctx)
        self.assertFalse(result.ok)
        self.assertIn("bash", result.output + (result.error or ""))


if __name__ == "__main__":
    unittest.main()
