"""M2 tools: write/edit (unique-match, read-before-edit, mtime, backups), glob, grep."""

import tempfile
import time
import unittest
from pathlib import Path

from lean.tools import ToolContext, execute_tool


class WorkspaceCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
        self.ctx = ToolContext(workspace=self.ws)
        self.approved = ToolContext(workspace=self.ws, approve_all=True)

    def tearDown(self):
        self._tmp.cleanup()

    def read(self, path, ctx=None):
        return execute_tool("read", {"path": path}, ctx or self.ctx)


class TestWriteTool(WorkspaceCase):
    def test_create_new_file_and_parents(self):
        result = execute_tool("write", {"path": "sub/dir/new.txt", "content": "hello\n"}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertEqual((self.ws / "sub/dir/new.txt").read_text(encoding="utf-8"), "hello\n")

    def test_create_empty_file(self):
        result = execute_tool("write", {"path": "empty.txt", "content": ""}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertEqual((self.ws / "empty.txt").read_text(encoding="utf-8"), "")

    def test_overwrite_without_read_refused(self):
        (self.ws / "a.txt").write_text("original\n", encoding="utf-8")
        result = execute_tool("write", {"path": "a.txt", "content": "clobbered\n"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("overwrite refused", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "original\n")

    def test_overwrite_after_read_ok(self):
        (self.ws / "a.txt").write_text("original\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        result = execute_tool("write", {"path": "a.txt", "content": "updated\n"}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "updated\n")

    def test_overwrite_after_read_but_external_change_refused(self):
        (self.ws / "a.txt").write_text("original\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        time.sleep(0.02)
        (self.ws / "a.txt").write_text("external change, longer\n", encoding="utf-8")
        result = execute_tool("write", {"path": "a.txt", "content": "mine\n"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("changed since", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "external change, longer\n")

    def test_overwrite_with_approve_all_ok(self):
        (self.ws / "a.txt").write_text("original\n", encoding="utf-8")
        result = execute_tool("write", {"path": "a.txt", "content": "updated\n"}, self.approved)
        self.assertTrue(result.ok, result.error)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "updated\n")

    def test_oversize_content_refused(self):
        result = execute_tool("write", {"path": "big.txt", "content": "x" * 256_001}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("256000", result.output)
        self.assertFalse((self.ws / "big.txt").exists())

    def test_missing_content_refused(self):
        result = execute_tool("write", {"path": "a.txt"}, self.ctx)
        self.assertFalse(result.ok)

    def test_write_escape_refused(self):
        result = execute_tool("write", {"path": "../evil.txt", "content": "x"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertFalse((self.ws.parent / "evil.txt").exists())

    def test_overwrite_keeps_backup(self):
        backups = self.ws.parent / "backups"
        ctx = ToolContext(workspace=self.ws, backups_dir=backups)
        (self.ws / "a.txt").write_text("original\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt", ctx).ok)
        result = execute_tool("write", {"path": "a.txt", "content": "v2\n"}, ctx)
        self.assertTrue(result.ok, result.error)
        backup = backups / "a.txt"
        self.assertTrue(backup.is_file())
        self.assertEqual(backup.read_text(encoding="utf-8"), "original\n")
        self.assertEqual(result.to_event()["backup"], str(backup))


class TestEditTool(WorkspaceCase):
    def test_unique_edit_ok(self):
        (self.ws / "a.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        result = execute_tool("edit", {"path": "a.txt", "old": "beta", "new": "BETA"}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertIn("replaced 1", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "alpha\nBETA\ngamma\n")

    def test_edit_without_read_refused(self):
        (self.ws / "a.txt").write_text("alpha\n", encoding="utf-8")
        result = execute_tool("edit", {"path": "a.txt", "old": "alpha", "new": "omega"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("read the file first", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "alpha\n")

    def test_edit_after_external_change_refused(self):
        (self.ws / "a.txt").write_text("alpha\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        time.sleep(0.02)
        (self.ws / "a.txt").write_text("someone else was here, longer\n", encoding="utf-8")
        result = execute_tool("edit", {"path": "a.txt", "old": "longer", "new": "mine"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("changed since", result.output)

    def test_edit_absent_old_refused_with_zero_count(self):
        (self.ws / "a.txt").write_text("alpha\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        result = execute_tool("edit", {"path": "a.txt", "old": "missing", "new": "x"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("0 times", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "alpha\n")

    def test_edit_ambiguous_refused_with_count(self):
        (self.ws / "a.txt").write_text("same\nsame\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        result = execute_tool("edit", {"path": "a.txt", "old": "same", "new": "diff"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("2 times", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "same\nsame\n")

    def test_edit_replace_all_ok(self):
        (self.ws / "a.txt").write_text("same\nsame\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        result = execute_tool(
            "edit", {"path": "a.txt", "old": "same", "new": "diff", "replace_all": True}, self.ctx
        )
        self.assertTrue(result.ok, result.error)
        self.assertIn("replaced 2", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "diff\ndiff\n")

    def test_chained_edits_without_reread_ok(self):
        (self.ws / "a.txt").write_text("one two three\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        first = execute_tool("edit", {"path": "a.txt", "old": "one", "new": "1"}, self.ctx)
        self.assertTrue(first.ok, first.error)
        second = execute_tool("edit", {"path": "a.txt", "old": "three", "new": "3"}, self.ctx)
        self.assertTrue(second.ok, second.error)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "1 two 3\n")

    def test_edit_keeps_backup(self):
        backups = self.ws.parent / "backups"
        ctx = ToolContext(workspace=self.ws, backups_dir=backups)
        (self.ws / "a.txt").write_text("before\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt", ctx).ok)
        result = execute_tool("edit", {"path": "a.txt", "old": "before", "new": "after"}, ctx)
        self.assertTrue(result.ok, result.error)
        self.assertEqual((backups / "a.txt").read_text(encoding="utf-8"), "before\n")
        self.assertEqual(result.to_event()["backup"], str(backups / "a.txt"))

    def test_edit_missing_file_refused(self):
        result = execute_tool("edit", {"path": "nope.txt", "old": "x", "new": "y"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("not found", result.output)

    def test_edit_empty_old_refused(self):
        (self.ws / "a.txt").write_text("alpha\n", encoding="utf-8")
        self.assertTrue(self.read("a.txt").ok)
        result = execute_tool("edit", {"path": "a.txt", "old": "", "new": "x"}, self.ctx)
        self.assertFalse(result.ok)

    def test_edit_escape_refused(self):
        result = execute_tool("edit", {"path": "../outside.txt", "old": "x", "new": "y"}, self.ctx)
        self.assertFalse(result.ok)


class TestGlobTool(WorkspaceCase):
    def setUp(self):
        super().setUp()
        (self.ws / "a").mkdir()
        (self.ws / "a/b.py").write_text("x", encoding="utf-8")
        (self.ws / "a/c.txt").write_text("x", encoding="utf-8")
        (self.ws / "top.py").write_text("x", encoding="utf-8")
        (self.ws / ".git").mkdir()
        (self.ws / ".git/skip.py").write_text("x", encoding="utf-8")
        (self.ws / "node_modules").mkdir()
        (self.ws / "node_modules/skip.py").write_text("x", encoding="utf-8")

    def test_glob_basename_pattern(self):
        result = execute_tool("glob", {"pattern": "*.py"}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.output.splitlines(), ["a/b.py", "top.py"])

    def test_glob_path_pattern(self):
        result = execute_tool("glob", {"pattern": "a/*.txt"}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.output.splitlines(), ["a/c.txt"])

    def test_glob_cap_truncates(self):
        many = self.ws / "many"
        many.mkdir()
        for i in range(250):
            (many / f"f{i:03d}.py").write_text("x", encoding="utf-8")
        result = execute_tool("glob", {"pattern": "*.py"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.output.splitlines()), 200)

    def test_glob_symlink_escape_excluded(self):
        outside = self.ws.parent / "evil.py"
        outside.write_text("evil", encoding="utf-8")
        self.addCleanup(outside.unlink, missing_ok=True)
        (self.ws / "link.py").symlink_to(outside)
        result = execute_tool("glob", {"pattern": "*.py"}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertNotIn("link.py", result.output.splitlines())

    def test_glob_missing_pattern_refused(self):
        result = execute_tool("glob", {}, self.ctx)
        self.assertFalse(result.ok)


class TestGrepTool(WorkspaceCase):
    def setUp(self):
        super().setUp()
        (self.ws / "a.py").write_text("nothing\na needle here\nlast\n", encoding="utf-8")
        (self.ws / "b.txt").write_text("needle in text\n", encoding="utf-8")

    def test_grep_substring(self):
        result = execute_tool("grep", {"pattern": "needle"}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertIn("a.py:2:a needle here", result.output)
        self.assertIn("b.txt:1:needle in text", result.output)

    def test_grep_regex(self):
        result = execute_tool("grep", {"pattern": "need.e", "regex": True}, self.ctx)
        self.assertTrue(result.ok, result.error)
        self.assertIn("needle", result.output)

    def test_grep_invalid_regex_refused(self):
        result = execute_tool("grep", {"pattern": "[unclosed", "regex": True}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("invalid regex", result.output.lower())

    def test_grep_cap_100_hits(self):
        (self.ws / "many.py").write_text("\n".join("hit" for _ in range(150)), encoding="utf-8")
        result = execute_tool("grep", {"pattern": "hit", "path": "many.py"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.output.splitlines()), 100)

    def test_grep_no_matches_ok_empty(self):
        result = execute_tool("grep", {"pattern": "absent-string"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual(result.output, "")

    def test_grep_escape_refused(self):
        result = execute_tool("grep", {"pattern": "x", "path": "../outside.txt"}, self.ctx)
        self.assertFalse(result.ok)

    def test_grep_missing_pattern_refused(self):
        result = execute_tool("grep", {}, self.ctx)
        self.assertFalse(result.ok)


if __name__ == "__main__":
    unittest.main()
