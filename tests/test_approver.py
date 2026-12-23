"""Interactive E/D/A approver: every branch + CLI --ask wiring (shell-gpt style)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from lean import cli
from lean.tools import InteractiveApprover, ToolContext, execute_tool

try:
    from tests.fake_gateway import FakeGateway, hello_script
except ImportError:  # pragma: no cover
    from fake_gateway import FakeGateway, hello_script  # type: ignore


class FakeInput:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0
        self.prompts = []

    def __call__(self, prompt=""):
        self.calls += 1
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


class TestInteractiveApprover(unittest.TestCase):
    def _approver(self, answers):
        out = []
        fake_in = FakeInput(answers)
        approver = InteractiveApprover(input_fn=fake_in, output_fn=out.append)
        return approver, fake_in, out

    def test_execute_once(self):
        approver, fake_in, _out = self._approver(["e"])
        self.assertTrue(approver("bash", {"command": "ls -la"}))
        self.assertEqual(fake_in.calls, 1)
        self.assertIn("ls -la", fake_in.prompts[0])
        self.assertIn("[E]", fake_in.prompts[0])

    def test_deny(self):
        approver, fake_in, _out = self._approver(["d"])
        self.assertFalse(approver("bash", {"command": "rm -rf build"}))
        self.assertEqual(fake_in.calls, 1)

    def test_always_allow_for_session(self):
        approver, fake_in, _out = self._approver(["a"])
        self.assertTrue(approver("bash", {"command": "ls"}))
        self.assertTrue(approver("bash", {"command": "pwd"}))
        self.assertEqual(fake_in.calls, 1)
        self.assertTrue(approver.always_allowed)

    def test_invalid_then_execute_reprompts(self):
        approver, fake_in, out = self._approver(["what", "E"])
        self.assertTrue(approver("bash", {"command": "ls"}))
        self.assertEqual(fake_in.calls, 2)
        self.assertTrue(any("E, D or A" in line for line in out))

    def test_eof_denies(self):
        approver, _fake_in, _out = self._approver([])
        self.assertFalse(approver("bash", {"command": "ls"}))

    def test_wired_into_tool_context_deny_blocks_side_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            approver, _in, _out = self._approver(["d"])
            ctx = ToolContext(workspace=ws, approver=approver)
            result = execute_tool("bash", {"command": "touch marker.txt"}, ctx)
            self.assertFalse(result.ok)
            self.assertFalse((ws / "marker.txt").exists())

    def test_wired_into_tool_context_always(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            approver, fake_in, _out = self._approver(["A"])
            ctx = ToolContext(workspace=ws, approver=approver)
            self.assertTrue(execute_tool("bash", {"command": "echo one"}, ctx).ok)
            self.assertTrue(execute_tool("bash", {"command": "echo two"}, ctx).ok)
            self.assertEqual(fake_in.calls, 1)


class TestCliAskWiring(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self._old_cwd = Path.cwd()
        self._old_env = {k: os.environ.get(k) for k in ("LEAN_BASE_URL", "LEAN_API_KEY", "LEAN_MODEL")}
        os.chdir(self.ws)

    def tearDown(self):
        os.chdir(self._old_cwd)
        for key, value in self._old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmp.cleanup()

    def test_ask_always_allows_bash_session(self):
        fake_in = FakeInput(["a"])
        with FakeGateway(hello_script(), api_key="test-key") as gateway:
            os.environ["LEAN_BASE_URL"] = gateway.base_url
            os.environ["LEAN_API_KEY"] = "test-key"
            os.environ["LEAN_MODEL"] = "uncensored-auto"
            out, err = io.StringIO(), io.StringIO()
            with mock.patch("builtins.input", fake_in):
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cli.main(["--one-shot", "create hello.py and run it", "--ask"])
        self.assertEqual(rc, 0)
        self.assertTrue((self.ws / "hello.py").is_file())
        self.assertEqual(fake_in.calls, 1)  # 'A' covered both bash calls
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        self.assertEqual(events[0]["type"], "session.meta")


if __name__ == "__main__":
    unittest.main()
