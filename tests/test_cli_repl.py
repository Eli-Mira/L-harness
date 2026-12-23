"""CLI smoke: `L` with no flags opens the REPL; slash commands run headless."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from lean import cli

try:
    from tests.fake_gateway import FakeGateway
except ImportError:  # pragma: no cover
    from fake_gateway import FakeGateway  # type: ignore


class FakeInput:
    def __init__(self, lines):
        self.lines = list(lines)
        self.prompts = []

    def __call__(self, prompt=""):
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


class TestCliReplSmoke(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
        self._old_cwd = Path.cwd()
        self._env_keys = ("LEAN_BASE_URL", "LEAN_API_KEY", "LEAN_MODEL", "XDG_DATA_HOME", "XDG_CONFIG_HOME")
        self._old_env = {k: os.environ.get(k) for k in self._env_keys}
        os.chdir(self.ws)
        os.environ["XDG_DATA_HOME"] = str(Path(self._tmp.name) / "data")
        os.environ["XDG_CONFIG_HOME"] = str(Path(self._tmp.name) / "config")

    def tearDown(self):
        os.chdir(self._old_cwd)
        for key, value in self._old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmp.cleanup()

    def test_slash_commands_run_noninteractively(self):
        fake_in = FakeInput([
            "/help", "/models", "/tokens", "/model", "/compact",
            "/undo-last-edit", "/bogus", "/exit",
        ])
        with FakeGateway([], api_key="test-key") as gw:
            os.environ["LEAN_BASE_URL"] = gw.base_url
            os.environ["LEAN_API_KEY"] = "test-key"
            os.environ["LEAN_MODEL"] = "uncensored-auto"
            out, err = io.StringIO(), io.StringIO()
            with mock.patch("builtins.input", fake_in):
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cli.main([])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("/compact", text)  # /help output
        self.assertIn("uncensored-auto", text)  # /models against fake gateway
        self.assertIn("tokens:", text)  # /tokens
        self.assertIn("model:", text)  # /model with no arg
        self.assertIn("nothing to compact", text)  # /compact on fresh history: clean no-op
        self.assertIn("nothing to undo", text)  # /undo-last-edit with no backups
        self.assertIn("unknown command", text.lower())


if __name__ == "__main__":
    unittest.main()
