"""One-shot CLI against the fake gateway: create hello.py and run it (M1 gate)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from lean import cli
from lean.session import load_session

try:
    from tests.fake_gateway import FakeGateway, hello_script
except ImportError:  # pragma: no cover - direct unittest discovery fallback
    from fake_gateway import FakeGateway, hello_script  # type: ignore


class TestOneShot(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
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

    def _run(self, gateway, extra_args):
        os.environ["LEAN_BASE_URL"] = gateway.base_url
        os.environ["LEAN_API_KEY"] = "test-key"
        os.environ["LEAN_MODEL"] = "uncensored-auto"
        session_file = self.ws / "session.jsonl"
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(
                ["--one-shot", "create hello.py and run it", "--session-file", str(session_file)]
                + extra_args
            )
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        return rc, events, err.getvalue(), session_file

    def test_create_and_run_completes(self):
        with FakeGateway(hello_script(), api_key="test-key") as gateway:
            rc, events, _err, session_file = self._run(gateway, ["--approve-all"])
        self.assertEqual(rc, 0)
        self.assertTrue((self.ws / "hello.py").is_file())
        self.assertIn('print("hello from lean")', (self.ws / "hello.py").read_text(encoding="utf-8"))
        self.assertEqual(
            [e["type"] for e in events],
            [
                "session.meta", "user", "probe", "assistant", "tool_start", "tool_result",
                "assistant", "tool_start", "tool_result", "assistant",
            ],
        )
        probe = events[2]
        self.assertEqual(probe["protocol"], "text")  # fake gateway is text-only: probe falls back
        runs = [e for e in events if e["type"] == "tool_result"]
        self.assertEqual(runs[0]["exit"], 0)
        self.assertIn("hello from lean", runs[1]["output"])
        self.assertEqual(load_session(session_file), events)

    def test_replays_identically(self):
        sequences = []
        for label in ("a", "b"):
            ws2 = Path(self._tmp.name) / f"ws-{label}"
            ws2.mkdir()
            os.chdir(ws2)
            with FakeGateway(hello_script(), api_key="test-key") as gateway:
                _rc, events, _err, _sf = self._run(gateway, ["--approve-all"])
            sequences.append(
                [
                    (e["type"], (e.get("tool_call") or {}).get("name"), (e.get("tool_call") or {}).get("args", {}).get("command"))
                    for e in events
                ]
            )
        self.assertEqual(sequences[0], sequences[1])

    def test_bash_denied_without_approve_all(self):
        with FakeGateway(hello_script(), api_key="test-key") as gateway:
            rc, events, _err, _sf = self._run(gateway, [])
        self.assertEqual(rc, 0)
        self.assertFalse((self.ws / "hello.py").exists())
        results = [e for e in events if e["type"] == "tool_result"]
        self.assertTrue(all(not r["ok"] for r in results))
        self.assertIn("permission denied", results[0].get("error", "").lower())

    def test_gateway_401_surfaces(self):
        with FakeGateway(hello_script(), api_key="right-key") as gateway:
            rc, events, err, _sf = self._run(gateway, ["--approve-all"])
        self.assertEqual(rc, 1)
        combined = err + " ".join(e.get("error", "") for e in events)
        self.assertIn("401", combined)
        self.assertIn("LEAN_API_KEY", combined)


if __name__ == "__main__":
    unittest.main()
