"""Review hardening: bash env filtering, stream deadline, max turns, single repair."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lean import cli
from lean.gateway import GatewayError, _parse_sse
from lean.loop import ModelReply, run_loop
from lean.tools import ToolContext, execute_tool, filtered_env

try:
    from lean.loop import repair_history as _loop_repair  # noqa: F401  (patch target sanity)
except ImportError:  # pragma: no cover
    _loop_repair = None


class TestBashEnvFiltering(unittest.TestCase):
    def test_filtered_env_allowlist_and_denylist(self):
        source = {
            "PATH": "/usr/bin",
            "HOME": "/home/tester",
            "LEAN_BASE_URL": "http://127.0.0.1:8791/v1",
            "LEAN_MODEL": "uncensored-auto",
            "LEAN_API_KEY": "gateway-secret",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "MY_TOKEN_VALUE": "tok",
            "CUSTOM_PASSWORD": "pw",
            "RANDOM_THING": "not-allowlisted",
        }
        out = filtered_env(source)
        self.assertEqual(out["PATH"], "/usr/bin")
        self.assertEqual(out["LEAN_BASE_URL"], "http://127.0.0.1:8791/v1")
        self.assertEqual(out["LEAN_MODEL"], "uncensored-auto")
        for dropped in ("LEAN_API_KEY", "AWS_SECRET_ACCESS_KEY", "MY_TOKEN_VALUE", "CUSTOM_PASSWORD", "RANDOM_THING"):
            self.assertNotIn(dropped, out)

    def test_bash_cannot_read_secret_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ToolContext(workspace=Path(tmp), approve_all=True)
            env = {
                "MY_SECRET_TOKEN": "shh-token",
                "SOME_API_KEY": "shh-key",
                "LEAN_API_KEY": "shh-gateway",
                "LEAN_BASE_URL": "http://local.example/v1",
            }
            command = (
                "python3 -c \"import os; "
                "print('TOK:' + os.environ.get('MY_SECRET_TOKEN','ABSENT')); "
                "print('KEY:' + os.environ.get('SOME_API_KEY','ABSENT')); "
                "print('GW:' + os.environ.get('LEAN_API_KEY','ABSENT')); "
                "print('URL:' + os.environ.get('LEAN_BASE_URL','ABSENT')); "
                "print('PATHOK:' + str('PATH' in os.environ))\""
            )
            with mock.patch.dict(os.environ, env):
                result = execute_tool("bash", {"command": command}, ctx)
            self.assertTrue(result.ok, result.error)
            self.assertIn("TOK:ABSENT", result.output)
            self.assertIn("KEY:ABSENT", result.output)
            self.assertIn("GW:ABSENT", result.output)
            self.assertIn("URL:http://local.example/v1", result.output)
            self.assertIn("PATHOK:True", result.output)
            for secret in ("shh-token", "shh-key", "shh-gateway"):
                self.assertNotIn(secret, result.output)


class _FakeStream:
    def __init__(self, lines):
        self._lines = lines

    def __iter__(self):
        return iter(self._lines)


class TestStreamDeadline(unittest.TestCase):
    LINES = [
        b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n',
        b"data: [DONE]\n",
    ]

    def test_deadline_aborts_trickling_stream(self):
        ticks = iter([0.0, 0.0, 1000.0])
        with self.assertRaises(GatewayError) as cm:
            _parse_sse(_FakeStream(self.LINES), deadline_seconds=300, clock=lambda: next(ticks))
        self.assertIn("deadline", str(cm.exception).lower())

    def test_stream_completing_under_deadline_parses(self):
        ticks = iter([0.0, 1.0, 2.0])
        reply, _acc = _parse_sse(_FakeStream(self.LINES), deadline_seconds=300, clock=lambda: next(ticks))
        self.assertEqual(reply.text, "hi")


class TestMaxTurnsDefault(unittest.TestCase):
    def test_cli_default_max_turns_is_40(self):
        self.assertEqual(cli.build_parser().get_default("max_turns"), 40)


class TestRepairOncePerTurn(unittest.TestCase):
    def test_repair_runs_once_per_loop_turn_not_per_layer(self):
        import lean.loop as loop_module

        real_repair = loop_module.repair_history
        calls = []

        def counting(messages):
            calls.append(1)
            return real_repair(messages)

        replies = [
            ModelReply('```tool\n{"name":"bash","args":{"command":"echo hi"}}\n```'),
            ModelReply("done"),
        ]

        def model(messages):
            return replies.pop(0)

        history = [
            {"role": "user", "content": "task"},
            {"role": "user", "content": "[bash exit 0]\norphan output"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ToolContext(workspace=Path(tmp), approve_all=True)
            with mock.patch.object(loop_module, "repair_history", counting):
                result = run_loop(history, model, ctx)
        self.assertEqual(result.outcome.value, "stop")
        self.assertEqual(len(calls), 2)  # exactly one repair pass per turn (2 turns)
        repair_events = [e for e in result.events if e["type"] == "repair"]
        self.assertEqual(len(repair_events), 1)


if __name__ == "__main__":
    unittest.main()
