"""Loop-level compaction: 100-turn exit test, context-error retry, --compact (M4)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from lean import cli
from lean.context import estimate_messages_tokens
from lean.loop import ContextLengthExceeded, ModelReply, Outcome, run_loop
from lean.tools import ToolContext

try:
    from tests.fake_gateway import FakeGateway, hello_script
except ImportError:  # pragma: no cover
    from fake_gateway import FakeGateway, hello_script  # type: ignore

SYSTEM = {"role": "system", "content": "sys"}
GOAL = {"role": "user", "content": "Fix parser in src/parse.py; tests failing in tests/test_parse.py"}


def tool_turn(i, out_len=400):
    args = {"command": f"echo step{i}"}
    assistant = {
        "role": "assistant",
        "content": f"step {i}\n```tool\n{json.dumps({'name': 'bash', 'args': args})}\n```",
    }
    observation = {"role": "user", "content": f"[bash exit 0]\nstep{i} output\n" + ("y" * out_len)}
    return [assistant, observation]


def big_history(n_turns=100):
    msgs = [SYSTEM, GOAL]
    for i in range(n_turns):
        msgs.extend(tool_turn(i))
    return msgs


SUMMARY = (
    "Goal: fix parser in src/parse.py\n"
    "Files: src/parse.py, tests/test_parse.py\n"
    "Decisions: keep event format\n"
    "Next: rerun failing tests and fix remaining failure"
)


class QueueModel:
    """Steps are ModelReply instances or the string 'ctx' (raise context error)."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = 0
        self.seen = []

    def __call__(self, messages):
        self.calls += 1
        self.seen.append(list(messages))
        step = self.steps.pop(0) if self.steps else ModelReply("done")
        if step == "ctx":
            raise ContextLengthExceeded("maximum context length exceeded")
        return step


class LoopCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.ctx = ToolContext(workspace=self.ws, approve_all=True)

    def tearDown(self):
        self._tmp.cleanup()


class TestHundredTurnCompaction(LoopCase):
    def test_100_turn_session_compacts_and_loop_continues(self):
        history = big_history(100)
        before = estimate_messages_tokens(history)
        model = QueueModel([ModelReply(SUMMARY), ModelReply("Parser fixed and tests pass.")])
        result = run_loop(history, model, self.ctx, window=4000, max_turns=5)

        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual(model.calls, 2)  # 1 summary call + 1 continuation call

        compact_events = [e for e in result.events if e["type"] == "compact"]
        self.assertEqual(len(compact_events), 1)
        event = compact_events[0]
        self.assertEqual(event["action"], "summarize")
        self.assertIn("src/parse.py", event["summary"])
        self.assertIn("Next:", event["summary"])
        self.assertGreater(event["tokens_before"], 10000)
        self.assertGreater(event["tokens_before"], event["tokens_after"])
        self.assertLessEqual(event["tokens_after"], 4000)

        # Goal preserved verbatim, summary present, recent tail kept, loop finished.
        self.assertEqual(result.messages[0], SYSTEM)
        self.assertEqual(result.messages[1], GOAL)
        joined = "\n".join(m["content"] for m in result.messages)
        self.assertIn("[summary of earlier turns]", joined)
        self.assertIn("src/parse.py", joined)
        self.assertLessEqual(len(result.messages), 10)
        self.assertEqual(result.messages[-1]["content"], "Parser fixed and tests pass.")
        self.assertGreater(before, event["tokens_before"] - 1)  # sanity: measured same history


class TestContextErrorRetry(LoopCase):
    def _history(self, pairs=3):
        msgs = [GOAL]
        for i in range(pairs):
            msgs.extend(tool_turn(i, out_len=20))
        return msgs

    def test_gateway_context_error_summarizes_and_retries_once(self):
        model = QueueModel(["ctx", ModelReply(SUMMARY), ModelReply("recovered and done")])
        result = run_loop(self._history(4), model, self.ctx, max_turns=5)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual(model.calls, 3)  # fail + summarize + retry
        compact_events = [e for e in result.events if e["type"] == "compact"]
        self.assertEqual(len(compact_events), 1)
        self.assertEqual(compact_events[0]["action"], "summarize")
        self.assertIn("src/parse.py", compact_events[0]["summary"])

    def test_summary_also_failing_with_context_stays_compact_no_loop(self):
        model = QueueModel(["ctx", "ctx", ModelReply("never reached")])
        result = run_loop(self._history(4), model, self.ctx, max_turns=5)
        self.assertEqual(result.outcome, Outcome.COMPACT)
        self.assertEqual(model.calls, 2)  # initial + one guarded summary attempt

    def test_compact_first_forces_summarize(self):
        model = QueueModel([ModelReply(SUMMARY), ModelReply("done after summary")])
        result = run_loop(self._history(4), model, self.ctx, max_turns=5, compact_first=True)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertEqual(model.calls, 2)
        compact_events = [e for e in result.events if e["type"] == "compact"]
        self.assertEqual([e["action"] for e in compact_events], ["summarize"])


class TestCliCompactFlag(unittest.TestCase):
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

    def test_one_shot_compact_flag_completes_task(self):
        with FakeGateway(hello_script(), api_key="test-key") as gw:
            os.environ["LEAN_BASE_URL"] = gw.base_url
            os.environ["LEAN_API_KEY"] = "test-key"
            os.environ["LEAN_MODEL"] = "uncensored-auto"
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = cli.main(
                    ["--one-shot", "create hello.py and run it", "--approve-all", "--compact"]
                )
        self.assertEqual(rc, 0)
        self.assertTrue((self.ws / "hello.py").is_file())


if __name__ == "__main__":
    unittest.main()
