"""Loop turn/driver tests with a scripted model function (no gateway)."""

import tempfile
import unittest
from pathlib import Path

from lean.loop import ModelReply, Outcome, run_loop, run_turn
from lean.tools import ToolContext

TOOL_ECHO = '```tool\n{"name":"bash","args":{"command":"echo hi"}}\n```'
MALFORMED = '```tool\n{"name": }\n```'


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else ModelReply("done")
        return reply if isinstance(reply, ModelReply) else ModelReply(str(reply))


class TestRunLoop(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.ctx = ToolContext(workspace=self.ws, approve_all=True)
        self.messages = [{"role": "user", "content": "say hi"}]

    def tearDown(self):
        self._tmp.cleanup()

    def test_tool_then_done(self):
        model = ScriptedModel([ModelReply(TOOL_ECHO), ModelReply("I said hi. Done.")])
        result = run_loop(self.messages, model, self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual([e["type"] for e in result.events], ["assistant", "tool_start", "tool_result", "assistant"])
        tool_result = next(e for e in result.events if e["type"] == "tool_result")
        self.assertIn("hi", tool_result["output"])
        observations = [m["content"] for m in result.messages if m["role"] == "user"]
        self.assertTrue(any("hi" in content for content in observations))

    def test_two_parse_errors_stop(self):
        model = ScriptedModel([ModelReply(MALFORMED), ModelReply(MALFORMED)])
        result = run_loop(self.messages, model, self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNotNone(result.error)
        self.assertIn("2 consecutive", result.error)

    def test_parse_error_then_recover(self):
        model = ScriptedModel([ModelReply(MALFORMED), ModelReply(TOOL_ECHO), ModelReply("ok done")])
        result = run_loop(self.messages, model, self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual(model.calls, 3)

    def test_truncated_reply_reprompts_via_run_turn(self):
        model = ScriptedModel([ModelReply('```tool\n{"name":"bash","args":{"command":"echo')])
        turn = run_turn(self.messages, model, self.ctx)
        self.assertEqual(turn.outcome, Outcome.CONTINUE)
        self.assertTrue(any(e["type"] == "error" for e in turn.events))
        correction = turn.messages_added[-1]["content"]
        self.assertIn("could not be used", correction)

    def test_compact_outcome_skips_model(self):
        model = ScriptedModel([ModelReply("never called")])
        big = [{"role": "user", "content": "word " * 100}]
        result = run_loop(big, model, self.ctx, window=16)
        self.assertEqual(result.outcome, Outcome.COMPACT)
        self.assertEqual(model.calls, 0)

    def test_max_turns_stops(self):
        model = ScriptedModel([ModelReply(TOOL_ECHO)] * 10)
        result = run_loop(self.messages, model, self.ctx, max_turns=2)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNotNone(result.error)
        self.assertIn("max", result.error.lower())


if __name__ == "__main__":
    unittest.main()
