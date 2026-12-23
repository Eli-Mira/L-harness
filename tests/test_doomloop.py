"""Doom-loop counter (3 identical calls stop) + ambiguous edit through the loop."""

import tempfile
import unittest
from pathlib import Path

from lean.loop import ModelReply, Outcome, run_loop
from lean.tools import ToolContext


def tool_reply(name, args):
    import json

    return ModelReply("```tool\n" + json.dumps({"name": name, "args": args}) + "\n```")


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else ModelReply("done")
        return reply


class LoopCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.ctx = ToolContext(workspace=self.ws, approve_all=True)
        self.messages = [{"role": "user", "content": "go"}]

    def tearDown(self):
        self._tmp.cleanup()


class TestDoomLoop(LoopCase):
    def test_repeated_failing_bash_stops_at_three(self):
        failing = tool_reply("bash", {"command": "echo tick >> count.txt; exit 1"})
        model = ScriptedModel([failing] * 10)
        result = run_loop(self.messages, model, self.ctx, max_turns=10)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNotNone(result.error)
        self.assertIn("doom", result.error.lower())
        self.assertEqual(model.calls, 3)  # stopped when the 3rd identical call arrived
        # The 3rd identical call was NOT executed: only 2 side effects landed.
        self.assertEqual((self.ws / "count.txt").read_text(encoding="utf-8").splitlines(), ["tick", "tick"])
        self.assertTrue(any(e["type"] == "error" and "doom" in e["error"].lower() for e in result.events))

    def test_alternating_calls_do_not_trip(self):
        replies = [
            tool_reply("bash", {"command": "echo a >> log.txt"}),
            tool_reply("bash", {"command": "echo b >> log.txt"}),
            tool_reply("bash", {"command": "echo a >> log.txt"}),
            tool_reply("bash", {"command": "echo b >> log.txt"}),
            ModelReply("all done"),
        ]
        model = ScriptedModel(replies)
        result = run_loop(self.messages, model, self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual(len((self.ws / "log.txt").read_text(encoding="utf-8").splitlines()), 4)

    def test_doom_limit_configurable(self):
        same = tool_reply("bash", {"command": "echo tick >> count.txt"})
        model = ScriptedModel([same] * 10)
        result = run_loop(self.messages, model, self.ctx, max_turns=10, doom_limit=2)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIn("doom", (result.error or "").lower())
        self.assertEqual(model.calls, 2)
        self.assertEqual(len((self.ws / "count.txt").read_text(encoding="utf-8").splitlines()), 1)


class TestAmbiguousEditThroughLoop(LoopCase):
    def test_ambiguous_edit_refused_with_count_and_loop_continues(self):
        (self.ws / "a.txt").write_text("same\nsame\n", encoding="utf-8")
        replies = [
            tool_reply("read", {"path": "a.txt"}),
            tool_reply("edit", {"path": "a.txt", "old": "same", "new": "diff"}),
            ModelReply("The edit was ambiguous; stopping here."),
        ]
        model = ScriptedModel(replies)
        result = run_loop(self.messages, model, self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "same\nsame\n")
        edit_results = [e for e in result.events if e["type"] == "tool_result" and e["name"] == "edit"]
        self.assertEqual(len(edit_results), 1)
        self.assertFalse(edit_results[0]["ok"])
        self.assertIn("2 times", edit_results[0]["output"] + edit_results[0]["error"])


if __name__ == "__main__":
    unittest.main()
