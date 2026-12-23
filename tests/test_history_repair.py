"""History repair: orphan results dropped, missing results synthesized (M3)."""

import json
import tempfile
import unittest
from pathlib import Path

from lean.context import repair_history
from lean.loop import ModelReply, run_loop
from lean.tools import ToolContext


def assistant_tool(name="bash", args=None, prose="working"):
    block = json.dumps({"name": name, "args": args or {"command": "ls"}})
    return {"role": "assistant", "content": f"{prose}\n```tool\n{block}\n```"}


def observation(name="bash", output="file.py"):
    return {"role": "user", "content": f"[{name} exit 0]\n{output}"}


SYSTEM = {"role": "system", "content": "sys"}
TASK = {"role": "user", "content": "do the task"}


class TestRepairHistory(unittest.TestCase):
    def test_well_formed_unchanged(self):
        history = [SYSTEM, TASK, assistant_tool(), observation(), {"role": "assistant", "content": "done"}]
        repaired, repairs = repair_history(history)
        self.assertEqual(repaired, history)
        self.assertEqual(repairs, [])

    def test_orphan_result_dropped(self):
        history = [SYSTEM, TASK, observation()]
        repaired, repairs = repair_history(history)
        self.assertEqual(repaired, [SYSTEM, TASK])
        self.assertTrue(any("orphan" in r for r in repairs))

    def test_orphan_after_plain_assistant_dropped(self):
        history = [SYSTEM, TASK, {"role": "assistant", "content": "thinking aloud"}, observation()]
        repaired, repairs = repair_history(history)
        self.assertEqual([m["role"] for m in repaired], ["system", "user", "assistant"])
        self.assertTrue(any("orphan" in r for r in repairs))

    def test_missing_result_synthesized(self):
        history = [SYSTEM, TASK, assistant_tool()]
        repaired, repairs = repair_history(history)
        self.assertEqual(len(repaired), 4)
        self.assertEqual(repaired[-1]["role"], "user")
        self.assertIn("[bash failed]", repaired[-1]["content"])
        self.assertIn("history repaired", repaired[-1]["content"])
        self.assertTrue(any("missing" in r for r in repairs))

    def test_incomplete_fence_stripped(self):
        broken = {"role": "assistant", "content": 'Working on it\n```tool\n{"name":"bash","args":{"command":"l'}
        repaired, repairs = repair_history([SYSTEM, TASK, broken])
        content = repaired[-1]["content"]
        self.assertIn("Working on it", content)
        self.assertIn("incomplete", content)
        self.assertNotIn("```tool", content)
        self.assertTrue(any("incomplete" in r for r in repairs))

    def test_repair_is_idempotent(self):
        history = [
            SYSTEM,
            TASK,
            observation(),  # orphan
            {"role": "assistant", "content": 'plan\n```tool\n{"name":"bash","args":{"command":"l'},
            assistant_tool("read", {"path": "a.py"}),  # missing its result
        ]
        once, repairs1 = repair_history(history)
        twice, repairs2 = repair_history(once)
        self.assertTrue(repairs1)
        self.assertEqual(repairs2, [])
        self.assertEqual(twice, once)


class TestRepairInLoop(unittest.TestCase):
    def test_loop_repairs_before_send_and_logs_event(self):
        seen = []

        def model(messages):
            seen.append(list(messages))
            return ModelReply("clean done")

        with tempfile.TemporaryDirectory() as tmp:
            ctx = ToolContext(workspace=Path(tmp), approve_all=True)
            history = [TASK, observation()]  # orphan observation up front
            result = run_loop(history, model, ctx)
        self.assertEqual(len(seen[0]), 1)  # orphan never reached the model
        self.assertTrue(any(e["type"] == "repair" for e in result.events))


if __name__ == "__main__":
    unittest.main()
