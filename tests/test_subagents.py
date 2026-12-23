"""Subagents: task tool spawns a restricted child loop (M8)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from lean import cli
from lean.loop import ModelReply, Outcome, run_loop
from lean.session import load_session
from lean.tools import ToolContext

try:
    from tests.fake_gateway import FakeGateway
except ImportError:  # pragma: no cover
    from fake_gateway import FakeGateway  # type: ignore


def tool_reply(name, args, prose="working"):
    return ModelReply(f"{prose}\n```tool\n{json.dumps({'name': name, 'args': args})}\n```")


class QueueModel:
    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = 0
        self.seen = []

    def __call__(self, messages):
        self.calls += 1
        self.seen.append(list(messages))
        return self.steps.pop(0) if self.steps else ModelReply("done")


class SubagentCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.ctx = ToolContext(workspace=self.ws, approve_all=True)

    def tearDown(self):
        self._tmp.cleanup()

    def parent_messages(self, extra=""):
        msgs = [{"role": "user", "content": "parent task"}]
        if extra:
            msgs.append({"role": "user", "content": extra})
        return msgs


class TestSubagentLoop(SubagentCase):
    def test_child_completes_scripted_task(self):
        model = QueueModel([
            tool_reply("task", {"task": "create log.txt with one line"}),
            tool_reply("bash", {"command": "echo child >> log.txt"}),
            ModelReply("child created log"),
            ModelReply("parent summary"),
        ])
        result = run_loop(self.parent_messages(), model, self.ctx, max_turns=10)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual(model.calls, 4)  # parent, child x2, parent
        self.assertEqual((self.ws / "log.txt").read_text(encoding="utf-8"), "child\n")
        observations = [m["content"] for m in result.messages if m["role"] == "user"]
        self.assertTrue(any("child created log" in o for o in observations))
        subagent_events = [e for e in result.events if e["type"] == "subagent"]
        self.assertEqual(len(subagent_events), 1)
        self.assertEqual(subagent_events[0]["task"], "create log.txt with one line")
        self.assertEqual(subagent_events[0]["outcome"], "stop")
        self.assertTrue(subagent_events[0]["events"])
        self.assertEqual(result.messages[-1]["content"], "parent summary")

    def test_child_cannot_see_parent_history(self):
        parent_model = QueueModel([
            tool_reply("task", {"task": "say hi"}),
            ModelReply("parent done"),
        ])
        child_model = QueueModel([ModelReply("child ok")])
        history = [
            {"role": "user", "content": "PARENT-SECRET-MARKER"},
            {"role": "user", "content": "parent task"},
        ]
        result = run_loop(history, parent_model, self.ctx, subagent_model_fn=child_model)
        self.assertEqual(result.outcome, Outcome.STOP)
        seen = child_model.seen[0]
        self.assertEqual(len(seen), 2)  # sub-prompt system + task user only
        self.assertIn("subagent", seen[0]["content"])
        self.assertEqual(seen[1]["content"], "say hi")
        joined = "\n".join(m["content"] for m in seen)
        self.assertNotIn("PARENT-SECRET-MARKER", joined)

    def test_depth_limit_enforced(self):
        parent_model = QueueModel([
            tool_reply("task", {"task": "outer"}),
            ModelReply("parent done"),
        ])
        child_model = QueueModel([
            tool_reply("task", {"task": "spawn again"}),
            ModelReply("nested refused, finishing"),
        ])
        result = run_loop(
            self.parent_messages(), parent_model, self.ctx,
            subagent_model_fn=child_model,
        )
        self.assertEqual(result.outcome, Outcome.STOP)
        subagent_events = [e for e in result.events if e["type"] == "subagent"]
        self.assertEqual(len(subagent_events), 1)  # exactly one generation spawned
        child_events = subagent_events[0]["events"]
        task_results = [e for e in child_events if e["type"] == "tool_result" and e["name"] == "task"]
        self.assertEqual(len(task_results), 1)
        self.assertFalse(task_results[0]["ok"])
        self.assertIn("depth", task_results[0]["output"] + (task_results[0]["error"] or ""))
        observations = [m["content"] for m in result.messages if m["role"] == "user"]
        self.assertTrue(any("nested refused" in o for o in observations))

    def test_approval_denial_propagates_to_child(self):
        deny_ctx = ToolContext(workspace=self.ws, approver=lambda n, a: False)
        model = QueueModel([
            tool_reply("task", {"task": "append to log"}),
            tool_reply("bash", {"command": "echo x >> log.txt"}),
            ModelReply("bash was denied"),
            ModelReply("parent done"),
        ])
        result = run_loop(self.parent_messages(), model, deny_ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertFalse((self.ws / "log.txt").exists())
        subagent_events = [e for e in result.events if e["type"] == "subagent"]
        self.assertEqual(len(subagent_events), 1)
        self.assertIn("permission denied", json.dumps(subagent_events[0]["events"]).lower())
        observations = [m["content"] for m in result.messages if m["role"] == "user"]
        self.assertTrue(any("bash was denied" in o for o in observations))

    def test_child_max_turns_bounded(self):
        parent_model = QueueModel([
            tool_reply("task", {"task": "loop forever"}),
            ModelReply("parent done"),
        ])
        child_model = QueueModel([
            tool_reply("bash", {"command": "echo a >> log.txt"}),
            tool_reply("bash", {"command": "echo b >> log.txt"}),
            tool_reply("bash", {"command": "echo c >> log.txt"}),
        ])
        result = run_loop(
            self.parent_messages(), parent_model, self.ctx,
            subagent_model_fn=child_model, subagent_max_turns=2,
        )
        self.assertEqual(result.outcome, Outcome.STOP)
        subagent_events = [e for e in result.events if e["type"] == "subagent"]
        self.assertEqual(subagent_events[0]["turns"], 2)
        task_results = [e for e in result.events if e["type"] == "tool_result" and e["name"] == "task"]
        self.assertFalse(task_results[0]["ok"])

    def test_missing_task_text_refused(self):
        model = QueueModel([
            tool_reply("task", {}),
            ModelReply("parent done"),
        ])
        result = run_loop(self.parent_messages(), model, self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        task_results = [e for e in result.events if e["type"] == "tool_result" and e["name"] == "task"]
        self.assertFalse(task_results[0]["ok"])
        self.assertIn("task requires", task_results[0]["output"])

    def test_optional_child_session_file(self):
        model = QueueModel([
            tool_reply("task", {"task": "quick job"}),
            ModelReply("child finished"),
            ModelReply("parent done"),
        ])
        result = run_loop(
            self.parent_messages(), model, self.ctx, subagent_session_dir=self.ws / "subs"
        )
        self.assertEqual(result.outcome, Outcome.STOP)
        files = sorted((self.ws / "subs").glob("*.jsonl"))
        self.assertEqual(len(files), 1)
        events = load_session(files[0])
        self.assertTrue(any(e["type"] == "assistant" for e in events))
        subagent_events = [e for e in result.events if e["type"] == "subagent"]
        self.assertEqual(subagent_events[0]["session_file"], str(files[0]))


class TestSubagentCliFakeGateway(unittest.TestCase):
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

    def test_one_shot_task_tool_against_fake_gateway(self):
        script = [
            '```tool\n{"name":"task","args":{"task":"create greeting.txt with a greeting"}}\n```',
            '```tool\n{"name":"write","args":{"path":"greeting.txt","content":"hello from child\\n"}}\n```',
            "created greeting.txt",
            "all done",
        ]
        session_file = self.ws / "session.jsonl"
        with FakeGateway(script, api_key="test-key") as gw:
            os.environ["LEAN_BASE_URL"] = gw.base_url
            os.environ["LEAN_API_KEY"] = "test-key"
            os.environ["LEAN_MODEL"] = "uncensored-auto"
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = cli.main([
                    "--one-shot", "delegate the greeting file", "--approve-all",
                    "--session-file", str(session_file),
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(
            (self.ws / "greeting.txt").read_text(encoding="utf-8"), "hello from child\n"
        )
        events = load_session(session_file)
        self.assertTrue(any(e["type"] == "subagent" for e in events))


if __name__ == "__main__":
    unittest.main()
