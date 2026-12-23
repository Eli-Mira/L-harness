"""Todo tool: bounded replace-list state, session event, REPL /todos (M6)."""

import json
import tempfile
import unittest
from pathlib import Path

from lean.config import Config
from lean.gateway import ProbeCache, ProbeResult
from lean.loop import ModelReply
from lean.repl import run_repl
from lean.session import load_session
from lean.tools import ToolContext, execute_tool


class TestTodoTool(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ctx = ToolContext(workspace=Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_replace_list_and_render(self):
        result = execute_tool(
            "todo",
            {"todos": [
                {"text": "write tests", "status": "done"},
                {"text": "ship it", "status": "in_progress"},
                {"text": "celebrate"},
            ]},
            self.ctx,
        )
        self.assertTrue(result.ok, result.error)
        self.assertIn("[x] write tests", result.output)
        self.assertIn("[~] ship it", result.output)
        self.assertIn("[ ] celebrate", result.output)
        self.assertEqual(
            self.ctx.todos,
            [
                {"text": "write tests", "status": "done"},
                {"text": "ship it", "status": "in_progress"},
                {"text": "celebrate", "status": "pending"},
            ],
        )
        event = result.to_event()
        self.assertEqual(event["todos"], self.ctx.todos)

    def test_replace_is_wholesale(self):
        execute_tool("todo", {"todos": [{"text": "old"}]}, self.ctx)
        execute_tool("todo", {"todos": [{"text": "new"}]}, self.ctx)
        self.assertEqual(self.ctx.todos, [{"text": "new", "status": "pending"}])

    def test_bounds_refused(self):
        too_many = execute_tool("todo", {"todos": [{"text": str(i)} for i in range(21)]}, self.ctx)
        self.assertFalse(too_many.ok)
        self.assertIn("20", too_many.output)
        bad_status = execute_tool("todo", {"todos": [{"text": "x", "status": "bogus"}]}, self.ctx)
        self.assertFalse(bad_status.ok)
        long_text = execute_tool("todo", {"todos": [{"text": "x" * 201}]}, self.ctx)
        self.assertFalse(long_text.ok)
        self.assertIn("200", long_text.output)
        missing = execute_tool("todo", {}, self.ctx)
        self.assertFalse(missing.ok)
        not_list = execute_tool("todo", {"todos": "nope"}, self.ctx)
        self.assertFalse(not_list.ok)
        self.assertEqual(self.ctx.todos, [])  # refusals never mutate state


class _FakeInput:
    def __init__(self, lines):
        self.lines = list(lines)

    def __call__(self, prompt=""):
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


class _QueueModel:
    def __init__(self, steps):
        self.steps = list(steps)

    def __call__(self, messages):
        return self.steps.pop(0) if self.steps else ModelReply("done")


class TestTodosReplAndSession(unittest.TestCase):
    def test_todo_tool_records_session_event_and_slash_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            sessions = root / "sessions"
            out = []
            todo_call = ModelReply(
                "```tool\n"
                + json.dumps({"name": "todo", "args": {"todos": [
                    {"text": "write tests", "status": "in_progress"},
                    {"text": "ship it"},
                ]}})
                + "\n```"
            )
            model = _QueueModel([todo_call, ModelReply("planned")])
            cfg = Config(base_url="http://fake/v1", api_key="k", model="m1", protocol="text", window=100000)
            ctx = ToolContext(workspace=ws, approver=lambda n, a: True)
            rc = run_repl(
                config=cfg,
                workspace=ws,
                sessions_dir_path=sessions,
                input_fn=_FakeInput(["plan it", "/todos", "/exit"]),
                output_fn=out.append,
                ctx=ctx,
                probe_cache=ProbeCache(probe_fn=lambda c: ProbeResult(alias=c.model)),
                model_factory=lambda c, p: model,
                history_path=root / "history",
                max_turns=10,
            )
            self.assertEqual(rc, 0)
            text = "\n".join(out)
            self.assertIn("[~] write tests", text)
            self.assertIn("[ ] ship it", text)
            self.assertEqual(ctx.todos[0]["text"], "write tests")
            session_files = sorted(sessions.glob("*.jsonl"))
            self.assertEqual(len(session_files), 1)
            events = load_session(session_files[0])
            todo_events = [e for e in events if e["type"] == "tool_result" and e.get("todos")]
            self.assertEqual(len(todo_events), 1)
            self.assertEqual(todo_events[0]["todos"][1], {"text": "ship it", "status": "pending"})


if __name__ == "__main__":
    unittest.main()
