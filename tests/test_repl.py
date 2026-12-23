"""Interactive REPL: scripted inputs drive the loop without a real terminal."""

import json
import tempfile
import unittest
from pathlib import Path

from lean.config import Config
from lean.gateway import ProbeCache, ProbeResult
from lean.loop import ModelReply
from lean.repl import run_repl
from lean.session import SessionWriter, load_session
from lean.tools import ToolContext


class FakeInput:
    def __init__(self, lines):
        self.lines = list(lines)
        self.prompts = []

    def __call__(self, prompt=""):
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        item = self.lines.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class QueueModel:
    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = 0
        self.seen = []

    def __call__(self, messages):
        self.calls += 1
        self.seen.append(list(messages))
        step = self.steps.pop(0) if self.steps else ModelReply("done")
        if step == "interrupt":
            raise KeyboardInterrupt
        return step


def tool_reply(name, args, prose="working"):
    return ModelReply(f"{prose}\n```tool\n{json.dumps({'name': name, 'args': args})}\n```")


class ReplCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        self.sessions = self.root / "sessions"

    def tearDown(self):
        self._tmp.cleanup()

    def run_repl(self, inputs, steps, *, probe_native=False, models=None, ctx=None, config=None):
        out = []
        fake_in = FakeInput(inputs)
        model = QueueModel(steps)
        probed = []

        def probe_fn(cfg):
            probed.append(cfg.model)
            return ProbeResult(
                alias=cfg.model, streaming=True,
                native_tools=probe_native, tool_call_index=True,
            )

        cfg = config or Config(
            base_url="http://fake/v1", api_key="k", model="m1", protocol="auto", window=100000
        )
        ctx = ctx or ToolContext(workspace=self.ws, approver=lambda n, a: True)
        rc = run_repl(
            config=cfg,
            workspace=self.ws,
            sessions_dir_path=self.sessions,
            input_fn=fake_in,
            output_fn=out.append,
            ctx=ctx,
            probe_cache=ProbeCache(probe_fn=probe_fn),
            model_factory=lambda c, p: model,
            models_fn=lambda c: models or ["m1", "m2"],
            history_path=self.root / "history",
            max_turns=10,
        )
        return rc, out, model, probed, ctx

    def session_files(self):
        return sorted(self.sessions.glob("*.jsonl")) if self.sessions.exists() else []

    def latest_events(self):
        return load_session(self.session_files()[-1])


class TestReplBasics(ReplCase):
    def test_help_and_exit(self):
        rc, out, _model, _probed, _ctx = self.run_repl(["/help", "/exit"], [])
        self.assertEqual(rc, 0)
        text = "\n".join(out)
        for cmd in ("/model", "/models", "/compact", "/tokens", "/resume", "/fork", "/undo-last-edit", "/exit"):
            self.assertIn(cmd, text)

    def test_ctrl_d_exits_cleanly(self):
        rc, _out, _m, _p, _c = self.run_repl([], [])
        self.assertEqual(rc, 0)

    def test_ctrl_c_at_prompt_cancels_and_continues(self):
        rc, out, _m, _p, _c = self.run_repl([KeyboardInterrupt(), "/exit"], [])
        self.assertEqual(rc, 0)
        self.assertIn("cancel", "\n".join(out).lower())

    def test_normal_task_prints_done_and_records_session(self):
        rc, out, model, _p, _c = self.run_repl(["do the thing", "/exit"], [ModelReply("all done here")])
        self.assertEqual(rc, 0)
        self.assertIn("all done here", "\n".join(out))
        types = [e["type"] for e in self.latest_events()]
        self.assertEqual(types[0], "session.meta")
        self.assertIn("probe", types)
        self.assertLess(types.index("user"), types.index("assistant"))
        seen_text = "\n".join(m["content"] for m in model.seen[0])
        self.assertIn("do the thing", seen_text)

    def test_multiline_backslash_continuation(self):
        rc, _out, model, _p, _c = self.run_repl(
            ["line one\\", "line two", "/exit"], [ModelReply("ok")]
        )
        self.assertEqual(rc, 0)
        user_msgs = [m["content"] for m in model.seen[0] if m["role"] == "user"]
        self.assertIn("line one\nline two", user_msgs)

    def test_ctrl_c_during_turn_cancels_turn(self):
        rc, out, model, _p, _c = self.run_repl(["task", "/exit"], ["interrupt"])
        self.assertEqual(rc, 0)
        self.assertIn("cancel", "\n".join(out).lower())
        self.assertEqual(model.calls, 1)

    def test_unknown_slash_command(self):
        rc, out, _m, _p, _c = self.run_repl(["/bogus", "/exit"], [])
        self.assertEqual(rc, 0)
        self.assertIn("unknown command", "\n".join(out).lower())


class TestReplSlashCommands(ReplCase):
    def test_model_switch_probes_and_logs_event(self):
        rc, out, _m, probed, _c = self.run_repl(["/model other-model", "/exit"], [])
        self.assertEqual(rc, 0)
        self.assertIn("other-model", probed)
        self.assertIn("other-model", "\n".join(out))
        events = self.latest_events()
        model_events = [e for e in events if e["type"] == "model"]
        self.assertEqual(len(model_events), 1)
        self.assertEqual(model_events[0]["model"], "other-model")

    def test_model_no_arg_shows_current(self):
        _rc, out, _m, _p, _c = self.run_repl(["/model", "/exit"], [])
        self.assertIn("m1", "\n".join(out))

    def test_models_lists_aliases(self):
        _rc, out, _m, _p, _c = self.run_repl(["/models", "/exit"], [], models=["alpha", "beta"])
        text = "\n".join(out)
        self.assertIn("alpha", text)
        self.assertIn("beta", text)

    def test_tokens_reports_estimate_vs_window(self):
        _rc, out, _m, _p, _c = self.run_repl(
            ["do it", "/tokens", "/exit"], [ModelReply("done")]
        )
        text = "\n".join(out)
        self.assertIn("tokens:", text)
        self.assertIn("100000", text)

    def test_compact_forces_summary(self):
        steps = [
            tool_reply("bash", {"command": "echo one"}),
            ModelReply("first done"),
            tool_reply("bash", {"command": "echo two"}),
            ModelReply("second done"),
            ModelReply("Goal: g\nFiles: f.py\nDecisions: d\nNext: n"),
        ]
        rc, out, model, _p, _c = self.run_repl(["one", "two", "/compact", "/exit"], steps)
        self.assertEqual(rc, 0)
        self.assertIn("compacted (summarize)", "\n".join(out))
        events = self.latest_events()
        compact_events = [e for e in events if e["type"] == "compact"]
        self.assertEqual(len(compact_events), 1)
        self.assertEqual(compact_events[0]["action"], "summarize")
        self.assertEqual(model.calls, 5)

    def test_resume_restores_history(self):
        self.sessions.mkdir(parents=True)
        path = self.sessions / "20260101-000000-old.jsonl"
        with SessionWriter(path) as writer:
            writer.append({"type": "session.meta", "id": path.stem, "model": "m1"})
            writer.append({"type": "user", "text": "old task"})
            writer.append({
                "type": "assistant", "text": "reading",
                "tool_call": {"name": "read", "args": {"path": "a.py"}},
                "tool_calls": [{"name": "read", "args": {"path": "a.py"}}],
            })
            writer.append({"type": "tool_result", "name": "read", "ok": True, "exit": 0, "output": "code", "truncated": False, "error": None})
            writer.append({"type": "assistant", "text": "old done", "tool_call": None, "tool_calls": []})
        rc, out, model, _p, _c = self.run_repl(
            ["/resume 20260101-000000-old", "next task", "/exit"], [ModelReply("continued")]
        )
        self.assertEqual(rc, 0)
        self.assertIn("resumed", "\n".join(out).lower())
        seen_text = "\n".join(m["content"] for m in model.seen[-1])
        self.assertIn("old task", seen_text)
        self.assertIn("code", seen_text)
        self.assertIn("next task", seen_text)

    def test_fork_copies_session_and_keeps_history(self):
        steps = [ModelReply("done one"), ModelReply("done two")]
        rc, out, model, _p, _c = self.run_repl(
            ["task one", "/fork myfork", "task two", "/exit"], steps
        )
        self.assertEqual(rc, 0)
        forked = [p for p in self.session_files() if "myfork" in p.name]
        self.assertEqual(len(forked), 1)
        events = load_session(forked[0])
        self.assertTrue(any(e["type"] == "session.fork" for e in events))
        seen_text = "\n".join(m["content"] for m in model.seen[-1])
        self.assertIn("task one", seen_text)
        self.assertIn("task two", seen_text)

    def test_undo_last_edit_restores_backup(self):
        (self.ws / "a.txt").write_text("before\n", encoding="utf-8")
        steps = [
            tool_reply("read", {"path": "a.txt"}),
            tool_reply("edit", {"path": "a.txt", "old": "before", "new": "after"}),
            ModelReply("edited"),
        ]
        rc, out, _m, _p, _c = self.run_repl(["edit it", "/undo-last-edit", "/exit"], steps)
        self.assertEqual(rc, 0)
        self.assertIn("before", (self.ws / "a.txt").read_text(encoding="utf-8"))
        self.assertIn("restored a.txt", "\n".join(out))


if __name__ == "__main__":
    unittest.main()
