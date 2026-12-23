"""Native tool-call accumulation (incl. missing index) + loop execution (M3)."""

import tempfile
import unittest
from pathlib import Path

from lean.config import Config
from lean.gateway import make_model_fn
from lean.loop import ContextLengthExceeded, ModelReply, Outcome, run_loop
from lean.protocol import MalformedToolCall, NativeAccumulator, ToolCall
from lean.tools import ToolContext

try:
    from tests.fake_gateway import FakeGateway
except ImportError:  # pragma: no cover
    from fake_gateway import FakeGateway  # type: ignore


def choice(delta, finish=None):
    return {"delta": delta, "finish_reason": finish}


class TestNativeAccumulator(unittest.TestCase):
    def test_indexed_args_split_across_chunks(self):
        acc = NativeAccumulator()
        acc.feed_choice(choice({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "bash", "arguments": '{"command":"ec'}}]}))
        acc.feed_choice(choice({"tool_calls": [{"index": 0, "function": {"arguments": 'ho hi"}'}}]}, finish="tool_calls"))
        text, calls, finish = acc.finish()
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(calls, (ToolCall("bash", {"command": "echo hi"}),))
        self.assertTrue(acc.tool_call_index_present)

    def test_missing_index_appends_to_last_call(self):
        acc = NativeAccumulator()
        acc.feed_choice(choice({"tool_calls": [{"function": {"name": "bash", "arguments": '{"command":"ec'}}]}))
        acc.feed_choice(choice({"tool_calls": [{"function": {"arguments": 'ho"}'}}]}, finish="tool_calls"))
        _text, calls, _finish = acc.finish()
        self.assertEqual(calls, (ToolCall("bash", {"command": "echo"}),))
        self.assertFalse(acc.tool_call_index_present)

    def test_interleaved_indexes_stay_separate(self):
        acc = NativeAccumulator()
        acc.feed_choice(choice({"tool_calls": [{"index": 0, "function": {"name": "read", "arguments": '{"path":'}}]}))
        acc.feed_choice(choice({"tool_calls": [{"index": 1, "function": {"name": "bash", "arguments": '{"command":"ls"}'}}]}))
        acc.feed_choice(choice({"tool_calls": [{"index": 0, "function": {"arguments": '"a.py"}'}}]}, finish="tool_calls"))
        _text, calls, _finish = acc.finish()
        self.assertEqual(calls, (ToolCall("read", {"path": "a.py"}), ToolCall("bash", {"command": "ls"})))

    def test_malformed_arguments_raise(self):
        acc = NativeAccumulator()
        acc.feed_choice(choice({"tool_calls": [{"index": 0, "function": {"name": "bash", "arguments": "{broken"}}]}, finish="tool_calls"))
        with self.assertRaises(MalformedToolCall):
            acc.finish()


class TestNativeGatewayChat(unittest.TestCase):
    def _cfg(self, gw):
        return Config(base_url=gw.base_url, api_key="test-key", model="uncensored-auto")

    def test_native_round_trip_and_tools_sent(self):
        script = [
            {"tool_calls": [{"name": "bash", "args": {"command": "echo hi"}}]},
            "all done",
        ]
        with FakeGateway(script, native=True) as gw:
            fn = make_model_fn(self._cfg(gw), protocol="native")
            reply = fn([{"role": "user", "content": "run echo"}])
            self.assertEqual(reply.tool_calls, (ToolCall("bash", {"command": "echo hi"}),))
            sent = gw.requests[0]["body"]
            names = [t["function"]["name"] for t in sent["tools"]]
            self.assertEqual(sorted(names), ["bash", "edit", "glob", "grep", "read", "task", "todo", "write"])
            reply2 = fn([{"role": "user", "content": "again"}])
            self.assertEqual(reply2.text, "all done")
            self.assertEqual(reply2.tool_calls, ())

    def test_native_missing_index_still_parses(self):
        script = [{"tool_calls": [{"name": "bash", "args": {"command": "echo hi"}}]}]
        with FakeGateway(script, native=True, include_tool_index=False) as gw:
            fn = make_model_fn(self._cfg(gw), protocol="native")
            reply = fn([{"role": "user", "content": "run echo"}])
        self.assertEqual(reply.tool_calls, (ToolCall("bash", {"command": "echo hi"}),))

    def test_malformed_native_args_surface_as_reply_error(self):
        script = [{"tool_calls": [{"name": "bash", "args": "{broken"}]}]
        with FakeGateway(script, native=True) as gw:
            fn = make_model_fn(self._cfg(gw), protocol="native")
            reply = fn([{"role": "user", "content": "run echo"}])
        self.assertEqual(reply.tool_calls, ())
        self.assertIsNotNone(reply.error)


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.seen = []

    def __call__(self, messages):
        self.calls += 1
        self.seen.append(list(messages))
        return self.replies.pop(0) if self.replies else ModelReply("done")


class TestNativeLoop(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.ctx = ToolContext(workspace=self.ws, approve_all=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_multiple_native_calls_execute_sequentially(self):
        replies = [
            ModelReply(
                "",
                tool_calls=(
                    ToolCall("bash", {"command": "echo one >> log.txt"}),
                    ToolCall("bash", {"command": "echo two >> log.txt"}),
                ),
            ),
            ModelReply("finished"),
        ]
        result = run_loop([{"role": "user", "content": "go"}], ScriptedModel(replies), self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertIsNone(result.error)
        self.assertEqual(
            (self.ws / "log.txt").read_text(encoding="utf-8").splitlines(), ["one", "two"]
        )
        assistant_events = [e for e in result.events if e["type"] == "assistant" and e.get("tool_calls")]
        self.assertEqual(len(assistant_events[0]["tool_calls"]), 2)
        results = [e for e in result.events if e["type"] == "tool_result"]
        self.assertEqual(len(results), 2)
        # unified history: assistant message carries the tool blocks for repair/resend
        assistant_msgs = [m for m in result.messages if m["role"] == "assistant"]
        self.assertIn("```tool", assistant_msgs[0]["content"])

    def test_native_truncated_calls_not_executed(self):
        replies = [
            ModelReply(
                "", finish_reason="length",
                tool_calls=(ToolCall("bash", {"command": "touch marker.txt"}),),
            ),
            ModelReply("ok done"),
        ]
        result = run_loop([{"role": "user", "content": "go"}], ScriptedModel(replies), self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertFalse((self.ws / "marker.txt").exists())
        self.assertTrue(any(e["type"] == "error" for e in result.events))

    def test_native_reply_error_reprompts(self):
        replies = [ModelReply("", error="native args are not JSON"), ModelReply("done anyway")]
        model = ScriptedModel(replies)
        result = run_loop([{"role": "user", "content": "go"}], model, self.ctx)
        self.assertEqual(result.outcome, Outcome.STOP)
        self.assertEqual(model.calls, 2)
        self.assertTrue(any(e["type"] == "error" for e in result.events))

    def test_context_length_from_model_compacts(self):
        def exploding(messages):
            raise ContextLengthExceeded("maximum context length exceeded")

        result = run_loop([{"role": "user", "content": "go"}], exploding, self.ctx)
        self.assertEqual(result.outcome, Outcome.COMPACT)


if __name__ == "__main__":
    unittest.main()
