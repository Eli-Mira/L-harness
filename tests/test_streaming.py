"""Streaming deltas and tool event timing (UX-1)."""

import json
import tempfile
import unittest
from pathlib import Path

from lean.gateway import _parse_sse
from lean.loop import ModelReply, run_loop
from lean.tools import ToolContext


def tool_reply(name, args):
    return ModelReply(f"```tool\n{json.dumps({'name': name, 'args': args})}\n```")


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __iter__(self):
        return iter(self.lines)


class TestStreamingDeltas(unittest.TestCase):
    def lines(self):
        return [
            b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"think "}}]}',
            b'data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}',
            b'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}',
            b"data: [DONE]",
        ]

    def test_deltas_arrive_in_order(self):
        seen = []
        _parse_sse(FakeResponse(self.lines()), on_delta=lambda kind, text: seen.append((kind, text)))
        self.assertEqual(seen, [("reasoning", "think "), ("text", "Hel"), ("text", "lo")])

    def test_streamed_assembly_matches_plain(self):
        streamed, _ = _parse_sse(FakeResponse(self.lines()), on_delta=lambda _k, _t: None)
        plain, _ = _parse_sse(FakeResponse(self.lines()))
        self.assertEqual(streamed.text, plain.text)

    def test_no_callback_is_silent(self):
        reply, _ = _parse_sse(FakeResponse(self.lines()))
        self.assertEqual(reply.text, "Hello")


class TestToolEvents(unittest.TestCase):
    def test_tool_start_precedes_result_and_carries_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "a.txt").write_text("alpha\n", encoding="utf-8")
            replies = [tool_reply("read", {"path": "a.txt"}), ModelReply("done")]

            def model(_messages):
                return replies.pop(0)

            ctx = ToolContext(workspace=workspace, approve_all=True)
            result = run_loop([{"role": "user", "content": "read it"}], model, ctx, max_turns=3)

            types = [event["type"] for event in result.events]
            index = types.index("tool_start")
            self.assertEqual(types[index + 1], "tool_result")
            start = result.events[index]
            self.assertEqual(start["name"], "read")
            self.assertEqual(start["args"], {"path": "a.txt"})
            self.assertIsInstance(result.events[index + 1]["elapsed_ms"], int)

    def test_long_argument_is_bounded_in_the_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            replies = [
                tool_reply("write", {"path": "big.txt", "content": "x" * 5000}),
                ModelReply("done"),
            ]

            def model(_messages):
                return replies.pop(0)

            ctx = ToolContext(workspace=workspace, approve_all=True)
            result = run_loop([{"role": "user", "content": "write"}], model, ctx, max_turns=3)
            start = next(event for event in result.events if event["type"] == "tool_start")
            self.assertLessEqual(len(start["args"]["content"]), 120)


if __name__ == "__main__":
    unittest.main()
