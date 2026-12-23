"""Context tiers: prune (>15 turns), trim (~80%), summarize (~90%) (M4)."""

import json
import unittest

from lean.context import (
    compact_history,
    estimate_messages_tokens,
    prune_history,
    trim_history,
)
from lean.loop import ContextLengthExceeded, ModelReply

SYSTEM = {"role": "system", "content": "sys"}
GOAL = {"role": "user", "content": "Fix parser in src/parse.py; tests failing"}


def tool_turn(i, out_len=400):
    args = {"command": f"echo step{i}"}
    assistant = {
        "role": "assistant",
        "content": f"step {i}\n```tool\n{json.dumps({'name': 'bash', 'args': args})}\n```",
    }
    observation = {
        "role": "user",
        "content": f"[bash exit 0]\nstep{i} output\n" + ("y" * out_len),
    }
    return [assistant, observation]


def history(n_turns, out_len=400):
    msgs = [SYSTEM, GOAL]
    for i in range(n_turns):
        msgs.extend(tool_turn(i, out_len))
    return msgs


def joined(messages):
    return "\n".join(m["content"] for m in messages)


def window_for(messages, fraction):
    """Window placing the post-prune estimate at `fraction` of the window."""
    pruned, _notes = prune_history(messages)
    return int(estimate_messages_tokens(pruned) / fraction)


class TestEstimate(unittest.TestCase):
    def test_estimator_chars_div_3_5_plus_overhead(self):
        self.assertEqual(estimate_messages_tokens([{"role": "user", "content": "x" * 35}]), 14)


class TestPrune(unittest.TestCase):
    def test_prune_stubs_old_results_keeps_header_and_first_line(self):
        msgs = history(20)
        original_first_obs = msgs[3]["content"]
        pruned, notes = prune_history(msgs)
        self.assertEqual(len(notes), 4)  # turns 0-3 are older than 15 turns
        stub = pruned[3]["content"]
        self.assertTrue(stub.startswith("[bash exit 0]"))
        self.assertIn("step0 output", stub)
        self.assertIn("elided", stub)
        self.assertIn("rerun to see", stub)
        self.assertLess(len(stub), len(original_first_obs))
        # Matches the observation shape repair expects (not an orphan).
        self.assertRegex(stub, r"^\[bash (exit 0|ok|failed)\]")
        # Recent results untouched.
        self.assertEqual(pruned[-1]["content"], msgs[-1]["content"])
        self.assertNotIn("elided", pruned[-1]["content"])

    def test_prune_is_idempotent_on_stubs(self):
        once, notes1 = prune_history(history(20))
        twice, notes2 = prune_history(once)
        self.assertTrue(notes1)
        self.assertEqual(notes2, [])
        self.assertEqual(twice, once)

    def test_prune_noop_for_young_history(self):
        msgs = history(3)
        pruned, notes = prune_history(msgs)
        self.assertEqual(notes, [])
        self.assertEqual(pruned, msgs)


class TestTrim(unittest.TestCase):
    def test_trim_to_80_percent_keeps_goal_and_latest(self):
        msgs = history(30, out_len=300)
        window = window_for(msgs, 0.85)  # post-prune estimate sits between 80% and 90%
        result = compact_history(msgs, window=window)
        self.assertEqual(result.action, "trim")
        self.assertLessEqual(result.tokens_after, int(window * 0.8) + 20)
        self.assertLess(result.tokens_after, result.tokens_before)
        self.assertEqual(result.messages[0], SYSTEM)
        self.assertEqual(result.messages[1], GOAL)
        self.assertEqual(result.messages[-1], msgs[-1])  # latest preserved
        text = joined(result.messages)
        self.assertNotIn("step0 output", text)  # oldest middle turns dropped first
        self.assertIn("step29 output", text)  # recent kept

    def test_trim_never_splits_tool_pairs(self):
        msgs = history(30, out_len=300)
        window = window_for(msgs, 0.85)
        trimmed, notes = trim_history(msgs, window)
        self.assertTrue(notes)
        for i, msg in enumerate(trimmed):
            if msg["role"] == "assistant" and "```tool" in msg["content"]:
                following = trimmed[i + 1] if i + 1 < len(trimmed) else None
                self.assertIsNotNone(following)
                self.assertRegex(following["content"], r"^\[bash (exit 0|ok|failed)\]")


class TestSummarize(unittest.TestCase):
    SUMMARY = (
        "Goal: fix parser in src/parse.py\n"
        "Files: src/parse.py, tests/test_parse.py\n"
        "Decisions: keep event format\n"
        "Next: rerun failing tests"
    )

    def test_summarize_over_90_percent(self):
        msgs = history(30, out_len=300)
        window = window_for(msgs, 0.95)
        seen = []

        def summarize_fn(request):
            seen.append(request)
            return ModelReply(self.SUMMARY)

        result = compact_history(msgs, window=window, summarize_fn=summarize_fn)
        self.assertEqual(result.action, "summarize")
        self.assertIn("src/parse.py", result.summary)
        self.assertIn("Next:", result.summary)
        self.assertLessEqual(result.tokens_after, window)
        self.assertEqual(result.messages[0], SYSTEM)
        self.assertEqual(result.messages[1], GOAL)
        summary_msg = result.messages[2]
        self.assertTrue(summary_msg["content"].startswith("[summary of earlier turns]"))
        self.assertIn("src/parse.py", summary_msg["content"])
        self.assertEqual(result.messages[-1], msgs[-1])
        self.assertLessEqual(len(result.messages), 8)
        # The summary request itself carries the fixed template + middle transcript.
        request = seen[0]
        self.assertIn("Goal:", request[0]["content"])
        self.assertIn("Files:", request[0]["content"])
        self.assertIn("step10 output", request[1]["content"])

    def test_summarize_runtime_failure_falls_back_to_trim(self):
        msgs = history(30, out_len=300)
        window = window_for(msgs, 0.95)

        def boom(request):
            raise RuntimeError("model unavailable")

        result = compact_history(msgs, window=window, summarize_fn=boom)
        self.assertEqual(result.action, "trim")
        self.assertIsNone(result.summary)
        self.assertLessEqual(result.tokens_after, int(window * 0.8) + 20)
        self.assertEqual(result.messages[1], GOAL)

    def test_summarize_context_failure_falls_back_to_trim(self):
        msgs = history(30, out_len=300)
        window = window_for(msgs, 0.95)

        def ctx(request):
            raise ContextLengthExceeded("maximum context length exceeded")

        result = compact_history(msgs, window=window, summarize_fn=ctx)
        self.assertEqual(result.action, "trim")
        self.assertIsNone(result.summary)

    def test_force_summarize_with_middle(self):
        msgs = history(4, out_len=50)
        calls = []

        def summarize_fn(request):
            calls.append(request)
            return ModelReply(self.SUMMARY)

        result = compact_history(msgs, window=32768, summarize_fn=summarize_fn, force=True)
        self.assertEqual(result.action, "summarize")
        self.assertEqual(len(calls), 1)
        self.assertIn("src/parse.py", result.summary)

    def test_force_without_middle_is_noop_and_never_calls_model(self):
        calls = []

        def summarize_fn(request):
            calls.append(request)
            return ModelReply("should not happen")

        result = compact_history([SYSTEM, GOAL], window=32768, summarize_fn=summarize_fn, force=True)
        self.assertEqual(result.action, "none")
        self.assertEqual(calls, [])

    def test_prune_only_when_under_thresholds(self):
        msgs = history(20, out_len=50)
        result = compact_history(msgs, window=32768)
        self.assertEqual(result.action, "prune")
        self.assertLess(result.tokens_after, result.tokens_before)
        self.assertTrue(any("pruned" in note for note in result.notes))


if __name__ == "__main__":
    unittest.main()
