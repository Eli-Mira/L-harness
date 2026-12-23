"""Text-protocol parser tests (M0 exit gate from the research doc, section 4)."""

import unittest

from lean.protocol import (
    Done,
    MalformedToolCall,
    ToolCall,
    TruncatedToolCall,
    parse_reply,
)


class TestParseReply(unittest.TestCase):
    def test_good_block(self):
        text = 'Looking at the file.\n```tool\n{"name":"read","args":{"path":"a.py"}}\n```'
        result = parse_reply(text)
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.name, "read")
        self.assertEqual(result.args, {"path": "a.py"})

    def test_prose_plus_block(self):
        text = (
            "First I will list the directory, then read the file.\n"
            '```tool\n{"name":"bash","args":{"command":"ls"}}\n```\n'
            "That should show what exists."
        )
        result = parse_reply(text)
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.name, "bash")

    def test_two_blocks_takes_last(self):
        text = (
            '```tool\n{"name":"bash","args":{"command":"ls"}}\n```\n'
            "Actually, read it directly:\n"
            '```tool\n{"name":"read","args":{"path":"x.py"}}\n```'
        )
        result = parse_reply(text)
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.name, "read")
        self.assertEqual(result.args, {"path": "x.py"})

    def test_no_block_is_done(self):
        result = parse_reply("  All done. Created and verified.  ")
        self.assertIsInstance(result, Done)
        self.assertEqual(result.text, "All done. Created and verified.")

    def test_explicit_done_block(self):
        text = '```tool\n{"name":"done","args":{"text":"finished the task"}}\n```'
        result = parse_reply(text)
        self.assertIsInstance(result, Done)
        self.assertEqual(result.text, "finished the task")

    def test_bash_string_args_normalized(self):
        text = '```tool\n{"name":"bash","args":"ls -la"}\n```'
        result = parse_reply(text)
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.name, "bash")
        self.assertEqual(result.args, {"command": "ls -la"})

    def test_non_tool_fence_ignored(self):
        text = "Here is the code:\n```python\nprint('hi')\n```"
        result = parse_reply(text)
        self.assertIsInstance(result, Done)

    def test_trailing_comma_repaired(self):
        text = '```tool\n{"name":"read","args":{"path":"a.py",}}\n```'
        result = parse_reply(text, )
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.args, {"path": "a.py"})

    def test_python_style_dict_repaired(self):
        text = "```tool\n{'name': 'read', 'args': {'path': 'a.py'}}\n```"
        result = parse_reply(text)
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.name, "read")
        self.assertEqual(result.args, {"path": "a.py"})

    def test_unclosed_fence_is_truncated(self):
        text = '```tool\n{"name":"read","args":{"path":"a.py"}'
        with self.assertRaises(TruncatedToolCall):
            parse_reply(text)

    def test_length_finish_reason_fails_tool_call(self):
        text = '```tool\n{"name":"read","args":{"path":"a.py"}}\n```'
        with self.assertRaises(TruncatedToolCall):
            parse_reply(text, finish_reason="length")

    def test_garbage_json_is_malformed(self):
        text = '```tool\n{"name": }\n```'
        with self.assertRaises(MalformedToolCall):
            parse_reply(text)

    def test_missing_name_is_malformed(self):
        text = '```tool\n{"args":{"path":"a.py"}}\n```'
        with self.assertRaises(MalformedToolCall):
            parse_reply(text)

    def test_args_must_be_object_or_bash_string(self):
        text = '```tool\n{"name":"read","args":42}\n```'
        with self.assertRaises(MalformedToolCall):
            parse_reply(text)

    def test_prose_json_fence_is_not_a_call(self):
        for text in (
            'Here is the package:\n```json\n{"version": "1.0", "deps": []}\n```',
            "Example array:\n```json\n[1, 2, 3]\n```",
            "Plain code:\n```\nprint('hi')\n```",
        ):
            result = parse_reply(text)
            self.assertIsInstance(result, Done, text)

    def test_untagged_fence_with_real_tool_name_still_calls(self):
        text = '```\n{"name":"read","args":{"path":"a.py"}}\n```'
        result = parse_reply(text)
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.name, "read")

    def test_last_block_wins_only_among_real_calls(self):
        text = (
            '```tool\n{"name":"read","args":{"path":"x.py"}}\n```\n'
            "The shape is:\n```json\n{\"ok\": true}\n```"
        )
        result = parse_reply(text)
        self.assertIsInstance(result, ToolCall)
        self.assertEqual(result.name, "read")


if __name__ == "__main__":
    unittest.main()
