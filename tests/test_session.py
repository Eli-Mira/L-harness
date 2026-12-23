"""JSONL session round-trip, torn-line tolerance, message replay (M1)."""

import tempfile
import unittest
from pathlib import Path

from lean.session import SessionWriter, load_session, messages_from_events, new_session_id


class TestSession(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "s.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def _write_three(self):
        with SessionWriter(self.path) as writer:
            writer.append({"type": "session.meta", "id": "x", "model": "m"})
            writer.append({"type": "user", "text": "do it"})
            writer.append({"type": "assistant", "text": "working", "tool_call": {"name": "bash", "args": {"command": "echo hi"}}})
            writer.append({"type": "tool_result", "name": "bash", "ok": True, "exit": 0, "output": "hi", "truncated": False})

    def test_round_trip(self):
        self._write_three()
        events = load_session(self.path)
        self.assertEqual(len(events), 4)
        self.assertEqual(events[1]["text"], "do it")

    def test_torn_final_line_ignored(self):
        self._write_three()
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write('{"type":"assistant","text":"cut off')
        events = load_session(self.path)
        self.assertEqual(len(events), 4)

    def test_corrupt_middle_line_raises(self):
        self.path.write_text(
            '{"type":"user","text":"a"}\nnot json\n{"type":"user","text":"b"}\n',
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            load_session(self.path)

    def test_messages_replay(self):
        self._write_three()
        messages = messages_from_events(load_session(self.path))
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertIn("hi", messages[2]["content"])

    def test_session_id_slug(self):
        sid = new_session_id("create hello.py and run it!")
        self.assertTrue(sid[:8].isdigit())
        self.assertIn("hello", sid)


if __name__ == "__main__":
    unittest.main()
