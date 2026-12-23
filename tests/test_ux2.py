"""UX-2: markdown rendering, approval card and REPL chrome."""

import tempfile
import unittest
from pathlib import Path

from lean.config import Config
from lean.gateway import ProbeCache, ProbeResult
from lean.loop import ModelReply
from lean.markdown import MarkdownStream, render_inline
from lean.repl import run_repl
from lean.tools import ToolContext, format_tool_approval_prompt


class Collector:
    def __init__(self):
        self.parts = []

    def __call__(self, text):
        self.parts.append(text)

    def text(self):
        return "".join(self.parts)


class TestMarkdown(unittest.TestCase):
    def render(self, lines, color=False, width=80):
        out = Collector()
        stream = MarkdownStream(out, color=color, width=width)
        for line in lines:
            stream.feed(line + "\n")
        stream.flush()
        return out.text()

    def test_heading_markers_removed(self):
        self.assertEqual(self.render(["# Title"]).strip(), "Title")

    def test_inline_markers_removed(self):
        text = render_inline("**bold** and `code` and *it*", color=False)
        self.assertEqual(text, "bold and code and it")

    def test_bullet_rendered(self):
        text = self.render(["- first", "- second"])
        self.assertIn("• first", text)
        self.assertIn("• second", text)

    def test_code_fence_hidden_and_body_kept(self):
        text = self.render(["```python", "def f():", "```"])
        self.assertNotIn("```", text)
        self.assertIn("def f():", text)

    def test_partial_line_waits_for_newline(self):
        out = Collector()
        stream = MarkdownStream(out, color=False)
        stream.feed("half")
        self.assertEqual(out.text(), "")
        stream.feed(" line\n")
        self.assertIn("half line", out.text())

    def test_flush_renders_remainder(self):
        out = Collector()
        stream = MarkdownStream(out, color=False)
        stream.feed("tail")
        stream.flush()
        self.assertEqual(out.text().strip(), "tail")

    def test_wrapping_respects_width(self):
        text = self.render(["word " * 30], width=40)
        for line in text.splitlines():
            self.assertLessEqual(len(line), 40)

    def test_color_off_has_no_escapes(self):
        text = self.render(["# Title", "**bold**", "```python", "x = 1"],  color=False)
        self.assertNotIn("\x1b", text)


class TestApprovalCard(unittest.TestCase):
    def test_long_command_is_not_truncated(self):
        command = "echo " + "x" * 400
        card = format_tool_approval_prompt("bash", {"command": command}, color=False)
        self.assertIn(command, card)
        self.assertNotIn("...", card.split("[E]")[0].replace(command, ""))

    def test_timeout_is_shown(self):
        card = format_tool_approval_prompt("bash", {"command": "sleep 1", "timeout": 5}, color=False)
        self.assertIn("timeout: 5s", card)

    def test_diff_preview_is_shown(self):
        preview = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+new"
        card = format_tool_approval_prompt("edit", {"path": "x.py", "_preview": preview}, color=False)
        for expected in ("--- a/x.py", "+++ b/x.py", "@@ -1 +1 @@", "-old", "+new"):
            self.assertIn(expected, card)

    def test_preview_not_leaked_as_raw_argument(self):
        card = format_tool_approval_prompt("edit", {"path": "x.py", "_preview": "+new"}, color=False)
        self.assertNotIn("_preview", card)


class FakeInput:
    def __init__(self, lines):
        self.lines = list(lines)
        self.prompts = []

    def __call__(self, prompt=""):
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


class TestReplChrome(unittest.TestCase):
    def run_repl(self, inputs):
        out = []
        fake_in = FakeInput(inputs)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "ws"
            workspace.mkdir()
            config = Config(
                base_url="http://fake/v1", api_key="k", model="m1",
                protocol="text", window=100000,
            )
            rc = run_repl(
                config=config,
                workspace=workspace,
                sessions_dir_path=root / "sessions",
                input_fn=fake_in,
                output_fn=out.append,
                ctx=ToolContext(workspace=workspace, approver=lambda n, a: True),
                probe_cache=ProbeCache(probe_fn=lambda cfg: ProbeResult(alias=cfg.model)),
                model_factory=lambda c, p: (lambda messages: ModelReply("done")),
                models_fn=lambda c: ["m1"],
                history_path=root / "history",
                max_turns=2,
            )
        return rc, out, fake_in

    def test_prompt_shows_token_meter(self):
        _rc, _out, fake_in = self.run_repl(["/exit"])
        self.assertTrue(any(p.endswith("lean> ") and p.startswith("[") for p in fake_in.prompts), fake_in.prompts)

    def test_status_command(self):
        _rc, out, _in = self.run_repl(["/status", "/exit"])
        text = "\n".join(out)
        for expected in ("model: m1", "workspace:", "session:", "tokens:", "router:"):
            self.assertIn(expected, text)

    def test_reasoning_toggle_without_renderer(self):
        _rc, out, _in = self.run_repl(["/reasoning", "/exit"])
        self.assertIn("needs a TTY renderer", "\n".join(out))

    def test_expand_with_no_results(self):
        _rc, out, _in = self.run_repl(["/expand", "/exit"])
        self.assertIn("no tool results yet", "\n".join(out))

    def test_banner_shows_workspace_and_session(self):
        _rc, out, _in = self.run_repl(["/exit"])
        text = "\n".join(out)
        self.assertIn("session", text)
        self.assertIn("lean m1", text)


if __name__ == "__main__":
    unittest.main()
