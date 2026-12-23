"""Baseline prompt budget test: all-in <= 2500 tokens (research Q3 / M0 gate)."""

import tempfile
import unittest
from pathlib import Path

from lean.prompt import (
    BUDGET_TOKENS,
    build_system_prompt,
    estimate_tokens,
    format_prompt_stats,
    prompt_stats,
)


class TestPromptBudget(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cwd = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_baseline_within_budget(self):
        text = build_system_prompt(self.cwd)
        self.assertLessEqual(estimate_tokens(text), BUDGET_TOKENS)

    def test_sections_present(self):
        sections, _total = prompt_stats(build_system_prompt(self.cwd))
        names = {name for name, _ in sections}
        for expected in ("Role", "Protocol", "Tools", "Safety", "Loop rules", "Project instructions"):
            self.assertIn(expected, names)

    def test_stats_total_matches_estimate(self):
        text = build_system_prompt(self.cwd)
        stats, total = prompt_stats(text)
        self.assertEqual(total, estimate_tokens(text))
        self.assertTrue(all(tokens > 0 for _, tokens in stats))

    def test_stats_output_shows_total_and_budget(self):
        out = format_prompt_stats(build_system_prompt(self.cwd))
        self.assertIn("total", out.lower())
        self.assertIn(str(BUDGET_TOKENS), out)

    def test_tools_section_lists_only_bash_and_read(self):
        stats = dict(prompt_stats(build_system_prompt(self.cwd))[0])
        tools_text = build_system_prompt(self.cwd)
        # Find the Tools section body from the rendered prompt.
        start = tools_text.index("## Tools")
        end = tools_text.index("## ", start + 5)
        section = tools_text[start:end]
        self.assertIn("bash", section)
        self.assertIn("read", section)
        for absent in ("glob", "grep", "todo", "mcp"):
            self.assertNotIn(absent, section.lower())

    def test_project_instructions_included_and_capped(self):
        (self.cwd / "AGENTS.md").write_text("Be terse.\n" + ("x" * 6000), encoding="utf-8")
        text = build_system_prompt(self.cwd)
        self.assertIn("Be terse.", text)
        self.assertIn("truncated", text.lower())
        self.assertLessEqual(estimate_tokens(text), BUDGET_TOKENS)


if __name__ == "__main__":
    unittest.main()
