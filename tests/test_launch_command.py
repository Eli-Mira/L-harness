"""Launch command is `L` (single capital letter); `lean` kept as a free alias."""

import tomllib
import unittest
from pathlib import Path

from lean.cli import build_parser

ROOT = Path(__file__).resolve().parent.parent


class TestLaunchCommand(unittest.TestCase):
    def test_pyproject_scripts_define_L(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = data["project"]["scripts"]
        self.assertEqual(scripts["L"], "lean.cli:main")

    def test_pyproject_keeps_lean_alias(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(data["project"]["scripts"].get("lean"), "lean.cli:main")

    def test_parser_prog_is_L(self):
        self.assertEqual(build_parser().prog, "L")


if __name__ == "__main__":
    unittest.main()
