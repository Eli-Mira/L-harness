"""System-prompt assembly and token budgeting.

The baseline prompt lives in ``prompts/system.md.tpl`` (repo root) and is
rendered with ``string.Template`` variables. Token estimates use chars/3.5
(research Q4 — no tokenizer dependency). The all-in budget is 2500 tokens and
is asserted by tests; ``--show-prompt-stats`` prints per-section counts
(borrowed from gptme).
"""

from __future__ import annotations

import math
import os
import re
import string
import subprocess
from datetime import date
from pathlib import Path

BUDGET_TOKENS = 2500
MAX_PROJECT_TOKENS = 700

# One terse line per tool. M1 keeps this in sync with lean.tools.TOOL_SPECS
# (single source of truth lives in tools.py from M1 on; kept local here in M0
# so prompt assembly has no dependency on the tool implementations).
_TOOL_LINES = (
    '- bash: args {"command": str, "timeout": optional seconds}. Runs one command in a fresh '
    "shell in the workspace; output is capped and elided head+tail.\n"
    '- read: args {"path": str, "offset": optional 1-based line, "limit": optional lines}. '
    "Caps at ~200 lines / 12 KB per call; page with offset to see more."
)


def estimate_tokens(text: str) -> int:
    """Chars/3.5 estimate (research Q4)."""
    return math.ceil(len(text) / 3.5)


def locate_template(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_path = os.environ.get("LEAN_PROMPT_TEMPLATE", "")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve()
    candidates.append(here.parents[2] / "prompts" / "system.md.tpl")  # src/lean -> repo root
    candidates.append(Path.cwd() / "prompts" / "system.md.tpl")
    candidates.append(Path.cwd() / "system.md.tpl")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"system prompt template not found; tried: {tried}")


def find_project_instructions(cwd: Path) -> str:
    """Nearest AGENTS.md/LEAN.md walking cwd -> parents, capped at 700 tokens."""
    max_chars = int(MAX_PROJECT_TOKENS * 3.5)
    current = Path(cwd).resolve()
    while True:
        for name in ("AGENTS.md", "LEAN.md"):
            candidate = current / name
            if candidate.is_file():
                try:
                    text = candidate.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    return "(unreadable)"
                if len(text) > max_chars:
                    text = text[:max_chars].rstrip() + "\n[project instructions truncated]"
                return text or "(empty)"
        if (current / ".git").exists() or current.parent == current:
            break
        current = current.parent
    return "(none found)"


def git_line(cwd: Path) -> str:
    """One-line git summary for the env block; never raises."""
    try:
        branch = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        if branch.returncode != 0:
            return "git: n/a"
        status = subprocess.run(
            ["git", "-C", str(cwd), "status", "--porcelain"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        dirty = len([ln for ln in status.stdout.splitlines() if ln.strip()]) if status.returncode == 0 else 0
        name = branch.stdout.strip() or "?"
        return f"git: {name} ({dirty} dirty)" if dirty else f"git: {name} (clean)"
    except (OSError, subprocess.SubprocessError):
        return "git: n/a"


def build_system_prompt(
    cwd: Path | None = None,
    *,
    template_path: Path | None = None,
    tools_text: str | None = None,
    project_instructions: str | None = None,
    today: str | None = None,
) -> str:
    """Render the baseline system prompt for ``cwd`` (default: process cwd)."""
    workspace = Path(cwd).resolve() if cwd is not None else Path.cwd()
    template_text = locate_template(template_path).read_text(encoding="utf-8")
    rendered = string.Template(template_text).substitute(
        date=today or date.today().isoformat(),
        git_line=git_line(workspace),
        tools=tools_text if tools_text is not None else _TOOL_LINES,
        project_instructions=(
            project_instructions
            if project_instructions is not None
            else find_project_instructions(workspace)
        ),
    )
    return rendered.strip() + "\n"


_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def prompt_stats(prompt_text: str) -> tuple[list[tuple[str, int]], int]:
    """Per-section token estimates plus the total for the whole prompt."""
    matches = list(_HEADING_RE.finditer(prompt_text))
    sections: list[tuple[str, int]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(prompt_text)
        sections.append((match.group(1), estimate_tokens(prompt_text[match.start() : end])))
    return sections, estimate_tokens(prompt_text)


def format_prompt_stats(prompt_text: str) -> str:
    sections, total = prompt_stats(prompt_text)
    lines = [f"{name}: {tokens} tok" for name, tokens in sections]
    verdict = "within budget" if total <= BUDGET_TOKENS else "OVER BUDGET"
    lines.append(f"total: {total} tok (budget {BUDGET_TOKENS}, {verdict})")
    return "\n".join(lines)
