"""Model tools (M1: only ``bash`` and ``read``).

Safety model:

- ``read`` is read-only, confined to the workspace, and always allowed.
- ``bash`` is the one dangerous tool. Model-supplied command text reaches a
  shell through exactly one documented invocation — ``subprocess.run(
  ["bash", "-c", command], ...)`` in ``_bash`` below (never ``shell=True``
  on a formatted string) — and only after the approval policy passes:
  explicit ``approve_all``, or an injected approver callback, else denied.
  Every run is a fresh subshell (no stateful shell), with a timeout and
  head+tail output elision.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MAX_READ_LINES = 200
MAX_READ_CHARS = 12_000
DEFAULT_OUTPUT_CAP = 10_000
DEFAULT_TIMEOUT = 120.0
MAX_TIMEOUT = 600.0


@dataclass(frozen=True)
class ToolSpec:
    name: str
    summary: str  # one terse line for the system prompt


TOOL_SPECS: dict[str, ToolSpec] = {
    "bash": ToolSpec(
        "bash",
        '- bash: args {"command": str, "timeout": optional seconds}. Runs one command in a fresh '
        "shell in the workspace; output is capped and elided head+tail.",
    ),
    "read": ToolSpec(
        "read",
        '- read: args {"path": str, "offset": optional 1-based line, "limit": optional lines}. '
        "Caps at ~200 lines / 12 KB per call; page with offset to see more.",
    ),
}


def tool_prompt_lines() -> str:
    """Render the Tools prompt section (single source of truth for prompt.py)."""
    return "\n".join(spec.summary for spec in TOOL_SPECS.values())


@dataclass
class ToolContext:
    workspace: Path
    approve_all: bool = False
    approver: Callable[[str, dict], bool] | None = None
    timeout: float = DEFAULT_TIMEOUT
    max_output_chars: int = DEFAULT_OUTPUT_CAP

    def bash_allowed(self, args: dict) -> bool:
        if self.approve_all:
            return True
        if self.approver is not None:
            try:
                return bool(self.approver("bash", args))
            except Exception:
                return False
        return False


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: str = ""
    exit_code: int | None = None
    truncated: bool = False
    error: str | None = None

    def to_event(self) -> dict:
        return {
            "type": "tool_result",
            "name": self.name,
            "ok": self.ok,
            "exit": self.exit_code,
            "output": self.output,
            "truncated": self.truncated,
            "error": self.error,
        }

    def observation_text(self) -> str:
        return format_tool_observation(
            self.name, self.ok, self.exit_code, self.output, self.truncated, self.error
        )


def format_tool_observation(name, ok, exit_code, output, truncated=False, error=None) -> str:
    """The user-role message a tool result becomes (shared by loop/session)."""
    if exit_code is not None:
        header = f"[{name} exit {exit_code}]"
    else:
        header = f"[{name} {'ok' if ok else 'failed'}]"
    parts = [header]
    if error:
        parts.append(f"error: {error}")
    if output:
        parts.append(output)
    return "\n".join(parts)


def elide(text: str, cap: int = DEFAULT_OUTPUT_CAP) -> tuple[str, bool]:
    """Head+tail elision at ``cap`` chars with an elided-count marker (mini pattern)."""
    if len(text) <= cap:
        return text, False
    marker_len = len("\n[... 999999999 chars elided ...]\n")
    usable = max(cap - marker_len, 0)
    head = usable // 2
    tail = usable - head
    elided = len(text) - head - tail
    marker = f"\n[... {elided} chars elided ...]\n"
    return text[:head] + marker + (text[len(text) - tail :] if tail else ""), True


def _error(name: str, message: str) -> ToolResult:
    return ToolResult(name=name, ok=False, output=message, error=message)


def _decode(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "")


def _read(args: dict, ctx: ToolContext) -> ToolResult:
    path_arg = args.get("path")
    if not isinstance(path_arg, str) or not path_arg:
        return _error("read", "read requires a string 'path' argument")
    workspace = ctx.workspace.resolve()
    raw = Path(path_arg)
    target = (raw if raw.is_absolute() else workspace / raw).resolve()
    if not target.is_relative_to(workspace):
        return _error("read", f"path escapes the workspace: {path_arg}")
    if not target.exists():
        return _error("read", f"file not found: {path_arg}")
    if target.is_dir():
        return _error("read", f"is a directory (use bash ls): {path_arg}")
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return _error("read", f"could not read {path_arg}: {exc}")
    try:
        offset = int(args.get("offset", 1))
        limit = int(args.get("limit", MAX_READ_LINES))
    except (TypeError, ValueError):
        return _error("read", "'offset' and 'limit' must be integers")
    offset = max(offset, 1)
    limit = max(1, min(limit, MAX_READ_LINES))
    lines = text.splitlines()
    if offset > max(len(lines), 1) and lines:
        return _error("read", f"offset {offset} is beyond the end of {path_arg} ({len(lines)} lines)")
    selected = lines[offset - 1 : offset - 1 + limit]
    body = "\n".join(selected)
    body, truncated = elide(body, MAX_READ_CHARS)
    return ToolResult(name="read", ok=True, output=body, exit_code=0, truncated=truncated)


def _bash(args: dict, ctx: ToolContext) -> ToolResult:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return _error("bash", "bash requires a non-empty string 'command' argument")
    if not ctx.bash_allowed(args):
        return _error(
            "bash",
            "permission denied: bash requires approval "
            "(approve interactively or run with --approve-all)",
        )
    try:
        timeout = float(args.get("timeout", ctx.timeout))
    except (TypeError, ValueError):
        return _error("bash", "'timeout' must be a number of seconds")
    if timeout <= 0:
        return _error("bash", "'timeout' must be positive")
    timeout = min(timeout, MAX_TIMEOUT)
    env = {**os.environ, "PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb"}
    try:
        # The single documented place model text reaches a shell: one explicit
        # bash -c invocation, permission-gated above, fresh subshell, timed out.
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=ctx.workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        partial = _decode(exc.stdout)
        if exc.stderr:
            partial += ("\n[stderr]\n" if partial else "") + _decode(exc.stderr)
        body, truncated = elide(partial, ctx.max_output_chars)
        return ToolResult(
            name="bash", ok=False, output=body, truncated=truncated,
            error=f"timed out after {timeout:g}s",
        )
    except OSError as exc:
        return _error("bash", f"could not start shell: {exc}")
    combined = proc.stdout or ""
    if proc.stderr:
        combined += ("\n[stderr]\n" if combined else "") + proc.stderr
    body, truncated = elide(combined, ctx.max_output_chars)
    return ToolResult(
        name="bash",
        ok=proc.returncode == 0,
        output=body,
        exit_code=proc.returncode,
        truncated=truncated,
    )


def execute_tool(name: str, args: dict, ctx: ToolContext) -> ToolResult:
    """Dispatch one tool call. Never raises; failures come back as results."""
    if not isinstance(args, dict):
        return _error(str(name), "tool args must be a JSON object")
    handlers = {"bash": _bash, "read": _read}
    handler = handlers.get(name)
    if handler is None:
        available = ", ".join(sorted(TOOL_SPECS))
        return _error(str(name), f"unknown tool {name!r}; available tools: {available}")
    try:
        return handler(args, ctx)
    except Exception as exc:  # a tool bug must surface as an observation, not a crash
        return _error(name, f"tool {name} failed unexpectedly: {exc}")
