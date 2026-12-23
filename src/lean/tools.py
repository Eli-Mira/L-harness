"""Model tools: read, write, edit, bash, glob, grep (M2 complete set).

Safety model:

- All paths are confined to the workspace (resolved, symlink escapes refused).
- ``bash`` is the one shell tool. Model-supplied command text reaches a shell
  through exactly one documented invocation — ``subprocess.run(
  ["bash", "-c", command], ...)`` in ``_bash`` below (never ``shell=True``
  on a formatted string) — and only after the approval policy passes:
  explicit ``approve_all``, or an injected approver callback (see
  ``InteractiveApprover`` for the E/D/A console UX), else denied. Every run
  is a fresh subshell, with a timeout and head+tail output elision. The
  subprocess environment is filtered (``filtered_env``): an allowlist of
  basics plus non-secret ``LEAN_*`` variables — anything matching
  KEY/TOKEN/SECRET/PASSWORD/CREDENTIAL is dropped, so harness-held API
  keys are never readable by model-issued commands.
- ``write`` refuses to overwrite an existing file unless it was read this
  session (and unchanged since) or ``approve_all`` is set.
- ``edit`` requires read-before-edit plus an unchanged mtime/size, and a
  unique ``old`` match (count reported on refusal; never fuzzy-applied).
- Before any overwrite/edit, the previous content is copied to the session
  backups dir (``ToolContext.backups_dir``) for a future ``/undo-last-edit``.
"""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable

from .terminal import color_enabled, paint

MAX_READ_LINES = 200
MAX_READ_CHARS = 12_000
DEFAULT_OUTPUT_CAP = 10_000
DEFAULT_TIMEOUT = 120.0
MAX_TIMEOUT = 600.0
MAX_WRITE_CHARS = 256_000
MAX_EDIT_CHARS = 1_000_000
GLOB_MAX_RESULTS = 200
GREP_MAX_HITS = 100
GREP_MAX_OUTPUT = 8_000
GREP_MAX_FILE_BYTES = 2_000_000
MAX_SCAN_FILES = 50_000
_SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache"}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    summary: str  # one terse line for the system prompt


TOOL_SPECS: dict[str, ToolSpec] = {
    "read": ToolSpec(
        "read",
        '- read: args {"path": str, "offset": optional 1-based line, "limit": optional lines}. '
        "Caps at ~200 lines / 12 KB per call; page with offset to see more.",
    ),
    "write": ToolSpec(
        "write",
        '- write: args {"path": str, "content": str}. Creates a file, or overwrites one read '
        "this session. Content capped at 256K chars; parents created.",
    ),
    "edit": ToolSpec(
        "edit",
        '- edit: args {"path": str, "old": str, "new": str, "replace_all": optional bool}. '
        "Read first; old must match exactly once (count reported otherwise).",
    ),
    "bash": ToolSpec(
        "bash",
        '- bash: args {"command": str, "timeout": optional seconds}. Runs one command in a fresh '
        "shell in the workspace; output is capped and elided head+tail.",
    ),
    "glob": ToolSpec(
        "glob",
        '- glob: args {"pattern": str, "path": optional dir}. Sorted workspace-relative '
        "matches capped at 200; skips .git/node_modules/.venv.",
    ),
    "grep": ToolSpec(
        "grep",
        '- grep: args {"pattern": str, "path": optional file/dir, "regex": optional bool}. '
        "Substring (or regex) search as path:line:text, capped at 100 hits.",
    ),
    "todo": ToolSpec(
        "todo",
        '- todo: args {"todos": [{"text": str, "status": '
        '"pending|in_progress|done"}]}. Replaces whole list (max 20 items, 200 chars each).',
    ),
    "task": ToolSpec(
        "task",
        '- task: args {"task": str}. Delegates one bounded job to a restricted child agent '
        "(depth 1) and returns its final answer.",
    ),
}


def tool_prompt_lines() -> str:
    """Render the Tools prompt section (single source of truth for prompt.py)."""
    return "\n".join(spec.summary for spec in TOOL_SPECS.values())


_TOOL_PARAMETERS: dict[str, tuple[list[str], dict]] = {
    "read": (["path"], {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}),
    "write": (["path", "content"], {"path": {"type": "string"}, "content": {"type": "string"}}),
    "edit": (
        ["path", "old", "new"],
        {
            "path": {"type": "string"},
            "old": {"type": "string"},
            "new": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
    ),
    "bash": (["command"], {"command": {"type": "string"}, "timeout": {"type": "number"}}),
    "glob": (["pattern"], {"pattern": {"type": "string"}, "path": {"type": "string"}}),
    "grep": (
        ["pattern"],
        {"pattern": {"type": "string"}, "path": {"type": "string"}, "regex": {"type": "boolean"}},
    ),
    "todo": (["todos"], {"todos": {"type": "array", "items": {"type": "object"}}}),
    "task": (["task"], {"task": {"type": "string"}}),
}


def openai_tool_schemas() -> list[dict]:
    """OpenAI ``tools`` payload for the native protocol (one entry per tool)."""
    schemas: list[dict] = []
    for name, spec in TOOL_SPECS.items():
        required, properties = _TOOL_PARAMETERS[name]
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": spec.summary,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": True,
                    },
                },
            }
        )
    return schemas


@dataclass
class ToolContext:
    workspace: Path
    approve_all: bool = False
    approver: Callable[[str, dict], bool] | None = None
    timeout: float = DEFAULT_TIMEOUT
    max_output_chars: int = DEFAULT_OUTPUT_CAP
    backups_dir: Path | None = None
    # resolved path -> (mtime_ns, size) captured at read/write/edit time
    read_files: dict[Path, tuple[int, int]] = field(default_factory=dict)
    todos: list[dict] = field(default_factory=list)
    allowed_tools: frozenset[str] | None = None  # None = all; subagents restrict this
    mcp_clients: dict = field(default_factory=dict)
    extra_schemas: list[dict] = field(default_factory=list)

    def approved(self, name: str, args: dict) -> bool:
        if self.approve_all:
            return True
        if self.approver is not None:
            try:
                return bool(self.approver(name, args))
            except Exception:
                return False
        return False

    def bash_allowed(self, args: dict) -> bool:
        return self.approved("bash", args)


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: str = ""
    exit_code: int | None = None
    truncated: bool = False
    error: str | None = None
    backup: str | None = None
    todos: list[dict] | None = None

    def to_event(self) -> dict:
        return {
            "type": "tool_result",
            "name": self.name,
            "ok": self.ok,
            "exit": self.exit_code,
            "output": self.output,
            "truncated": self.truncated,
            "error": self.error,
            "backup": self.backup,
            "todos": self.todos,
        }

    def observation_text(self) -> str:
        return format_tool_observation(
            self.name, self.ok, self.exit_code, self.output, self.truncated, self.error
        )


TODO_MAX_ITEMS = 20
TODO_MAX_TEXT_CHARS = 200
TODO_STATUSES = ("pending", "in_progress", "done")
_TODO_MARKS = {"done": "[x]", "in_progress": "[~]", "pending": "[ ]"}


def render_todos(todos: list[dict]) -> str:
    """Compact one-line-per-item rendering shared by the tool and the REPL."""
    if not todos:
        return "(no todos)"
    return "\n".join(
        f"{_TODO_MARKS.get(str(item.get('status', 'pending')), '[ ]')} {item.get('text', '')}"
        for item in todos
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


def format_tool_approval_prompt(name: str, args: dict, color: bool | None = None) -> str:
    """Approval card: full command, timeout and the diff preview - never truncated."""
    if color is None:
        color = color_enabled(stream=sys.stderr)
    visible = {k: v for k, v in args.items() if k != "_preview"}
    command = visible.get("command")
    if isinstance(command, str) and command.strip():
        detail = command  # the approver must see the whole command
    else:
        detail = str(
            visible.get("path") or json.dumps(visible, ensure_ascii=False, default=str)
        )
    lines = [f"[{name}] {detail}"]
    if name == "bash" and visible.get("timeout") is not None:
        lines.append(f"timeout: {visible.get('timeout')}s")
    preview = args.get("_preview")
    if isinstance(preview, str) and preview.strip():
        for line in preview.splitlines():
            if line.startswith(("+++", "---")):
                lines.append(paint(line, "bold", color))
            elif line.startswith("+"):
                lines.append(paint(line, "ok", color))
            elif line.startswith("-"):
                lines.append(paint(line, "err", color))
            elif line.startswith("@@"):
                lines.append(paint(line, "accent", color))
            else:
                lines.append(line)
    lines.append("[E]xecute once, [D]eny, [A]lways allow this session? ")
    return "\n".join(lines)


class InteractiveApprover:
    """Console E/D/A approver (shell-gpt style): execute once / deny / always.

    ``input_fn``/``output_fn`` are injectable for tests. EOF (or Ctrl-C)
    denies. Once the user answers A, every later approval passes silently
    for the rest of the session.
    """

    def __init__(self, input_fn=None, output_fn=print) -> None:
        self._input = input if input_fn is None else input_fn
        self._output = output_fn
        self._always = False

    @property
    def always_allowed(self) -> bool:
        return self._always

    def __call__(self, name: str, args: dict) -> bool:
        if self._always:
            return True
        prompt = format_tool_approval_prompt(name, args)
        while True:
            try:
                answer = self._input(prompt)
            except (EOFError, KeyboardInterrupt):
                return False
            choice = str(answer).strip().lower()
            if choice in ("e", "execute", "y", "yes"):
                return True
            if choice in ("d", "deny", "n", "no"):
                return False
            if choice in ("a", "always"):
                self._always = True
                return True
            self._output("Please answer E, D or A.")


def diff_preview(
    old_text: str,
    new_text: str,
    path: str,
    *,
    max_lines: int = 40,
    max_chars: int = 2000,
) -> str:
    """Bounded unified diff for approval prompts (write/edit previews)."""
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        )
    )
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... diff truncated ({len(lines)} lines total)"]
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = elide(text, max_chars)[0]
    return text or "(no changes)"


_ENV_DENY_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
_ENV_ALLOW = {
    "PATH", "HOME", "LANG", "LANGUAGE", "TERM", "PWD", "SHELL", "USER",
    "LOGNAME", "TMPDIR", "TZ", "SYSTEMROOT", "WINDIR",
}


def filtered_env(environ: dict | None = None) -> dict:
    """Environment for bash subprocesses: allowlist basics + safe LEAN_*.

    Denylist wins first: any variable whose name contains KEY, TOKEN,
    SECRET, PASSWORD or CREDENTIAL (case-insensitive) is dropped — this
    includes LEAN_API_KEY — and anything not allowlisted (or LEAN_*) is
    dropped too. Model-issued commands therefore cannot read credentials
    the harness process holds.
    """
    source = os.environ if environ is None else environ
    out: dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if any(marker in upper for marker in _ENV_DENY_MARKERS):
            continue
        if key in _ENV_ALLOW or upper in _ENV_ALLOW or key.startswith("LEAN_"):
            out[key] = value
    return out


def _error(name: str, message: str) -> ToolResult:
    return ToolResult(name=name, ok=False, output=message, error=message)


def _decode(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "")


def _resolve(ctx: ToolContext, path_arg: object, name: str) -> tuple[Path | None, ToolResult | None]:
    """Resolve a model-supplied path inside the workspace (symlink-safe)."""
    if not isinstance(path_arg, str) or not path_arg:
        return None, _error(name, f"{name} requires a string 'path' argument")
    workspace = ctx.workspace.resolve()
    raw = Path(path_arg)
    target = (raw if raw.is_absolute() else workspace / raw).resolve()
    if not target.is_relative_to(workspace):
        return None, _error(name, f"path escapes the workspace: {path_arg}")
    return target, None


def _track(ctx: ToolContext, target: Path) -> None:
    try:
        st = target.stat()
    except OSError:
        return
    ctx.read_files[target] = (st.st_mtime_ns, st.st_size)


def _freshness_error(
    ctx: ToolContext,
    target: Path,
    name: str,
    *,
    read_first_msg: str,
    changed_msg: str,
) -> ToolResult | None:
    """Read-before-edit gate: tracked this session and unchanged since."""
    tracked = ctx.read_files.get(target)
    if tracked is None:
        return _error(name, read_first_msg)
    try:
        st = target.stat()
    except OSError:
        return _error(name, changed_msg)
    if (st.st_mtime_ns, st.st_size) != tracked:
        return _error(name, changed_msg)
    return None


def _backup(ctx: ToolContext, target: Path) -> str | None:
    if ctx.backups_dir is None:
        return None
    try:
        rel = target.relative_to(ctx.workspace.resolve())
        dest = ctx.backups_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, dest)
        return str(dest)
    except (OSError, ValueError):
        return None


def _walk_files(root: Path):
    """Yield files under root in deterministic order, pruning heavy dirs."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for filename in sorted(filenames):
            yield Path(dirpath) / filename


def _read(args: dict, ctx: ToolContext) -> ToolResult:
    target, err = _resolve(ctx, args.get("path"), "read")
    if err is not None or target is None:
        return err  # type: ignore[return-value]
    path_arg = args.get("path")
    if not target.exists():
        return _error("read", f"file not found: {path_arg}")
    if target.is_dir():
        return _error("read", f"is a directory (use bash ls): {path_arg}")
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return _error("read", f"could not read {path_arg}: {exc}")
    _track(ctx, target)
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


def _write(args: dict, ctx: ToolContext) -> ToolResult:
    target, err = _resolve(ctx, args.get("path"), "write")
    if err is not None or target is None:
        return err  # type: ignore[return-value]
    path_arg = args.get("path")
    content = args.get("content")
    if not isinstance(content, str):
        return _error("write", "write requires a string 'content' argument")
    if len(content) > MAX_WRITE_CHARS:
        return _error("write", f"content exceeds {MAX_WRITE_CHARS} char cap")
    existed = target.exists()
    if existed and target.is_dir():
        return _error("write", f"is a directory: {path_arg}")
    if ctx.approver is not None and not ctx.approve_all:
        old_text = ""
        if existed:
            try:
                old_text = target.read_bytes().decode("utf-8", errors="replace")
            except OSError:
                old_text = ""
        preview = diff_preview(old_text, content, str(path_arg))
        if not ctx.approved("write", {**args, "_preview": preview}):
            return _error("write", "permission denied: write declined at approval prompt")
    backup: str | None = None
    if existed:
        if target in ctx.read_files:
            fresh = _freshness_error(
                ctx, target, "write",
                read_first_msg="",
                changed_msg=f"file changed since it was read ({path_arg}); re-read before overwriting",
            )
            if fresh is not None:
                return fresh
        elif not ctx.approve_all:
            return _error(
                "write",
                "overwrite refused: read the file first or run with --approve-all",
            )
        backup = _backup(ctx, target)
    else:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return _error("write", f"could not create parent directory for {path_arg}: {exc}")
    try:
        target.write_bytes(content.encode("utf-8"))
    except OSError as exc:
        return _error("write", f"could not write {path_arg}: {exc}")
    _track(ctx, target)
    verb = "created" if not existed else "written"
    return ToolResult(
        name="write", ok=True,
        output=f"wrote {path_arg} ({len(content)} chars, {verb})",
        exit_code=0, backup=backup,
    )


def _edit(args: dict, ctx: ToolContext) -> ToolResult:
    target, err = _resolve(ctx, args.get("path"), "edit")
    if err is not None or target is None:
        return err  # type: ignore[return-value]
    path_arg = args.get("path")
    old, new = args.get("old"), args.get("new")
    if not isinstance(old, str) or old == "":
        return _error("edit", "edit requires a non-empty string 'old' argument")
    if not isinstance(new, str):
        return _error("edit", "edit requires a string 'new' argument")
    if not target.exists():
        return _error("edit", f"file not found: {path_arg}")
    if target.is_dir():
        return _error("edit", f"is a directory: {path_arg}")
    fresh = _freshness_error(
        ctx, target, "edit",
        read_first_msg=f"read-before-edit refused: read the file first ({path_arg})",
        changed_msg=f"file changed since it was read ({path_arg}); re-read before editing",
    )
    if fresh is not None:
        return fresh
    try:
        raw = target.read_bytes()
    except OSError as exc:
        return _error("edit", f"could not read {path_arg}: {exc}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return _error("edit", f"{path_arg} is not a UTF-8 text file; edit refused")
    if len(text) > MAX_EDIT_CHARS:
        return _error("edit", f"file exceeds {MAX_EDIT_CHARS} char edit cap: {path_arg}")

    crlf = "\r\n" in text

    def nl(value: str) -> str:
        value = value.replace("\r\n", "\n")
        return value.replace("\n", "\r\n") if crlf else value

    needle, replacement = nl(old), nl(new)
    count = text.count(needle)
    if count == 0:
        return _error("edit", f"old string occurs 0 times in {path_arg}; widen the context and retry")
    replace_all = bool(args.get("replace_all"))
    if count > 1 and not replace_all:
        return _error(
            "edit",
            f"old string occurs {count} times in {path_arg} (ambiguous); "
            "widen the context or set replace_all=true",
        )
    updated = text.replace(needle, replacement) if replace_all else text.replace(needle, replacement, 1)
    replaced = count if replace_all else 1
    if ctx.approver is not None and not ctx.approve_all:
        preview = diff_preview(text, updated, str(path_arg))
        if not ctx.approved("edit", {**args, "_preview": preview}):
            return _error("edit", "permission denied: edit declined at approval prompt")
    backup = _backup(ctx, target)
    try:
        target.write_bytes(updated.encode("utf-8"))
    except OSError as exc:
        return _error("edit", f"could not write {path_arg}: {exc}")
    _track(ctx, target)
    return ToolResult(
        name="edit", ok=True,
        output=f"edited {path_arg}: replaced {replaced} occurrence(s)",
        exit_code=0, backup=backup,
    )


def _glob(args: dict, ctx: ToolContext) -> ToolResult:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        return _error("glob", "glob requires a non-empty string 'pattern' argument")
    root_arg = args.get("path", ".")
    root, err = _resolve(ctx, root_arg, "glob")
    if err is not None or root is None:
        return err  # type: ignore[return-value]
    if not root.exists() or not root.is_dir():
        return _error("glob", f"not a directory: {root_arg}")
    workspace = ctx.workspace.resolve()
    results: list[str] = []
    truncated = False
    scanned = 0
    for candidate in _walk_files(root):
        scanned += 1
        if scanned > MAX_SCAN_FILES:
            truncated = True
            break
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError):
            continue
        if not resolved.is_relative_to(workspace):
            continue  # symlink escape: never list outside files
        rel = candidate.relative_to(root).as_posix()
        if "/" in pattern:
            matched = fnmatch.fnmatch(rel, pattern) or PurePosixPath(rel).match(pattern)
        else:
            matched = fnmatch.fnmatch(candidate.name, pattern)
        if matched:
            results.append(rel)
    truncated = truncated or len(results) > GLOB_MAX_RESULTS
    results.sort()
    return ToolResult(
        name="glob", ok=True,
        output="\n".join(results[:GLOB_MAX_RESULTS]),
        exit_code=0, truncated=truncated,
    )


def _grep(args: dict, ctx: ToolContext) -> ToolResult:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        return _error("grep", "grep requires a non-empty string 'pattern' argument")
    compiled = None
    if args.get("regex"):
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            return _error("grep", f"invalid regex: {exc}")
    path_arg = args.get("path", ".")
    target, err = _resolve(ctx, path_arg, "grep")
    if err is not None or target is None:
        return err  # type: ignore[return-value]
    if not target.exists():
        return _error("grep", f"file not found: {path_arg}")
    workspace = ctx.workspace.resolve()
    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = list(_walk_files(target))
    else:
        return _error("grep", f"not a file or directory: {path_arg}")

    hits: list[str] = []
    truncated = False
    scanned = 0
    stop = False
    for candidate in files:
        if stop:
            break
        scanned += 1
        if scanned > MAX_SCAN_FILES:
            truncated = True
            break
        try:
            resolved = candidate.resolve()
            size = candidate.stat().st_size
        except (OSError, RuntimeError):
            continue
        if not resolved.is_relative_to(workspace):
            continue  # symlink escape
        if size > GREP_MAX_FILE_BYTES:
            continue
        try:
            raw = candidate.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue  # binary file: skip
        rel = candidate.relative_to(workspace).as_posix()
        for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
            matched = compiled.search(line) if compiled is not None else pattern in line
            if matched:
                hits.append(f"{rel}:{lineno}:{line}")
                if len(hits) > GREP_MAX_HITS:
                    truncated = True
                    stop = True
                    break
    body, elided = elide("\n".join(hits[:GREP_MAX_HITS]), GREP_MAX_OUTPUT)
    return ToolResult(
        name="grep", ok=True, output=body, exit_code=0, truncated=truncated or elided,
    )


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
    env = {**filtered_env(), "PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb"}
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


def _todo(args: dict, ctx: ToolContext) -> ToolResult:
    """Replace the whole todo list (bounded); state lives on the context
    and is recorded on the tool_result session event."""
    raw = args.get("todos")
    if raw is None:
        return _error("todo", "todo requires a 'todos' list argument")
    if not isinstance(raw, list):
        return _error("todo", "todos must be a list")
    if len(raw) > TODO_MAX_ITEMS:
        return _error("todo", f"too many todos: {len(raw)} (max {TODO_MAX_ITEMS})")
    normalized: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            return _error("todo", "each todo must be an object with text/status")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            return _error("todo", "each todo requires a non-empty string 'text'")
        if len(text) > TODO_MAX_TEXT_CHARS:
            return _error("todo", f"todo text exceeds {TODO_MAX_TEXT_CHARS} char cap")
        status = item.get("status", "pending")
        if status not in TODO_STATUSES:
            return _error(
                "todo",
                f"invalid todo status {status!r} (pending|in_progress|done)",
            )
        normalized.append({"text": text, "status": status})
    ctx.todos = normalized
    return ToolResult(
        name="todo", ok=True, output=render_todos(normalized), exit_code=0,
        todos=[dict(item) for item in normalized],
    )


_HANDLERS = {
    "read": _read,
    "write": _write,
    "edit": _edit,
    "bash": _bash,
    "glob": _glob,
    "grep": _grep,
    "todo": _todo,
}


def _execute_mcp(name: str, args: dict, ctx: ToolContext) -> ToolResult:
    """Dispatch an ``mcp__<server>__<tool>`` call through the approval gate."""
    server_name, sep, tool_name = name[len("mcp__") :].partition("__")
    if not sep or not server_name or not tool_name:
        return _error(name, f"malformed MCP tool name {name!r} (expected mcp__<server>__<tool>)")
    client = (ctx.mcp_clients or {}).get(server_name)
    if client is None:
        return _error(name, f"MCP server {server_name!r} is not connected")
    if not ctx.approved(name, args):
        return _error(
            name,
            "permission denied: MCP tool calls require approval (like bash)",
        )
    try:
        text = client.call_tool(tool_name, args)
    except Exception as exc:
        return _error(name, f"MCP tool call failed: {exc}")
    body, truncated = elide(str(text), ctx.max_output_chars)
    return ToolResult(name=name, ok=True, output=body, exit_code=0, truncated=truncated)


def execute_tool(name: str, args: dict, ctx: ToolContext) -> ToolResult:
    """Dispatch one tool call. Never raises; failures come back as results."""
    if not isinstance(args, dict):
        return _error(str(name), "tool args must be a JSON object")
    if ctx.allowed_tools is not None and name not in ctx.allowed_tools:
        return _error(
            str(name),
            f"tool {name!r} is not available in this restricted toolset",
        )
    if name.startswith("mcp__"):
        try:
            return _execute_mcp(name, args, ctx)
        except Exception as exc:  # never raise across the loop boundary
            return _error(name, f"MCP tool call failed unexpectedly: {exc}")
    handler = _HANDLERS.get(name)
    if handler is None:
        available = ", ".join(sorted(TOOL_SPECS))
        return _error(str(name), f"unknown tool {name!r}; available tools: {available}")
    try:
        return handler(args, ctx)
    except Exception as exc:  # a tool bug must surface as an observation, not a crash
        return _error(name, f"tool {name} failed unexpectedly: {exc}")
