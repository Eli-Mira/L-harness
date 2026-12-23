"""Interactive REPL for lean (``L`` with no flags).

Terminal UX notes (accessibility skill): plain-text prompts only (no color
or cursor tricks that screen readers stumble on), one prompt per input,
every action reachable from the keyboard, errors stated in words with the
next step. Ctrl-C cancels the current line/turn and returns to the prompt;
Ctrl-D (EOF) exits. A trailing backslash continues input on the next line.

All input/output/model effects are injectable so the whole state machine
is testable without a TTY (see tests/test_repl.py).
"""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import Config, data_dir, sessions_dir as default_sessions_dir
from .context import compact_event, compact_history, estimate_messages_tokens
from .gateway import GatewayError, ProbeCache, list_models, make_model_fn, probe_gateway
from .loop import Outcome, run_loop
from .prompt import build_system_prompt
from .render import LiveRenderer
from .session import SessionWriter, find_session_file, load_session, messages_from_events, new_session_id
from .terminal import color_enabled
from .tools import InteractiveApprover, ToolContext, render_todos

HELP_TEXT = """\
Commands:
  /help                  show this help
  /model [alias]         show or switch model alias (re-probes the alias)
  /models                list gateway model aliases
  /tokens                estimated tokens vs configured window
  /status                model, workspace, session, tokens, router state
  /reasoning             toggle display of model reasoning (TTY)
  /expand [n]            show the nth most recent tool result in full
  /compact               summarize/trim history now (force)
  /resume [id]           resume a session by id/prefix (default: most recent)
  /fork [name]           copy the current session to a new id and continue there
  /undo-last-edit        restore the most recent backup for this session
  /todos                 show the model's todo list
  /exit                  quit (Ctrl-D also quits; Ctrl-C cancels the current turn)
Any other line is a task for the model. End a line with \\ to continue it."""

_PROMPT = "lean> "
_CONTINUATION = "... "


def _setup_readline(history_path: Path):
    """Best-effort readline history; returns the module or None."""
    try:
        import readline
    except ImportError:
        return None
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        if history_path.is_file():
            readline.read_history_file(str(history_path))
    except Exception:
        pass
    return readline


def run_repl(
    *,
    config: Config,
    workspace: Path,
    system_prompt: str | None = None,
    input_fn=None,
    output_fn=print,
    ctx: ToolContext | None = None,
    sessions_dir_path: Path | None = None,
    history_path: Path | None = None,
    probe_cache: ProbeCache | None = None,
    supervisor=None,
    model_factory: Callable[[Config, str], object] | None = None,
    models_fn: Callable[[Config], list[str]] | None = None,
    max_turns: int = 40,
    timeout: float = 120.0,
    renderer=None,
    color: bool | None = None,
) -> int:
    read_line = input if input_fn is None else input_fn
    out = output_fn
    workspace = Path(workspace)
    if renderer is None:
        enabled = color if color is not None else color_enabled()
        if enabled:
            renderer = LiveRenderer(sys.stdout, sys.stderr, color=True)

    def _on_delta(kind: str, text: str) -> None:
        if renderer is None:
            return
        if kind == "reasoning":
            renderer.reasoning(text)
        else:
            renderer.text_delta(text)
    sessions_dir = Path(sessions_dir_path) if sessions_dir_path is not None else default_sessions_dir()
    hist_path = Path(history_path) if history_path is not None else data_dir() / "history"
    readline_mod = _setup_readline(hist_path)

    if probe_cache is None:
        probe_cache = ProbeCache(probe_fn=lambda cfg: probe_gateway(cfg, timeout=timeout))
    if model_factory is None:
        model_factory = lambda cfg, proto: make_model_fn(  # noqa: E731
            cfg, timeout=timeout, protocol=proto, supervisor=supervisor,
            extra_tools=list(getattr(ctx, "extra_schemas", []) or []) if ctx is not None else [],
            on_delta=_on_delta,
        )
    if models_fn is None:
        models_fn = lambda cfg: list_models(cfg, timeout=timeout)  # noqa: E731

    base_protocol = config.protocol
    resolved = "text"
    probe_result = None

    def resolve_protocol():
        nonlocal resolved, probe_result
        if base_protocol == "auto":
            probe_result = probe_cache.get(config)
            resolved = "native" if probe_result.native_tools else "text"
        elif base_protocol in ("text", "native"):
            probe_result = None
            resolved = base_protocol
        else:
            probe_result = None
            resolved = "text"
        return resolved

    if ctx is None:
        ctx = ToolContext(
            workspace=workspace,
            approver=InteractiveApprover(input_fn=read_line, output_fn=out),
            timeout=timeout,
        )

    system_text = system_prompt if system_prompt is not None else build_system_prompt(workspace)
    messages: list[dict] = [{"role": "system", "content": system_text}]

    session_path = sessions_dir / f"{new_session_id('')}.jsonl"
    writer = SessionWriter(session_path)

    def _early_emit(event: dict) -> None:
        writer.append(event)

    if supervisor is not None:
        supervisor.on_event = _early_emit
        supervisor.ensure_running()
    resolve_protocol()
    model_fn = model_factory(config, resolved)

    def set_backups_dir() -> None:
        ctx.backups_dir = session_path.parent / "backups" / session_path.stem

    recent_results: list[dict] = []

    def emit(event: dict) -> None:
        writer.append(event)
        if event.get("type") == "tool_result":
            recent_results.append(event)
            del recent_results[:-20]
        if renderer is None:
            return
        kind = event.get("type")
        if kind == "tool_start":
            renderer.tool_start(str(event.get("name", "tool")), event.get("args") or {})
        elif kind == "tool_result":
            renderer.tool_end(event)
        elif kind == "error":
            renderer.error(str(event.get("error", "")))
        elif kind == "compact":
            renderer.notice("context compacted")

    def emit_probe() -> None:
        if probe_result is not None:
            emit(
                {
                    "type": "probe",
                    "alias": config.model,
                    "streaming": probe_result.streaming,
                    "native_tools": probe_result.native_tools,
                    "tool_call_index": probe_result.tool_call_index,
                    "protocol": resolved,
                    "error": probe_result.error,
                }
            )

    set_backups_dir()
    emit(
        {
            "type": "session.meta",
            "id": session_path.stem,
            "cwd": str(workspace),
            "model": config.model,
            "protocol": resolved,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    emit_probe()
    out(f"lean {config.model} ({resolved}) · {workspace} · session {session_path.stem}")
    out("— /help for commands, Ctrl-D to exit")

    def prompt_text() -> str:
        used = estimate_messages_tokens(messages)
        window = config.window or 0
        meter = f"[{used / 1000:.1f}K/{window / 1000:.0f}K] " if window else ""
        return f"{meter}{_PROMPT}"

    def read_task_line() -> str | None:
        """Read one logical line (backslash continuation). None = cancelled/EOF handled by caller flags."""
        line = read_line(prompt_text())
        while line.rstrip().endswith("\\"):
            line = line.rstrip()[:-1] + "\n" + read_line(_CONTINUATION)
        return line

    exit_after_turn = False
    try:
        while True:
            try:
                raw = read_task_line()
            except EOFError:
                break
            except KeyboardInterrupt:
                out("cancelled — type /exit or press Ctrl-D to quit")
                continue
            if raw is None:
                break
            line = raw.strip()
            if not line:
                continue

            if line.startswith("/"):
                parts = line[1:].split(None, 1)
                command = parts[0].lower() if parts else ""
                arg = parts[1].strip() if len(parts) > 1 else ""

                if command in ("exit", "quit"):
                    break
                if command == "help":
                    out(HELP_TEXT)
                elif command == "model":
                    if not arg:
                        out(f"model: {config.model} (protocol {resolved})")
                    else:
                        config.model = arg
                        probe_cache.invalidate(arg)
                        resolve_protocol()
                        emit_probe()
                        emit({"type": "model", "model": arg, "protocol": resolved})
                        model_fn = model_factory(config, resolved)
                        out(f"model: {arg} (protocol {resolved})")
                elif command == "models":
                    try:
                        for alias in models_fn(config):
                            out(alias)
                    except GatewayError as exc:
                        out(f"error: {exc}")
                elif command == "tokens":
                    used = estimate_messages_tokens(messages)
                    pct = (used / config.window * 100) if config.window else 0
                    out(f"tokens: {used} / window {config.window} ({pct:.0f}%)")
                elif command == "status":
                    used = estimate_messages_tokens(messages)
                    out(f"model: {config.model} (protocol {resolved})")
                    out(f"workspace: {workspace}")
                    out(f"session: {session_path.stem}")
                    out(f"tokens: {used} / {config.window}")
                    started = bool(getattr(supervisor, "started_by_us", False))
                    out(f"router: {'started by this L' if started else 'not started by this L'}")
                elif command == "reasoning":
                    if renderer is not None and hasattr(renderer, "show_reasoning"):
                        renderer.show_reasoning = not renderer.show_reasoning
                        out(f"reasoning display: {'on' if renderer.show_reasoning else 'off'}")
                    else:
                        out("reasoning display needs a TTY renderer")
                elif command == "expand":
                    try:
                        index = int(arg) if arg else 1
                    except ValueError:
                        index = 1
                    if not recent_results:
                        out("no tool results yet")
                    elif index < 1 or index > len(recent_results):
                        out(f"only {len(recent_results)} recent tool results")
                    else:
                        event = recent_results[-index]
                        out(f"[{event.get('name')} exit {event.get('exit')}]")
                        out(str(event.get("output", "")))
                elif command == "compact":
                    result = compact_history(
                        messages, window=config.window, summarize_fn=model_fn, force=True
                    )
                    if result.action == "none":
                        out("nothing to compact")
                    else:
                        messages = result.messages
                        emit(compact_event(result))
                        out(
                            f"compacted ({result.action}): "
                            f"{result.tokens_before} -> {result.tokens_after} tokens"
                        )
                elif command == "resume":
                    target = find_session_file(sessions_dir, arg)
                    if target is None:
                        out(f"error: no session matching {arg!r} — try /resume with no argument")
                    else:
                        writer.close()
                        session_path = target
                        writer = SessionWriter(session_path)
                        set_backups_dir()
                        events = load_session(session_path)
                        messages = [{"role": "system", "content": system_text}] + messages_from_events(events)
                        emit({"type": "session.resume", "id": session_path.stem})
                        out(f"resumed {session_path.stem} ({len(events)} events)")
                elif command == "fork":
                    name = arg or "fork"
                    new_path = sessions_dir / f"{new_session_id(name)}.jsonl"
                    old_id = session_path.stem
                    writer.close()
                    shutil.copyfile(session_path, new_path)
                    session_path = new_path
                    writer = SessionWriter(session_path)
                    set_backups_dir()
                    emit({"type": "session.fork", "from": old_id})
                    out(f"forked to {session_path.stem}")
                elif command == "todos":
                    todos = getattr(ctx, "todos", [])
                    out(render_todos(todos) if todos else "no todos")
                elif command == "undo-last-edit":
                    backups = ctx.backups_dir
                    candidates = (
                        [p for p in backups.rglob("*") if p.is_file()]
                        if backups is not None and Path(backups).is_dir()
                        else []
                    )
                    if not candidates:
                        out("nothing to undo (no backups for this session)")
                    else:
                        latest = max(candidates, key=lambda p: p.stat().st_mtime)
                        rel = latest.relative_to(backups)  # type: ignore[arg-type]
                        dest = workspace / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(latest, dest)
                        ctx.read_files.pop(dest.resolve(), None)
                        out(f"restored {rel.as_posix()}")
                else:
                    out(f"unknown command: /{command} (try /help)")
                continue

            # Ordinary task line: run one loop turn-set.
            messages.append({"role": "user", "content": line})
            emit({"type": "user", "text": line})
            try:
                result = run_loop(
                    messages, model_fn, ctx,
                    max_turns=max_turns, window=config.window, on_event=emit,
                )
            except KeyboardInterrupt:
                emit({"type": "error", "error": "turn cancelled (Ctrl-C)"})
                out("turn cancelled (Ctrl-C)")
                continue
            except GatewayError as exc:
                emit({"type": "error", "error": str(exc)})
                out(f"error: {exc}")
                continue
            messages = result.messages
            if result.outcome is Outcome.COMPACT:
                out("context limit reached even after compaction — history still exceeds the window")
            elif result.error:
                out(f"stopped: {result.error}")
            else:
                final_text = ""
                for message in reversed(messages):
                    if message.get("role") == "assistant":
                        text = str(message.get("content", "")).strip()
                        if "```tool" in text:
                            text = text.split("```tool", 1)[0].strip()
                        final_text = text
                        break
                if renderer is not None:
                    renderer.final(final_text)
                elif final_text:
                    out(final_text)
            if exit_after_turn:
                break
    finally:
        for _mcp_client in (getattr(ctx, "mcp_clients", None) or {}).values():
            try:
                _mcp_client.close()
            except Exception:
                pass
        if supervisor is not None:
            try:
                supervisor.stop()
            except Exception:
                pass
        try:
            writer.close()
        except Exception:
            pass
        if readline_mod is not None:
            try:
                readline_mod.write_history_file(str(hist_path))
            except Exception:
                pass
    return 0
