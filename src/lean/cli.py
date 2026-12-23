"""Command-line interface for lean (launch command: ``L``).

- ``--show-prompt-stats``: per-section baseline-prompt token counts (M0).
- ``--list-models``: authenticated ``GET /v1/models`` alias list (M3).
- ``--one-shot "task"``: headless loop against the gateway; session events
  are written as JSONL to the session file and echoed to stdout (M1).
  Non-interactive, so shell commands run only with explicit ``--approve-all``
  (or ``--ask`` for the interactive E/D/A approver, prompts on stderr).
- ``--protocol auto|text|native``: auto probes the alias (M3) and picks
  native only when the probe passes; text is always the fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config, sessions_dir
from .gateway import GatewayError, ProbeCache, list_models, make_model_fn, probe_gateway
from .loop import Outcome, run_loop
from .prompt import BUDGET_TOKENS, build_system_prompt, estimate_tokens, format_prompt_stats
from .repl import run_repl
from .router import RouterSupervisor
from .session import SessionWriter, new_session_id
from .tools import InteractiveApprover, ToolContext


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="L", description="Ultra-lean terminal coding harness.")
    parser.add_argument("--model", default=None, help="model alias (default: config/env)")
    parser.add_argument("--base-url", default=None, help="gateway base URL including /v1")
    parser.add_argument("--protocol", choices=["auto", "text", "native"], default=None,
                        help="auto (default): probe the alias, native only if it passes")
    parser.add_argument("--window", type=int, default=None, help="assumed context window (tokens)")
    parser.add_argument("--show-prompt-stats", action="store_true",
                        help="print per-section baseline prompt token counts and exit")
    parser.add_argument("--one-shot", default=None, metavar="TASK",
                        help="run one task non-interactively against the gateway")
    parser.add_argument("--approve-all", action="store_true",
                        help="auto-approve shell commands (explicit opt-in; off by default)")
    parser.add_argument("--ask", action="store_true",
                        help="ask interactively before shell commands (E/D/A); prompts go to stderr")
    parser.add_argument("--session-file", default=None, help="JSONL session path for --one-shot")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=120.0, help="gateway/tool timeout seconds")
    parser.add_argument("--compact", action="store_true",
                        help="force a context compaction pass before the first model call")
    parser.add_argument("--list-models", action="store_true",
                        help="list gateway model aliases (authenticated /models) and exit")
    parser.add_argument("--verbose", action="store_true", help="show tracebacks on error")
    return parser


def _resolve_protocol(config, probe_cache: ProbeCache, timeout: float):
    """Resolve auto/text/native for the configured alias (probe cached per alias)."""
    probe_result = None
    resolved = config.protocol
    if resolved == "auto":
        # Probe with the CLI timeout: this router can be slow to first token.
        probe_result = probe_cache.get(config)
        resolved = "native" if probe_result.native_tools else "text"
    elif resolved not in ("text", "native"):
        print(
            f"lean: unknown protocol {config.protocol!r} in config; using text",
            file=sys.stderr,
        )
        resolved = "text"
    if probe_result is not None:
        print(
            f"lean: probe {config.model}: streaming={probe_result.streaming} "
            f"native_tools={probe_result.native_tools} "
            f"tool_call_index={probe_result.tool_call_index} -> {resolved}"
            + (f" error={probe_result.error}" if probe_result.error else ""),
            file=sys.stderr,
        )
    return resolved, probe_result


def _config_overrides(args: argparse.Namespace) -> dict:
    overrides: dict[str, object] = {}
    if args.model is not None:
        overrides["model"] = args.model
    if args.base_url is not None:
        overrides["base_url"] = args.base_url
    if args.protocol is not None:
        overrides["protocol"] = args.protocol
    if args.window is not None:
        overrides["window"] = args.window
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(overrides=_config_overrides(args))
    except Exception as exc:  # ConfigError and friends: show the message, not a stack
        if args.verbose:
            raise
        print(f"lean: configuration error: {exc}", file=sys.stderr)
        return 2

    if args.list_models:
        supervisor = RouterSupervisor(
            config, on_event=lambda e: print(f"lean: router {e}", file=sys.stderr)
        )
        previous_signals = supervisor.install_signal_handlers()
        try:
            supervisor.ensure_running()
            models = list_models(config, timeout=args.timeout)
        except GatewayError as exc:
            print(f"lean: {exc}", file=sys.stderr)
            return 1
        finally:
            supervisor.restore_signal_handlers(previous_signals)
            supervisor.stop()
        for alias in models:
            print(alias)
        return 0

    workspace = Path.cwd()
    try:
        system_prompt = build_system_prompt(workspace)
    except Exception as exc:
        if args.verbose:
            raise
        print(f"lean: could not build system prompt: {exc}", file=sys.stderr)
        return 2

    if args.show_prompt_stats:
        print(format_prompt_stats(system_prompt))
        if not args.one_shot:
            return 0 if estimate_tokens(system_prompt) <= BUDGET_TOKENS else 1

    if not args.one_shot:
        approver = None
        if not args.approve_all:
            approver = InteractiveApprover(output_fn=lambda text: print(text, file=sys.stderr))
        ctx = ToolContext(
            workspace=workspace,
            approve_all=args.approve_all,
            approver=approver,
            timeout=args.timeout,
        )
        supervisor = RouterSupervisor(config)
        previous_signals = supervisor.install_signal_handlers()
        try:
            return run_repl(
                config=config,
                workspace=workspace,
                system_prompt=system_prompt,
                ctx=ctx,
                supervisor=supervisor,
                max_turns=args.max_turns,
                timeout=args.timeout,
            )
        finally:
            supervisor.restore_signal_handlers(previous_signals)

    session_path = (
        Path(args.session_file)
        if args.session_file
        else sessions_dir() / f"{new_session_id(args.one_shot)}.jsonl"
    )
    approver = None
    if args.ask and not args.approve_all:
        approver = InteractiveApprover(output_fn=lambda text: print(text, file=sys.stderr))
    ctx = ToolContext(
        workspace=workspace,
        approve_all=args.approve_all,
        approver=approver,
        timeout=args.timeout,
        backups_dir=session_path.parent / "backups" / session_path.stem,
    )
    router_events: list[dict] = []
    supervisor = RouterSupervisor(config, on_event=router_events.append)
    previous_signals = supervisor.install_signal_handlers()
    supervisor.ensure_running()
    # Protocol resolution: --protocol/config forces text|native; auto probes
    # the alias once (cached per alias) and native wins only if it passes.
    probe_cache = ProbeCache(probe_fn=lambda cfg: probe_gateway(cfg, timeout=args.timeout))
    resolved_protocol, probe_result = _resolve_protocol(config, probe_cache, args.timeout)
    model_fn = make_model_fn(
        config, timeout=args.timeout, protocol=resolved_protocol, supervisor=supervisor
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": args.one_shot},
    ]

    writer = SessionWriter(session_path)
    router_flushed = 0

    def emit(event: dict) -> None:
        writer.append(event)
        print(json.dumps(event, ensure_ascii=False), flush=True)

    try:
        emit(
            {
                "type": "session.meta",
                "id": session_path.stem,
                "cwd": str(workspace),
                "model": config.model,
                "protocol": resolved_protocol,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        for router_event in router_events:
            emit(router_event)
        router_flushed = len(router_events)
        emit({"type": "user", "text": args.one_shot})
        if probe_result is not None:
            emit(
                {
                    "type": "probe",
                    "alias": config.model,
                    "streaming": probe_result.streaming,
                    "native_tools": probe_result.native_tools,
                    "tool_call_index": probe_result.tool_call_index,
                    "protocol": resolved_protocol,
                    "error": probe_result.error,
                }
            )
        result = run_loop(
            messages,
            model_fn,
            ctx,
            max_turns=args.max_turns,
            window=config.window,
            compact_first=args.compact,
            on_event=emit,
        )
    except GatewayError as exc:
        emit({"type": "error", "error": str(exc)})
        print(f"lean: {exc}", file=sys.stderr)
        return 1
    finally:
        supervisor.restore_signal_handlers(previous_signals)
        supervisor.stop()
        for router_event in router_events[router_flushed:]:
            emit(router_event)
        writer.close()

    if result.outcome is Outcome.COMPACT:
        print(
            "lean: context limit reached even after compaction "
            "(prune/trim/summarize); history still exceeds the model window",
            file=sys.stderr,
        )
        return 1
    if result.error is not None:
        print(f"lean: stopped: {result.error}", file=sys.stderr)
        return 1
    return 0
