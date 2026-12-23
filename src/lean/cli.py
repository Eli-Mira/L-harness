"""Command-line interface for lean.

- ``--show-prompt-stats``: per-section baseline-prompt token counts (M0).
- ``--one-shot "task"``: headless loop against the gateway; session events
  are written as JSONL to the session file and echoed to stdout (M1).
  Non-interactive, so shell commands run only with explicit ``--approve-all``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config, sessions_dir
from .gateway import GatewayError, make_model_fn
from .loop import Outcome, run_loop
from .prompt import BUDGET_TOKENS, build_system_prompt, estimate_tokens, format_prompt_stats
from .session import SessionWriter, new_session_id
from .tools import InteractiveApprover, ToolContext


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lean", description="Ultra-lean terminal coding harness.")
    parser.add_argument("--model", default=None, help="model alias (default: config/env)")
    parser.add_argument("--base-url", default=None, help="gateway base URL including /v1")
    parser.add_argument("--protocol", choices=["text", "native"], default=None)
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
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=120.0, help="gateway/tool timeout seconds")
    parser.add_argument("--verbose", action="store_true", help="show tracebacks on error")
    return parser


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

    if args.protocol == "native":
        print("lean: the native tool protocol arrives in M3; use --protocol text", file=sys.stderr)
        return 2

    try:
        config = load_config(overrides=_config_overrides(args))
    except Exception as exc:  # ConfigError and friends: show the message, not a stack
        if args.verbose:
            raise
        print(f"lean: configuration error: {exc}", file=sys.stderr)
        return 2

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
        print(
            'lean: interactive mode is not implemented yet; use --one-shot "task" '
            "or --show-prompt-stats",
            file=sys.stderr,
        )
        return 2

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
    model_fn = make_model_fn(config, timeout=args.timeout)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": args.one_shot},
    ]

    writer = SessionWriter(session_path)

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
                "protocol": config.protocol,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        emit({"type": "user", "text": args.one_shot})
        result = run_loop(
            messages,
            model_fn,
            ctx,
            max_turns=args.max_turns,
            window=config.window,
            on_event=emit,
        )
    except GatewayError as exc:
        emit({"type": "error", "error": str(exc)})
        print(f"lean: {exc}", file=sys.stderr)
        return 1
    finally:
        writer.close()

    if result.outcome is Outcome.COMPACT:
        print("lean: context limit reached; compaction arrives in M4", file=sys.stderr)
        return 1
    if result.error is not None:
        print(f"lean: stopped: {result.error}", file=sys.stderr)
        return 1
    return 0
