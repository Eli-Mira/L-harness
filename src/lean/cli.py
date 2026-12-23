"""Command-line interface for lean.

M0: ``--show-prompt-stats`` prints per-section baseline-prompt token counts.
M1 adds the headless one-shot loop (see ``lean.loop``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .prompt import BUDGET_TOKENS, build_system_prompt, estimate_tokens, format_prompt_stats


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

    # One-shot execution lands in M1 (lean.loop); M0 keeps the flag honest.
    print(f"lean: one-shot mode (model={config.model}) is implemented in M1", file=sys.stderr)
    return 2
