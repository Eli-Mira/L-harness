"""The agent loop: model -> parse -> permission -> execute -> observe.

``run_turn`` is a pure function over ``(messages, model_fn, ctx)`` plus the
injected effects (model call, tool execution); it returns new messages,
session events, and a ``continue`` / ``compact`` / ``stop`` outcome
(OpenCode-style, research Q4). ``run_loop`` drives turns until stop, with
the protocol fallback ladder: one re-prompt on parse failure, stop on the
second consecutive failure. Gateway errors from ``model_fn`` propagate to
the driver (the CLI owns error surfacing).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .prompt import estimate_tokens
from .protocol import Done, ProtocolError, ToolCall, format_error_message, parse_reply
from .tools import ToolContext, execute_tool

DEFAULT_MAX_TURNS = 10
DEFAULT_DOOM_LIMIT = 3
COMPACT_THRESHOLD = 0.9


class Outcome(Enum):
    CONTINUE = "continue"
    COMPACT = "compact"
    STOP = "stop"


@dataclass(frozen=True)
class ModelReply:
    text: str
    finish_reason: str | None = None


@dataclass
class TurnResult:
    outcome: Outcome
    events: list[dict]
    messages_added: list[dict]
    error: str | None = None


@dataclass
class LoopResult:
    outcome: Outcome
    messages: list[dict]
    events: list[dict]
    error: str | None = None
    turns: int = 0


ModelFn = Callable[[list[dict]], ModelReply]


def estimate_messages_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(str(m.get("content", ""))) + 4 for m in messages)


def tool_signature(name: str, args: dict) -> str:
    """Canonical identity of a tool call, for doom-loop detection."""
    return json.dumps({"name": name, "args": args}, sort_keys=True, ensure_ascii=False, default=str)


def _assistant_event(text: str, tool_call: ToolCall | None) -> dict:
    return {
        "type": "assistant",
        "text": text,
        "tool_call": {"name": tool_call.name, "args": tool_call.args} if tool_call else None,
    }


def run_turn(
    messages: list[dict],
    model_fn: ModelFn,
    ctx: ToolContext,
    *,
    window: int = 32768,
    recent_signatures: tuple[str, ...] = (),
    doom_limit: int = DEFAULT_DOOM_LIMIT,
) -> TurnResult:
    if estimate_messages_tokens(messages) > window * COMPACT_THRESHOLD:
        return TurnResult(Outcome.COMPACT, [], [])

    reply = model_fn(list(messages))
    assistant_msg = {"role": "assistant", "content": reply.text}

    try:
        parsed = parse_reply(reply.text, reply.finish_reason)
    except ProtocolError as exc:
        correction = {"role": "user", "content": format_error_message(exc)}
        return TurnResult(
            Outcome.CONTINUE,
            [_assistant_event(reply.text, None), {"type": "error", "error": str(exc)}],
            [assistant_msg, correction],
            error=str(exc),
        )

    if isinstance(parsed, Done):
        return TurnResult(Outcome.STOP, [_assistant_event(reply.text, None)], [assistant_msg])

    # Doom-loop guard: refuse to execute the Nth identical call in a row.
    signature = tool_signature(parsed.name, parsed.args)
    streak = 0
    for previous in reversed(recent_signatures):
        if previous == signature:
            streak += 1
        else:
            break
    if streak + 1 >= doom_limit:
        detail = json.dumps(parsed.args, ensure_ascii=False, default=str)[:120]
        message = (
            f"doom loop: identical tool call repeated {doom_limit} times in a row "
            f"({parsed.name} {detail}); stopped and asking — change approach"
        )
        return TurnResult(
            Outcome.STOP,
            [_assistant_event(reply.text, parsed), {"type": "error", "error": message}],
            [assistant_msg],
            error=message,
        )

    result = execute_tool(parsed.name, parsed.args, ctx)  # permission gate lives in tools
    observation = {"role": "user", "content": result.observation_text()}
    return TurnResult(
        Outcome.CONTINUE,
        [_assistant_event(reply.text, parsed), result.to_event()],
        [assistant_msg, observation],
    )


def run_loop(
    messages: list[dict],
    model_fn: ModelFn,
    ctx: ToolContext,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    window: int = 32768,
    doom_limit: int = DEFAULT_DOOM_LIMIT,
    on_event: Callable[[dict], None] | None = None,
) -> LoopResult:
    current = list(messages)
    all_events: list[dict] = []
    consecutive_errors = 0
    recent_signatures: list[str] = []
    turns = 0
    for _ in range(max_turns):
        turns += 1
        turn = run_turn(
            current, model_fn, ctx,
            window=window,
            recent_signatures=tuple(recent_signatures),
            doom_limit=doom_limit,
        )
        current = current + turn.messages_added
        for event in turn.events:
            all_events.append(event)
            if on_event is not None:
                on_event(event)
        if turn.outcome is Outcome.STOP:
            return LoopResult(Outcome.STOP, current, all_events, turn.error, turns)
        if turn.outcome is Outcome.COMPACT:
            return LoopResult(Outcome.COMPACT, current, all_events, None, turns)
        if turn.error is not None:
            consecutive_errors += 1
            recent_signatures.clear()  # a parse failure breaks any in-a-row streak
            if consecutive_errors >= 2:
                message = f"stopped after {consecutive_errors} consecutive protocol parse failures: {turn.error}"
                return LoopResult(Outcome.STOP, current, all_events, message, turns)
        else:
            consecutive_errors = 0
            for event in turn.events:
                call = event.get("tool_call") if event.get("type") == "assistant" else None
                if isinstance(call, dict) and "name" in call:
                    recent_signatures.append(tool_signature(str(call["name"]), call.get("args") or {}))
    message = f"stopped: max turns ({max_turns}) exceeded without a final answer"
    return LoopResult(Outcome.STOP, current, all_events, message, turns)
