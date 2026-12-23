"""The agent loop: model -> parse -> permission -> execute -> observe.

``run_turn`` is a pure function over ``(messages, model_fn, ctx)`` plus the
injected effects (model call, tool execution); it returns new messages,
session events, and a ``continue`` / ``compact`` / ``stop`` outcome
(OpenCode-style, research Q4). ``run_loop`` drives turns until stop, with
the protocol fallback ladder: one re-prompt on parse failure, stop on the
second consecutive failure. Before each send, context tiers (prune /
trim / summarize, ``lean.context``) compact oversized histories; a
gateway context-length error forces one compaction + retry in the same
turn. Other gateway errors propagate to the driver (the CLI surfaces them).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .context import compact_event, compact_history, estimate_messages_tokens, repair_history
from .protocol import (
    Done,
    MalformedToolCall,
    ProtocolError,
    ToolCall,
    TruncatedToolCall,
    format_error_message,
    parse_reply,
)
from .tools import ToolContext, execute_tool

DEFAULT_MAX_TURNS = 10
DEFAULT_DOOM_LIMIT = 3
COMPACT_THRESHOLD = 0.9


class Outcome(Enum):
    CONTINUE = "continue"
    COMPACT = "compact"
    STOP = "stop"


class ContextLengthExceeded(Exception):
    """Raised by the model layer when the gateway rejects for context size.

    The loop answers with a forced compaction (summarize, trim fallback)
    and one retry; only if that makes no progress does it surface COMPACT.
    """

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass(frozen=True)
class ModelReply:
    text: str
    finish_reason: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()  # native protocol (empty in text mode)
    error: str | None = None  # native parse failure surfaced by the gateway layer


@dataclass
class TurnResult:
    outcome: Outcome
    events: list[dict]
    messages_added: list[dict]
    error: str | None = None
    messages: list[dict] | None = None  # full adopted history when compaction happened


@dataclass
class LoopResult:
    outcome: Outcome
    messages: list[dict]
    events: list[dict]
    error: str | None = None
    turns: int = 0


ModelFn = Callable[[list[dict]], ModelReply]


def tool_signature(name: str, args: dict) -> str:
    """Canonical identity of a tool call, for doom-loop detection."""
    return json.dumps({"name": name, "args": args}, sort_keys=True, ensure_ascii=False, default=str)


def _assistant_event(
    text: str,
    tool_call: ToolCall | None = None,
    tool_calls: tuple[ToolCall, ...] = (),
) -> dict:
    """Unified assistant event for both protocols (tool_call + tool_calls)."""
    calls = tool_calls or ((tool_call,) if tool_call is not None else ())
    return {
        "type": "assistant",
        "text": text,
        "tool_call": {"name": calls[0].name, "args": calls[0].args} if calls else None,
        "tool_calls": [{"name": call.name, "args": call.args} for call in calls],
    }


def _streak_len(recent: list[str] | tuple[str, ...], signature: str) -> int:
    streak = 0
    for previous in reversed(recent):
        if previous == signature:
            streak += 1
        else:
            break
    return streak


def _doom_message(call: ToolCall, doom_limit: int) -> str:
    detail = json.dumps(call.args, ensure_ascii=False, default=str)[:120]
    return (
        f"doom loop: identical tool call repeated {doom_limit} times in a row "
        f"({call.name} {detail}); stopped and asking — change approach"
    )


def _render_native_content(text: str, calls: tuple[ToolCall, ...]) -> str:
    """Canonical history form: native calls rendered as text tool blocks."""
    parts = [text] if text.strip() else []
    for call in calls:
        block = json.dumps({"name": call.name, "args": call.args}, ensure_ascii=False)
        parts.append(f"```tool\n{block}\n```")
    return "\n".join(parts)


def _error_turn(
    reply: ModelReply,
    assistant_msg: dict,
    exc: ProtocolError,
    prefix_events: list[dict],
) -> TurnResult:
    correction = {"role": "user", "content": format_error_message(exc)}
    return TurnResult(
        Outcome.CONTINUE,
        prefix_events + [_assistant_event(reply.text, None), {"type": "error", "error": str(exc)}],
        [assistant_msg, correction],
        error=str(exc),
    )


def run_turn(
    messages: list[dict],
    model_fn: ModelFn,
    ctx: ToolContext,
    *,
    window: int = 32768,
    recent_signatures: tuple[str, ...] = (),
    doom_limit: int = DEFAULT_DOOM_LIMIT,
    force_compact: bool = False,
) -> TurnResult:
    # History was repaired once by run_loop before this turn (adopted there);
    # run_turn does not re-repair. This list now carries prefix events
    # (repair is done by the caller; compaction events append below).
    repair_events: list[dict] = []

    compaction = compact_history(
        messages, window=window, summarize_fn=model_fn, force=force_compact
    )
    compaction_happened = compaction.action != "none"
    if compaction_happened:
        repair_events.append(compact_event(compaction))
        messages = compaction.messages

    def finish(result: TurnResult) -> TurnResult:
        if compaction_happened and result.messages is None:
            result.messages = messages + result.messages_added
        return result

    if estimate_messages_tokens(messages) > window * COMPACT_THRESHOLD:
        result = TurnResult(Outcome.COMPACT, repair_events, [])
        result.messages = messages if compaction_happened else None
        return result

    try:
        reply = model_fn(list(messages))
    except ContextLengthExceeded:
        forced = compact_history(messages, window=window, summarize_fn=model_fn, force=True)
        progressed = forced.action != "none" and forced.tokens_after < forced.tokens_before
        if not progressed:
            result = TurnResult(Outcome.COMPACT, repair_events, [])
            result.messages = messages if compaction_happened else None
            return result
        repair_events.append(compact_event(forced))
        messages = forced.messages
        compaction_happened = True
        if estimate_messages_tokens(messages) > window * COMPACT_THRESHOLD:
            result = TurnResult(Outcome.COMPACT, repair_events, [])
            result.messages = messages
            return result
        try:
            reply = model_fn(list(messages))
        except ContextLengthExceeded:
            result = TurnResult(Outcome.COMPACT, repair_events, [])
            result.messages = messages
            return result
    assistant_msg = {"role": "assistant", "content": reply.text}

    # Native parse failure surfaced by the gateway layer: re-prompt, execute nothing.
    if reply.error:
        return finish(_error_turn(reply, assistant_msg, MalformedToolCall(reply.error), repair_events))

    # Native protocol: structured tool calls execute sequentially, in order.
    if reply.tool_calls:
        native_msg = {
            "role": "assistant",
            "content": _render_native_content(reply.text, reply.tool_calls),
        }
        if reply.finish_reason == "length":
            return finish(_error_turn(
                reply, native_msg,
                TruncatedToolCall(
                    "native tool call truncated (finish_reason=length); "
                    "the call was not executed — re-issue it concisely"
                ),
                repair_events,
            ))
        virtual = list(recent_signatures)
        for call in reply.tool_calls:
            signature = tool_signature(call.name, call.args)
            if _streak_len(virtual, signature) + 1 >= doom_limit:
                message = _doom_message(call, doom_limit)
                return finish(TurnResult(
                    Outcome.STOP,
                    repair_events
                    + [_assistant_event(reply.text, None, reply.tool_calls), {"type": "error", "error": message}],
                    [native_msg],
                    error=message,
                ))
            virtual.append(signature)
        events = repair_events + [_assistant_event(reply.text, None, reply.tool_calls)]
        added = [native_msg]
        for call in reply.tool_calls:
            result = execute_tool(call.name, call.args, ctx)  # permission gate lives in tools
            events.append(result.to_event())
            added.append({"role": "user", "content": result.observation_text()})
        return finish(TurnResult(Outcome.CONTINUE, events, added))

    try:
        parsed = parse_reply(reply.text, reply.finish_reason)
    except ProtocolError as exc:
        return finish(_error_turn(reply, assistant_msg, exc, repair_events))

    if isinstance(parsed, Done):
        return finish(TurnResult(
            Outcome.STOP,
            repair_events + [_assistant_event(reply.text, None)],
            [assistant_msg],
        ))

    # Doom-loop guard: refuse to execute the Nth identical call in a row.
    signature = tool_signature(parsed.name, parsed.args)
    if _streak_len(recent_signatures, signature) + 1 >= doom_limit:
        message = _doom_message(parsed, doom_limit)
        return finish(TurnResult(
            Outcome.STOP,
            repair_events
            + [_assistant_event(reply.text, parsed), {"type": "error", "error": message}],
            [assistant_msg],
            error=message,
        ))

    result = execute_tool(parsed.name, parsed.args, ctx)  # permission gate lives in tools
    observation = {"role": "user", "content": result.observation_text()}
    return finish(TurnResult(
        Outcome.CONTINUE,
        repair_events + [_assistant_event(reply.text, parsed), result.to_event()],
        [assistant_msg, observation],
    ))


def run_loop(
    messages: list[dict],
    model_fn: ModelFn,
    ctx: ToolContext,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    window: int = 32768,
    doom_limit: int = DEFAULT_DOOM_LIMIT,
    compact_first: bool = False,
    on_event: Callable[[dict], None] | None = None,
) -> LoopResult:
    current = list(messages)
    all_events: list[dict] = []
    consecutive_errors = 0
    recent_signatures: list[str] = []
    turns = 0
    first_turn = True
    for _ in range(max_turns):
        turns += 1
        repaired, repairs = repair_history(current)
        if repairs:
            current = repaired
            event = {"type": "repair", "repairs": repairs}
            all_events.append(event)
            if on_event is not None:
                on_event(event)
        turn = run_turn(
            current, model_fn, ctx,
            window=window,
            recent_signatures=tuple(recent_signatures),
            doom_limit=doom_limit,
            force_compact=compact_first and first_turn,
        )
        first_turn = False
        current = turn.messages if turn.messages is not None else current + turn.messages_added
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
                if event.get("type") != "assistant":
                    continue
                calls = event.get("tool_calls")
                if not calls and isinstance(event.get("tool_call"), dict):
                    calls = [event["tool_call"]]
                for call in calls or []:
                    if isinstance(call, dict) and "name" in call:
                        recent_signatures.append(tool_signature(str(call["name"]), call.get("args") or {}))
    message = f"stopped: max turns ({max_turns}) exceeded without a final answer"
    return LoopResult(Outcome.STOP, current, all_events, message, turns)
