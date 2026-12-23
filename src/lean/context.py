"""Context management (research Q4): repair, prune, trim, summarize.

Tier 0 — ``repair_history`` makes a message list safe to (re)send:

- orphan tool results (an observation user message with no preceding
  assistant tool call) are dropped;
- an assistant tool-call block with no following observation gets a
  synthesized error observation, so the call/result pairing is intact;
- an assistant message ending in an unclosed tool fence (truncated call
  that was nevertheless recorded) has the incomplete block stripped.

Tiers 1-3 — ``compact_history`` (M4), checked before every model send:

1. Prune: tool results older than 15 tool turns become short stubs
   (header + first line + elided count). Zero model calls.
2. Trim: above 80% of the window, drop middle turn-units, keeping the
   system prompt, the original goal, and the most recent units.
3. Summarize: above 90% (or forced, e.g. after a gateway context-length
   error), replace the middle with one model-produced summary
   (Goal/Files/Decisions/Next) plus the last few messages. If the model
   fails to summarize, fall back to trimming — never loop on it.

Everything here is pure over message lists; the loop applies results and
records ``compact`` session events. Token estimates use chars/3.5 + 4/msg.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .prompt import estimate_tokens
from .protocol import _FENCE_RE, _loads_with_repair

_OBS_RE = re.compile(r"^\[([A-Za-z0-9_-]+) (?:exit \d+|ok|failed)\]")
_ANY_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)")
_CANDIDATE_TAGS = {"tool", "json", ""}


def _is_observation(content: str) -> bool:
    return bool(_OBS_RE.match(content))


def _last_tool_block(content: str) -> tuple[bool, str]:
    """(has a parseable tool block, its tool name or 'tool')."""
    found = False
    name = "tool"
    for match in _FENCE_RE.finditer(content):
        if match.group(1).lower() not in _CANDIDATE_TAGS:
            continue
        try:
            obj = _loads_with_repair(match.group(2))
        except Exception:
            continue
        candidate = obj.get("name") or obj.get("tool")
        if isinstance(candidate, str) and candidate.strip():
            found = True
            name = candidate.strip()
    return found, name


def _strip_incomplete_fence(content: str) -> tuple[str, bool]:
    """Cut an unclosed tool-ish fence at the end; True if anything was cut."""
    open_tag: str | None = None
    open_start: int | None = None
    last_open_end = 0
    for marker in _ANY_FENCE_RE.finditer(content):
        if open_tag is None:
            open_tag = marker.group(1).lower()
            open_start = marker.start()
            last_open_end = marker.end()
        else:
            open_tag = None
            open_start = None
    if open_tag is None or open_start is None:
        return content, False
    if open_tag not in _CANDIDATE_TAGS:
        return content, False
    body = content[last_open_end:].strip()
    if open_tag == "" and not (body.startswith("{") or '"name"' in body):
        return content, False  # untagged prose fence, not a tool call
    kept = content[:open_start].rstrip()
    notice = "[incomplete tool call dropped by history repair]"
    return (f"{kept}\n{notice}" if kept else notice), True


def repair_history(messages: list[dict]) -> tuple[list[dict], list[str]]:
    """Return (repaired messages, human-readable repair notes)."""
    out: list[dict] = []
    repairs: list[str] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        content = str(message.get("content", ""))

        if role == "user" and _is_observation(content):
            previous = out[-1] if out else None
            previous_has_tool = bool(
                previous is not None
                and previous.get("role") == "assistant"
                and _last_tool_block(str(previous.get("content", "")))[0]
            )
            if not previous_has_tool:
                repairs.append(f"dropped orphan tool result: {content[:60]}")
                continue
            out.append(dict(message))
            continue

        if role == "assistant":
            stripped_content, stripped = _strip_incomplete_fence(content)
            if stripped:
                repairs.append("stripped incomplete tool-call fence from assistant message")
                content = stripped_content
            entry = dict(message)
            entry["content"] = content
            out.append(entry)
            has_tool, name = _last_tool_block(content)
            if has_tool:
                following = messages[index + 1] if index + 1 < len(messages) else None
                following_ok = bool(
                    following is not None
                    and following.get("role") == "user"
                    and _is_observation(str(following.get("content", "")))
                )
                if not following_ok:
                    out.append(
                        {
                            "role": "user",
                            "content": (
                                f"[{name} failed]\n"
                                "error: tool result missing (history repaired); "
                                "re-issue the call if still needed"
                            ),
                        }
                    )
                    repairs.append(f"synthesized missing tool result for {name}")
            continue

        out.append(dict(message))
    return out, repairs


# ---------------------------------------------------------------------------
# Token estimation + prune / trim / summarize tiers (M4)
# ---------------------------------------------------------------------------

PRUNE_MAX_AGE_TURNS = 15
TRIM_FRACTION = 0.8
SUMMARIZE_FRACTION = 0.9
SUMMARY_TAIL_MESSAGES = 5
_TRANSCRIPT_MAX_CHARS = 12_000
_TRANSCRIPT_MSG_MAX_CHARS = 500

SUMMARY_SYSTEM_PROMPT = (
    "You summarize a coding-agent session for continuation. Reply with exactly "
    "these headings, each on its own line group:\n"
    "Goal: ...\n"
    "Files: ...\n"
    "Decisions: ...\n"
    "Next: ...\n"
    "Preserve file paths and pending steps verbatim. Under 300 words."
)


def estimate_messages_tokens(messages: list[dict]) -> int:
    """Chars/3.5 per message + 4/msg overhead (research Q4; no tokenizer dep)."""
    return sum(estimate_tokens(str(m.get("content", ""))) + 4 for m in messages)


@dataclass
class CompactionResult:
    messages: list[dict]
    action: str  # "none" | "prune" | "trim" | "summarize"
    notes: list[str]
    summary: str | None
    tokens_before: int
    tokens_after: int


def compact_event(result: CompactionResult) -> dict:
    """Session event for a compaction (research Q5 `compact` event shape)."""
    return {
        "type": "compact",
        "action": result.action,
        "summary": result.summary,
        "tokens_before": result.tokens_before,
        "tokens_after": result.tokens_after,
        "notes": result.notes,
    }


def _units(messages: list[dict]) -> list[list[dict]]:
    """Group messages into turn units; a tool call + its observations stay together."""
    units: list[list[dict]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        content = str(message.get("content", ""))
        if message.get("role") == "assistant" and _last_tool_block(content)[0]:
            unit = [message]
            following = index + 1
            while (
                following < len(messages)
                and messages[following].get("role") == "user"
                and _is_observation(str(messages[following].get("content", "")))
            ):
                unit.append(messages[following])
                following += 1
            units.append(unit)
            index = following
        else:
            units.append([message])
            index += 1
    return units


def _is_stub(content: str) -> bool:
    return "\n[elided " in content


def _stub_observation(content: str) -> str:
    close = content.find("]")
    header = content[: close + 1] if close >= 0 else "[tool]"
    body = content[close + 1 :].lstrip("\n") if close >= 0 else content
    lines = [line for line in body.splitlines() if line.strip()]
    first = lines[0][:120] if lines else ""
    marker = f"[elided {len(content)} chars — rerun to see]"
    return f"{header}\n{first}\n{marker}" if first else f"{header}\n{marker}"


def prune_history(
    messages: list[dict], *, max_age_turns: int = PRUNE_MAX_AGE_TURNS
) -> tuple[list[dict], list[str]]:
    """Stub tool results older than ``max_age_turns`` tool turns (tier 1)."""
    units = _units(messages)

    def _is_tool_unit(unit: list[dict]) -> bool:
        return (
            len(unit) > 1
            and unit[0].get("role") == "assistant"
            and _last_tool_block(str(unit[0].get("content", "")))[0]
        )

    total_turns = sum(1 for unit in units if _is_tool_unit(unit))
    out: list[dict] = []
    notes: list[str] = []
    turn_no = 0
    for unit in units:
        tool_unit = _is_tool_unit(unit)
        if tool_unit:
            turn_no += 1
        age = total_turns - turn_no if tool_unit else -1
        for position, message in enumerate(unit):
            content = str(message.get("content", ""))
            if (
                tool_unit
                and position >= 1
                and message.get("role") == "user"
                and _is_observation(content)
                and age > max_age_turns
                and not _is_stub(content)
            ):
                entry = dict(message)
                entry["content"] = _stub_observation(content)
                out.append(entry)
                notes.append(f"pruned tool result from turn {turn_no}")
            else:
                out.append(dict(message))
    return out, notes


def _split_head_middle_tail(
    messages: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Head = [system?] + first user (the goal); tail = last units (<=5 msgs)."""
    head: list[dict] = []
    index = 0
    if messages and messages[0].get("role") == "system":
        head.append(messages[0])
        index = 1
    if index < len(messages) and messages[index].get("role") == "user":
        head.append(messages[index])
        index += 1
    rest = messages[index:]
    units = _units(rest)
    tail_units: list[list[dict]] = []
    count = 0
    for unit in reversed(units):
        if count and count + len(unit) > SUMMARY_TAIL_MESSAGES:
            break
        tail_units.append(unit)
        count += len(unit)
    tail_units.reverse()
    tail = [message for unit in tail_units for message in unit]
    middle_units = units[: len(units) - len(tail_units)]
    middle = [message for unit in middle_units for message in unit]
    return head, middle, tail


def trim_history(
    messages: list[dict], window: int, *, target_fraction: float = TRIM_FRACTION
) -> tuple[list[dict], list[str]]:
    """Drop middle turn-units down to ``target_fraction`` of window (tier 2)."""
    head, _middle, _tail = _split_head_middle_tail(messages)
    rest = messages[len(head) :]
    units = _units(rest)
    budget = int(window * target_fraction) - estimate_messages_tokens(head)
    kept_units: list[list[dict]] = []
    used = 0
    for unit in reversed(units):
        unit_tokens = estimate_messages_tokens(unit)
        if kept_units and used + unit_tokens > budget:
            break
        kept_units.append(unit)
        used += unit_tokens
    kept_units.reverse()
    kept_count = sum(len(unit) for unit in kept_units)
    dropped = len(rest) - kept_count
    if dropped <= 0:
        return [dict(m) for m in messages], []
    kept: list[dict] = [dict(m) for m in head]
    kept.append({"role": "user", "content": "[middle turns trimmed to fit context]"})
    kept.extend(dict(m) for unit in kept_units for m in unit)
    return kept, [f"trimmed {dropped} middle messages"]


def _try_summarize(
    messages: list[dict], summarize_fn: Callable[[list[dict]], object]
) -> tuple[list[dict], str, str] | None:
    """One guarded summary call; None on empty middle or any model failure."""
    head, middle, tail = _split_head_middle_tail(messages)
    if not middle:
        return None
    lines = [
        f"{message.get('role')}: {str(message.get('content', ''))[:_TRANSCRIPT_MSG_MAX_CHARS]}"
        for message in middle
    ]
    transcript = "\n".join(lines)
    if len(transcript) > _TRANSCRIPT_MAX_CHARS:
        transcript = transcript[:_TRANSCRIPT_MAX_CHARS] + "\n[transcript truncated]"
    request = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": transcript},
    ]
    try:
        reply = summarize_fn(request)
    except Exception:
        return None  # guard: a failing model must never break the loop
    summary = reply if isinstance(reply, str) else str(getattr(reply, "text", "") or "")
    summary = summary.strip()
    if not summary:
        return None
    new_messages = (
        [dict(m) for m in head]
        + [{"role": "user", "content": f"[summary of earlier turns]\n{summary}"}]
        + [dict(m) for m in tail]
    )
    return new_messages, summary, f"summarized {len(middle)} messages"


def compact_history(
    messages: list[dict],
    *,
    window: int,
    summarize_fn: Callable[[list[dict]], object] | None = None,
    force: bool = False,
) -> CompactionResult:
    """Apply repair -> prune -> (trim | summarize) tiers for ``window`` tokens.

    Summarize wins above 90% (or when forced, e.g. after a gateway
    context-length error); trim covers the 80-90% band and is also the
    fallback when summarizing fails or is unavailable.

    Assumes ``messages`` was already repaired once by the caller
    (``run_loop``); this function does not re-run ``repair_history``.
    """
    notes: list[str] = []
    tokens_before = estimate_messages_tokens(messages)
    current = messages

    pruned, prune_notes = prune_history(current)
    if prune_notes:
        notes += prune_notes
        current = pruned
    after_prune = estimate_messages_tokens(current)

    def finish(action: str, summary: str | None = None) -> CompactionResult:
        return CompactionResult(
            current, action, list(notes), summary,
            tokens_before, estimate_messages_tokens(current),
        )

    if force or after_prune > window * SUMMARIZE_FRACTION:
        if summarize_fn is not None:
            attempt = _try_summarize(current, summarize_fn)
            if attempt is not None:
                new_messages, summary, note = attempt
                notes.append(note)
                return CompactionResult(
                    new_messages, "summarize", list(notes), summary,
                    tokens_before, estimate_messages_tokens(new_messages),
                )
        trimmed, trim_notes = trim_history(current, window)
        if trim_notes:
            notes += trim_notes
            current = trimmed
            return finish("trim")
        return finish("prune" if prune_notes else "none")

    if after_prune > window * TRIM_FRACTION:
        trimmed, trim_notes = trim_history(current, window)
        if trim_notes:
            notes += trim_notes
            current = trimmed
            return finish("trim")
        return finish("prune" if prune_notes else "none")

    return finish("prune" if prune_notes else "none")
