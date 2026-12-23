"""History repair (research Q4 tier 0 / M3 item 6).

``repair_history`` makes a message list safe to (re)send to a model:

- orphan tool results (an observation user message with no preceding
  assistant tool call) are dropped;
- an assistant tool-call block with no following observation gets a
  synthesized error observation, so the call/result pairing is intact;
- an assistant message ending in an unclosed tool fence (truncated call
  that was nevertheless recorded) has the incomplete block stripped.

Repair is pure and idempotent: repairing a repaired history is a no-op.
Token estimation and prune/trim/summarize tiers live in the loop (M4);
this module only fixes structural damage.
"""

from __future__ import annotations

import re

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
