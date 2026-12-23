"""Text tool-call protocol: one fenced JSON block per turn.

Contract (research Q2, text-first):

- The model replies with brief reasoning plus exactly one fenced block tagged
  ``tool`` (``json`` and untagged fences whose body is a JSON object are also
  accepted) containing ``{"name": "<tool>", "args": {...}}``.
- If several candidate blocks appear, the **last** one wins.
- A reply with no candidate block is a final answer (``Done``), as is an
  explicit ``{"name": "done", ...}`` block.
- For ``bash``, ``args`` may be a plain string command (normalized to
  ``{"command": ...}``).
- Malformed JSON gets bounded repairs (extract outermost object, strip
  trailing commas, Python-literal dicts). Unrepairable blocks raise
  ``MalformedToolCall``.
- An unclosed ``tool`` fence, or any tool block arriving with
  ``finish_reason="length"``, raises ``TruncatedToolCall``: the call must fail,
  never execute (mini-swe-agent / Pi rule).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass


class ProtocolError(Exception):
    """Base class for reply-parse failures."""


class TruncatedToolCall(ProtocolError):
    """The tool call was cut off mid-stream; fail it, never execute it."""


class MalformedToolCall(ProtocolError):
    """The tool block could not be parsed or repaired into a call."""

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict


@dataclass(frozen=True)
class Done:
    text: str


_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)\s*\n(.*?)```", re.DOTALL)
_ANY_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)")
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
_CANDIDATE_TAGS = {"tool", "json", ""}


def _ends_inside_tool_fence(text: str) -> bool:
    """True if the text ends inside an unclosed tool-ish fence."""
    open_tag: str | None = None
    for marker in _ANY_FENCE_RE.finditer(text):
        if open_tag is None:
            open_tag = marker.group(1).lower()
        else:
            open_tag = None
    if open_tag is None:
        return False
    if open_tag not in _CANDIDATE_TAGS:
        return False
    # Body after the final opening fence looks like a partial JSON object.
    last_open = None
    for marker in _ANY_FENCE_RE.finditer(text):
        last_open = marker
    if last_open is None:
        return False
    body = text[last_open.end() :].strip()
    return body.startswith("{") or '"name"' in body


def _loads_with_repair(raw: str) -> dict:
    """Parse JSON with bounded repairs; raise MalformedToolCall if all fail."""
    text = raw.strip()
    attempts: list[str] = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        attempts.append(text[start : end + 1])
    attempts.append(_TRAILING_COMMA_RE.sub(r"\1", attempts[-1]))
    for candidate in attempts:
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj
    try:
        obj = ast.literal_eval(text)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        obj = None
    if isinstance(obj, dict):
        return obj
    raise MalformedToolCall("tool block is not valid JSON (repairs exhausted)", raw=text[:500])


def _to_outcome(obj: dict, raw: str) -> ToolCall | Done:
    name = obj.get("name") or obj.get("tool")
    if not isinstance(name, str) or not name.strip():
        raise MalformedToolCall('tool block must contain a string "name"', raw=raw[:500])
    name = name.strip()
    args = obj.get("args", {})
    if name == "done":
        if isinstance(args, dict):
            text = str(args.get("text") or args.get("summary") or obj.get("text") or "done")
        else:
            text = str(args or obj.get("text") or "done")
        return Done(text)
    if isinstance(args, str):
        if name == "bash":
            return ToolCall(name, {"command": args})
        try:
            parsed = json.loads(args)
        except (json.JSONDecodeError, ValueError) as exc:
            raise MalformedToolCall(f"args for {name!r} is a string that is not JSON", raw=raw[:500]) from exc
        if not isinstance(parsed, dict):
            raise MalformedToolCall(f"args for {name!r} must be a JSON object", raw=raw[:500])
        args = parsed
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise MalformedToolCall(f"args for {name!r} must be a JSON object", raw=raw[:500])
    return ToolCall(name, args)


def _looks_like_call(obj: dict) -> bool:
    """A fence is a call only if it carries a non-empty tool name."""
    name = obj.get("name") or obj.get("tool")
    return isinstance(name, str) and bool(name.strip())


def parse_reply(text: str, finish_reason: str | None = None) -> ToolCall | Done:
    """Parse one model reply into a ToolCall or Done. Raises ProtocolError."""
    candidates: list[tuple[str, str]] = []
    for match in _FENCE_RE.finditer(text):
        tag = match.group(1).lower()
        if tag in _CANDIDATE_TAGS:
            candidates.append((tag, match.group(2)))

    if _ends_inside_tool_fence(text):
        raise TruncatedToolCall(
            "reply ends inside an unclosed tool block (truncated); "
            "re-issue the call concisely in a complete fenced block"
        )
    # Walk newest-first. An explicitly tagged ```tool block is authoritative:
    # malformed content there is a protocol error. Untagged/```json fences are
    # only calls when they parse to a dict with a real name - otherwise they
    # are prose (a code sample or a quoted example) and must not execute.
    for tag, raw in reversed(candidates):
        try:
            obj = _loads_with_repair(raw)
        except MalformedToolCall:
            if tag == "tool":
                raise
            continue
        if tag != "tool" and not _looks_like_call(obj):
            continue
        if finish_reason == "length":
            raise TruncatedToolCall(
                "stream ended with finish_reason=length and a partial tool call; "
                "the call was not executed — re-issue it concisely"
            )
        return _to_outcome(obj, raw)
    return Done(text.strip())


class NativeAccumulator:
    """Accumulates streamed OpenAI ``tool_calls`` deltas into ToolCalls.

    Deltas are merged by ``index`` when present. Some compatible endpoints
    omit ``index`` entirely (simonw/llm 0.37.3 bug): then deltas append to
    the last call, which is the only sane interpretation of that stream.
    Function name/arguments may themselves arrive split across chunks.
    """

    def __init__(self) -> None:
        self._text_parts: list[str] = []
        self._calls: list[dict[str, str]] = []
        self.finish_reason: str | None = None
        self.data_chunks = 0
        self._saw_tool_delta = False
        self._all_indexed = True

    @property
    def text(self) -> str:
        return "".join(self._text_parts)

    @property
    def tool_call_index_present(self) -> bool:
        return self._saw_tool_delta and self._all_indexed

    def _slot(self, index: object) -> dict[str, str]:
        if index is None:
            self._all_indexed = False
            if not self._calls:
                self._calls.append({"id": "", "name": "", "args": ""})
            return self._calls[-1]
        try:
            position = max(int(index), 0)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            self._all_indexed = False
            if not self._calls:
                self._calls.append({"id": "", "name": "", "args": ""})
            return self._calls[-1]
        while len(self._calls) <= position:
            self._calls.append({"id": "", "name": "", "args": ""})
        return self._calls[position]

    def feed_choice(self, choice: dict) -> None:
        self.data_chunks += 1
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str):
            self._text_parts.append(content)
        for tool_delta in delta.get("tool_calls") or []:
            if not isinstance(tool_delta, dict):
                continue
            self._saw_tool_delta = True
            slot = self._slot(tool_delta.get("index"))
            function = tool_delta.get("function") or {}
            if isinstance(function.get("name"), str):
                slot["name"] += function["name"]
            if isinstance(function.get("arguments"), str):
                slot["args"] += function["arguments"]
            if isinstance(tool_delta.get("id"), str) and tool_delta["id"]:
                slot["id"] = tool_delta["id"]
        if choice.get("finish_reason"):
            self.finish_reason = str(choice["finish_reason"])

    def finish(self) -> tuple[str, tuple[ToolCall, ...], str | None]:
        calls: list[ToolCall] = []
        for slot in self._calls:
            if not slot["name"]:
                continue
            raw = slot["args"].strip() or "{}"
            try:
                args = json.loads(raw)
            except (json.JSONDecodeError, ValueError) as exc:
                raise MalformedToolCall(
                    f"native tool call arguments for {slot['name']!r} are not valid JSON",
                    raw=raw[:300],
                ) from exc
            if not isinstance(args, dict):
                raise MalformedToolCall(
                    f"native tool call arguments for {slot['name']!r} must be a JSON object",
                    raw=raw[:300],
                )
            calls.append(ToolCall(slot["name"], args))
        return self.text, tuple(calls), self.finish_reason


def format_error_message(error: ProtocolError) -> str:
    """User-role correction message sent after a parse failure (re-prompt once)."""
    return (
        "Your last reply could not be used as a tool call.\n"
        f"Problem: {error}\n"
        "Reply again with brief reasoning, then exactly one fenced block tagged "
        "tool containing one JSON object like "
        '{"name": "bash", "args": {"command": "ls"}}, '
        "or finish with plain text and no tool block."
    )
