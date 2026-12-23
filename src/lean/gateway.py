"""Gateway client (urllib, stdlib only): streaming chat, /models, probe.

M3 scope (research Q7):

- SSE ``data:`` parsing tolerant of ``[DONE]``, missing usage, and
  missing tool-call ``index`` (see ``lean.protocol.NativeAccumulator``).
- Bounded retry (3 attempts) with exponential backoff on 429/5xx and
  transport errors; ``Retry-After`` honored (capped). 401/404/context
  errors are deterministic and never retried.
- Error mapping: 401 -> key hint, 404 -> ``--list-models`` hint,
  context-length 400 -> ``ContextLengthExceeded`` (loop turns it COMPACT).
- Capability probe per alias: does the endpoint stream, return native
  ``tool_calls`` for a forced ``ping`` call, and carry ``index`` on deltas?
  Verdicts are cached per (base_url, alias) in ``ProbeCache``; the CLI
  picks native only when the probe passes, text otherwise.
- The API key is sent as a Bearer header and never logged or in errors.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

from .config import Config
from .loop import ContextLengthExceeded, ModelFn, ModelReply
from .protocol import MalformedToolCall, NativeAccumulator, ToolCall
from .tools import openai_tool_schemas

_CONTEXT_MARKERS = (
    "context_length",
    "context length",
    "maximum context",
    "context window",
    "too many tokens",
)


class GatewayError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message

    @property
    def hint(self) -> str:
        if self.status == 401:
            return (
                "gateway rejected the API key — check LEAN_API_KEY or "
                "~/.config/uncensored-router.key"
            )
        if self.status == 404:
            return "model alias not found — list known aliases with --list-models"
        if self.status == 429:
            return "rate limited — wait and retry"
        if self.status == 0:
            return "check the gateway is running at the configured base URL"
        return ""

    def __str__(self) -> str:
        base = f"gateway HTTP {self.status}: {self.message}" if self.status else self.message
        return f"{base} ({self.hint})" if self.hint else base


def _is_context_error(status: int, body: str) -> bool:
    if status != 400:
        return False
    lowered = body.lower()
    return any(marker in lowered for marker in _CONTEXT_MARKERS)


def _headers(config: Config, extra: dict | None = None) -> dict:
    headers = dict(extra or {})
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    return headers


def _retry_delay(headers, attempt: int, backoff_base: float) -> float:
    raw = None
    try:
        raw = headers.get("Retry-After") if headers is not None else None
    except Exception:
        raw = None
    if raw:
        try:
            return max(0.0, min(float(raw), 30.0))
        except (TypeError, ValueError):
            pass
    return backoff_base * (2**attempt)


def _open_with_retry(
    config: Config,
    make_request: Callable[[], urllib.request.Request],
    timeout: float,
    *,
    retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    backoff_base: float = 0.5,
):
    attempt = 0
    while True:
        try:
            return urllib.request.urlopen(make_request(), timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                body = ""
            if _is_context_error(exc.code, body):
                raise ContextLengthExceeded(body.strip() or exc.reason) from exc
            if (exc.code == 429 or exc.code >= 500) and attempt < retries:
                sleep(_retry_delay(exc.headers, attempt, backoff_base))
                attempt += 1
                continue
            raise GatewayError(exc.code, body.strip() or exc.reason) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                sleep(backoff_base * (2**attempt))
                attempt += 1
                continue
            raise GatewayError(0, f"cannot reach gateway at {config.base_url}: {exc}") from exc


def list_models(
    config: Config,
    *,
    timeout: float = 30.0,
    retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    backoff_base: float = 0.5,
) -> list[str]:
    def make_request() -> urllib.request.Request:
        return urllib.request.Request(
            config.base_url.rstrip("/") + "/models",
            headers=_headers(config),
            method="GET",
        )

    with _open_with_retry(
        config, make_request, timeout, retries=retries, sleep=sleep, backoff_base=backoff_base
    ) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    return [str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]


def _parse_sse(
    response,
    *,
    deadline_seconds: float = 300.0,
    clock=time.monotonic,
    on_delta: Callable[[str, str], None] | None = None,
) -> tuple[ModelReply, NativeAccumulator]:
    """Parse an SSE stream; returns (reply, accumulator) for probe metadata.

    ``deadline_seconds`` is an overall budget (urllib timeouts are per-read,
    so a trickling stream could otherwise hang forever); exceeding it aborts
    with a clear GatewayError.

    ``on_delta(kind, text)`` receives live ``text``/``reasoning`` deltas for
    UI rendering; the assembled reply is unaffected.
    """
    accumulator = NativeAccumulator()
    started = clock()
    for raw_line in response:
        if clock() - started > deadline_seconds:
            raise GatewayError(
                0, f"gateway stream exceeded {deadline_seconds:g}s overall deadline (aborted)"
            )
        line = (
            raw_line.decode("utf-8", errors="replace").strip()
            if isinstance(raw_line, bytes)
            else str(raw_line).strip()
        )
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            continue  # tolerate keep-alive / malformed chunks
        for choice in chunk.get("choices", []) or []:
            if on_delta is not None and isinstance(choice, dict):
                delta = choice.get("delta") or {}
                if isinstance(delta, dict):
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(reasoning, str) and reasoning:
                        on_delta("reasoning", reasoning)
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        on_delta("text", content)
            accumulator.feed_choice(choice)
    try:
        text, calls, finish = accumulator.finish()
    except MalformedToolCall as exc:
        return (
            ModelReply(accumulator.text, accumulator.finish_reason, (), str(exc)),
            accumulator,
        )
    return ModelReply(text, finish, calls), accumulator


def _parse_json_body(response, *, native: bool) -> ModelReply:
    payload = json.loads(response.read().decode("utf-8", errors="replace"))
    choices = payload.get("choices") or [{}]
    first = choices[0] if choices else {}
    message = first.get("message") or {}
    calls: tuple[ToolCall, ...] = ()
    error: str | None = None
    if native:
        parsed: list[ToolCall] = []
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function") or {}
            name = str(function.get("name", ""))
            raw_args = function.get("arguments", "{}")
            if isinstance(raw_args, dict):
                args = raw_args
            else:
                try:
                    args = json.loads(raw_args or "{}")
                except (json.JSONDecodeError, ValueError):
                    error = f"native tool call arguments for {name!r} are not valid JSON"
                    parsed = []
                    break
            if not name:
                continue
            if not isinstance(args, dict):
                error = f"native tool call arguments for {name!r} must be a JSON object"
                parsed = []
                break
            parsed.append(ToolCall(name, args))
        if error is None:
            calls = tuple(parsed)
    return ModelReply(str(message.get("content", "")), first.get("finish_reason"), calls, error)


def chat_reply(
    config: Config,
    messages: list[dict],
    *,
    timeout: float = 120.0,
    retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    backoff_base: float = 0.5,
    protocol: str = "text",
    max_tokens: int | None = None,
    stream_deadline: float = 300.0,
    extra_tools: list | None = None,
    on_delta: Callable[[str, str], None] | None = None,
) -> ModelReply:
    native = protocol == "native"
    payload: dict = {"model": config.model, "messages": messages, "stream": True}
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if native:
        payload["tools"] = openai_tool_schemas() + list(extra_tools or [])
        payload["tool_choice"] = "auto"
    body = json.dumps(payload).encode("utf-8")

    def make_request() -> urllib.request.Request:
        return urllib.request.Request(
            config.base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers=_headers(config, {"Content-Type": "application/json", "Accept": "text/event-stream"}),
            method="POST",
        )

    with _open_with_retry(
        config, make_request, timeout, retries=retries, sleep=sleep, backoff_base=backoff_base
    ) as response:
        content_type = ""
        try:
            content_type = response.headers.get("Content-Type", "") or ""
        except Exception:
            content_type = ""
        if "text/event-stream" in content_type:
            reply, _accumulator = _parse_sse(
                response, deadline_seconds=stream_deadline, on_delta=on_delta
            )
            if native:
                return reply
            # Text mode: ignore any tool_calls the model emitted unprompted.
            return ModelReply(reply.text, reply.finish_reason)
        return _parse_json_body(response, native=native)


def _is_connection_refused(exc: GatewayError) -> bool:
    if exc.status != 0:
        return False
    text = str(exc)
    return "Connection refused" in text or "Connection reset" in text or "Errno 111" in text


def make_model_fn(
    config: Config,
    *,
    timeout: float = 120.0,
    protocol: str = "text",
    max_tokens: int | None = None,
    retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    stream_deadline: float = 300.0,
    supervisor=None,
    extra_tools: list | None = None,
    on_delta: Callable[[str, str], None] | None = None,
) -> ModelFn:
    def _call(messages: list[dict]) -> ModelReply:
        return chat_reply(
            config, messages,
            timeout=timeout, retries=retries, sleep=sleep,
            protocol=protocol, max_tokens=max_tokens, stream_deadline=stream_deadline,
            extra_tools=extra_tools, on_delta=on_delta,
        )

    def _model_fn(messages: list[dict]) -> ModelReply:
        try:
            return _call(messages)
        except GatewayError as exc:
            # Mid-session connection-refused: restart the router once, retry once.
            if supervisor is not None and _is_connection_refused(exc) and supervisor.restart_once():
                return _call(messages)
            raise

    return _model_fn


@dataclass(frozen=True)
class ProbeResult:
    alias: str
    streaming: bool = False
    native_tools: bool = False
    tool_call_index: bool = False
    error: str | None = None


_PING_TOOL = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "health check tool",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": True},
    },
}


def probe_gateway(config: Config, *, timeout: float = 30.0) -> ProbeResult:
    """One tiny request per alias: streaming? native ping? indexed deltas?

    Never raises: any gateway failure becomes a verdict with ``error``
    set (callers fall back to the text protocol).
    """
    alias = config.model
    payload = {
        "model": alias,
        "messages": [{"role": "user", "content": "ping"}],
        "stream": True,
        "tools": [_PING_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "ping"}},
        "max_tokens": 16,
    }
    body = json.dumps(payload).encode("utf-8")

    def make_request() -> urllib.request.Request:
        return urllib.request.Request(
            config.base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers=_headers(config, {"Content-Type": "application/json", "Accept": "text/event-stream"}),
            method="POST",
        )

    try:
        with _open_with_retry(config, make_request, timeout, retries=0, sleep=lambda _s: None) as response:
            content_type = ""
            try:
                content_type = response.headers.get("Content-Type", "") or ""
            except Exception:
                content_type = ""
            if "text/event-stream" in content_type:
                reply, accumulator = _parse_sse(response, deadline_seconds=timeout)
                return ProbeResult(
                    alias=alias,
                    streaming=accumulator.data_chunks > 0,
                    native_tools=any(call.name == "ping" for call in reply.tool_calls),
                    tool_call_index=accumulator.tool_call_index_present,
                    error=reply.error,
                )
            reply = _parse_json_body(response, native=True)
            return ProbeResult(
                alias=alias,
                streaming=False,
                native_tools=any(call.name == "ping" for call in reply.tool_calls),
                tool_call_index=False,
                error=reply.error,
            )
    except (GatewayError, ContextLengthExceeded) as exc:
        return ProbeResult(alias=alias, error=str(exc))


class ProbeCache:
    """Per-(base_url, alias) verdict cache; switch model -> re-probe."""

    def __init__(self, probe_fn: Callable[[Config], ProbeResult] = probe_gateway) -> None:
        self._probe_fn = probe_fn
        self._cache: dict[tuple[str, str], ProbeResult] = {}

    def get(self, config: Config) -> ProbeResult:
        key = (config.base_url, config.model)
        if key not in self._cache:
            self._cache[key] = self._probe_fn(config)
        return self._cache[key]

    def invalidate(self, alias: str) -> None:
        for key in [k for k in self._cache if k[1] == alias]:
            del self._cache[key]
