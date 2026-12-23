"""Minimal gateway client (urllib, stdlib only): streaming chat + /models.

M1 scope: one blocking streaming request per turn, SSE ``data:`` parsing
tolerant of ``[DONE]`` and missing usage, HTTP errors mapped to a typed
``GatewayError`` with an actionable hint. Retry/backoff, the capability
probe, and the native protocol land in M3 (research Q7). The API key is
sent as a Bearer header and never logged or included in errors.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import Config
from .loop import ModelFn, ModelReply


class GatewayError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message

    @property
    def hint(self) -> str:
        if self.status == 401:
            return "gateway rejected the API key — check LEAN_API_KEY or ~/.config/lean/gateway.key"
        if self.status == 404:
            return "model alias not found — check the alias or list models with --show-prompt-stats off; see /models in M3"
        if self.status == 429:
            return "rate limited — wait and retry"
        if self.status == 0:
            return "check the gateway is running at the configured base URL"
        return ""

    def __str__(self) -> str:
        base = f"gateway HTTP {self.status}: {self.message}" if self.status else self.message
        return f"{base} ({self.hint})" if self.hint else base


def _headers(config: Config, extra: dict | None = None) -> dict:
    headers = dict(extra or {})
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    return headers


def _open(config: Config, request: urllib.request.Request, timeout: float):
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            body = ""
        raise GatewayError(exc.code, body.strip() or exc.reason) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise GatewayError(0, f"cannot reach gateway at {config.base_url}: {exc}") from exc


def list_models(config: Config, *, timeout: float = 30.0) -> list[str]:
    request = urllib.request.Request(
        config.base_url.rstrip("/") + "/models",
        headers=_headers(config),
        method="GET",
    )
    with _open(config, request, timeout) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    return [str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]


def _parse_sse(response) -> ModelReply:
    parts: list[str] = []
    finish_reason: str | None = None
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else str(raw_line).strip()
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
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                parts.append(content)
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
    return ModelReply("".join(parts), finish_reason)


def _parse_json_body(response) -> ModelReply:
    payload = json.loads(response.read().decode("utf-8", errors="replace"))
    choices = payload.get("choices") or [{}]
    first = choices[0] if choices else {}
    message = first.get("message") or {}
    return ModelReply(str(message.get("content", "")), first.get("finish_reason"))


def chat_reply(config: Config, messages: list[dict], *, timeout: float = 120.0) -> ModelReply:
    body = json.dumps(
        {"model": config.model, "messages": messages, "stream": True}
    ).encode("utf-8")
    request = urllib.request.Request(
        config.base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers=_headers(config, {"Content-Type": "application/json", "Accept": "text/event-stream"}),
        method="POST",
    )
    with _open(config, request, timeout) as response:
        content_type = ""
        try:
            content_type = response.headers.get("Content-Type", "") or ""
        except Exception:
            content_type = ""
        if "text/event-stream" in content_type:
            return _parse_sse(response)
        return _parse_json_body(response)


def make_model_fn(config: Config, *, timeout: float = 120.0) -> ModelFn:
    def _model_fn(messages: list[dict]) -> ModelReply:
        return chat_reply(config, messages, timeout=timeout)

    return _model_fn
