"""Fake OpenAI-compatible gateway for tests (stdlib http.server only).

Serves canned SSE chat-completion streams. Each POST to
``/v1/chat/completions`` consumes the next scripted reply from the list
(a reply is either plain text, or ``{"text": ..., "finish_reason": ...}``,
or ``{"status": 429}`` for a canned HTTP error). Replies are split into
several SSE deltas so clients must accumulate streaming chunks. When the
script runs out, a plain ``done`` reply is returned.

If ``api_key`` is set, requests without a matching ``Authorization: Bearer``
header get a canned 401 (mirrors the real local gateway's behavior).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _sse_chunks(text: str, finish_reason: str) -> list[bytes]:
    pieces = [text[i : i + 16] for i in range(0, len(text), 16)] or [""]
    out: list[bytes] = []
    for i, piece in enumerate(pieces):
        chunk = {
            "choices": [
                {
                    "delta": {"content": piece},
                    "finish_reason": finish_reason if i == len(pieces) - 1 else None,
                }
            ]
        }
        out.append(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
    out.append(b"data: [DONE]\n\n")
    return out


class _Handler(BaseHTTPRequestHandler):
    server_version = "FakeGateway/1.0"

    def log_message(self, format: str, *args: object) -> None:  # keep test output clean
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        expected = getattr(self.server, "expected_api_key", "")
        if not expected:
            return True
        if self.headers.get("Authorization", "") == f"Bearer {expected}":
            return True
        self._send_json(
            401,
            {
                "error": {
                    "message": "Missing or malformed Authorization header",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        )
        return False

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            if not self._check_auth():
                return
            self._send_json(200, {"data": [{"id": "uncensored-auto"}, {"id": "fake-model"}]})
            return
        self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = {}
        self.server.requests.append(  # type: ignore[attr-defined]
            {"path": self.path, "authorization": self.headers.get("Authorization", ""), "body": body}
        )
        if not self._check_auth():
            return
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        reply = self.server.next_reply()  # type: ignore[attr-defined]
        if isinstance(reply, dict) and "status" in reply:
            self._send_json(
                int(reply["status"]),
                {"error": {"message": str(reply.get("message", "canned error")), "type": "server_error"}},
            )
            return
        if isinstance(reply, dict):
            text = str(reply.get("text", "done"))
            finish = str(reply.get("finish_reason", "stop"))
        else:
            text, finish = str(reply), "stop"
        payload = b"".join(_sse_chunks(text, finish))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class FakeGateway:
    """Context-manager fake gateway bound to an ephemeral localhost port."""

    def __init__(self, replies: list, *, api_key: str = "") -> None:
        self.replies = list(replies)
        self.api_key = api_key
        self.requests: list[dict] = []
        self._index = 0
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def next_reply(self):
        with self._lock:
            if self._index >= len(self.replies):
                return "done"
            reply = self.replies[self._index]
            self._index += 1
            return reply

    @property
    def base_url(self) -> str:
        assert self._server is not None, "gateway not started"
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> "FakeGateway":
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.expected_api_key = self.api_key  # type: ignore[attr-defined]
        server.requests = self.requests  # type: ignore[attr-defined]
        server.next_reply = self.next_reply  # type: ignore[attr-defined]
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> "FakeGateway":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def hello_script() -> list[str]:
    """Canned 3-turn script: create hello.py via bash, run it, finish."""
    create = (
        "I'll create hello.py with a greeting.\n"
        "```tool\n"
        '{"name":"bash","args":{"command":"cat > hello.py <<\'EOF\'\\nprint(\\"hello from lean\\")\\nEOF"}}\n'
        "```"
    )
    run = (
        "Now run it to verify.\n"
        "```tool\n"
        '{"name":"bash","args":{"command":"python3 hello.py"}}\n'
        "```"
    )
    done = "Created hello.py and ran it; output was `hello from lean`. Done."
    return [create, run, done]
