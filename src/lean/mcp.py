"""Minimal MCP client over stdio (JSON-RPC 2.0, newline-delimited).

Supports ``initialize``, ``notifications/initialized``, ``tools/list`` and
``tools/call`` with bounded timeouts (select-based reads on the pipe),
server stderr captured to a log file, and clean shutdown. Subprocess
environment starts from the same filtered allowlist as bash
(``lean.tools.filtered_env``) plus only the variables named in the
server's ``env_allow`` config and any explicit ``extra_env``.

Remote MCP over streamable HTTP is deliberately not implemented (see
README follow-up note); stdio covers local servers, which is the
router-adjacent use case this harness targets.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import time
from pathlib import Path

from .config import data_dir
from .tools import filtered_env


class McpError(Exception):
    """Base class for MCP client failures."""


class McpTimeout(McpError):
    """A request exceeded its deadline."""


class McpProtocolError(McpError):
    """Malformed response or JSON-RPC error from the server."""


class McpServerCrashed(McpError):
    """Server exited (EOF / not running) mid-request."""


class McpToolError(McpError):
    """The tool itself reported an error (result.isError)."""


def namespaced(server: str, tool: str) -> str:
    return f"mcp__{server}__{tool}"


def schemas_and_specs(server_name: str, tools: list) -> tuple[list[dict], list[str]]:
    """OpenAI tool schemas + prompt lines for one server's tools."""
    schemas: list[dict] = []
    lines: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            continue
        bare = tool["name"]
        ns = namespaced(server_name, bare)
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}, "additionalProperties": True}
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": ns,
                    "description": str(tool.get("description") or f"MCP tool {bare} from {server_name}"),
                    "parameters": schema,
                },
            }
        )
        lines.append(f"- {ns}: MCP tool from {server_name}; args per its schema.")
    return schemas, lines


class McpClient:
    def __init__(
        self,
        name: str,
        command: list[str],
        *,
        env_allow=(),
        extra_env: dict | None = None,
        timeout: float = 30.0,
        log_path: Path | None = None,
    ) -> None:
        self.name = name
        self.command = list(command)
        self.env_allow = list(env_allow or ())
        self.extra_env = dict(extra_env or {})
        self.timeout = float(timeout)
        self.log_path = Path(log_path) if log_path is not None else data_dir() / f"mcp-{name}.log"
        self.tools: list[dict] = []
        self._proc: subprocess.Popen | None = None
        self._buffer = bytearray()
        self._next_id = 1
        self._log_fh = None

    # -- process lifecycle ---------------------------------------------------
    def _env(self) -> dict:
        env = filtered_env()
        for key in self.env_allow:
            if key in os.environ:
                env[key] = os.environ[key]
        env.update(self.extra_env)
        return env

    def connect(self) -> None:
        if self._proc is not None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "ab")
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_fh,
            env=self._env(),
            bufsize=0,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "lean", "version": "0.1.0"},
            },
        )
        self._write({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    # -- JSON-RPC -------------------------------------------------------------
    def _write(self, obj: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise McpServerCrashed(f"MCP server {self.name!r} is not running")
        try:
            self._proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise McpServerCrashed(f"MCP server {self.name!r} died while writing: {exc}") from exc

    def _readline(self, deadline: float) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpTimeout(f"MCP request to {self.name!r} timed out after {self.timeout:g}s")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise McpTimeout(f"MCP request to {self.name!r} timed out after {self.timeout:g}s")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise McpServerCrashed(f"MCP server {self.name!r} exited without responding")
            self._buffer.extend(chunk)
        line, _, rest = self._buffer.partition(b"\n")
        self._buffer = bytearray(rest)
        return line.decode("utf-8", errors="replace")

    def _read_message(self, deadline: float) -> dict:
        line = self._readline(deadline)
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError) as exc:
            raise McpProtocolError(f"malformed MCP response from {self.name!r}: {line[:120]!r}") from exc
        if not isinstance(obj, dict):
            raise McpProtocolError(f"malformed MCP response from {self.name!r} (not an object)")
        return obj

    def _request(self, method: str, params: dict) -> dict:
        if self._proc is None:
            raise McpServerCrashed(f"MCP server {self.name!r} is not running")
        if self._proc.poll() is not None:
            raise McpServerCrashed(
                f"MCP server {self.name!r} exited with code {self._proc.returncode}"
            )
        rid = self._next_id
        self._next_id += 1
        self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.monotonic() + self.timeout
        while True:
            message = self._read_message(deadline)
            if message.get("id") != rid:
                continue  # notification or stray response; keep waiting
            if "error" in message:
                raise McpProtocolError(f"{method} failed: {message['error']}")
            result = message.get("result")
            return result if isinstance(result, dict) else {}

    # -- tools API -------------------------------------------------------------
    def list_tools(self) -> list[dict]:
        result = self._request("tools/list", {})
        tools = result.get("tools")
        if not isinstance(tools, list):
            raise McpProtocolError("tools/list result is missing the tools list")
        self.tools = [t for t in tools if isinstance(t, dict)]
        return self.tools

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        contents = result.get("content") or []
        texts = [
            str(item.get("text", ""))
            for item in contents
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        text = "\n".join(texts)
        if result.get("isError"):
            raise McpToolError(text or "MCP tool returned an error")
        return text
