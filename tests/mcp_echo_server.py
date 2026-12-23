#!/usr/bin/env python3
"""Tiny stdio MCP server fixture for tests (JSON-RPC over stdio).

Tools: echo, append, getenv, slow, die. Set MCP_TEST_MALFORMED=1 to answer
with non-JSON lines. Startup line goes to stderr (client logs it).
"""

import json
import os
import sys
import time

print("echo server ready", file=sys.stderr, flush=True)
MALFORMED = os.environ.get("MCP_TEST_MALFORMED") == "1"


def send(obj):
    if MALFORMED:
        sys.stdout.write("this is not json\n")
    else:
        sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


TOOLS = [
    {
        "name": "echo",
        "description": "echo back text",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "append",
        "description": "append text to a file path",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
            "required": ["path", "text"],
        },
    },
    {
        "name": "getenv",
        "description": "return an env var value",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "slow",
        "description": "sleep then echo",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "delay": {"type": "number"}},
        },
    },
    {
        "name": "die",
        "description": "exit immediately without responding",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        method = req.get("method")
        rid = req.get("id")
        params = req.get("params") or {}
        if method == "initialize":
            send({
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "echo", "version": "0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "die":
                sys.stdout.flush()
                os._exit(3)
            if name == "slow":
                time.sleep(float(args.get("delay", 1)))
                text = f"echo:{args.get('text', '')}"
            elif name == "append":
                with open(args["path"], "a", encoding="utf-8") as fh:
                    fh.write(args.get("text", ""))
                text = "appended"
            elif name == "getenv":
                text = os.environ.get(str(args.get("name", "")), "")
            elif name == "echo":
                text = f"echo:{args.get('text', '')}"
            else:
                send({
                    "jsonrpc": "2.0", "id": rid,
                    "result": {"content": [{"type": "text", "text": "unknown tool"}], "isError": True},
                })
                continue
            send({
                "jsonrpc": "2.0", "id": rid,
                "result": {"content": [{"type": "text", "text": text}], "isError": False},
            })
        elif rid is not None:
            send({
                "jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601, "message": f"method not found: {method}"},
            })


if __name__ == "__main__":
    main()
