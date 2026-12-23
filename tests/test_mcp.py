"""MCP stdio client: list/call/timeout/crash/malformed, gating, config (M7)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lean.config import load_config
from lean.mcp import (
    McpClient,
    McpProtocolError,
    McpServerCrashed,
    McpTimeout,
)
from lean.tools import ToolContext, execute_tool

FIXTURE = Path(__file__).resolve().parent / "mcp_echo_server.py"


class McpCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.clients = []

    def tearDown(self):
        for client in self.clients:
            client.close()
        self._tmp.cleanup()

    def make_client(self, *, timeout=5.0, env_allow=(), extra_env=None):
        client = McpClient(
            "echo",
            [sys.executable, str(FIXTURE)],
            env_allow=list(env_allow),
            extra_env=extra_env or {},
            timeout=timeout,
            log_path=self.root / "echo-server.log",
        )
        self.clients.append(client)
        return client


class TestMcpClient(McpCase):
    def test_list_and_call(self):
        client = self.make_client()
        client.connect()
        names = [t["name"] for t in client.list_tools()]
        self.assertIn("echo", names)
        self.assertIn("append", names)
        self.assertEqual(client.call_tool("echo", {"text": "hi"}), "echo:hi")

    def test_stderr_captured_to_log(self):
        client = self.make_client()
        client.connect()
        client.close()
        log = (self.root / "echo-server.log").read_text(encoding="utf-8", errors="replace")
        self.assertIn("echo server ready", log)

    def test_timeout(self):
        client = self.make_client(timeout=0.3)
        client.connect()
        with self.assertRaises(McpTimeout):
            client.call_tool("slow", {"delay": 2, "text": "late"})

    def test_server_crash(self):
        client = self.make_client()
        client.connect()
        with self.assertRaises(McpServerCrashed):
            client.call_tool("die", {})

    def test_malformed_response(self):
        client = self.make_client(extra_env={"MCP_TEST_MALFORMED": "1"})
        with self.assertRaises(McpProtocolError):
            client.connect()

    def test_env_allowlist(self):
        client = self.make_client(env_allow=["LEAN_TEST_FOO"])
        env = {"LEAN_TEST_FOO": "barval", "LEAN_TEST_SECRET": "shh"}
        with mock.patch.dict(os.environ, env):
            client.connect()
            self.assertEqual(client.call_tool("getenv", {"name": "LEAN_TEST_FOO"}), "barval")
            self.assertEqual(client.call_tool("getenv", {"name": "LEAN_TEST_SECRET"}), "")
            self.assertEqual(client.call_tool("getenv", {"name": "PATH"}), os.environ["PATH"])


class TestMcpToolGate(McpCase):
    def test_namespaced_call_allowed(self):
        client = self.make_client()
        client.connect()
        target = self.root / "out.txt"
        ctx = ToolContext(workspace=self.root, approve_all=True)
        ctx.mcp_clients["echo"] = client
        result = execute_tool(
            "mcp__echo__append", {"path": str(target), "text": "hello"}, ctx
        )
        self.assertTrue(result.ok, result.error)
        self.assertEqual(target.read_text(encoding="utf-8"), "hello")

    def test_default_deny_without_approval(self):
        client = self.make_client()
        client.connect()
        target = self.root / "out.txt"
        ctx = ToolContext(workspace=self.root)  # no approver, no approve-all
        ctx.mcp_clients["echo"] = client
        result = execute_tool(
            "mcp__echo__append", {"path": str(target), "text": "hello"}, ctx
        )
        self.assertFalse(result.ok)
        self.assertIn("permission denied", result.output.lower())
        self.assertFalse(target.exists())

    def test_unknown_server(self):
        ctx = ToolContext(workspace=self.root, approve_all=True)
        result = execute_tool("mcp__nope__echo", {"text": "hi"}, ctx)
        self.assertFalse(result.ok)
        self.assertIn("not connected", result.output)


class TestMcpConfig(unittest.TestCase):
    def test_toml_mcp_section_parsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "config.toml").write_text(
                '[mcp.echo]\ncommand = "python3 server.py"\nargs = ["--port", "9"]\n'
                'env_allow = ["FOO"]\ntimeout = 12\n',
                encoding="utf-8",
            )
            cfg = load_config(env={}, config_home=home)
            self.assertEqual(
                cfg.mcp_servers["echo"],
                {
                    "command": ["python3", "server.py"],
                    "args": ["--port", "9"],
                    "env_allow": ["FOO"],
                    "timeout": 12.0,
                },
            )


if __name__ == "__main__":
    unittest.main()
