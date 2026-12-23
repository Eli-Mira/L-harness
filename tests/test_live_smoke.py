"""Live smoke test against the real gateway at 127.0.0.1:8791.

Skip-if-unreachable. Passes on a clean reply OR a cleanly mapped error —
it never depends on a specific model behind the router succeeding.
Uses a tiny prompt and small max_tokens.
"""

import socket
import unittest

from lean.config import load_config
from lean.gateway import GatewayError, chat_reply, list_models, probe_gateway
from lean.loop import ContextLengthExceeded


def _reachable() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 8791), timeout=2):
            return True
    except OSError:
        return False


class TestLiveGatewaySmoke(unittest.TestCase):
    def test_live_gateway_clean_outcome(self):
        if not _reachable():
            self.skipTest("gateway not reachable at 127.0.0.1:8791")
        config = load_config()  # defaults: real base URL + ~/.config/uncensored-router.key
        probe = probe_gateway(config, timeout=15)
        self.assertIsInstance(probe.streaming, bool)
        self.assertIsInstance(probe.native_tools, bool)
        try:
            models = list_models(config, timeout=10, retries=1, sleep=lambda _s: None)
            self.assertIsInstance(models, list)
        except GatewayError as exc:
            self.assertIn(exc.status, (401, 404, 429, 400, 500, 502, 503))
            self.assertTrue(str(exc))
        try:
            reply = chat_reply(
                config,
                [{"role": "user", "content": "ping"}],
                timeout=30, retries=0, max_tokens=8, sleep=lambda _s: None,
            )
            self.assertIsInstance(reply.text, str)
        except ContextLengthExceeded:
            pass  # clean typed outcome
        except GatewayError as exc:
            self.assertTrue(str(exc))  # clean mapped error is a pass here
            if exc.status == 401:
                self.assertTrue("LEAN_API_KEY" in str(exc) or "gateway.key" in str(exc) or "uncensored-router.key" in str(exc))


if __name__ == "__main__":
    unittest.main()
