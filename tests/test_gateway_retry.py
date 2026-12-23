"""Gateway retry/backoff, error mapping, context-length detection (M3)."""

import socket
import unittest

from lean.config import Config
from lean.gateway import GatewayError, chat_reply

try:
    from tests.fake_gateway import FakeGateway
except ImportError:  # pragma: no cover
    from fake_gateway import FakeGateway  # type: ignore


class FakeSleep:
    def __init__(self):
        self.delays = []

    def __call__(self, seconds):
        self.delays.append(seconds)


def cfg_for(gateway, key="test-key"):
    return Config(base_url=gateway.base_url, api_key=key, model="uncensored-auto")


MSGS = [{"role": "user", "content": "hi"}]


class TestRetry(unittest.TestCase):
    def test_429_retry_respects_retry_after_then_succeeds(self):
        script = [{"status": 429, "retry_after": 3}, {"status": 429}, "recovered"]
        with FakeGateway(script) as gw:
            sleep = FakeSleep()
            reply = chat_reply(cfg_for(gw), MSGS, sleep=sleep, retries=3, backoff_base=0.5)
        self.assertEqual(reply.text, "recovered")
        self.assertEqual(sleep.delays[0], 3)  # Retry-After header wins
        self.assertEqual(sleep.delays[1], 1.0)  # backoff_base * 2**attempt
        self.assertEqual(len(gw.requests), 3)

    def test_5xx_retry_exhausted_raises(self):
        with FakeGateway([{"status": 500}] * 5) as gw:
            sleep = FakeSleep()
            with self.assertRaises(GatewayError) as cm:
                chat_reply(cfg_for(gw), MSGS, sleep=sleep, retries=2, backoff_base=0.5)
        self.assertEqual(cm.exception.status, 500)
        self.assertEqual(len(sleep.delays), 2)
        self.assertEqual(len(gw.requests), 3)  # initial + 2 retries

    def test_401_not_retried_with_auth_hint(self):
        with FakeGateway(["ok"], api_key="right-key") as gw:
            sleep = FakeSleep()
            with self.assertRaises(GatewayError) as cm:
                chat_reply(cfg_for(gw, key="wrong-key"), MSGS, sleep=sleep, retries=3)
        self.assertEqual(cm.exception.status, 401)
        self.assertIn("LEAN_API_KEY", str(cm.exception))
        self.assertEqual(sleep.delays, [])
        self.assertEqual(len(gw.requests), 1)

    def test_transport_error_retries_then_fails(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()  # nothing listening now
        cfg = Config(base_url=f"http://127.0.0.1:{port}/v1", api_key="k", model="uncensored-auto")
        sleep = FakeSleep()
        with self.assertRaises(GatewayError) as cm:
            chat_reply(cfg, MSGS, sleep=sleep, retries=2, backoff_base=0.5, timeout=5)
        self.assertEqual(cm.exception.status, 0)
        self.assertIn("cannot reach", str(cm.exception))
        self.assertEqual(len(sleep.delays), 2)

    def test_context_length_error_is_typed(self):
        from lean.loop import ContextLengthExceeded

        script = [{"status": 400, "message": "This model's maximum context length is 8192 tokens"}]
        with FakeGateway(script) as gw:
            with self.assertRaises(ContextLengthExceeded):
                chat_reply(cfg_for(gw), MSGS, sleep=FakeSleep(), retries=0)

    def test_404_hint_mentions_list_models(self):
        with FakeGateway([{"status": 404, "message": "model not found"}]) as gw:
            with self.assertRaises(GatewayError) as cm:
                chat_reply(cfg_for(gw), MSGS, sleep=FakeSleep(), retries=0)
        self.assertEqual(cm.exception.status, 404)
        self.assertIn("--list-models", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
