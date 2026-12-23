"""Per-alias capability probe: streaming? native tool_calls? index present?"""

import unittest

from lean.config import Config
from lean.gateway import ProbeCache, ProbeResult, probe_gateway

try:
    from tests.fake_gateway import FakeGateway
except ImportError:  # pragma: no cover
    from fake_gateway import FakeGateway  # type: ignore


def cfg_for(gateway, key="test-key", model="uncensored-auto"):
    return Config(base_url=gateway.base_url, api_key=key, model=model)


class TestProbeGateway(unittest.TestCase):
    def test_text_only_gateway(self):
        with FakeGateway(["unused"]) as gw:
            result = probe_gateway(cfg_for(gw))
        self.assertTrue(result.streaming)
        self.assertFalse(result.native_tools)
        self.assertFalse(result.tool_call_index)
        self.assertIsNone(result.error)
        self.assertEqual(result.alias, "uncensored-auto")

    def test_native_gateway_with_index(self):
        with FakeGateway([], native=True, include_tool_index=True) as gw:
            result = probe_gateway(cfg_for(gw))
        self.assertTrue(result.streaming)
        self.assertTrue(result.native_tools)
        self.assertTrue(result.tool_call_index)

    def test_native_gateway_without_index(self):
        with FakeGateway([], native=True, include_tool_index=False) as gw:
            result = probe_gateway(cfg_for(gw))
        self.assertTrue(result.native_tools)
        self.assertFalse(result.tool_call_index)

    def test_probe_401_returns_verdict_not_raise(self):
        with FakeGateway([], api_key="right-key") as gw:
            result = probe_gateway(cfg_for(gw, key="wrong-key"))
        self.assertFalse(result.native_tools)
        self.assertIsNotNone(result.error)
        self.assertIn("401", result.error)


class TestProbeCache(unittest.TestCase):
    def test_cached_per_alias(self):
        calls = []

        def fake_probe(config):
            calls.append(config.model)
            return ProbeResult(alias=config.model, streaming=True, native_tools=False, tool_call_index=False)

        cache = ProbeCache(probe_fn=fake_probe)
        base = dict(base_url="http://x/v1", api_key="k")
        first = cache.get(Config(model="alias-a", **base))
        second = cache.get(Config(model="alias-a", **base))
        self.assertIs(first, second)
        self.assertEqual(calls, ["alias-a"])
        cache.get(Config(model="alias-b", **base))
        self.assertEqual(calls, ["alias-a", "alias-b"])


if __name__ == "__main__":
    unittest.main()
