"""RouterSupervisor: ensure/start/stop ownership, signals, restart-once, config (M6)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from lean.config import Config, ConfigError, load_config
from lean.gateway import GatewayError, make_model_fn
from lean.loop import ModelReply
from lean.router import RouterSupervisor


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeRunner:
    def __init__(self, returncodes=()):
        self.calls = []
        self._codes = list(returncodes)

    def __call__(self, cmd, timeout=None):
        self.calls.append((list(cmd), timeout))
        code = self._codes.pop(0) if self._codes else 0
        return SimpleNamespace(returncode=code, stdout="", stderr="")


class FakeProber:
    def __init__(self, results):
        self._results = list(results)
        self.calls = 0

    def __call__(self, config):
        self.calls += 1
        if len(self._results) > 1:
            return self._results.pop(0)
        return self._results[0] if self._results else False


class FakeSignalModule:
    SIGINT = 2
    SIGTERM = 15

    def __init__(self):
        self.handlers = {}

    def signal(self, signum, handler):
        self.handlers[signum] = handler
        return None


def make_config(**overrides):
    base = dict(
        base_url="http://127.0.0.1:8791/v1",
        api_key="k",
        model="uncensored-auto",
        protocol="auto",
        window=32768,
    )
    base.update(overrides)
    return Config(**base)


def make_supervisor(prober_results, returncodes=(), **config_overrides):
    events = []
    runner = FakeRunner(returncodes)
    clock = FakeClock()
    supervisor = RouterSupervisor(
        make_config(**config_overrides),
        runner=runner,
        prober=FakeProber(prober_results),
        clock=clock,
        sleep=clock.sleep,
        on_event=events.append,
        signal_module=FakeSignalModule(),
        atexit_register=lambda fn: None,
        poll_interval=0.5,
    )
    return supervisor, runner, events


class TestEnsureRunning(unittest.TestCase):
    def test_already_running_never_starts_or_stops(self):
        supervisor, runner, _events = make_supervisor([True])
        self.assertTrue(supervisor.ensure_running())
        self.assertEqual(runner.calls, [])
        self.assertFalse(supervisor.started_by_us)
        self.assertFalse(supervisor.stop())
        self.assertEqual(runner.calls, [])

    def test_autostart_waits_for_health_and_owns_stop(self):
        supervisor, runner, events = make_supervisor([False, False, True])
        self.assertTrue(supervisor.ensure_running())
        self.assertEqual(runner.calls[0][0], ["uncensored-router", "start"])
        self.assertEqual([e["phase"] for e in events], ["starting", "healthy"])
        self.assertTrue(supervisor.started_by_us)
        self.assertTrue(supervisor.stop())
        self.assertEqual(runner.calls[1][0], ["uncensored-router", "stop"])
        self.assertFalse(supervisor.stop())  # idempotent
        self.assertEqual(len(runner.calls), 2)

    def test_auto_start_disabled(self):
        supervisor, runner, _events = make_supervisor([False], router_auto_start=False)
        self.assertFalse(supervisor.ensure_running())
        self.assertEqual(runner.calls, [])

    def test_start_command_failure(self):
        supervisor, runner, events = make_supervisor([False], returncodes=[1])
        self.assertFalse(supervisor.ensure_running())
        self.assertFalse(supervisor.started_by_us)
        self.assertFalse(supervisor.stop())
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(events[-1]["phase"], "failed")

    def test_health_timeout(self):
        supervisor, runner, events = make_supervisor(
            [False], router_health_timeout=2.0
        )
        self.assertFalse(supervisor.ensure_running())
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(events[-1]["phase"], "failed")

    def test_stop_on_exit_false_never_stops(self):
        supervisor, runner, _events = make_supervisor([False, True], router_stop_on_exit=False)
        self.assertTrue(supervisor.ensure_running())
        self.assertFalse(supervisor.stop())
        self.assertEqual(len(runner.calls), 1)  # only the start


class TestRestartOnce(unittest.TestCase):
    def test_restart_only_once(self):
        supervisor, runner, _events = make_supervisor([True, True])
        self.assertTrue(supervisor.ensure_running())
        self.assertTrue(supervisor.restart_once())
        self.assertFalse(supervisor.restart_once())
        starts = [c for c, _t in runner.calls if c[-1] == "start"]
        self.assertEqual(len(starts), 1)


class TestSignals(unittest.TestCase):
    def test_sigint_stops_owned_router_and_raises(self):
        supervisor, runner, _events = make_supervisor([False, True])
        fake_signal = supervisor._signal_module
        previous = supervisor.install_signal_handlers()
        self.assertIn(fake_signal.SIGINT, fake_signal.handlers)
        self.assertIn(fake_signal.SIGTERM, fake_signal.handlers)
        self.assertTrue(supervisor.ensure_running())
        handler = fake_signal.handlers[fake_signal.SIGINT]
        with self.assertRaises(KeyboardInterrupt):
            handler(fake_signal.SIGINT, None)
        self.assertIn(["uncensored-router", "stop"], [c for c, _t in runner.calls])
        self.assertIsInstance(previous, dict)


class TestModelFnRestartRetry(unittest.TestCase):
    def _fn(self, fake_supervisor, chat_side_effects):
        fn = make_model_fn(make_config(), supervisor=fake_supervisor)
        return fn

    def test_connection_refused_restarts_and_retries_once(self):
        supervisor = mock.Mock()
        supervisor.restart_once.return_value = True
        fn = self._fn(supervisor, None)
        refusal = GatewayError(0, "cannot reach gateway: [Errno 111] Connection refused")
        with mock.patch("lean.gateway.chat_reply", side_effect=[refusal, ModelReply("ok")]) as chat:
            reply = fn([{"role": "user", "content": "hi"}])
        self.assertEqual(reply.text, "ok")
        self.assertEqual(chat.call_count, 2)
        supervisor.restart_once.assert_called_once_with()

    def test_restart_unavailable_surfaces_error(self):
        supervisor = mock.Mock()
        supervisor.restart_once.return_value = False
        fn = self._fn(supervisor, None)
        refusal = GatewayError(0, "cannot reach gateway: [Errno 111] Connection refused")
        with mock.patch("lean.gateway.chat_reply", side_effect=refusal) as chat:
            with self.assertRaises(GatewayError):
                fn([{"role": "user", "content": "hi"}])
        self.assertEqual(chat.call_count, 1)


class TestRouterConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_defaults(self):
        cfg = load_config(env={}, config_home=self.home)
        self.assertTrue(cfg.router_auto_start)
        self.assertTrue(cfg.router_stop_on_exit)
        self.assertEqual(cfg.router_start_command, "uncensored-router start")
        self.assertEqual(cfg.router_stop_command, "uncensored-router stop")
        self.assertEqual(cfg.router_health_timeout, 30.0)

    def test_toml_router_section(self):
        (self.home / "config.toml").write_text(
            '[router]\nauto_start = false\nstop_on_exit = false\n'
            'start_command = "myrouter up"\nstop_command = ["myrouter", "down"]\nhealth_timeout = 5\n',
            encoding="utf-8",
        )
        cfg = load_config(env={}, config_home=self.home)
        self.assertFalse(cfg.router_auto_start)
        self.assertFalse(cfg.router_stop_on_exit)
        self.assertEqual(cfg.router_start_command, "myrouter up")
        self.assertEqual(cfg.router_stop_command, "myrouter down")
        self.assertEqual(cfg.router_health_timeout, 5.0)

    def test_env_overrides(self):
        cfg = load_config(
            env={
                "LEAN_ROUTER_AUTO_START": "false",
                "LEAN_ROUTER_HEALTH_TIMEOUT": "7.5",
                "LEAN_ROUTER_START_COMMAND": "custom start",
            },
            config_home=self.home,
        )
        self.assertFalse(cfg.router_auto_start)
        self.assertEqual(cfg.router_health_timeout, 7.5)
        self.assertEqual(cfg.router_start_command, "custom start")

    def test_bad_bool_env_names_variable(self):
        with self.assertRaises(ConfigError) as cm:
            load_config(env={"LEAN_ROUTER_AUTO_START": "banana"}, config_home=self.home)
        self.assertIn("LEAN_ROUTER_AUTO_START", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
