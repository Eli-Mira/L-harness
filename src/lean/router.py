"""Router lifecycle supervision (M6).

The local gateway (``uncensored-router``) may not be running when lean
starts. ``RouterSupervisor`` probes ``{base_url}/models`` (then
``/healthz``); if unreachable and auto-start is configured, it runs the
start command, waits for health with a bounded timeout, and logs
``router_start`` events. On exit (atexit + SIGINT/SIGTERM handlers) it
stops the gateway **only if this process started it** — a gateway the
user already had running is never stopped. A mid-session
connection-refused can be answered with ``restart_once`` (one restart,
one retry) by the gateway layer.

All effects are injectable (runner/prober/clock/sleep/signal module) so
the lifecycle is unit-testable without touching a real router or process
signal table.
"""

from __future__ import annotations

import atexit
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request
from typing import Callable

from .config import Config


def _default_runner(cmd: list[str], timeout: float | None = None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _default_probe(config: Config) -> bool:
    """Reachable = the server answered HTTP at all (even 401/404)."""
    headers = {}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    for suffix in ("/models", "/healthz"):
        url = config.base_url.rstrip("/") + suffix
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=3):
                return True
        except urllib.error.HTTPError:
            return True  # server is up and answering
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return False


class RouterSupervisor:
    def __init__(
        self,
        config: Config,
        *,
        runner: Callable | None = None,
        prober: Callable[[Config], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        on_event: Callable[[dict], None] | None = None,
        signal_module=None,
        atexit_register=None,
        poll_interval: float = 0.5,
    ) -> None:
        self.config = config
        self._runner = runner or _default_runner
        self._prober = prober or _default_probe
        self._clock = clock
        self._sleep = sleep
        self.on_event = on_event
        self._signal_module = signal_module if signal_module is not None else signal
        self._atexit_register = atexit_register or atexit.register
        self._poll_interval = poll_interval
        self.started_by_us = False
        self._stopped = False
        self._restarted = False
        self._atexit_registered = False
        self.events: list[dict] = []

    # -- events ------------------------------------------------------------
    def _emit(self, event: dict) -> None:
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)

    # -- lifecycle ----------------------------------------------------------
    def ensure_running(self) -> bool:
        if self._prober(self.config):
            return True
        if not self.config.router_auto_start:
            return False
        return self._start_and_wait()

    def _start_and_wait(self) -> bool:
        command = shlex.split(self.config.router_start_command)
        if not command:
            self._emit({"type": "router_start", "phase": "failed", "error": "empty start command"})
            return False
        self._emit({"type": "router_start", "phase": "starting", "command": " ".join(command)})
        try:
            proc = self._runner(command, timeout=self.config.router_health_timeout)
        except Exception as exc:
            self._emit({"type": "router_start", "phase": "failed", "error": str(exc)})
            return False
        if getattr(proc, "returncode", 1) != 0:
            self._emit({
                "type": "router_start", "phase": "failed",
                "error": f"start command exited {getattr(proc, 'returncode', '?')}",
            })
            return False
        self.started_by_us = True
        self._stopped = False
        if self.config.router_stop_on_exit and not self._atexit_registered:
            self._atexit_register(self.stop)
            self._atexit_registered = True
        deadline = self._clock() + self.config.router_health_timeout
        while True:
            if self._prober(self.config):
                self._emit({"type": "router_start", "phase": "healthy"})
                return True
            if self._clock() >= deadline:
                self._emit({
                    "type": "router_start", "phase": "failed",
                    "error": f"router not healthy within {self.config.router_health_timeout:g}s",
                })
                return False
            self._sleep(self._poll_interval)

    def restart_once(self) -> bool:
        """Restart after a mid-session connection failure — at most once."""
        if self._restarted or not self.config.router_auto_start:
            return False
        self._restarted = True
        self.started_by_us = False  # old instance is gone; _start_and_wait re-owns
        return self._start_and_wait()

    def stop(self) -> bool:
        """Stop the gateway only if this process started it (and may stop it)."""
        if not self.started_by_us or self._stopped:
            return False
        if not self.config.router_stop_on_exit:
            return False
        self._stopped = True
        command = shlex.split(self.config.router_stop_command)
        if command:
            try:
                self._runner(command, timeout=10)
            except Exception:
                pass
        self.started_by_us = False
        self._emit({"type": "router_stop"})
        return True

    # -- signals ------------------------------------------------------------
    def install_signal_handlers(self) -> dict:
        previous: dict = {}
        for signum in (self._signal_module.SIGINT, self._signal_module.SIGTERM):
            try:
                previous[signum] = self._signal_module.signal(signum, self._handle_signal)
            except Exception:
                pass  # not the main thread, or unsupported platform
        return previous

    def restore_signal_handlers(self, previous: dict) -> None:
        for signum, handler in (previous or {}).items():
            try:
                self._signal_module.signal(signum, handler)
            except Exception:
                pass

    def _handle_signal(self, signum, frame) -> None:  # noqa: ARG002
        self.stop()
        if signum == self._signal_module.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + int(signum))
