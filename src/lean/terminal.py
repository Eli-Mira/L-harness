"""Terminal capabilities: TTY detection, ANSI color roles and a spinner.

Stdlib only. Everything degrades to plain text when the stream is not a TTY,
``NO_COLOR`` is set, or ``TERM=dumb`` (the accessibility default).
"""

from __future__ import annotations

import os
import shutil
import sys
import threading

RESET = "\x1b[0m"
_ROLES = {
    "dim": "\x1b[2m",
    "bold": "\x1b[1m",
    "accent": "\x1b[38;5;99m",
    "ok": "\x1b[38;5;78m",
    "warn": "\x1b[38;5;214m",
    "err": "\x1b[38;5;203m",
    "muted": "\x1b[38;5;245m",
}


def color_enabled(stream=None, no_color: bool = False) -> bool:
    """True only for a real TTY that accepts color."""
    if no_color or os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    target = stream if stream is not None else sys.stdout
    return bool(getattr(target, "isatty", lambda: False)())


def paint(text: str, role: str, enabled: bool = True) -> str:
    """Wrap text in a color role; unchanged when disabled or unknown."""
    if not enabled or role not in _ROLES:
        return text
    return f"{_ROLES[role]}{text}{RESET}"


def terminal_width(default: int = 80) -> int:
    return shutil.get_terminal_size((default, 24)).columns


class Spinner:
    """A tiny threaded spinner for the status line (no-op when disabled)."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, stream=None, enabled: bool = True, interval: float = 0.1) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled and bool(
            getattr(self.stream, "isatty", lambda: False)()
        )
        self.interval = interval
        self._label = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None

    def start(self, label: str = "") -> None:
        if not self.enabled or self._thread is not None:
            return
        with self._lock:
            self._label = label
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def update(self, label: str) -> None:
        with self._lock:
            self._label = label

    def _run(self) -> None:
        index = 0
        while not self._stop.is_set():
            with self._lock:
                label = self._label
            frame = self.FRAMES[index % len(self.FRAMES)]
            self.stream.write(f"\r\x1b[2K{frame} {label}")
            self.stream.flush()
            index += 1
            self._stop.wait(self.interval)

    def stop(self, final: str = "") -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
            self._thread = None
        self.stream.write("\r\x1b[2K")
        if final:
            self.stream.write(final + "\n")
        self.stream.flush()
