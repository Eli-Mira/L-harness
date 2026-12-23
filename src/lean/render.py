"""Renderers: turn live model deltas and loop events into terminal output.

``PlainRenderer`` is the non-TTY default and stays screen-reader friendly:
streamed text only, tool chatter only in verbose mode. ``LiveRenderer`` adds
color, a status spinner, thinking display and one-line tool cards for a real
terminal. Neither one invents progress: every line comes from a real event.
"""

from __future__ import annotations

import json
import sys
from typing import TextIO

from .markdown import MarkdownStream
from .terminal import Spinner, paint


def _preview(args: dict, limit: int = 80) -> str:
    text = (
        args.get("command")
        or args.get("path")
        or args.get("task")
        or args.get("pattern")
        or json.dumps(args, ensure_ascii=False, default=str)
    )
    text = str(text).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


class PlainRenderer:
    """Non-TTY-safe renderer: streamed text only, optional verbose tool lines."""

    def __init__(self, stream: TextIO | None = None, verbose: bool = False) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.verbose = verbose
        self._wrote_text = False

    def text_delta(self, text: str) -> None:
        self.stream.write(text)
        self.stream.flush()
        self._wrote_text = True

    def reasoning(self, text: str) -> None:  # hidden by default
        return

    def tool_start(self, name: str, args: dict) -> None:
        if self.verbose:
            self.stream.write(f"\n[{name}] {_preview(args)}\n")
            self.stream.flush()

    def tool_end(self, event: dict) -> None:
        if self.verbose or not event.get("ok", True):
            status = "ok" if event.get("ok") else f"failed exit {event.get('exit')}"
            self.stream.write(f"[{event.get('name')} {status}]\n")
            self.stream.flush()

    def status(self, label: str) -> None:
        return

    def notice(self, text: str) -> None:
        self.stream.write(f"\n{text}\n")
        self.stream.flush()

    def error(self, text: str) -> None:
        self.stream.write(f"\nerror: {text}\n")
        self.stream.flush()

    def final(self, text: str) -> None:
        if not self._wrote_text and text.strip():
            self.stream.write(text + "\n")
        elif self._wrote_text and not text.endswith("\n"):
            self.stream.write("\n")
        self.stream.flush()
        self._wrote_text = False


class LiveRenderer(PlainRenderer):
    """TTY renderer: colors, spinner status line, thinking, tool cards."""

    def __init__(
        self,
        stream: TextIO | None = None,
        err: TextIO | None = None,
        color: bool = True,
        show_reasoning: bool = False,
        verbose: bool = False,
    ) -> None:
        super().__init__(stream, verbose)
        self.err = err if err is not None else sys.stderr
        self.color = color
        self.show_reasoning = show_reasoning
        self.spinner = Spinner(self.err, enabled=color)
        self._reasoning_chars = 0
        self._markdown = MarkdownStream(self._write, color=color)
        self._wrote_text = False

    def _write(self, text: str) -> None:
        self.stream.write(text)
        self.stream.flush()

    def _p(self, text: str, role: str) -> str:
        return paint(text, role, self.color)

    def text_delta(self, text: str) -> None:
        self.spinner.stop()
        self._markdown.feed(text)
        self._wrote_text = True

    def reasoning(self, text: str) -> None:
        self._reasoning_chars += len(text)
        if self.show_reasoning:
            self.spinner.stop()
            self.err.write(self._p(text, "dim"))
            self.err.flush()
        else:
            self.status(f"thinking ({self._reasoning_chars} chars)")

    def tool_start(self, name: str, args: dict) -> None:
        self.spinner.stop()
        self.stream.write("\n" + self._p(f"→ {name}", "accent") + f" {_preview(args)}\n")
        self.stream.flush()
        self.spinner.start(f"running {name}")

    def tool_end(self, event: dict) -> None:
        self.spinner.stop()
        name = event.get("name")
        elapsed = event.get("elapsed_ms")
        timing = f" {elapsed}ms" if isinstance(elapsed, int) else ""
        if event.get("ok"):
            line = self._p(f"✓ {name}", "ok") + timing
        else:
            exit_code = event.get("exit")
            suffix = f" exit {exit_code}" if exit_code is not None else ""
            line = self._p(f"✗ {name}", "err") + suffix + timing
        self.stream.write(line + "\n")
        self.stream.flush()

    def status(self, label: str) -> None:
        self.spinner.update(label)
        if not self.spinner.running:
            self.spinner.start(label)

    def notice(self, text: str) -> None:
        self.spinner.stop()
        self.stream.write(self._p(text, "warn") + "\n")
        self.stream.flush()

    def error(self, text: str) -> None:
        self.spinner.stop()
        self.err.write(self._p(f"error: {text}", "err") + "\n")
        self.err.flush()

    def final(self, text: str) -> None:
        self.spinner.stop()
        self._markdown.flush()
        if self._wrote_text:
            self._write("\n")
            self._wrote_text = False
        elif text.strip():
            self._write(text + "\n")
        self._reasoning_chars = 0
