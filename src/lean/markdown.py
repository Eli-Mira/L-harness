"""Tiny line-oriented markdown renderer for the terminal (stdlib only).

The caller feeds complete lines (see ``MarkdownStream``) so the same code
renders a live stream and a finished message. Supports headings, bullets,
ordered lists, blockquotes, rules, fenced code with a very small
highlighter, and inline bold/italic/code/links. No tables, no HTML.
"""

from __future__ import annotations

import re
import textwrap
from typing import Callable

from .terminal import paint, terminal_width

_FENCE = re.compile(r"^\s*```\s*([A-Za-z0-9_+.-]*)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_ORDERED = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_RULE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_QUOTE = re.compile(r"^\s*>\s?(.*)$")

_INLINE_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")

_KEYWORDS = {
    "python": {"def", "class", "return", "import", "from", "if", "elif", "else", "for", "while", "try", "except", "finally", "with", "as", "raise", "yield", "async", "await", "pass", "break", "continue", "in", "not", "and", "or", "lambda", "None", "True", "False"},
    "bash": {"if", "then", "else", "elif", "fi", "for", "while", "do", "done", "case", "esac", "function", "export", "local", "return", "exit", "set", "source"},
    "sh": {"if", "then", "else", "fi", "for", "while", "do", "done", "export", "local", "return", "exit", "set", "source"},
}


def render_inline(text: str, color: bool = True) -> str:
    """Style bold/italic/inline-code/links; markers disappear either way."""
    text = _LINK.sub(lambda m: f"{m.group(1)} ({m.group(2)})", text)
    text = _INLINE_CODE.sub(lambda m: paint(m.group(1), "accent", color), text)
    text = _BOLD.sub(lambda m: paint(m.group(1), "bold", color), text)
    text = _ITALIC.sub(lambda m: paint(m.group(1), "dim", color), text)
    return text


def highlight(code: str, lang: str, color: bool = True) -> str:
    """A deliberately tiny highlighter: comments, strings, keywords."""
    if not color:
        return code
    lang = (lang or "").lower()
    comment = ""
    if lang in ("python", "py", "bash", "sh", "toml", "yaml", "yml"):
        marker = "#"
        if marker in code:
            body, _, tail = code.partition(marker)
            code, comment = body, paint(marker + tail, "dim", True)
    elif lang in ("json", "jsonc"):
        code = re.sub(r'"(?:\\.|[^"\\])*"(?=\s*:)', lambda m: paint(m.group(0), "accent", True), code)
        code = re.sub(r'"(?:\\.|[^"\\])*"', lambda m: paint(m.group(0), "ok", True), code)
        return code
    elif lang in ("js", "javascript", "ts", "typescript"):
        if "//" in code:
            body, _, tail = code.partition("//")
            code, comment = body, paint("//" + tail, "dim", True)
    else:
        return code

    words = set(_KEYWORDS.get(lang, set())) | set(_KEYWORDS.get("python" if lang in ("python", "py") else lang, set()))
    parts = re.split(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')', code)
    rendered = []
    for part in parts:
        if part and part[0] in "\"'":
            rendered.append(paint(part, "ok", True))
            continue
        rendered.append(
            re.sub(
                r"\b[A-Za-z_][A-Za-z0-9_]*\b",
                lambda m: paint(m.group(0), "accent", True) if m.group(0) in words else m.group(0),
                part,
            )
        )
    return "".join(rendered) + comment


def wrap_text(text: str, width: int, indent: str = "") -> list[str]:
    """Wrap one logical line, preserving its own leading indentation."""
    if width <= 0:
        return [text]
    return (
        textwrap.wrap(
            text,
            width=width,
            subsequent_indent=indent,
            replace_whitespace=False,
            drop_whitespace=True,
            break_long_words=True,
            break_on_hyphens=False,
        )
        or [""]
    )


class MarkdownStream:
    """Feed text deltas; renders every complete line through a markdown pass."""

    def __init__(self, write: Callable[[str], None], color: bool = True, width: int | None = None) -> None:
        self.write = write
        self.color = color
        self.width = width if width is not None else terminal_width()
        self._buffer = ""
        self._in_code = False
        self._lang = ""

    def feed(self, text: str) -> None:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._render_line(line)

    def flush(self) -> None:
        if self._buffer:
            self._render_line(self._buffer)
            self._buffer = ""

    def _render_line(self, line: str) -> None:
        fence = _FENCE.match(line)
        if fence:
            self._in_code = not self._in_code
            self._lang = fence.group(1).lower() if self._in_code else ""
            return
        if self._in_code:
            for piece in wrap_text(line, self.width - 2):
                self.write("  " + highlight(piece, self._lang, self.color) + "\n")
            return
        if _RULE.match(line):
            self.write(paint("─" * min(self.width, 40), "dim", self.color) + "\n")
            return
        heading = _HEADING.match(line)
        if heading:
            text = render_inline(heading.group(2), self.color)
            style = "bold" if len(heading.group(1)) <= 2 else "bold"
            self.write(paint(text, style, self.color) + "\n")
            return
        quote = _QUOTE.match(line)
        if quote:
            self.write(paint("│ ", "muted", self.color) + render_inline(quote.group(1), self.color) + "\n")
            return
        bullet = _BULLET.match(line)
        if bullet:
            indent = bullet.group(1)
            body = render_inline(bullet.group(2), self.color)
            for index, piece in enumerate(wrap_text(body, self.width - len(indent) - 2, indent="  ")):
                self.write(f"{indent}{'• ' if index == 0 else '  '}{piece}\n")
            return
        ordered = _ORDERED.match(line)
        if ordered:
            indent, marker, rest = ordered.groups()
            body = render_inline(rest, self.color)
            for index, piece in enumerate(wrap_text(body, self.width - len(indent) - len(marker) - 1, indent=" " * (len(marker) + 1))):
                self.write(f"{indent}{marker + ' ' if index == 0 else ' ' * (len(marker) + 1)}{piece}\n")
            return
        rendered = render_inline(line, self.color)
        for piece in wrap_text(rendered, self.width):
            self.write(piece + "\n")
