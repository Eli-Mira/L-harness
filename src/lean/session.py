"""Append-only JSONL sessions (research Q5).

One JSON object per line: ``session.meta``, ``user``, ``assistant``,
``tool_result``, ``compact``, ``model``, ``error``. Crash-safe appends,
torn final line on load is ignored, resume = replay the file.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import TextIO

from .tools import format_tool_observation

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def new_session_id(task: str = "") -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = _SLUG_RE.sub("-", task.lower()).strip("-")[:40].strip("-")
    return f"{stamp}-{slug}" if slug else stamp


class SessionWriter:
    """Append-only JSONL writer. Flushes after every event (crash-safe)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO = self.path.open("a", encoding="utf-8")

    def append(self, event: dict) -> None:
        self._fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_session(path: Path) -> list[dict]:
    """Load events. A torn final line is ignored; mid-file corruption raises."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    last_content = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    events: list[dict] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if index == last_content:
                break  # torn write at crash time: ignore the partial tail
            raise ValueError(f"corrupt session line {index + 1} in {path}: {exc}") from exc
    return events


def list_session_files(sessions_dir: Path) -> list[Path]:
    """All session files under a dir, oldest first (by mtime)."""
    directory = Path(sessions_dir)
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)


def find_session_file(sessions_dir: Path, query: str = "") -> Path | None:
    """Find a session by exact id, unique-ish prefix, or (empty) most recent."""
    files = list_session_files(sessions_dir)
    if not files:
        return None
    if not query:
        return files[-1]
    for path in files:
        if path.stem == query:
            return path
    matches = [p for p in files if p.stem.startswith(query)]
    return matches[-1] if matches else None


def messages_from_events(events: list[dict]) -> list[dict]:
    """Rebuild chat messages from session events (system prompt excluded)."""
    messages: list[dict] = []
    for event in events:
        kind = event.get("type")
        if kind == "user":
            messages.append({"role": "user", "content": str(event.get("text", ""))})
        elif kind == "assistant":
            text = str(event.get("text", ""))
            calls = event.get("tool_calls") or (
                [event["tool_call"]] if isinstance(event.get("tool_call"), dict) else []
            )
            # Text-mode events already carry the fenced block in text; native
            # events need their tool calls rendered back into history form.
            if calls and "```tool" not in text:
                parts = [text] if text.strip() else []
                for call in calls:
                    if isinstance(call, dict) and call.get("name"):
                        block = json.dumps(
                            {"name": call["name"], "args": call.get("args") or {}},
                            ensure_ascii=False,
                        )
                        parts.append(f"```tool\n{block}\n```")
                text = "\n".join(parts)
            messages.append({"role": "assistant", "content": text})
        elif kind == "tool_result":
            messages.append(
                {
                    "role": "user",
                    "content": format_tool_observation(
                        str(event.get("name", "tool")),
                        bool(event.get("ok")),
                        event.get("exit"),
                        str(event.get("output", "")),
                        bool(event.get("truncated")),
                        event.get("error"),
                    ),
                }
            )
        elif kind == "compact":
            summary = event.get("summary")
            if summary:
                messages.append({"role": "user", "content": f"[summary of earlier turns]\n{summary}"})
    return messages
