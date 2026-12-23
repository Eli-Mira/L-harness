# L Harness UX v2 - plan (for approval)

Status: PROPOSED - nothing implemented yet.
Date: 2026-12-23

## 1. The problem

L works but feels dead. Today:

- The model reply arrives whole; nothing streams while you wait.
- No reasoning/thinking is shown even when the model sends it.
- Tool calls appear only as the final text observation - no "running read ..."
  line, no spinner, no elapsed time, no pass/fail marker.
- No token/context meter, no retry/failover visibility, no colors, no markdown.
- Long gateway waits look like a frozen terminal.

## 2. Research - what the references do

| Harness | License | UX worth borrowing |
| --- | --- | --- |
| OpenCode TUI | MIT | keybind-driven UI, @file context, `!shell` mode, session switcher, undo/redo, command palette |
| Crush (Charm) | FSL-1.1-MIT (ideas only) | rich TUI in every terminal: streaming markdown, tool cards, LSP context, MCP, mid-session model switch |
| Gemini CLI | Apache-2.0 | streaming output, slash commands, checkpoints, MCP, `--output-format json/stream-json` for scripts |
| aider | Apache-2.0 | streaming markdown, token/cost meter, colored diff display |
| gptme | MIT | minimal-context mode, per-section prompt stats |
| mini-swe-agent | MIT | one-action text protocol, concise tool output |
| shell-gpt | MIT | E/D/A approval UX |
| Claude Code (closed) | reference only | spinner with verbs, one-line tool calls, thinking blocks, permission prompts |

Common shape of a good agent CLI: a live status line, streamed text,
compact tool-call lines with status, a context/cost meter, and a
non-interactive mode that stays machine-readable.

## 3. Principles

1. **TTY-safe**: rich rendering only on a real terminal. Pipes, tests and
   `--one-shot` keep the plain/JSONL behavior exactly as today.
2. **No fake progress**: everything shown must come from real events.
3. **Accessible**: `--no-color`, `NO_COLOR`, `TERM=dumb`, plain mode, and no
   cursor tricks that break screen readers (the existing accessibility rule).
4. **No prompt changes**: the system prompt and its 704-token budget are
   untouched by this work.

## 4. Features

### P0 - makes it feel alive

1. **Streaming text**: gateway SSE deltas rendered as they arrive
   (`_parse_sse` gains an `on_delta` callback; the assembled final reply must
   be byte-identical to today's).
2. **Thinking indicator**: while waiting for the first token show
   `thinking (3s)`, and if the model sends `reasoning_content`, show it dimmed
   (toggle `--show-reasoning`).
3. **Tool call lines**: `→ read src/x.py` with a spinner, then
   `✓ read 12ms` or `✗ bash exit 1 (elided)`; elapsed time and a one-line
   summary. Approval prompts rendered above the line.
4. **Status line during waits**: spinner + elapsed + model alias + attempt
   (`waiting for glm-5.3-flash-free - 12s`), cleared on completion.
5. **Failover visibility**: when the router falls back, show
   `429 on kitani/qwen... -> trying malibu/glm...` (from the gateway's
   `X-Router-*` headers and aggregate error text).

### P1 - usable for real work

6. **Token/context meter** in the prompt: `[12.4K/1M]`, refreshed per turn
   (reuses `/tokens`).
7. **Markdown rendering**: headings, bold/italic, inline code, lists, fenced
   code with a tiny highlighter for python/json/bash, width-aware wrapping
   from `shutil.get_terminal_size()`.
8. **Diff previews** with color in write/edit approvals and a `--show-diff`
   flag.
9. **REPL chrome**: banner (model, cwd, session id, router state), short model
   name in the prompt, visible `cancelled` on Ctrl-C, tool output collapsed to
   head+tail with `/expand N`.
10. **`/status`** (session, tokens, model, router state) and **`/reasoning`**
    toggle.

### P2 - nice to have

11. Terminal bell on long-task completion; `/notify` toggle.
12. Colored session replay (`L --resume ... --replay`).
13. Theme config (a few palettes, default = terminal-safe 256 colors).

## 5. Architecture

- New `src/lean/terminal.py`: width, ANSI capability detection
  (`isatty`, `NO_COLOR`, `TERM`), color roles, spinner frames.
- New `src/lean/render.py`: a small `Renderer` interface -
  `text_delta`, `reasoning`, `tool_start`, `tool_end`, `status`, `notice`,
  `error`, `final` - with `PlainRenderer` (current behavior) and
  `LiveRenderer` (TTY). Tests can use a recording renderer.
- `gateway.chat_reply(..., on_delta=None)`: forward SSE content/reasoning
  deltas; keep the native accumulator unchanged.
- `loop`: emit a `tool_start` event before execution and include elapsed ms in
  the `tool_result` event. `repl` and `cli` consume events through the
  renderer; `--one-shot` keeps JSONL by default and gets `--render` for humans.
- No new dependencies (stdlib only): ANSI, `difflib`, `shutil`,
  `textwrap`, `unicodedata` for width.

## 6. Milestones

| Milestone | Scope | Exit test |
| --- | --- | --- |
| UX-1 | items 1-5 | fake gateway streams a 3-chunk reply: renderer receives them in order and the assembled reply equals the non-streamed one; status line and tool lines asserted via the recording renderer; plain mode unchanged |
| UX-2 | items 6-10 | markdown/wrapping snapshot tests at 80 and 40 columns; diff preview test; NO_COLOR/TERM=dumb produce zero escapes; REPL chrome tests |
| UX-3 | items 11-13 | bell/notify toggle test; replay renders a session; theme config parsing |

## 7. Effort

- UX-1: ~300 LOC + tests (biggest win)
- UX-2: ~400 LOC + tests
- UX-3: ~150 LOC + tests

## 8. Risks and mitigations

- Streaming changes the reply assembly path -> test streamed == non-streamed
  for text and native replies.
- ANSI in tests -> assert stripped text; escape sequences only in terminal
  unit tests.
- Width-dependent output -> fix `COLUMNS` in tests.
- The accessibility plain mode must remain the default for non-TTY.

## 9. Decision needed

Approve all three milestones, or only P0/P1? My recommendation: UX-1 and UX-2
(that is what turns L from "a prompt" into a usable harness); UX-3 optional.
