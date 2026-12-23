# lean — an ultra-lean terminal coding harness

`lean` (launch command: **`L`**) is a small, stdlib-only Python CLI agent for a
WSL terminal: six tools, one fenced-block or native tool protocol, JSONL
sessions, and a baseline system prompt measured at **632 tokens** (budget
2,500, enforced by a test). No skills catalog, no MCP, no subagents — anything
else is reachable via `bash`.

```sh
pip install -e .          # provides `L` (and `lean` as an alias)
python3 -m lean           # same thing, no install needed with PYTHONPATH=src
```

## Quickstart

1. **Give the gateway a key.** Even localhost requires one here. Put the key in
   `~/.config/uncensored-router.key` (mode 600), or set `LEAN_API_KEY`, or point
   `LEAN_GATEWAY_KEY` at a key file. Resolution order: `LEAN_API_KEY` >
   `LEAN_GATEWAY_KEY` file > `LEAN_KEY_FILE` > `~/.config/lean/gateway.key` >
   `~/.config/uncensored-router.key` > `[gateway] api_key` in config.toml.
2. **Check the gateway:** `L --list-models`
3. **Run it:** `L` (interactive REPL) or one-shot:
   `L --one-shot "fix the failing test in tests/test_auth.py" --approve-all`
4. **Audit the prompt:** `L --show-prompt-stats`

Configuration: CLI flags > env (`LEAN_BASE_URL`, `LEAN_API_KEY`, `LEAN_MODEL`,
`LEAN_PROTOCOL`, `LEAN_WINDOW`) > `~/.config/lean/config.toml` (`tomllib`;
`[gateway]` plus per-model `[models."alias"]` window/protocol overrides) >
defaults (`http://127.0.0.1:8791/v1`, model `uncensored-auto`, window 32,768).
Run `L --help` for the flag list — that output is the source of truth.

REPL slash commands: `/help`, `/model [alias]`, `/models`, `/tokens`,
`/compact`, `/resume [id]`, `/fork [name]`, `/undo-last-edit`, `/exit`.
Ctrl-C cancels the current line/turn; Ctrl-D exits; a trailing `\` continues
input on the next line. In interactive mode shell commands ask first
(E/D/A — execute once / deny / always allow this session). One-shot mode is
non-interactive: approvals happen only with `--approve-all`.

## Tools

| Tool | Notes (caps are enforced, not advisory) |
|---|---|
| `read` | ≤200 lines / 12 KB per call; page with `offset` |
| `write` | creates parents; ≤256K chars; overwriting needs a prior read (unchanged) or `--approve-all` |
| `edit` | read-before-edit + unchanged mtime/size; `old` must match **exactly once** (count reported otherwise; `replace_all` opts in) |
| `bash` | fresh subshell per call, 120s default timeout, output head+tail elided at 10K chars |
| `glob` | sorted matches, ≤200, skips `.git`/`node_modules`/`.venv` |
| `grep` | `path:line:text`, ≤100 hits / 8 KB, substring or `regex: true` |

Writing/editing with an approver attached shows a bounded unified-diff preview
(≤40 lines) in the approval prompt. Before any overwrite/edit, the previous
content is backed up under the session's `backups/` dir; `/undo-last-edit`
restores the most recent one.

## Protocols: text first, native after a probe

Default is **auto**: lean probes the alias once (cached per alias, re-probed on
`/model` switch) — streaming deltas? native `tool_calls` for a forced `ping`
call? `index` present on deltas? — and only then enables the native OpenAI
tool-call protocol (missing-`index` streams are accumulated onto the last
call). Otherwise it falls back to the **text protocol**: the model replies with
reasoning plus exactly one fenced ` ```tool ` JSON block per turn (the last
block wins), finished by a plain-text reply. Force either with
`--protocol text|native`. In both protocols, truncated calls
(`finish_reason=length` or an unclosed fence) are **failed, never executed**,
and identical calls three times in a row stop the loop (doom-loop guard).

## Sessions (JSONL)

One file per session: `~/.local/share/lean/sessions/<id>.jsonl` (XDG-aware).
Append-only, one JSON object per line; a torn final line is ignored on load.
Event types: `session.meta`, `probe`, `user`, `assistant` (with unified
`tool_call`/`tool_calls`), `tool_result` (incl. `backup` path), `repair`,
`compact` (action + tokens before/after), `model`, `session.resume`,
`session.fork`, `error`. Resume = replay the file (`/resume`); fork = copy it (`/fork`).
Compaction never rewrites the file — the original history stays on disk.

Context is managed in tiers before each send: repair structural damage,
prune tool results older than 15 turns to stubs, trim middle turns above 80%
of the window, summarize above 90% (or on a gateway context-length error,
with one retry). `/compact` forces the summarize tier.

## Threat model

The model is trusted to propose; it is never trusted to run anything.

- **Bash approval.** Shell commands need approval: interactive E/D/A, or
  `--approve-all` (explicit, off by default). Non-interactive one-shots deny
  by default. The single shell invocation is `subprocess.run(["bash", "-c", …])`
  after that gate — never `shell=True` on a formatted string.
- **Environment filtering.** Bash subprocesses get an allowlisted environment
  (PATH, HOME, LANG, TERM, PWD, … plus non-secret `LEAN_*`).
  Anything matching `*KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*` or
  `*CREDENTIAL*` (case-insensitive) is dropped first — including
  `LEAN_API_KEY` — so prompt-injected repo content cannot exfiltrate
  harness-held credentials through `env`/`printenv`.
- **Stream deadline.** Gateway streams have a 300s overall deadline on top of
  urllib's per-read timeout, so a trickling stream aborts cleanly instead of
  hanging. Retries are bounded (3 attempts, backoff, `Retry-After` honored);
  401/404/context errors are never retried.
- **Workspace confinement.** Every path argument resolves inside the workspace;
  symlink escapes are refused/dropped (read/write/edit/glob/grep).
- **Edit safety.** Unique-match edits, read-before-edit, mtime checks, and
  per-session backups (see Tools) — a confused model cannot silently rewrite
  files it has not read or that changed under it.
- **Doom loop.** Three identical calls in a row stop the loop and ask, instead
  of burning turns (and gateway quota) on a stuck retry.
- **History repair.** Orphan tool results are dropped, missing results are
  synthesized as errors, and truncated tool blocks are stripped before any
  resend — malformed history can never reach the model or execute.
- **Key handling.** Keys come only from env/key files, are sent as a Bearer
  header, are redacted from `repr`/logs, and never enter session JSONL.
- **Prompt injection.** File contents and command output are data, not
  instructions (stated in the system prompt); approvals and the env filter
  are the enforcement layer behind that statement.

## Development

Stdlib only, Python ≥3.12. Gates:

```sh
~/.venvs/tools/bin/python -m pytest -q     # or python3 -m unittest discover
PYTHONPATH=src python3 -m lean --show-prompt-stats
```

Tests run against a stdlib fake gateway (`tests/fake_gateway.py`: canned SSE
streams, native tool-call chunks with/without `index`, 429/Retry-After, 401).
One live smoke test (`tests/test_live_smoke.py`) runs against
`127.0.0.1:8791` when reachable and skips cleanly otherwise; it accepts a
clean reply or a cleanly mapped error.

Known limits: native-protocol history is stored in the canonical text-block
form internally (wire translation to strict OpenAI `tool_calls` history is
future work); the prompt template is located relative to the source tree, so
non-editable installs should run from a checkout; the real router can be slow
to first token, so probes use the CLI `--timeout` (default 120s) rather than
a short fixed budget.

## Router, MCP, todo and subagents (M6-M8)

- **Router lifecycle** - with `[router] auto_start = true` (default), `L`
  probes the gateway before a request and runs `uncensored-router start` if it
  is down, waiting for health. On exit it runs `stop` **only if this process
  started it** (`stop_on_exit`). A mid-session connection-refused error
  restarts it once and retries once. Commands and `health_timeout` are
  configurable.
- **MCP** - stdio servers from `[mcp."name"] command = ... args = [...]` expose
  their tools as `mcp__<server>__<tool>`. Every MCP call goes through the same
  approval gate as bash (deny by default unless approved).
- **Todo** - the `todo` tool replaces a bounded task list; `/todos` in the REPL
  shows it.
- **Subagents** - the `task` tool delegates one job to a restricted child loop:
  fresh context (only the task text), depth limit 1 (no nested tasks), 8 turns
  by default, toolset limited to read/write/edit/bash/glob/grep/todo, and the
  parent's approval policy. `[subagents] model = "alias"` overrides the child
  model. The child's events are recorded as one bounded `subagent` session
  event, and `--subagent-session-dir` writes a separate JSONL per child.
