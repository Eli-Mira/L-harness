# Open review findings

Independent reviews of this codebase found the items below. The HIGH parser
issue is fixed; the rest are tracked here so nothing is silently dropped.

## Fixed

- Prose fences (untagged / ```json) were treated as tool calls; a quoted
  example could execute. Now only call-shaped blocks count, and an explicit
  ```tool block stays authoritative. (commit 2f33910)

## Open - medium

- Gateway robustness: a non-JSON 200 body, a mid-stream transport error, or an
  SSE `data: {"error": ...}` payload should map to `GatewayError` instead of
  crashing the REPL or being silently dropped.
- Bash approval prompt truncates the command at 200 chars - show the full
  command (wrapped) and the timeout before asking.
- The env filter is defense-in-depth, not a boundary: an approved command can
  read `/proc/$PPID/environ` and key files. The threat model should say the
  approval prompt is the boundary (optionally set PR_SET_DUMPABLE=0).
- Missing-`index` native streams merge distinct calls; the probe detects it,
  so prefer the text protocol when `tool_call_index` is false.
- Session IDs collide within one second (start/fork); add a random suffix and
  catch fork I/O errors in the REPL.
- `read` loads the whole file before applying its caps - stream instead.
- Summarizer reuses the main model function, which sends tool schemas in
  native mode - use a tools-free call for summaries.

## Open - low

- Write/edit approval runs before the read/freshness check (approve a diff
  that is then refused).
- A failed `read` still marks the file as read.
- Model-supplied grep regex has no timeout.
- Session JSONL and backups are created world-readable under the default umask.
- Resume replays pre-compact history plus the summary.
- Uncaught `ValueError` on `/resume` of a corrupt session; uncaught `/fork` I/O.
- Unclosed `tool` fence with an empty body is treated as Done.
- Workspace `AGENTS.md` is injected as trusted instructions (documented
  prompt-injection surface).
- `window` is not validated > 0.
- Error observations duplicate the message.
- `tool_calls` assumed to be a list in `_parse_json_body`.
- Silent backup failures.
