# dsh-chat activity display

Compact mode groups successful exploration, shows shell commands when requested,
and prints the agent's checklist when a `todo_write` call succeeds. Checklist
status is agent-reported, not independent verification. Example from a Flash/low
smoke test in a synthetic directory:

```text
• Explored
  Read example.txt
• Running
  $ printf display-ok
• Ran printf display-ok
  tool completed; no failure marker reported · 0.14s
  display-ok

DeepSeek >
`example.txt` contains: `display fixture`

`printf display-ok` printed: `display-ok`
Worked for 00:00:04 · Commands: 1 · Files read: 1 · Confirmed file changes: 0 · Tool/command errors: 0
```

TTY output uses a refreshable status line; redirected output and `TERM=dumb`
use periodic plain text. `/activity`, `/plan`, `/changes`, and `/diff` are local.
`/display verbose` adds bounded tool information; neither mode prints reasoning
blocks. Commands and results with common credential indicators are redacted.
The heuristic is not a guarantee: arbitrary secrets without recognizable labels,
plugin stderr, model commentary, final answers, and `/diff` can contain sensitive
material. Treat terminal transcripts accordingly.

Headless tool results are text projections and may be truncated. The wrapper
reports an unknown shell exit for truncated results and distinguishes DSH's
nonzero-exit, timeout, signal, and promoted-job markers. The absence of a
failure marker is not an independent test result. A Slurm submission is not an
experiment completion; detached jobs can survive Ctrl+C. No job polling is
added. Tool inputs may be truncated by DSH. Search match counts are not inferred
from ambiguous result formats. Targeted file comparisons cover readable UTF-8
files up to 128 KiB, and patch paths are bounded to 20 entries; unavailable,
large, binary, deleted, concurrently edited, or other files may not yield a
reliable count or diff. The final Git comparison reports net worktree changes,
not attribution, and may be unavailable outside a repository.

DSH 0.3.0-rc.2 emits committed text blocks and a separate lossless final answer;
the display buffers text until it can distinguish commentary from the final.
Reference: [Headless JSON projection](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/src/json-stream.ts)
and [Headless README](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/README.md).
The installed version's source remains the authority for its exact behavior.

Verify without inference: `python3 -m unittest discover -s tools/tests -v`.
The suite includes a sanitized native event fixture and mock subprocess resume.
The eight-entry delegation policy is documented in [DSH-SUBAGENTS.md](DSH-SUBAGENTS.md).

## Rollback

```sh
cp -p ~/.local/bin/dsh-chat.pre-activity-20261215 ~/.local/bin/dsh-chat
```

The backup is the previous wrapper, including its default-off delegation policy.
