# Headless default-off subagent policy

`dsh-chat` applies a per-invocation DSH patch disabling `tool-subagent`,
`tool-subagent-fork`, `tool-subagent-control`, `tool-agent-team`,
`tool-workflow`, `workflow-ptc`, `subagent-spawn-in-process`, and
`subagent-fork-in-process`. These IDs were inspected in the installed DSH
0.3.0-rc.2 Headless composition. `/subagents` reports OFF and zero budget;
`/subagents off` keeps it off. `/subagents 1`, `2`, or `3` reports that temporary authorization is unsupported; no authorization is granted. No authorization is persisted or recovered on
resume. This policy applies only to this wrapper, not other DSH invocations,
other programs, or agents launched through shell commands. It is not a sandbox
against intentional shell-based delegation or other installed plugins.

The installed subagent manager reserves concurrent capacity and releases it at
teardown, and messaging can cold-resume children. Its observed manager
admission methods are package-private; the documented public service does not
expose a verified admission hook covering startup, resume, and additional input.
Therefore a cumulative budget, atomic reservation, and startup failure charging
are not implemented. Do not infer enforcement from lifecycle events or prompt
instructions. See the official [subagent subsystem](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/subagent)
and the installed `@deepseek-ai/dsh-subagent/src/manager.ts`. DSH documents
`--patch` as an extra overlay in `dsh --help`; the runtime must be re-audited
if the composition or version changes.

## Verification evidence

On 2026-12-15, the candidate ran from a synthetic directory with Flash/low.
Native JSON events were captured at `/tmp/dsh-chat-smoke-jiangm5/events.jsonl`;
the temporary path may be cleaned by the host. `ops_status` completed with
`state: ready`, no issues, and runtime 0.3.0-rc.2. Its actual inventory included
`bash`, `write`, `edit`, `apply_patch`, and `ops_inspect_local_file`, and did not
include native subagent, fork, workflow, team, or child messaging tools.
`ops_inspect_local_file` read a synthetic file, `bash` returned `shell-ok`,
and `acp_status` completed and reported billion-context 0.1.219. A second
invocation resumed the same session and recalled a token from the first turn;
both invocations received identical eight-entry overlays. The test exercised
file reading and shell execution; the inventory establishes availability, not
execution, of write/edit operations. It did not independently exercise every
possible plugin or shell-based delegation route. Cost was not measured.

Run `python3 -m unittest discover -s tools/tests -v` with the installed profile
to check local commands, generated overlays, and composed configuration. These
tests make no inference requests. Default new sessions remain Flash/high;
session-specific model and effort selections continue to be restored.

## Existing local compatibility patches

The existing dsh-ops 0.5.8 changes were inspected, not modified:

* `lib/presets/detect.js`: `modeOf` returns `standard` when no preset is selected.
  Original backup: `~/.dsh/backups/dsh-ops-detect-20261215-203410.js`.
* `lib/integration/diagnostics.js`: reports `presetOf(ctx, agent) ?? null`.
  Original backup: `~/.dsh/backups/dsh-ops-diagnostics-20261215-204119.js`.

## Rollback

Restore the backup created during deployment (substitute its recorded path):

```sh
cp -p ~/.local/bin/dsh-chat.pre-default-off-20261215 ~/.local/bin/dsh-chat
```

Alternatively, reinstall the previous `tools/dsh-chat.py` revision.
The overlay is temporary and does not change DSH profile files, plugins, model
settings, or histories. Restoring the previous wrapper also restores its previous
delegation behavior; the policy above will no longer apply.
