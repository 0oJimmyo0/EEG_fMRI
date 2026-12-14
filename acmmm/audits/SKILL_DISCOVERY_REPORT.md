# Skill discovery and application report

Date: 2026-12-13. Repository root: nested `eeg-fmri` checkout; working tree: `.work/acmmm-mm11`.

| Skill | Local file inspected | Lock entry | Application in this stage |
|---|---|---|---|
| source-driven-development | `.agents/skills/source-driven-development/SKILL.md` | Present in `skills-lock.json`, upstream `addyosmani/agent-skills` revision `57d90c8b288b6d87787e6451f24af6e095ef4488` | Manually applied: claims were tied to author/venue/publisher sources; current code and proceedings version were distinguished; unknown licensing and compatibility stayed unresolved. No model code was implemented. |
| verification-before-completion | `.agents/skills/verification-before-completion/SKILL.md` | Present in `skills-lock.json`, upstream `obra/superpowers` revision `522986dabe61efd8bee711a6ffe30df679cf6195` | Manually applied: repository state, file inventory, official source paths and documentation consistency are being freshly checked before final status. |
| systematic-debugging | `.agents/skills/systematic-debugging/SKILL.md` | Present in `skills-lock.json`, same `obra/superpowers` revision | Read and available. Applied to the initial wrong-directory Git discovery: traced `pwd` to outer workspace, found nested repo, reran checks there. No research verification failure required a repair cycle. |

Automatic skill activation: **not claimed**. Earlier failure report said source-driven-development was unavailable; this session verified the file exists. Root cause was prior discovery scope/worktree context, not missing skill files. This session manually read the actual skill contents and confirms their existence and pinned entries.

## Remaining blockers

No skill blocker remains. MM-1.1R itself remains PARTIAL because source availability does not establish numerical reproduction, BrainFLORA paper/checkpoint/split correspondence is not fully reconciled, and native fMRI foundation-model compatibility remains unresolved. No tests or experiments were run as part of this documentation stage.
