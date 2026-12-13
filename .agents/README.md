# Project agent skills

These skills are project-scoped and installed for Codex under `.agents/skills/`.
`skills-lock.json` records their upstream repositories, exact commits and installed
content hashes. Do not use the `-g` / `--global` option for this project.

## Installed set

| Skill | Upstream | Pinned commit | Review |
|---|---|---|---|
| `source-driven-development` | [addyosmani/agent-skills](https://github.com/addyosmani/agent-skills) | `57d90c8b288b6d87787e6451f24af6e095ef4488` | Skills CLI: Snyk medium warning; reviewed contents are one instruction file and contain no scripts or declared tool permissions. |
| `systematic-debugging` | [obra/superpowers](https://github.com/obra/superpowers) | `522986dabe61efd8bee711a6ffe30df679cf6195` | Skills CLI: low risk; reviewed instructions and helper files. |
| `verification-before-completion` | [obra/superpowers](https://github.com/obra/superpowers) | `522986dabe61efd8bee711a6ffe30df679cf6195` | Skills CLI: low risk; reviewed instruction file. |

All three upstream repositories provide MIT licenses; license texts are retained
in `.agents/licenses/` so the installed skill trees keep matching their lock hashes.
The Snyk warning for `source-driven-development` remains
recorded rather than suppressed. Its content directs the agent to treat fetched
documentation as untrusted data.

## Manage

Run commands from this repository root. These install or manage project skills;
omit `-g` so they stay out of the user's global Codex skill directory.

```sh
npx skills list --agent codex
npx skills update
npx skills add addyosmani/agent-skills --skill source-driven-development --agent codex
npx skills add obra/superpowers --skill verification-before-completion --skill systematic-debugging --agent codex
npx skills remove source-driven-development systematic-debugging verification-before-completion --agent codex --yes
```

Review the resulting skill files and `skills-lock.json` diff after any update.
