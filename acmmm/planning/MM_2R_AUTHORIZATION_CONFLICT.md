# MM-2R authorization conflict

**Status: acquisition remains blocked pending approval and policy update.** This is a policy diagnosis and proposal. No governing file or executable guard was changed.

## Controlling rules inspected

- `AGENTS.md` says existing research permissions and audit gates remain unchanged; current authorized scope is F0 audit/corrected P0, and new cohort processing and locked evaluation are prohibited.
- `pilot/SELF_AUDIT_PROTOCOL.md` says the current batch is F0 only, prohibits external data/test access in the described F0 scope, and requires a fresh scoped self-audit for changes to data manifests, source, configuration or execution.
- `pilot/BASELINE_FIDELITY_GATE.md` opens with “BLOCK P1/P2/P3 and new data until audit review” and “No new compute or dataset access authorized by this document.” It also preserves five locked participants/eight scans.
- `FAST_TRACK.md` records the completed F0.1 boundary and says no subsequent baseline or training is authorized by that closeout.
- The current MM-2A acquisition decision and handoff correctly stop before any signal access because these repository-wide rules conflict with the scoped task authorization.

## What requires the amendment

| Action | Current governing status | Reason |
|---|---|---|
| New public NATVIEW signal acquisition | Prohibited under current scope | `AGENTS.md` current-scope rule; fidelity gate blocks new data; this is a new cohort/product. Public access does not override project authorization. |
| Reading signal headers or archive members | Prohibited until acquisition/access is authorized | This is data access and processing beyond F0. The task scope also expressly forbids it before approval. |
| CPU inspection of one development run | Prohibited until a narrow data-access scope is added | CPU-only does not remove the data-access restriction. |
| Downloading a new foundation-model checkpoint | Not authorized | Current repository scope is F0/P0; task expressly excludes checkpoints. No global checkpoint-download firewall was found. A later model-specific scope and source/license review are required. |
| Native forward inference | Not authorized | Requires a future stage approval, model/data contracts, and fresh audit receipt. Existing launch receipts are scoped to their audited ICME commands/configurations; they do not authorize ACM MM jobs. |

## Documentation policy versus executable controls

Read-only inspection of the named project scripts found no universal repository-wide network or filesystem interceptor for arbitrary new datasets. Existing executable controls are scoped: e.g. NeuroBOLT/UnEBOLT scan allowlists, model launch gates, and hash-closed audit receipts. They fail closed for their defined ICME execution paths; they are not an ACM MM permission grant and an isolated Git worktree is not an exemption from `AGENTS.md`.

The controlling prohibition is therefore explicit repository policy plus the active task's scope. Cluster account, data-transfer and filesystem policies are separate controls. Current shell is on `gw01.vm.accre.vu`; this check did not establish that it is an approved transfer node or confirm a user/project quota. Dataset access terms are a fourth, separate control.

## Approval authority

The inspected repository instructions do not name a specific person or role authorized to amend the project-wide scope. Because the proposed amendment would expand research access beyond the existing F0/P0 scope, obtain explicit approval from the researcher and repository owner/research supervisor responsible for the locked-cohort policy. If these are different people, both approvals should be recorded. No amendment is active until that approval is recorded and a scoped policy change is reviewed and committed.

## Required sequence

1. Researcher reviews and approves the exact text in `MM_2R_PROPOSED_SCOPE_AMENDMENT.md`.
2. Repository owner/research supervisor confirms that the amendment does not conflict with institutional, cluster, IRB, or participant restrictions.
3. Implement only the approved ACM MM scoped policy addition; do not change executable ICME/ICML guards.
4. Run the repository's required documentation and self-audit review, then verify the policy diff and locked-data rules independently.
5. Only after a fresh, approved MM-2A.2 receipt exists may the separately approved allowlist be acquired and CPU-inspected.

The current session stops at step 1. MM-2R does not apply the amendment or authorize data access.
