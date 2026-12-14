# MM-2R authorization conflict

**Status: repository scope amendment approved and applied; signal acquisition remains blocked pending external access requirements and a fresh receipt.** No executable guard was changed.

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

Before the 2026-12-14 exception, the controlling prohibition was explicit repository policy plus the active task's scope. The additive exception now authorizes only the exact one-run NATVIEW acquisition described in `AGENTS.md`, conditional on provider access terms and a fresh receipt. Cluster account, data-transfer and filesystem policies remain separate controls. Read-only checks verified an ACCRE gateway, external HTTPS metadata access, writable group PanFS storage and group quota. These checks do not waive provider access terms.

## Approval authority

The repository instructions do not specify an additional supervisor approval step. The researcher approved the exact bounded exception in the preceding authorization; the repository owner separately approved it in the current authorization. The additive exception is recorded in root `AGENTS.md`. This establishes repository scope only; it does not substitute for NITRC registration, any applicable institutional HRPP/IRB determination, ACCRE access policy, or the required fresh scope-specific audit receipt. Those conditions remain prerequisites to signal access.

## Remaining acquisition gates

1. Researcher and repository-owner approvals are recorded; repository policy does not specify an additional supervisor sign-off. The researcher states there is no IRB concern; no further institutional approval is presumed without an applicable policy requirement.
2. Confirm active NITRC/INDI registration and noncommercial use before signal transfer.
3. Revalidate the exact allowlist and current provider metadata, use the verified ACCRE gateway/storage, and issue a fresh scope-specific receipt.
4. Only after these checks pass may the exact allowlist be acquired and CPU-inspected. Do not change executable ICME/ICML guards or access locked data.

The current session stops before transfer because NITRC registration is unconfirmed and the researcher has asked about expanding beyond the single-dataset scope. The current amendment remains limited to the exact NATVIEW allowlist.
