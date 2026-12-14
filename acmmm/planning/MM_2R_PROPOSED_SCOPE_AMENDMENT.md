# Proposed amendment — MM-2A.2 only

**Draft for researcher and repository-owner review. Not in force.** The text below is the complete proposed addition; it has not been added to `AGENTS.md` or any executable guard.

## Proposed policy addition

> ### Scoped ACM MM feasibility exception — MM-2A.2
>
> After explicit written approval by the researcher and repository owner/research supervisor, the ACM MM NeuroPlatonic worktree may perform MM-2A.2 only: acquire and inspect one deterministically selected development participant's matched EEG–fMRI Inscapes recording from the original NKI/FCP-INDI NATVIEW release (provider-described 600-second run), solely to verify recording timing and native-input feasibility. The approved file allowlist, provider revision, research-use basis, destination, and fresh audit receipt must be recorded before transfer. This permission would not apply to CineBrain, NEMAR-derived products, or another dataset.
>
> The exception is limited to no more than 20,000,000,000 decimal bytes of neural-data transfer, no more than 50,000,000,000 decimal bytes of additional storage including temporary/extracted products, one participant, one dataset, and CPU-only metadata/signal inspection. It authorizes zero GPU-hours, no Slurm jobs, no checkpoints, no model inference, no training, no alignment/retrieval experiments, and no additional participant or dataset. It expires at MM-2A.2 completion or 30 calendar days after written approval, whichever occurs first. Any expansion requires a new stage authorization.
>
> All existing controls remain active and unchanged: the five locked NeuroBOLT evaluation participants and associated artifacts, ICME baseline-fidelity gates, ICML scope and permissions, source and asset revision verification, exact allowlists, provenance and licensing review, privacy requirements, cluster policies, fresh hash-closed audit receipts, independent verification, and stage-specific stopping points. This exception does not authorize access to any locked evaluation data or modify executable launch/access guards.

## Exact policy delta if approved

```diff
 Current authorized scope is F0 audit/correct P0 within existing approved cap.
 Do not launch P1, innovation, new cohort processing or locked evaluation.
+Scoped exception for ACM MM NeuroPlatonic MM-2A.2, after written researcher and repository-owner/research-supervisor approval: the original NKI/FCP-INDI NATVIEW release, one deterministically selected development participant, one matched 600-second Inscapes EEG–fMRI run, exact preapproved file allowlist, <=20,000,000,000 decimal bytes transferred, <=50,000,000,000 decimal bytes additional storage, CPU-only inspection, zero GPU-hours. No CineBrain/NEMAR/other dataset, checkpoint acquisition, inference, training, alignment/retrieval experiment, or additional participant. Expires at MM-2A.2 completion or 30 calendar days after approval, whichever occurs first. All locked-data, ICME, ICML, provenance, license, cluster, audit-receipt and privacy guards remain unchanged. Requires a fresh scoped audit receipt before access.
```

Do not apply this patch until the required approvals and stage review are recorded. If the repository owner prefers not to amend global `AGENTS.md`, the same verbatim text can be added as an explicitly referenced scoped exception there; a standalone ACM MM note alone does not override the current `AGENTS.md` prohibition.
