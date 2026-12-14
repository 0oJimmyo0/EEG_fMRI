# Proposed amendment — MM-2A.2 only

**Approved and implemented 2026-12-14 as an additive `AGENTS.md` scope exception.** The researcher approval was given in the preceding authorization; repository-owner approval was given in the current authorization. The operative text is in the root `AGENTS.md`; this record preserves the reviewed proposal. It does not authorize transfer until the listed external access, institutional, ACCRE, allowlist, and audit-receipt conditions are verified.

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

The additive exception is now applied in `AGENTS.md`; no executable guard was changed. Repository instructions do not require a separate supervisor approval in addition to researcher and repository-owner approval. Institutional HRPP/IRB applicability and NITRC registration are external conditions and remain unresolved; do not transfer until those requirements are satisfied.
