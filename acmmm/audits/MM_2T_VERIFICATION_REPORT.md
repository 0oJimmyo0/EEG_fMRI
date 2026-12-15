# MM-2T — Timing provenance recovery and resumption report

**Date:** 2026-12-14
**Worktree:** `codex/acmmm-mm11`
**Status:** **PARTIAL — decision B (finite, source-supported timing uncertainty).**
**Scope:** Existing NATVIEW 17-file package; source/public metadata; CPU timeline arithmetic and synthetic regression tests. No additional signal or checkpoint access was performed.

## Recovery and authorization

The actual nested ACM MM worktree was recovered at `3d401cad797a2ae762c663787c06cf8e180152f1`, clean, with the MM-2G inference report and no MM-2T report/receipt. An additive MM-2T governance entry was then recorded and committed as `487581777609fbbf5e5c6dc2b96a9e64df45ecc0`. It adds only the bounded ACM MM timing-review scope to `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`, and the MM decision log. ICME/ICML permissions, executable guards, and locked NeuroBOLT access were unchanged.

A fresh private receipt was created before rereading the existing files. Its current SHA-256 is `b675f740f8c7678a2b057857f6bed4ad547f3fc1f146644c25b35a60350148e3`. The 17 existing files matched the earlier exact file identities: 129,120,194 bytes, 17/17. The existing private timeline identity was receipt-bound. No new participant files, checkpoint, atlas, or signal were transferred; no header or participant signal was newly inspected under this resumption. Existing worktree artifacts were not altered.

The skill instructions were read and applied manually; automatic activation is not claimed. The 11 timing-contract tests passed, including explicit failure for unsupported dummy-volume assumptions, irregular/missing triggers, removed EEG boundaries, and invalid spatial identity. The ACCRE shell startup emitted its known Lmod `check_vm` error; ordinary permitted commands completed. No Slurm/GPU job ran.

## Evidence reconciliation

- The paper says five initial fMRI volumes are discarded. The [pinned official wrapper](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/blob/a7ac63d526e13817e1031e8a910cc58b46a18ae7/fmri/ccs_preproc_bids_docker.sh) sets `numDropping=0` and passes it to the [functional preprocessing script](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/blob/a7ac63d526e13817e1031e8a910cc58b46a18ae7/fmri/preprocessing/ccs_bids_01_funcpreproc.sh). That script can drop the configured count, but the checked-in default does not establish the invocation used for this run.
- The authorized run’s BOLD sidecar has TR=2.1 s and no explicit discarded-volume count or volume-onset table. The processed image has 288 volumes. Original EEGLAB provenance has 288 R128 triggers at 2.1-s intervals; 286 map to retained EEG samples and two lie in removed intervals. The BIDS scans table contains no acquisition-origin field, and the existing package has no raw BOLD time series or run-specific preprocessing log.
- Thus, equal volume and trigger counts support the ordinal relationship but do not identify which raw-volume index became retained volume zero. The **NATVIEW paper** reports the five-volume discard, whereas the **pinned wrapper default** is zero.

The finite timing set is C0 (output volume `j` ↔ trigger ordinal `j`) and C5 (output volume `j` ↔ trigger ordinal `j+5`, only while the trigger is observed). The C5 rule does not extrapolate missing triggers; any unmatched tail is excluded. They must both be reported if paired results are later authorized; no convention may be selected by score.

For the already reconstructed development run, full-support arithmetic for a 20-frame SwiFT context (42 seconds at TR 2.1) gives 226 C0 and 222 C5 rolling starts before nonoverlap restrictions, and at most 13 disjoint full-context candidates under either convention. This calculation also requires one uninterrupted EEG interval to contain the entire support. It is not an inference or retrieval result. Two trigger events fall in EEG gaps. Physiological delay remains a distinct RQ2 factor and was not estimated.

## Metadata-only cohort inventory

The official public S3 object listing was paginated for `raw_data/` and `preproc_data/`; the 40 pages returned 38,597 objects total. Across task-Inscapes paths, 40 run/session groups were listed; 39 had both modality products. Exactly 24 groups had the same complete 17-product file bundle as the inspected recording. Public JSON sidecars were read in memory for those complete bundles only: all 24 declare Inscapes and TR=2.1 s; none declares `NumberOfVolumesDiscardedByScanner`. Sixteen groups meet the predeclared metadata screen of raw and processed EEG `RecordingDuration >= 600 s`; these represent 13 people including the existing development participant (15 groups/12 people are newly eligible). No signal object body was downloaded or read.

A deterministic proposal selects one session per person (prefer session 01, then lexical session; lexical participant ordering), excluding the existing inspected participant, and takes the first five remaining eligible people. The exact 85-object allowlist is held outside Git. Its SHA-256 is `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`; expected total is 636,217,505 bytes. The private manifest also freezes roles: first three selected people are development, final two are reserved evaluation; the already inspected person remains development-only. Every object passed a provider HTTPS HEAD check against the paginated listing for content length and ETag. ETags are recorded as provider identity metadata, not treated as SHA-256. No object bodies were fetched.

## Decision and boundary

**Decision B.** Timing is bounded by two source-supported indexing conventions, but full paired-time correspondence is not declared verified. A run-specific raw volume count/log or provider clarification could narrow the set. Alternatively, a later explicitly approved sensitivity protocol can report both C0 and C5 without choosing between them. The existing development participant is permanently development-only.

MM-3A remains **proposed, not authorized**. The exact scope, manifest, split, resource caps, and timing sensitivity protocol are in `../planning/MM_3A_STAGE_REQUEST.md`. No acquisition, feature extraction, model inference, cross-modal similarity, retrieval, lag search, training, or evaluation occurred in MM-2T.

## Resource accounting

MM-2T acquired zero signal/checkpoint bytes and used zero GPU-hours/Slurm jobs. The private metadata inventory and proposed manifest occupy 11,566,827 bytes in the MM-2T private directory, below the 1 GB temporary-storage ceiling. The additional 85-object MM-3A manifest was verified only with metadata HEAD requests. The proposed MM-3A caps were reduced using the exact manifest and measured batch-one SwiFT throughput to 5 GB working storage and 0.5 aggregate A6000 GPU-hours; these are not currently authorized.
