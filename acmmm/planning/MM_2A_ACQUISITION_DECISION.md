# MM-2A acquisition decision and outcome

**Date:** 2026-12-14. **Scope:** one NATVIEW Inscapes development recording, exact 17-object allowlist. This is a technical feasibility acquisition, not final selection of the paper's primary cohort.

## Decision and authorization

The original-provider NATVIEW run was retained as the first technical sample because the exact objects could be fetched individually over HTTPS, within a 129,120,194-byte allowlist. The researcher confirmed NITRC/INDI registration and noncommercial academic use. The repository owner approved and applied the narrow MM-2A.2 exception. The researcher stated there is no IRB concern; repository policy did not specify an additional supervisor approval. No further institutional requirement was inferred.

The standing evidence-driven expansion principle does not expand this completed one-run authorization. No other participant, recording, dataset, stimulus, atlas or checkpoint was acquired.

## Acquisition outcome

- Fresh scope receipt: PASS, stored privately.
- Current HTTPS HEAD checks: 17/17 exact byte count, ETag and Last-Modified match with the private allowlist.
- Transfer mechanism: exact-object HTTPS via the original public S3 virtual-hosted endpoint with TLS verification. AWS CLI was unavailable. A small allowlisted metadata object verified GET behavior before the full transfer.
- Acquired: 17/17 files, 129,120,194 bytes. Each local byte count and local SHA-256 is verified and recorded privately. The provider supplied no independent SHA-256; local hashes identify the acquired bytes but do not establish provider authenticity.
- Destination: owner-only persistent ACCRE project storage outside all Git worktrees. No archive expansion; no GPU/Slurm use.
- One initial curl attempt failed before a URL was passed and transferred zero bytes. The omitted positional URL was identified, the corrected command passed a small exact-object GET check, and the approved transfer then completed. This failure and correction remain in private evidence.

## Actual recording qualification

The EEG file is readable as 60 EEG channels at 250 Hz, with 159,867 samples and a 639.468-second array. It includes ten boundary annotations, with a longest boundary-free interval of about 356.86 seconds. The official preprocessing source documents gradient artifact correction using `R128`, QRS/pulse correction, resampling to 250 Hz, non-EEG channel removal, 0.3–50 Hz filtering, cleaning/ASR, average reference and ICA/ICLabel. Per-run execution logs were not in the allowlist, so source code is processing provenance, not an independent proof that every operation completed for this file.

The BOLD NIfTI is a 4-D, 288-volume series at TR 2.1 seconds. Its filename and 3-mm grid indicate an MNI152 derivative, but both qform/sform codes are 1 (scanner-anatomical), not a standard-space code. This conflicts with using the file as a confirmed MNI atlas space. A finite, 288-row six-column motion-confound file is present.

Exact timing remains unresolved. The EEG event table contains 286 `R128` events, while the NIfTI contains 288 volumes; two inter-event intervals deviate by more than 50 ms from 2.1 seconds. The two 452-row scanner-trigger physio sidecars are byte-identical, have constant trigger values, and declare 62.5 Hz despite timestamp rows spanning roughly 607 seconds at about 2.08-second intervals. They do not independently resolve a scanner-to-EEG clock map. No lag was applied or estimated.

## Model implications and next gate

EEG input is a conditional path for CBraMod after its source-specific channel/time contract is verified; LaBraM additionally has a passband mismatch with the documented NATVIEW pipeline. Neither model was loaded. No native fMRI path is currently qualified: Brain-JEPA requires a valid ordered 450-region Tian-S3/Schaefer representation and verified coordinate transform; BrainLM similarly requires exact AAL-424 extraction; Brain-OF requires a documented ROI path; UBM requires the fs_LR CIFTI representation, which was not acquired. No model was run.

**MM-2A.2 aggregate status: PARTIAL.** Acquisition passed, but exact timing correspondence and the spatial coordinate contract remain unresolved. The smallest next research action is source-level resolution of (1) the NIfTI standard-space transform/provenance and (2) per-volume timing/dummy-volume mapping for this exact release. A separate MM-2B authorization is required before any atlas extraction, checkpoint download or native forward pass.

CineBrain remains a later multimedia candidate, not an automatic next acquisition. Any dataset/backbone/participant expansion must be proposed after a verified milestone with its scientific claim, cost and bounded authorization.
