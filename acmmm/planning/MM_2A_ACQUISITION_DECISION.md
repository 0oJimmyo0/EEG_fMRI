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

**Historical MM-2A.2 reading, corrected by MM-2D:** the EEG file has 60 channels at 250 Hz, 159,867 samples and ten boundary annotations. Original EEGLAB `urevent` provenance now establishes 288 R128 timestamps, of which 286 remain sample-linked; boundary restoration recovers original latencies. The longest uninterrupted segment is 358.168 seconds, not 356.86 seconds. Official preprocessing source documents gradient correction using R128, 250-Hz resampling, 0.3–50-Hz filtering, average reference and other cleaning; per-run execution logs remain absent.

The BOLD NIfTI is a 4-D, 288-volume series at TR 2.1 seconds. Its filename and 3-mm grid indicate an MNI152 derivative, but both qform/sform codes are 1 (scanner-anatomical), not a standard-space code. This conflicts with using the file as a confirmed MNI atlas space. A finite, 288-row six-column motion-confound file is present.

The original `urevent` table contains 288 R128 events exactly 2.1 seconds apart, matching the 288 retained BOLD volumes ordinally; two markers lie inside removed EEG gaps. This supports the retained sequence map, but the run-specific `ndvols`/dummy-volume operation is still not certified because its invocation/log is absent. The physio sidecars do not resolve the residual provenance question. No physiological lag was applied or estimated.

## Model implications and next gate

EEG input is a conditional path for CBraMod after its source-specific channel/time contract is verified; LaBraM additionally has a passband mismatch with the documented NATVIEW pipeline. Neither model was loaded. No native fMRI path is currently qualified: Brain-JEPA requires a valid ordered 450-region Tian-S3/Schaefer representation and verified coordinate transform; BrainLM similarly requires exact AAL-424 extraction; Brain-OF requires a documented ROI path; UBM requires the fs_LR CIFTI representation, which was not acquired. No model was run.

**MM-2A.2 aggregate status: PARTIAL. MM-2D correction:** the ordinal retained-volume event sequence is source-supported, with per-run initial trimming still conditional. The official CCS source and derivative suffix support MNI152 3-mm registration lineage, but NIfTI qform/sform codes remain inconsistent and exact template/atlas identity is not verified. See `NATIVE_RECORDING_INSPECTION.md`. Separate explicit authorization is required for atlas/reference products, checkpoint acquisition, atlas extraction and native forward inference.

CineBrain remains a later multimedia candidate, not an automatic next acquisition. Any dataset/backbone/participant expansion must be proposed after a verified milestone with its scientific claim, cost and bounded authorization.
