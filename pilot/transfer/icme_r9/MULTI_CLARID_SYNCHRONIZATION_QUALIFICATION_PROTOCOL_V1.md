# MULTI-CLARID Synchronization Qualification Protocol — Version 1.0

**Status:** Versioned prospective evidence protocol for EEG–BOLD synchronization qualification (v1.0, 2026-12-22). It is **not** a Task 2 external analysis-protocol freeze; Task 2/3 remain skipped because the Task 1 gate failed on the current v1.0.0 release. No participant data beyond existing R2A pilots was accessed.

## 1. Scope

Applies to resting-state EEG-fMRI external replication data from MULTI-CLARID (`ds005795`). It defines the minimal irrefutable synchronization contract that must be met before any participant-level EEG–BOLD alignment, observation-budget freeze, or selective cohort acquisition is authorized when the as-released timing evidence is contradictory or non-independent.

## 2. Required evidence hierarchy (strongest first)

1. **Authoritative raw acquisition records**: per-run scanner trigger log or EEG trigger channel with absolute clock/timestamps and documented dummy/discard volumes.
2. **Documented cross-modal timing contract**: explicit dataset/author documentation of dummy/discard counts, retained-volume mapping, and acquisition start/stop times; must state how released BOLD volume index `k` maps to EEG sample/trigger.
3. **Independent acquisition timestamps**: per-run BOLD and EEG start/stop timestamps with sub-second resolution and a common epoch, cross-checked against a recorded trigger sequence.
4. **Internal consistency only (necessary, never sufficient)**: trigger count = BOLD volume count, unique strictly increasing markers within recording, spacing consistent with TR, mapping residual ≤2.5 ms, sidecar duration consistent with volumes×TR and slice timing, and absence of contradictory provenance.

Exported `events.tsv`/`.vmrk` tables that are byte/position-identical across subjects or modalities are **not** independent timing evidence and cannot satisfy this protocol alone.

## 3. Pass criteria (all required)

- Documented dummy/discard/equilibrium convention, or explicit statement and proof that zero dummy/discard volumes existed, with provenance.
- Documented unique mapping of released BOLD volumes to EEG/trigger indices/samples, with an independent cross-modal timing anchor.
- Trigger count equals BOLD volume count; all markers unique, strictly increasing, within recording; spacing within 1 sample of TR; trigger-to-volume mapping residual ≤2.5 ms.
- BOLD `EstimatedAcquisitionDuration` (or equivalent sidecar) reconciles with volumes×TR/slice timing within sidecar rounding; any excess must be explained by documented dummy/discard acquisition.
- No unexplained contradiction across release README/CHANGES/sidecars/headers/physio/scans timestamps.
- Subject-specific event/marker records are not copied/identical across distinct subjects or modalities unless an explicit documented acquisition/export reason establishes independence.
- Offset/alignment is fixed prospectively from the documented timing contract; **never** selected, tuned or rescued using prediction performance, labels or outcomes.

## 4. Failure handling

If any criterion fails, synchronization is classified as scientifically indefensible for the current release. Stop MULTI-CLARID expansion, skip Task 2 protocol freeze and Task 3 cohort preparation, prepare (do not send unless separately authorized) an author clarification request, and preserve the failure evidence. Re-qualification requires new authoritative documentation/release and a new versioned protocol; prior stage decisions are not retroactively revised.
