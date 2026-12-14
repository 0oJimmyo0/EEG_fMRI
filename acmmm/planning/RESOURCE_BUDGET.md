# ACM MM resource plan

Planning ceilings only. No work in this stage consumes the provisional ACM MM allocation.

| Phase | Provisional A6000 GPU-hours | Current status |
|---|---:|---|
| Research qualification | 0 | Current scope; actual use 0 |
| Data/model compatibility | 10 | Not authorized |
| Baseline reproduction | 35 | Not authorized |
| Scientific diagnosis | 25 | Not authorized |
| Method development | 50 | Not authorized |
| Final experiments | 80 | Not authorized |
| Contingency | 40 | Not authorized |
| **Total ceiling** | **240** | Planning estimate only |

## Current source-metadata sizes (not local measurements)

The recovered source audit records approximately 241 GB for the full THINGS-EEG2 NEMAR release, 102 GB for the complete BrainFLORA HF bundle and 141 GB for the CineBrain HF release. These totals are not additive requirements: the selected retrieval subset has not been defined, EEG signals are absent from the BrainFLORA bundle, and file manifests/licenses have not been frozen. BrainFLORA's relevant checkpoint metadata totals about 1.30 GB, but no weights were downloaded. Exact local retrieval subset, temporary storage, cache volume, RAM and CPU cost remain unknown.

## Proposed first reproduction estimate

Proposal is an fMRI-only BrainFLORA checkpoint evaluation on the official preprocessed product and gallery, using the existing source evaluator with `--models single --modalities fmri`, after paper-version and manifest gates. GPU hours: **not established**; budget only a capped two-A6000 GPU-hour smoke allotment if separately approved, with CPU fallback for data/static checks. Storage: inspect manifest first; preliminary metadata upper bound is the full BrainFLORA HF bundle (102 GB), but that is not a justified retrieval download target. The exact fMRI subset/checkpoint bytes must be taken from current file metadata before approval. Do not download or execute now.

If the official metadata cannot isolate the data products needed, stop and revise the proposal rather than allocate the full bundle by default.

## Measurement policy

After an approved first batch, record actual wall time, GPU utilization/peak memory, bytes read/written, CPU/RAM and cache shape. Update the budget based on measured throughput. Do not assume continuous GPU availability or plan distributed/full foundation pretraining. No number in this document authorizes a job.
