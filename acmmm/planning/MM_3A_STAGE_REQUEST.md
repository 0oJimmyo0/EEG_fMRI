# MM-3A — Consolidated participant acquisition and initial diagnostic request

**Status: approved, bounded MM-3A stage.** Initial transfer is development-role objects only; fresh private preflight receipts remain mandatory.

## Question and stage boundary

The first scientific development experiment is whether the frozen, independently pretrained CBraMod EEG and SwiFT fMRI representations show cross-modal correspondence beyond simple neural features, random-network controls, and timing-aware nulls, and whether any result is stable to the unresolved five-volume convention. This is a development diagnostic, not publication-grade generalization evidence and not the NeuroPlatonic method test.

MM-2T resolved the timing question only to a finite set (C0/C5). The proposed stage must report both mappings and must not select one from results. No HRF lag is tuned. If an authority rejects this sensitivity set, paired scoring stays blocked until a run-specific timing source is obtained.

## Metadata-screened development cohort and exact manifest

Selection was made from the official NATVIEW public S3 object inventory and run sidecars, with no neural object bodies downloaded. Of 40 task-Inscapes session groups, 39 had both modality products, 24 had a complete matching 17-object bundle, and 16 met the deterministic duration screen (raw and processed EEG sidecars each report at least 600 s; BOLD sidecar reports TR=2.1 s). These 16 groups represent 13 participants including the existing development participant (15 groups/12 new participants). This is metadata eligibility only; actual dimensions, retained intervals, spatial identity, and marker correspondence must be verified per participant before feature extraction.

The frozen private manifest selects five additional participants by: exclude the already inspected development participant; require all 17 objects and the duration/TR criteria above; select one session per person, preferring session 01 then lexical session; sort eligible participant identifiers lexicographically; select the first five. No model output or signal value enters selection. The existing participant plus the first three selected participants are the four-person development pool. The final two selected participants are reserved independent evaluation participants; do not access their signal products or outcome-bearing information until the protocol and extraction outputs are frozen.

The private manifest is outside Git and contains all 85 exact S3 keys, byte counts, ETags, last-modified values, and participant/session assignments. It also freezes roles: the first three selected people are development, the final two are reserved evaluation, and the previously inspected person remains development-only. Manifest SHA-256: `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`. The exact authorized transfer total requested is **636,217,505 bytes** (0.636 GB decimal), well below the 2 GB proposed cap. All 85 identities were rechecked with provider HEAD metadata; no payloads were transferred. S3 ETags are not cryptographic hashes. At transfer, rerun the fresh receipt and HEAD checks, then compute local SHA-256 for each received file.

Per participant, the 17-object allowlist contains:

- Processed continuous EEG `.set`, its EEG JSON, channel TSV, and event TSV.
- The task-specific MNI152 3-mm preprocessed BOLD NIfTI, task-sidecar JSON, motion-confound vector, and released Schaefer-400 7-network BOLD TSV.
- Session scans TSV; electrode JSON/TSV; raw EEG channel and event sidecars; and the EEG- and fMRI-associated scanner-trigger physiological sidecars/series.

No raw EEG/BOLD source arrays, video/stimulus archive, additional atlas, or checkpoint is included. The existing nine verified spatial reference assets and frozen CBraMod/SwiFT checkpoints would be reused. Before any transfer, the private allowlist is the sole acquisition boundary; any changed size, ETag, source path, license, or participant role stops the affected transfer.

The [original NATVIEW portal](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) and [individual-download listing](https://fcon_1000.projects.nitrc.org/indi/retro/NAT_VIEW/nat_view_links.html) identify the official provider path. The researcher confirmed NITRC/INDI registration and noncommercial academic research use. Do not redistribute raw data or account evidence. ACCRE destination permission and available project quota must be rechecked before transfer.

## Requested caps and expected footprint

| Resource | Requested stage cap | Current estimate |
|---|---:|---:|
| New data transfer | 2,000,000,000 bytes | 636,217,505 bytes for the exact 85-object allowlist |
| Additional persistent/temporary storage | 5 GB | <2 GB target if transforms stream one participant/volume at a time (five uncompressed 3-mm BOLD copies would be ~1.6 GB if dimensions match the inspected run); verify measured peak before scaling |
| A6000 allocation | 0.5 GPU-hours aggregate | No batch-two SwiFT; batch-one only. Prior warm SwiFT throughput was ~0.017 s/window, with a 2.433 s first forward. Five full 288-frame runs imply at most about 1,345 20-frame windows before EEG/support exclusions; profile one participant, estimate <0.03 GPUh for pretrained inference, and stop at the 0.5-hour cap |
| CPU | 8 cores, 4 elapsed hours (32 core-hours maximum) | Estimate after the first participant’s receipt-bound preprocessing profile |
| New environments/checkpoints/datasets | 0 | Reuse pinned local environments, existing CBraMod/SwiFT checkpoints and approved reference assets |

The one-run development participant has only 13 maximum disjoint 42-second full-SwiFT-context windows before stricter physiological-lag margins; this is a small feasibility gallery. A per-participant eligibility pass must recompute exact common support and galleries under C0 and C5 before any score. If the gallery is too small or timing cannot be reconstructed, stop before paired scoring rather than loosening overlap exclusions.

## Frozen input and timing contracts

- **EEG:** pinned CBraMod; 19-channel deterministic mapping, source-documented project preprocessing adaptation, one-time volts-to-microvolts conversion, antialiased 250-to-200 Hz resampling, 30-second inputs, boundary-contained segmentation. Reuse the exact verified implementation. This remains an adaptation, not an exact reproduction of original CBraMod downstream preprocessing.
- **fMRI:** pinned SwiFT contrastive checkpoint; exact existing spatial adaptation, whole-brain mask and whole-recording normalization, retained TR=2.1 s, 20-frame full-context windows, batch size one. Final SwiFT attention depends on all 20 frames; output tokens are not treated as temporally independent.
- **Common supports:** one fMRI window covers 20 TR bins (42 s; first-to-last onset separation 39.9 s). Where needed, aggregate two 30-second EEG windows whose union covers the same 42-second interval; record both contributing intervals. Never filter across removed EEG intervals or pair through a gap. Preserve native timestamps and all source events.
- **C0/C5:** C0 pairs fMRI frame `j` with observed scanner trigger `j`; C5 pairs frame `j` with observed trigger `j+5`, only for observed triggers. Exclude unmatched frames and every EEG context intersecting a removed interval. Report each convention separately using identical participant splits and prespecified gallery construction. No score-based convention, layer, lag, window, or participant selection.
- **Normalization:** distinguish offline participant-held-out evaluation from prospective inference. Existing SwiFT whole-recording normalization is transductive; it may only be used if this stage explicitly defines offline run-level preprocessing, and it cannot support a causal/prospective claim. Fit all scaling, PCA/CCA/mappings, and selection on development participants only. Hold the two reserved participants out until the pipeline is frozen.

## Execution order and no-go gates

1. Recheck repository scope, current source/checkpoint hashes, research-use terms, exact 85-object manifest, ACCRE destination/write permission, quota and fresh audit receipt.
2. Transfer only the allowlist; verify bytes, ETags as provider metadata, and local SHA-256. Keep participant-level evidence private. Store the two reserved evaluation bundles in a separately permissioned, sealed directory; no preprocessing or feature-extraction job may read them before the development pipeline is frozen.
3. Independently qualify only the existing and three assigned development runs: EEG channel order/preprocessing/intervals/events; fMRI dimensions/TR/space; spatial transform and atlas occupancy. The two reserved evaluation bundles remain sealed until the pipeline, candidate rules, metrics and feature extraction are frozen. Reject a run on source/identity discrepancy; do not substitute another participant without a revised manifest.
4. Freeze participant roles, C0/C5 mapping implementation, common support exclusions, candidate galleries, metrics, random controls and nuisance controls before any metric result.
5. Stream frozen feature extraction for a development participant; verify cache identity, loaded model state, input/output semantics and repeatability. Profile cost before continuing. No training.
6. Run D0 synthetic/evaluation-infrastructure checks; then D1 geometry comparisons (band power and covariance controls; pretrained and fixed-seed random CBraMod against 450-ROI BOLD/SwiFT; band power against SwiFT; pretrained CBraMod against SwiFT) with calibrated geometry and participant-level reporting. No raw cosine between incompatible spaces.
7. Run D2 only as prespecified diagnostics: C0/C5, zero lag and only source-motivated fixed/calibration-only lag if separately fixed, full-context support, matched smoothing/uniform aggregation, block-aware temporal nulls and motion/stimulus controls. No evaluation-participant tuning.
8. Run D3 conventional paired-data baselines only after the synchronization uncertainty protocol is accepted: ridge, regularized CCA, reduced-rank regression, capacity-matched small MLP, and contrastive alignment only if justified. Count paired examples used in fitting, selection and calibration.
9. Freeze the development pipeline and cache identities, then open the two reserved participants only for one independent confirmation pass. Do not tune, select timing convention, or revise the method from those outcomes. Independently score all metrics and report candidate/gallery sizes, exclusions, participant coverage, resources, failures and uncertainty. Stop and return for review before any novel NeuroPlatonic method.

The initially small 4-development/2-reserved-evaluation design is only feasibility evidence. It cannot support a broad population-generalization claim. If the first diagnostics are verified and informative, a later expansion should add participants and, where the claim warrants it, a genuinely independent dataset/backbone and multimedia task. Name the claim/reviewer concern, estimate cost and obtain one bounded separate approval before that expansion.

## Approval record

Researcher approval was provided for this single consolidated MM-3A contract: the exact private five-person manifest, frozen six-person role split including the existing development participant, source-pinned encoders, and C0/C5 sensitivity protocol. The approval excludes other datasets/checkpoints, locked data and NeuroPlatonic training, and does not alter ICME/ICML permissions. Initial transfer is development-role only, after fresh receipts.


## Authorization update (2026-12-14)

The researcher approved this exact MM-3A scope. This supersedes the proposal-only status above. The private manifest is unchanged (85 objects/636,217,505 bytes; SHA-256 `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`). To preserve the reserved confirmation role, the initial transfer is restricted to the 51 development-role objects (382,041,187 expected bytes); the 34 reserved-role objects (254,176,318 expected bytes) remain unacquired until the protocol/cache freeze and progression gate. All other approved caps and stage boundaries remain in force. Exact preflight and resource receipts must be fresh and precede payload GETs, signal/header reads, or jobs.
