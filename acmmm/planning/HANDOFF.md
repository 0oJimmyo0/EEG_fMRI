# ACM MM NeuroPlatonic handoff

**Updated:** 2026-12-14 during MM-2F. **Current repository branch:** `codex/acmmm-mm11`; nested worktree under `eeg-fmri/.work/acmmm-mm11`. **MM-2F starting revision:** `8be8d59d249defdcbbe270e9f9b4558dc5f3a42a`. The new MM-2F scope and asset records are under review; no MM-2F assets or checkpoints have been acquired at this update.

## Scientific objective and publication standard

Study pair-efficient alignment of independently pretrained EEG/fMRI foundation representations under temporal-observability mismatch. RQ1 concerns shared geometry; RQ2 physiological delay and encoder context; RQ3 predictive views under limited pairing; RQ4 generalization across participants, acquisition conditions, models and functional tasks. NeuroPlatonic architecture remains unapproved.

Early development is intentionally resource-efficient; it does not constrain the final ACM Multimedia evidence. Smoke tests are not publication-grade results. When verified findings identify a claim or reviewer concern requiring more evidence, actively propose additional participants, independent datasets, backbones, calibration/unpaired-data budgets, repeated draws and multimedia/functional evaluations. Estimate cost and seek separate bounded authorization. Preserve strong comparators, participant-level statistical validity, reproducibility, novelty and publication-scope review.

## Current stage outcomes

- **MM-0:** PASS. **MM-1:** PARTIAL, accepted for bounded feasibility work. Historical NeuroSync qualification is preserved and superseded for experiment selection.
- **MM-2A acquisition/integrity:** 17 exact existing NATVIEW files, 129,120,194 bytes. The dataset is a single technical-development recording. No new signal was acquired during MM-2B.
- **MM-2D:** PARTIAL. Existing timeline reconstruction is source-consistent but run-specific dummy-volume trimming remains unresolved. MNI152 3-mm registration lineage is supported by the pinned NATVIEW CCS pipeline/output suffix, while exact template vintage/overlay and NIfTI coordinate semantics remain unresolved. The recorded SwiFT checkpoint-in-source-pack incident remains in `MM_2D_VERIFICATION_REPORT.md`.
- **MM-2B-E:** TECHNICAL PASS for one frozen CBraMod forward using a project-adapted NATVIEW input. Source `b9e961003214326972c567eff390e75b0287e32a`; existing approved checkpoint actual SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`. Strict loading, tensorwise state identity, finite nonconstant tokens and repeatability passed. Input and output were `[1,19,30,200]`; output is a channel-by-time-patch embedding grid, not a recording-level vector. See `../audits/MM_2B_EEG_VERIFICATION_REPORT.md`.
- **MM-2B-S:** Brain-JEPA original vs Meta NeuralBench context source audit complete; no fMRI inference. Original context is 160 frames; Meta's 16-frame pathway is a source-backed adaptation using mean padding/dynamic temporal positions. Both have global full-input attention support. See `BRAINJEPA_CONTEXT_COMPARISON.md`.
- **MM-2B-F:** PARTIAL/BLOCKED. No fMRI assets or weights were acquired. Exact atlas revisions/order/license, template vintage/overlay, Brain-JEPA checkpoint use terms and cryptographic integrity remain unresolved.
- **MM-2B-T:** BLOCKED. The 288 original R128 markers correspond ordinally to 288 retained BOLD volumes; two events fall in removed EEG intervals. The run-specific dummy-volume convention remains unresolved. No cross-modal similarity, alignment, retrieval or lag estimation occurred.
- **MM-2B-P:** PARTIAL. A source-backed fMRI execution contract exists, but requires exact asset and license qualification plus separate acquisition/inference approval.

## MM-2F current gates

- Researcher-approved scope is additive and ACM MM-only. It covers the existing 17 NATVIEW files, exactly nine public spatial products (242,634,642 expected bytes), CPU spatial QA/ROI extraction, and conditional batch-one Brain-JEPA original-context and short-context technical inference, capped at 0.5 A6000 GPU-hours and 10,000,000,000 additional working-storage bytes. No new signals, other datasets, other checkpoints, training or paired metrics are allowed.
- Exact spatial manifest is `MM_2F_FMRI_ASSET_MANIFEST.md` plus `MM_2F_spatial_assets.json`. The Brain-JEPA checkpoint, gradient mapping CSV and original normalization statistics are excluded or unavailable. The checkpoint and gradient-map terms remain unresolved; no checkpoint permission is inferred from Meta's implementation license.
- The old MM-2D receipt expired. Issue a fresh private MM-2F receipt bound to the committed exact manifest and prior verified 17-file identity before any asset transfer or signal read. Do not copy participant identifiers or private file identities into Git.
- `acmmm/qa/mm2f_assets.py` is the exact-nine HTTPS transfer utility; six synthetic tests pass. It rejects stale/dirty receipts, changed totals/IDs, off-list hosts, identity mismatches and in-worktree destinations. It is not yet run for transfer.
- ACCRE host is `gw02.vm.accre.vu`; approved project storage is private/writable and group quota has adequate headroom. Public HTTPS access works. ANTs/nibabel/FSL modules appear available through metadata, but module loading on this gateway fails because the site default `StdEnvACCRE/2023.lua` calls undefined `check_vm`. Validate the documented toolchain on a compliant CPU compute node; do not alter module files or inject compatibility functions.
- Gate B remains blocked: the 288 marker/volume ordinal map is conditional on unknown run-specific dummy-volume handling. Independent fMRI inference does not clear this gate.

## CBraMod result details

The selected NATVIEW interval was 30 seconds inside one uninterrupted segment, with margins. The source's canonical 19 channel order was used; T7/T8/P7/P8 aliases were canonicalized to T3/T4/T5/T6 without interpolation. Signal was read in microvolts once and resampled anti-aliased 250→200 Hz after isolating the continuous segment. No extra filtering or rereferencing was done because exact NATVIEW preprocessing equivalence is not established. Two forwards took 1.086104 s, max absolute repeat difference 0, variance 0.0844214931; peak allocated memory 34,654,208 bytes (~33 MiB). Measured forward compute was 0.000302 GPU-hours; conservative scheduler allocation including a failed pre-load attempt was ~0.00361 GPU-hours. No training or crossmodal calculations.

One exploratory parser briefly emitted the first row of a headerless numeric file within the already approved package during sidecar discovery; this row was not used. No other data or recording was accessed. The minimization lapse is documented in the audit report without reproducing the values.

## Source pins and blockers

- NATVIEW preprocessing: `a7ac63d526e13817e1031e8a910cc58b46a18ae7`.
- CBraMod: `b9e961003214326972c567eff390e75b0287e32a`.
- Brain-JEPA: `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`.
- Meta NeuralBench adapter: `facebookresearch/neuroai` `feb4a95409e7e3510bfc09f9be607d40a1662d40`.
- SwiFT conditional source: `0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`.

Original Brain-JEPA source has no declared GitHub license and no root LICENSE; its checkpoint is an author Drive object identified by Meta as 1,513,861,285 bytes, without a cryptographic digest or explicit checkpoint license. The gradient map source object is 344,558 bytes with Git blob SHA-1 only. Exact Schaefer-400/Tian-S3-50 atlas assets and the MNI reference are not pinned. Thus no fMRI asset should be acquired until one consolidated exact allowlist and terms review pass.

## Permissions and safeguards

The MM-2B exception is additive and expired at this stage. It permitted only the existing 17 NATVIEW files, one EEG interval, the existing approved CBraMod checkpoint, source inspection and one frozen batch-one CBraMod smoke within 0.25 aggregate A6000 GPU-hours. It did not authorize fMRI inference, new assets, paired analysis, training or more recordings. The successful run used an ACCRE GPU route and stayed within the cap. No ICME/ICML files or permissions were changed. All five locked NeuroBOLT test participants remain inaccessible. No independent review agent was used. Repository-local skills were read and followed manually; automatic activation is not claimed.

## Relevant documents

- `planning/RECORDING_TIMING_CONTRACT.md`
- `planning/NATIVE_RECORDING_INSPECTION.md`
- `planning/NATIVE_EEG_MODEL_CONTRACT.md`
- `planning/NATIVE_FMRI_MODEL_CONTRACT.md`
- `planning/NATIVE_FMRI_TEMPORAL_CONTRACT.md`
- `planning/BRAINJEPA_CONTEXT_COMPARISON.md`
- `planning/MM_2B_FMRI_ASSET_MANIFEST.md`
- `planning/MM_2B_FMRI_EXECUTION_CONTRACT.md`
- `planning/MM_2B_NATIVE_INFERENCE_PROPOSAL.md`
- `planning/BRAINJEPA_CONTEXT_COMPARISON.md`
- `planning/MM_2B_FMRI_ASSET_MANIFEST.md`
- `planning/MM_2B_FMRI_EXECUTION_CONTRACT.md`
- `planning/MODEL_DATASET_COMPATIBILITY.md`
- `planning/DIAGNOSTIC_EXPERIMENT_PLAN.md`
- `planning/PROGRESS_TRACKER.md`, `DECISION_LOG.md`, `SOURCE_REGISTRY.md`
- `audits/MM_2B_EEG_VERIFICATION_REPORT.md`
- Synthetic QA: `qa/cbramod_input.py`, `qa/prepare_cbramod_recording.py`, `qa/run_cbramod_smoke.py`, tests under `acmmm/tests/`.

## Exact next work package

Complete MM-2F only. Validate the nine-entry manifest (242,634,642 bytes), create a fresh private receipt anchored to the previous verified NATVIEW identity, and recheck provider metadata. Then acquire only the nine public spatial files into approved persistent project storage, verifying exact bytes plus available Git blob SHA-1 or S3 MD5/ETag and recording local SHA-256 privately. On an approved CPU route, verify source/template identity and spatial coverage, then extract the ordered 450-region series if QA passes. Do not download the Brain-JEPA checkpoint or gradient CSV while their terms remain unresolved; do not infer with substitute normalization unless a separately approved adaptation is defined. No paired evaluation is authorized. Stop at MM-2F and report the specific author clarification required for model inference.

## Mandatory stopping point and skills

MM-2B ends here. No more signals, assets, checkpoints, fMRI forward passes, alignment/retrieval, training, additional participants/datasets, locked data, ICME/ICML changes or remote push. Before future implementation, read and apply `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md`, plus applicable repository policy. Current status is not a scientific-method validation or publication result.
