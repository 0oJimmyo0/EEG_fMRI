# MM-2B independent model qualification and fMRI proposal (historical)

**Superseded for the current fMRI work by `MM_2F_BRAINJEPA_INFERENCE_CONTRACT.md` and `MM_2F_FMRI_ASSET_MANIFEST.md`.** The previous proposal did not include a frozen asset allowlist. Preserve its technical findings; do not reuse its expired authorization.

**Current outcome: MM-2B-E TECHNICAL PASS (one adapted CBraMod EEG smoke); MM-2B-S source contract verified; fMRI input and inference remain blocked.** The proposal below does not authorize additional assets or execution.

## Qualified EEG model

CBraMod official source `b9e961003214326972c567eff390e75b0287e32a`; existing approved checkpoint SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`. A single boundary-contained NATVIEW EEG interval was prepared as `[19,30,200]` float32 and passed twice as `[1,19,30,200]`. Strict loading, tensorwise equality, finite output, positive representation variance, and deterministic repeated output passed. The output is a grid of patch embeddings `[B,C,S,D]`, not a pooled recording embedding. Details and measured resources: `../audits/MM_2B_EEG_VERIFICATION_REPORT.md`.

The input used a documented project bridge: channel selection/name aliasing, one-time µV read, and anti-aliased 250→200-Hz resampling. The processed NATVIEW filter/reference history is not identical or fully documented relative to CBraMod's TUEG data processing. Therefore classify this as **released-code inference with a project-specific preprocessing adaptation**, not exact native pretraining-distribution fidelity. No cross-modal calculations were made.

## fMRI model and asset status

Brain-JEPA remains the preferred low-dimensional independent fMRI candidate over SwiFT for the first source/asset bridge, not because of any performance comparison. Original input is `[B,1,450,160]` after the dataset loader's channel axis, ordered Tian-S3-50 then Schaefer-400. At NATVIEW TR 2.1 s, this is 336 seconds of frame-bin support and allows at most one disjoint context in the longest verified EEG segment. Meta NeuralBench's target-encoder adapter supports a source-backed 16-frame path (33.6-s frame-bin support) with mean padding and context-dependent temporal positions. It is an adaptation, with global attention over the entire window; no token is a 2.1-s-local independent observation.

The fMRI input remains blocked by the exact MNI reference/header semantics, atlas releases/order, source-compatible 450-ROI extraction, population normalization, and checkpoint terms/integrity. See `MM_2B_FMRI_ASSET_MANIFEST.md` and `BRAINJEPA_CONTEXT_COMPARISON.md`. The author checkpoint's size and Drive ID are metadata, not permission or verified cryptographic identity. No fMRI assets or checkpoint were acquired.

## Next fMRI technical sequence, after exact approval

1. Resolve one precise allowlist for the gradient mapping, Schaefer-400 and Tian-S3-50 labels, exact 3-mm MNI reference/mask if required, and the Brain-JEPA checkpoint only if its license/use terms are established.
2. Verify input-space identity and label-preserving atlas extraction, parcel coverage/order, time indices, and explicit normalization adaptation.
3. On identical 160-frame input, compare original Brain-JEPA and the Meta adapter: checkpoint tensors, position tensors, token order and output semantics. Establish tolerances from deterministic source behavior before inspecting output values.
4. Only if the implementation comparison passes, run one 16-frame Meta-adapter forward as a technical context test.
5. Stop. No synchronized similarity, retrieval, alignment, lag search, training, or additional recording.

Proposed later ceiling is 0.5 aggregate A6000 GPU-hours for the two fMRI technical conditions, one GPU and batch one. This is not a current allocation. Actual environment and memory must be measured after exact configuration and inputs are authorized. Do not repeat the CBraMod inference.

## Gate B remains separate

The 288 original EEG `urevent` R128 markers correspond ordinally to 288 retained BOLD volumes at 2.1-s spacing; two marker times fall in EEG removed intervals. The event mapping is source-consistent, but run-specific initial dummy-volume handling remains unresolved. This prevents paired-time claims. No cross-modal lag may be chosen using signal or model similarity. Independent modality forwards cannot be described as synchronized representation alignment.

## Stop conditions and publication scope

Stop before fMRI inference if any asset identity/license, spatial transform, ROI ordering, normalization, checkpoint provenance, source comparison, or authorization gate fails. The one-run smoke is development evidence only. If verified findings support the hypotheses, later proposals should name the publication claim/reviewer question addressed by additional participants, datasets, backbones, calibration budgets and multimedia/functional tasks, estimate costs, and request bounded authorization. Provisional budgets do not cap eventual ACM MM publication-quality evidence.
