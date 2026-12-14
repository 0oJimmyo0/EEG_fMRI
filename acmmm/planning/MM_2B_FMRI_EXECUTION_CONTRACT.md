# MM-2B-P — Next independent fMRI technical execution contract

**Status: proposal only; acquisition and execution are not authorized.**

## Selected development route

Prioritize Brain-JEPA's source-backed Meta target-encoder adapter over immediate SwiFT execution. This is based on the lower-dimensional 450-ROI source pathway, not on performance. SwiFT requires a 96³, 2-mm volumetric conversion and mask/normalization bridge; it has no demonstrated runtime advantage. Preserve original Brain-JEPA's 160-frame context as the source-faithful reference. Treat 16-frame input as an adapter condition, not original-pretraining inference.

## Hard gates

1. Resolve the exact MNI reference vintage, affine and header semantics through official provenance and overlay QA. Do not edit the original NIfTI header.
2. Pin the exact Schaefer-400 and Tian-S3-50 atlas label assets, space, resolution, interpolation, ROI order, checksums, licenses and bytes. Verify all 450 parcels and Tian-then-Schaefer order.
3. Obtain author checkpoint-use terms and verify the current Drive object identity, size and available integrity metadata. The currently documented 1,513,861,285-byte object is not authorized for acquisition.
4. Pin both source revisions/files and the environment. The Meta source is MIT; the Brain-JEPA repository and weights have no verified license grant. No install is authorized in this stage.
5. Explicitly define the single-recording normalization adaptation. Population-level robust statistics are not available from this one recording; any substitute is not native fidelity.
6. Keep synchronized Gate B blocked: the run-specific dummy-volume handling is unresolved. A single-modality fMRI forward does not require EEG correspondence, but cannot support a paired claim.

## Proposed execution sequence after exact asset approval

**F0 — CPU input qualification:** verify all allowlisted object hashes/bytes; inspect archive safety; prepare an ROI tensor with source volume identity, affine/reference, atlas hashes/order, temporal indices and explicit normalization recorded. Independently check ROI coverage, ordering and temporal axis.

**F1 — matched 160-frame source comparison:** on identical `[1,450,160]` input, compare original Brain-JEPA and Meta adapter. Check shared checkpoint tensors, gradient and temporal positions, token order, axes, finite/noncollapsed outputs and repeatability. Define numerical tolerances from deterministic operations before examining model values; do not assume exact parity.

**F2 — conditional 16-frame technical forward:** only after F1 passes, run one Meta adapter forward on a predeclared 16-volume interval. At NATVIEW TR 2.1 s, this has 33.6-s frame-bin support (31.5-s onset-to-onset). Mean padding and changed temporal positions are part of the documented adaptation. Do not compare EEG, compute retrieval, optimize lag or call this a retrieval test.

The model uses global attention, so each representation depends on the full input window. A 358.168-s longest EEG-contiguous interval has at most ten disjoint 33.6-s spans by duration before filtering, physiological and edge margins; this is a geometric upper bound, not a synchronized candidate count.

## Proposed resources and stop rules

Request at most 0.5 aggregate A6000 GPU-hours for the matched 160-frame implementation check and conditional 16-frame test, one GPU and batch one. Profile actual memory after exact configuration and inputs are approved. CPU preprocessing is separately measured. Stop if any asset identity/license, reference space, parcel, order, normalization, checkpoint, loaded-state mapping or cap check fails; if output is nonfinite or collapsed; or if the allowed receipt is absent/stale. No additional recording or participant is included.

This technical test does not validate NeuroPlatonic, paired alignment, retrieval or any publication claim. If later verified findings are promising, propose the additional independent participants/datasets, backbones and multimedia/functional evaluations needed for ACM Multimedia, with claim-specific rationale, cost, and separate authorization. Initial development budgets do not cap publication-grade evidence.
