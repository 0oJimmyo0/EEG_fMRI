# MM-2B minimal native-forward proposal

**Status: NOT AUTHORIZED; currently BLOCKED by two specific data-contract issues.** No checkpoint, environment, atlas or inference was executed/acquired under MM-2A.2. This proposal does not extend the completed one-run authorization.

## Candidate pair

| Modality | Candidate | Source revision | Status after MM-2A |
|---|---|---|---|
| EEG | CBraMod | `b9e961003214326972c567eff390e75b0287e32a` | Conditional; observed input is 60-channel, 250-Hz, discontinuous at marked boundaries. Official path expects 200-Hz, 200-sample temporal patches. Exact channel-position compatibility and the native checkpoint identity/license/size must be pinned before approval. |
| fMRI | Brain-JEPA | `b1dfa93eb331d1e70476446b06fc8a1ac3c92345` | Preferred conditional independent anchor; requires ordered Schaefer-400 + Tian-S3-50, matching coordinates/gradient mapping and an established spatial transform. Checkpoint identity/license/size remain unresolved. |

BrainLM remains deferred: its AAL-424 representation and 200-frame context do not resolve the observed spatial mismatch or the common-context limit. Brain-OF and UBM are not substitutes for an independent fMRI encoder in this minimal pair.

## Required before an MM-2B request can be executable

1. **Spatial reference:** Resolve why the NIfTI path/grid indicate MNI152 3 mm but both qform/sform codes indicate scanner-anatomical coordinates. Obtain authoritative processing provenance or a verified transformation from the dataset provider. Do not rewrite header codes or infer the space from shape.
2. **Physical timing:** Resolve the 286 EEG `R128` event versus 288 BOLD volume mapping, including any omitted/dummy volumes and the two irregular marker intervals. The acquired physio sidecars do not establish this mapping. Use source metadata/provider evidence only; do not align by EEG–fMRI similarity.
3. **ROI construction:** After coordinate identity is established, source-pin exact Schaefer-400 and Tian-S3-50 atlas resources, region labels/order, Brain-JEPA coordinate/gradient mapping, normalization and an independently checked extraction procedure. No ROI extraction was authorized or performed in MM-2A.2.
4. **Checkpoint and environment:** Identify exact official CBraMod and Brain-JEPA checkpoint artifacts, revisions, file sizes, checksums/available integrity metadata, licenses, model load behavior and minimal pinned dependencies. These metadata must be reviewed before any weight download; actual model-state identity must be checked during the separately authorized inference stage.
5. **Input mapping:** Confirm one common physical interval falls inside the 356.86-second longest boundary-free EEG segment and maps to a contiguous 160-volume fMRI context. Freeze any 250→200 Hz EEG resampling and the 2.1-versus-2.205-second fMRI timing choice before execution. Do not treat approximate spacing as exact native equivalence.

If items 1 or 2 cannot be resolved from source/provider evidence, stop and revise the model or dataset choice. Do not force a native-input claim.

## Smallest proposed experiment after blockers and approval

One CPU-preprocessed, boundary-contained EEG segment and one source-defined 450×160 fMRI context from the same mapped recording interval; then one CBraMod frozen forward and one Brain-JEPA frozen forward. To respect different native contexts, the EEG model input would be a 30-second window centered within the mapped Brain-JEPA context; the fMRI context remains approximately 334 seconds at the observed 2.1-s TR. This is a single-context forward smoke, not a paired similarity, retrieval, lag, training or scientific performance experiment. Record the physical support difference explicitly.

Deterministic selection rule: among eligible contiguous EEG intervals, select the earliest boundary-free interval that contains one mapped 160-volume fMRI block with predeclared filter/resampling margins; choose its midpoint as the common reference time; place the 30-second CBraMod window around that midpoint. If no interval satisfies all margins and the validated clock map, stop.

### Verification plan

- Verify source, checkpoint, license, file SHA-256 or available provider integrity metadata, and actual loaded state.
- Independently verify channel order/positions, physical units, official preprocessing, EEG sampling, no boundary crossing, fMRI atlas identity/order, ROI normalization, TR/time support, common interval and no double lag shift.
- Verify exact input tensors against source contracts, finite outputs, nonzero representation variance and expected model output semantics/shapes from the pinned official code.
- Independently repeat preprocessing and compare deterministic inputs/outputs using tolerances declared before execution.
- Record runtime, memory and actual resource use. Stop after the two single-input forward checks.
- Do not calculate cross-modal similarity, retrieval, optimize lag, train, inspect another run, download another dataset, or access locked data in this proposed smoke.

### Resource and permission request to prepare later

This task does not request or consume GPU time. Once the data-contract blockers are resolved, propose one single-GPU, no-Slurm smoke with a strict maximum of **0.25 aggregate A6000 GPU-hours**, plus only the exact checkpoint/atlas files required. The request must state actual file sizes, isolated environment requirements, approved storage, GPU availability and stop conditions. Revise the cap only with measured evidence and separate approval. MM-2A.2 itself authorizes zero GPU-hours and expires at stage completion.

## Current decision

Do not advance to MM-2B yet. The smallest next action is to resolve the NIfTI spatial-reference provenance and the exact marker-to-volume mapping; both are now sharply identified, and no broader dataset survey is needed first.
