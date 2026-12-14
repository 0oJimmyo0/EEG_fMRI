# Native fMRI model contract — MM-2F spatial qualification

**Updated:** 2026-12-14. This is a data/preprocessing qualification report, not a Brain-JEPA inference result. The acquired NATVIEW fMRI data have been transformed and extracted into an ordered 450-region time series under the approved CPU-only scope. No Brain-JEPA checkpoint, gradient mapping, fMRI inference, or cross-modal analysis was run.

## Selected path and evidence

The selected fMRI product is a continuous float32 4-D NIfTI with 61×73×61×288 voxels/volumes, 3-mm spacing, TR 2.1 s, LAS orientation, finite stored values, and matching qform/sform matrices. Both header transform codes are scanner-anatomical. The pinned NATVIEW/CCS preprocessing source names its bundled `MNI152_T1_${res_std}mm.nii.gz` as the `applywarp` reference and writes `.mni152.${res_std}mm` outputs. For this run, the BOLD shape and affine exactly match the bundled CCS MNI152 3-mm reference. This combination supports the source-space interpretation despite the header-code mismatch; no header field was changed.

The source grid and template alignment were checked using header/affine comparison, template intensity comparison, and visual inspection of mean functional coverage over the target anatomy. This is gross spatial QA, not a reconstruction of the subject-specific warp or a proof of voxelwise anatomical alignment. The approved TemplateFlow MNI152NLin6Asym→MNI152NLin2009cAsym transform was applied to BOLD and Schaefer labels; the Tian S3 atlas was already supplied in the target space. BOLD used linear interpolation with 4-D time-series handling; atlas labels used ANTs `genericLabel`. Target-space brain mask and ordered label files were applied. The source NIfTI was not modified.

## 450-region extraction outcome

- Row order: Tian S3 labels 1–50, then Schaefer-400 17-network labels 1–400. This matches the Brain-JEPA and Meta wrapper order; the Brain-JEPA maintainer separately confirmed that subcortical rows come first in [issue #15](https://github.com/Eric-LRL/Brain-JEPA/issues/15).
- Spatial/time shape: `[450, 288]` float32, preserving all 288 BOLD volumes and the 2.1-s TR. No original Brain-JEPA normalization or temporal resampling was applied.
- Coverage: all 50 Tian and 400 Schaefer labels are present and have nonempty in-mask support. Tian counts range 42–364 voxels per parcel; Schaefer counts range 55–1,038 before target masking. Every parcel remained nonempty after masking.
- Overlap: 149 target voxels belong to both separate atlas maps, affecting 14 Tian and 16 Schaefer parcels. They were retained independently in each atlas-defined ROI; no arbitrary reassignment or zero-fill was used. This is a documented spatial-preprocessing adaptation.
- Signal checks: all output values finite; all 450 rows nonconstant. A second source-pinned CPU replay matched the stored float32 artifact exactly after serialization (`float32_exact_equal=True`; pre-cast float64 max difference was about 1.11e-5).
- Private output identity, source/data receipt binding and per-file hashes are stored outside Git with mode 0600. The public audit does not expose participant identity or file paths.

The produced ROI matrix is a qualified **candidate Brain-JEPA input representation**, not a model-native or biologically validated embedding. Spatial registration remains a documented adaptation because run-specific warp logs and exact qform/sform coordinate semantics are unavailable. The source-defined CCS template and visual/affine QA provide a defensible path to continue technical qualification; they do not establish synchronized EEG correspondence.

## Brain-JEPA model contract and present blockers

The pinned original implementation is `Eric-LRL/Brain-JEPA` revision `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`. Its documented pre-loader series is 450 ordered ROI traces with a 160-frame example; the original data loader adds the input channel axis, yielding `[B,1,450,160]`. It uses 16-frame temporal patches and gradient positional information. The pinned Meta downstream wrapper instead accepts `[B,450,N]`, returns ROI-major tokens of shape `[B,450×ceil(N/16),768]`, and pads a nonmultiple-of-16 context by repeating each ROI mean. The wrapper explicitly separates preprocessing from the headless encoder.

The [Meta model contract](https://facebookresearch.github.io/neuroai/stable/neuraltrain/generated/neuraltrain.models.brainjepa.model.NtBrainJepaVitB.html) describes an author checkpoint target encoder, the exact Google Drive object and byte-size check, and an authors' downstream recipe using robust per-ROI population scaling, recording-wide z-scoring and resampling to the pretraining frequency. These population statistics are not available in the approved assets. The same documentation describes a separate NeuralBench path that detrends and z-scores per recording at 1 Hz; that is a benchmark adaptation, not the authors' original normalization or a license grant.

The author repository has no declared license. [Issue #18](https://github.com/Eric-LRL/Brain-JEPA/issues/18), which asks whether academic use is permitted and requests the normalization archive, remains open without an author response as of this verification. Meta's code license does not grant rights to the Brain-JEPA checkpoint or gradient CSV. The pinned Meta loader uses `torch.load(..., weights_only=True)`, checks the checkpoint byte size and validates target-encoder key coverage; this safe-loading property does not resolve the use terms or provide an independently authenticated checkpoint digest. Neither checkpoint nor gradient CSV was acquired.

Therefore independent Brain-JEPA forward inference is **BLOCKED** pending: (1) explicit author-confirmed noncommercial academic use terms for checkpoint and gradient file; (2) a provider-verifiable checkpoint identity/digest or another approved integrity basis; (3) the original population normalization asset or a separately approved, explicitly adapted normalization protocol; and (4) a fresh stage receipt and successful final preflight. The ROI extraction alone does not clear those gates.

## Other fMRI encoders

| Model | Current status on this recording | Reason |
|---|---|---|
| SwiFT | Conditional fallback, not selected | Requires its own 2-mm volumetric normalization, masking and 96³ input path, plus a checkpoint-use review and measured resource profile. The previous source-only clone incident that fetched a checkpoint blob is preserved; no second source/model survey is justified now. |
| BrainLM | Deferred | Requires exact AAL-424 atlas/coordinate order and its 200-frame/training-rate contract; it does not resolve temporal-context or use-right concerns with less adaptation. |
| Brain-OF | Conditional shared-backbone comparator | Requires its exact processor, ROI ordering and checkpoint; no weights or inference. |
| UBM fMRI | Not compatible with current product without substantial conversion | NATVIEW input is volumetric NIfTI, not verified 91,282-element fs_LR CIFTI with required grayordinate ordering. |

## Gate status

- **Independent fMRI model-input preprocessing:** CPU spatial and ROI qualification complete with explicitly documented adaptation.
- **Independent Brain-JEPA representation:** BLOCKED; no weights loaded and no forward pass.
- **Synchronized EEG–fMRI evaluation:** BLOCKED separately by unresolved run-specific dummy-volume/acquisition-time convention. No alignment, retrieval, similarity, or lag optimization occurred.

## Sources

- [NATVIEW/CCS pinned source](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/tree/a7ac63d526e13817e1031e8a910cc58b46a18ae7), especially the volume preprocessing script and bundled MNI152 3-mm template.
- [Brain-JEPA pinned source](https://github.com/Eric-LRL/Brain-JEPA/tree/b1dfa93eb331d1e70476446b06fc8a1ac3c92345), [author clarification #15](https://github.com/Eric-LRL/Brain-JEPA/issues/15), [use/normalization question #18](https://github.com/Eric-LRL/Brain-JEPA/issues/18).
- [Pinned Meta loader](https://github.com/facebookresearch/neuroai/blob/feb4a95409e7e3510bfc09f9be607d40a1662d40/neuraltrain-repo/neuraltrain/models/brainjepa/loader.py) and [model documentation](https://facebookresearch.github.io/neuroai/stable/neuraltrain/generated/neuraltrain.models.brainjepa.model.NtBrainJepaVitB.html).
- [TemplateFlow NLin6Asym](https://github.com/templateflow/tpl-MNI152NLin6Asym/tree/d5c2fc10da4a21f39ec0dbcf341b2223d8e3e3ab), [NLin2009cAsym](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/tree/b58320ff13145bc8c9e9872075e42f00e8350684), [CBIG Schaefer atlas](https://github.com/ThomasYeoLab/CBIG/tree/634f676630929a71297852d01dd92a287103e861), and [Tian S3](https://github.com/yetianmed/subcortex/tree/dcad93421ea8021d6c5738df0a915a2223cd82aa).

## MM-2G update — independent SwiFT technical qualification (2026-12-14)

The earlier conditional status is superseded for the bounded technical path. SwiFT is now the selected independent fMRI **development anchor**, after one batch-one frozen forward passed using the pinned official backbone and checkpoint. Source: [official SwiFT revision `0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`](https://github.com/Transconnectome/SwiFT/tree/0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c).

The verified checkpoint is `pretrained_models/contrastive_pretrained.ckpt`, 52,998,337 bytes, Git blob SHA-1 `b7a2ef4021d61e07e7874a8c0e783b79459d5ee3`; local SHA-256 is `5922c84b31b4e59de1c26ed4839689234ce401216f5a2a4fbbf6a4d5940cce3e`. The pinned root license is Apache-2.0 and no separate checkpoint exception was present in the pinned tree. The checkpoint's contrastive projection head and two archived `model.head` tensors not instantiated by the current pinned backbone were excluded; all 165 required backbone tensors loaded strictly and matched exactly. The resulting full backbone feature map is `[1,288,2,2,2,20]`, float32. It has global dependence across the 20-frame context due to final-stage full attention.

**Fidelity classification:** released-code frozen inference with a documented NATVIEW spatial/input adaptation, not native dataset preprocessing or an exact paper reproduction. The model input was transformed from the existing 3-mm BOLD grid to the already approved 2-mm reference, masked, normalized over the whole run, and cropped/padded without removing in-mask voxels. The isolated runtime used PyTorch 2.12.1 rather than the pinned source environment's 2.0.1; MONAI 1.2.0 and einops 0.6.1 match the source environment. No independent golden activation fixture was available.

Batch-one repeatability passed the frozen `rtol=1e-4, atol=1e-4` check (maximum absolute difference 0). A batch-two comparison exceeded that tolerance (maximum absolute difference 0.0018921); batch size two is unqualified and the tolerance was not changed. Use batch one for any separately authorized continuation. The observed output dtype was independently corrected to float32 from the saved array headers. Full findings and residual limitations are in [`MM_2G_VERIFICATION_REPORT.md`](../audits/MM_2G_VERIFICATION_REPORT.md).

Synchronized EEG–fMRI evaluation remains **BLOCKED** by unresolved run-specific dummy-volume/time-origin provenance. This independent forward does not qualify correspondence, retrieval, alignment, lag, or generalization.
