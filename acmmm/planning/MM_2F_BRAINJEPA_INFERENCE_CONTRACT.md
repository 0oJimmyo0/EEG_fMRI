# MM-2F Brain-JEPA independent inference contract

**Status: BLOCKED — no checkpoint acquired, loaded or executed.** The authorized spatial qualification is complete; the dependent model-use gates are not. This document preserves the actual input preparation and specifies the precise blocker without treating ROI extraction as model inference.

## Gates kept separate

- **A, spatial/input preparation:** PASS WITH DOCUMENTED SPATIAL ADAPTATION. The approved nine public assets and existing NATVIEW recording yielded a privately stored `[450,288]` float32, finite, nonconstant and independently replayed ROI matrix. See `NATIVE_FMRI_MODEL_CONTRACT.md` and `audits/MM_2F_VERIFICATION_REPORT.md`.
- **B, independent Brain-JEPA inference:** BLOCKED. The original author repository has no declared license, no posted permission response to issue #18, and no original population normalization statistics in the approved products. The gradient-position CSV is also from the unlicensed source repository. No checkpoint or gradient file was downloaded.
- **C, synchronized EEG–fMRI evaluation:** BLOCKED independently by unresolved run-specific dummy-volume / physical acquisition-time convention. No cross-modal similarity, alignment, retrieval or lag optimization occurred.

## Frozen source contracts

- Brain-JEPA source revision: `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`.
- Meta NeuralTrain/NeuralBench source revision: `feb4a95409e7e3510bfc09f9be607d40a1662d40`.
- Meta loader constants: 450 ROIs, 160 original frames, 16-frame temporal patch, 768-dimensional tokens, pretraining sampling frequency `1/(3×0.735) = 0.4535147 Hz`.
- Meta downstream input: `[B,450,N]`, Tian-S3 rows 1–50 then Schaefer rows 51–450; any remainder is mean-padded to a multiple of 16; output is ROI-major `[B,450×ceil(N/16),768]`.
- Original Brain-JEPA training/data path uses a channel dimension and 160-frame input in the inspected configuration. Do not conflate its input contract with Meta's headless target-encoder wrapper.

## Exact prepared data state

The official CCS MNI152 3-mm source/template pathway and the actual BOLD affine/grid were checked. The original header was preserved. Mean-BOLD coverage was visually overlaid on the NLin2009cAsym target anatomy. The pinned TemplateFlow transform was applied to the continuous BOLD and Schaefer labels; Tian S3 was already in the target grid. Nearest-label handling, target brain masking, atlas-specific membership retention and all-label occupancy were checked. This remains an explicit spatial preprocessing adaptation, not the Brain-JEPA authors' complete native preprocessing.

The private 450×288 result has preserved BOLD timepoints and no normalization. The single 288-volume run can hold one 160-frame fMRI-only context (336 s of frame-bin support; 333.9 s onset span), but not two disjoint original-context examples. The exact Brain-JEPA downstream recipe documented by Meta includes population robust scaling per ROI, whole-recording z-scoring and resampling to 0.4535147 Hz. The population statistics are unavailable. NeuralBench's per-run detrend/z-score at 1 Hz is a distinct adaptation, not a replacement that can be labeled original-preprocessing fidelity.

## Checkpoint and gradient asset disposition

Meta's pinned loader identifies `jepa-ep300.pth.tar`, Google Drive ID `1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR`, expected size 1,513,861,285 bytes. It only verifies byte count; no provider-authenticated cryptographic checksum was found. The loader uses `torch.load(..., weights_only=True)` and checks that the loaded target encoder has no unexpected keys and no missing key other than the gradient buffer. These code checks do not grant checkpoint rights or establish source-provider authenticity.

The official [Brain-JEPA issue #18](https://github.com/Eric-LRL/Brain-JEPA/issues/18) remains open without a maintainer response as of 2026-12-14. It asks whether academic use is permitted and requests `normalization_params_train.npz`. The repository has no declared license. Meta's code license covers Meta's implementation only. The 450×30 gradient file is pinned at the Brain-JEPA revision and is used by the model for gradient-position embeddings, but it has no verified license either. It was not acquired. Thus the conditional “one checkpoint” ceiling is not itself permission to download or use it.

**Smallest external resolution:** a Brain-JEPA maintainer must confirm noncommercial academic research use and applicable restrictions separately for `jepa-ep300.pth.tar` and `gradient_mapping_450.csv`, provide or authenticate the expected checkpoint identity (ideally a SHA-256), and identify/share the original population normalization statistics with terms. No message has been sent. If only the rights are clarified but population statistics remain unavailable, original-preprocessing inference remains blocked; any substitute normalization requires a separately reviewed and approved adaptation contract.

## Proposed execution after blockers clear

No command is currently authorized to execute. After external terms and exact asset allowlist are resolved, issue one fresh stage-specific private receipt binding source revisions, data and asset hashes, approved use terms, exact command, output destination and resource cap. Then:

1. Use the source-pinned Meta target-encoder implementation and its `weights_only=True` loader in an isolated environment with no credentials or unrelated research mounts.
2. Verify checkpoint size and author/provider identity before opening; compare every loaded target-encoder tensor against the approved checkpoint state, permitting only the documented gradient-position buffer handling.
3. Load exact gradient mapping only after its terms pass; validate `[450,30]`, row order and label identity.
4. Obtain original population normalization asset and reproduce robust per-ROI population scaling, recording-wide z-scoring (`ddof=1` where prescribed), and the documented resampling. Preserve explicit details of temporal interpolation and adaptation from NATVIEW's 2.1-s TR.
5. Extract one deterministic 160-frame fMRI-only context from the single run. Verify input axes, 4,500 ROI×temporal tokens, output axis/order, finite/noncollapsed values, repeatability and predeclared numerical tolerances. Measure runtime and peak GPU memory within the 0.5 A6000 GPU-hour ceiling.
6. Only if the original implementation passes, compare the pinned Meta short-context adapter at a common supported context and then one 16-frame fMRI-only context, with every preprocessing change named. This remains a technical context adaptation and not retrieval evidence.

If normalization, checkpoint terms, gradient-file terms, exact atlas mapping or integrity remains unresolved, stop before inference. Do not substitute per-run normalization silently.

## Resource and stop record

- New public spatial asset payload: 242,634,642 bytes, exactly the nine-item allowlist; per-file sizes and SHA-256 values are in private ACCRE receipts.
- Additional participant data/checkpoints/gradient file: 0 bytes.
- Storage accounting: the earlier `du -sb` result of 525,507,471 bytes was apparent file size, not allocated storage. A fresh `du -sh` reports approximately 1.3 GB for `mm2f-work` and 290 MB for the separate spatial-assets directory (about 1.59 GB combined), within the 10,000,000,000-byte ceiling. The two measurements use different accounting modes and should not be compared as if they were the same quantity.
- GPU-hours: 0; no model inference, training or paired analysis.
- Next authorization required: exact checkpoint/gradient/normalization asset terms and one approved revised allowlist/receipt. No additional participant or dataset is needed to resolve this model gate.
