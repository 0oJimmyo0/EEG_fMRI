# MM-2G — SwiFT independent fMRI qualification

**Date:** 2026-12-14
**Worktree:** `codex/acmmm-mm11`
**Starting revision:** `8a6ca550d264d26712273fecfa9425366dc51ac9`
**Implementation revision for the authorized run:** `39f9c4ae3b6b4084bf7c5f3784c722a0831c6bb5`
**Status:** **PARTIAL overall; single-window frozen inference technically verified with a documented input/environment adaptation.**

## Scope and preserved protections

The additive repository scope in `AGENTS.md` and `pilot/SELF_AUDIT_PROTOCOL.md` authorizes only the already acquired 17-file NATVIEW package, nine existing spatial assets, the single pinned SwiFT checkpoint, narrowly scoped preprocessing, independent frozen inference, and same-recording throughput. No new participant data, datasets, atlases, masks, templates, or checkpoints were acquired. ICME/ICML permissions, audit guards, and all five locked NeuroBOLT participants remain unchanged. No paired metric, retrieval, alignment, lag optimization, training, or final evaluation was run. No remote push occurred.

Repository-local skills `source-driven-development`, `verification-before-completion`, and `systematic-debugging` were read and applied manually; automatic activation is not claimed. Governing audit and fidelity instructions were read. Fresh private receipts bind the transfer, current worktree revision, data and spatial identities, isolated dependencies, prepared windows, exact model source/checkpoint, command, output namespace, and budgets. Participant identity, signal values, private storage paths, and private receipts remain outside Git.

## Pinned source and checkpoint

Official SwiFT repository: [pinned revision `0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`](https://github.com/Transconnectome/SwiFT/tree/0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c). The inspected files were the README, root license, model loader, 4-D Swin implementation, patch embedding, classifier wrapper, preprocessing, datasets, and contrastive projection head.

The pinned README identifies `pretrained_models/contrastive_pretrained.ckpt` as the contrastively pretrained model and states that its training used HCP, ABCD, and UKB. The pinned repository root license is Apache-2.0; no checkpoint-specific exclusion or separate checkpoint license was present in the pinned tree. No inference was made about participant-level pretraining overlap with NATVIEW.

| Identity | Verified value |
|---|---|
| Checkpoint | `pretrained_models/contrastive_pretrained.ckpt` |
| Expected/actual bytes | 52,998,337 |
| GitHub object SHA-1 | `b7a2ef4021d61e07e7874a8c0e783b79459d5ee3` |
| Recomputed local Git blob SHA-1 | `b7a2ef4021d61e07e7874a8c0e783b79459d5ee3` |
| Local SHA-256 | `5922c84b31b4e59de1c26ed4839689234ce401216f5a2a4fbbf6a4d5940cce3e` |
| Provider SHA-256 | Not published in the provider object metadata |
| Safe metadata load | `torch.load(..., weights_only=True)` succeeded; no unrestricted deserialization fallback |

Only the exact checkpoint object was fetched over revision-pinned HTTPS. The separately documented prior source-clone pack deviation remains historical and is not counted as this stage’s direct asset transfer. The public checkpoint allowlist remains frozen at its pre-transfer state because its identity is receipt-bound; this audit records the subsequent transfer outcome. The two small pinned dependency wheels were acquired only under the additive stage-private overlay permission.

## Actual checkpoint architecture and representation

Checkpoint hparams, rather than README defaults, establish `swin4d_ver7`, input `[B,1,96,96,96,20]`, patch `[6,6,6,1]`, embedding width 36, depths `[2,2,6,2]`, heads `[3,6,12,24]`, multiplier 2, and final-stage full MSA. The actual official loader and official `SwinTransformer4D` source were used.

The checkpoint state has 173 tensors. The official backbone strictly loaded and tensorwise matched all 165 parameters in the pinned model implementation. Two archived `model.head` tensors (`[1,288]` and `[1]`) are not parameters of the current pinned `SwinTransformer4D`: the source comments out its generic head, while `pl_classifier.py` defines a separate `self.output_head`. Six `emb_mlp` tensors are the contrastive projection head. Neither unused legacy head nor projection head was loaded into or used as the reported backbone representation. `load_state_dict(..., strict=True)` passed for the 165 required backbone tensors with no missing or unexpected backbone keys.

The reported feature is the direct official backbone output `[B,C,Xtoken,Ytoken,Ztoken,T]`, not a task or projection head: observed shape `[1,288,2,2,2,20]`. Because the final stage uses full MSA over the final spatial-temporal token grid, each output token depends on the full 20-frame input context. The temporal dimension in the output must not be described as 2.1-second-local representation.

## Input preparation and fidelity classification

The pre-existing NATVIEW BOLD source was transformed using the already approved A3 spatial transform to the existing MNI152NLin2009cAsym 2-mm A4 reference. The existing A5 whole-brain mask was applied. Header and mask identities were rechecked against the prior nine-asset receipt. No original NIfTI header was modified. The transformed target volume has a `[97,115,97]` spatial grid; the mask contains 235,840 voxels and has bounding extent `[73,91,78]`. The whole mask fits inside 96³. Only margins outside the mask were removed, then background was symmetrically padded. No in-mask voxel was cropped; mask coverage retained was 100%.

The official SwiFT preprocessing source uses whole-recording nonzero whole-brain z-normalization and fills background with the minimum normalized brain value. The implementation applied the whole-brain mask first, computed normalization across this run, used that background fill, and retained the native NATVIEW TR of 2.1 seconds without temporal interpolation. Six deterministic nonoverlapping 20-frame windows began at volume indices 24, 72, 120, 168, 216, and 264. Their nominal frame-bin support is 42 seconds (39.9 seconds between first and last volume onsets).

This is **released-code frozen inference with a documented project spatial/input adaptation**, not an exact reproduction of SwiFT’s training-dataset preprocessing. In addition, the isolated environment uses Python 3.11.4, PyTorch 2.12.1 (CUDA build 13.2), MONAI 1.2.0, and einops 0.6.1. The pinned SwiFT environment specifies PyTorch 2.0.1; the installed MONAI/einops pins match upstream. The prior PyTorch build was reused and no shared environment was changed. There was no published activation fixture for an independent golden-output comparison.

Whole-recording normalization uses the entire run’s unsupervised BOLD distribution. Any later time-held-out experiment must predefine whether that transductive normalization is allowed or instead compute and freeze normalization using only its calibration/training interval. Do not silently carry the technical-smoke normalization into a leakage-sensitive split.

## Frozen forward result and throughput

One A6000 job executed the official frozen model in evaluation mode with CUDA FP16 autocast. The model was frozen, strict backbone state loading passed, and every loaded backbone tensor exactly matched the checkpoint. No EEG data entered the inference path.

| Check | Observed result |
|---|---|
| Input shape/dtype | `[1,1,96,96,96,20]`, float16 |
| Output shape/dtype | `[1,288,2,2,2,20]`, float32 |
| Finite/nondegenerate | PASS; central output standard deviation 1.0373; all six saved outputs finite and nonconstant |
| Same-input repeat | PASS; maximum absolute difference 0.0 under the prespecified `rtol=1e-4`, `atol=1e-4` |
| First/steady central forward | 2.433 s / 0.0170 s |
| Batch-one throughput | Six windows, approximately 0.01695–0.01698 s per forward after initialization |
| Batch-two diagnostic | Executed, but batch-one/batch-two parity exceeded the frozen tolerance: max absolute difference 0.0018921. Batch size 2 is **not qualified** and is not used for accepted representations. Tolerance was not changed after observing the result. |
| Peak allocated/reserved GPU memory | 1,148,874,752 / 1,518,338,048 bytes |
| Saved full feature map | 184,448 bytes/window as float32 NumPy; six files total 1,106,688 bytes |
| Model training / paired calculations | None |

The initial result JSON had a literal `float16` output-dtype label. Independent inspection of all six `.npy` array headers found float32, consistent with the model’s float32 positional parameters promoting activations under autocast. The original result and a private post-run correction receipt are preserved; the public record uses the verified float32 dtype. The batch-two tolerance failure is also preserved.

### Debugging and verification incidents

1. A fresh preflight checker initially failed on comma-formatted byte counts before any transfer. The checker was minimally corrected and the transfer proceeded only after a new PASS receipt.
2. The first CPU input-prep job stopped before reading signals because an environment receipt omitted a required signal-hash map. The receipt schema was corrected; the next job verified identities before opening signal payloads.
3. A CPU geometry assertion compared a 4-D ANTs origin/direction with a 3-D template. The failed transform was diagnosed as a dimensional comparison error; the check was corrected to the spatial origin and 3×3 direction block, a fresh receipt was issued, and the transform/preparation then passed.
4. The first GPU attempt stopped at strict load because the checkpoint includes two obsolete `model.head` tensors absent from current source. Source and classifier paths were inspected; only those exact unused archived keys and the separate projection head were excluded. The backbone then loaded strictly and tensorwise matched.
5. Batch-two parity failed the prespecified tolerance. This is retained as a limitation; no after-result tolerance change was made.
6. Output dtype metadata was corrected from the saved array headers without altering feature values.

All synthetic input-contract tests pass (9 tests). The independent output-file audit verified six output shapes, dtypes, finite values, nonzero variance, byte counts, and hashes. `git diff --check` and targeted repository verification are part of the final pass.

## Synchronization and scientific scope

Gate B remains **BLOCKED**. The 288 marker/288 BOLD ordinal relationship is source-consistent, but the run-specific dummy-volume/time-origin convention remains unresolved. No offset was selected from EEG/BOLD similarity. Do not calculate cross-modal similarity, retrieval, lag sensitivity, or alignment until the timing convention is supported and separately authorized.

The one-run technical result supports using SwiFT as the current independent fMRI **development anchor**, paired with the already verified but input-adapted CBraMod EEG pathway. It does not establish native preprocessing equivalence, cross-modal alignment, retrieval performance, generalization, or a publication-grade result. The inspected NATVIEW participant is development-only and cannot be described as untouched confirmation. If results from later authorized multi-participant work are promising, propose the additional participants, independent dataset/backbone, strong conventional fMRI/EEG controls, and multimedia or functional tasks needed for ACM MM claims, with the scientific question and cost stated. Early resource targets are not permanent publication limits.

## Resource record

- New network payload: checkpoint 52,998,337 bytes; MONAI 1.2.0 wheel 1,268,736 bytes; einops 0.6.1 wheel 42,232 bytes; total **54,309,305 bytes**. No new signal, atlas, reference image, or other model was transferred.
- A pip selection first chose an ACCRE wheelhouse `einops` build; it is retained only in the private stage overlay and shadowed by the exact PyPI 0.6.1 upstream pin. No shared environment changed.
- Private MM-2G working directory at final measurement: 279,333,758 bytes, below 5,000,000,000 bytes.
- CPU Slurm: three preparation jobs, 218 aggregate allocated CPU-job seconds (two fail-closed attempts and one successful preparation); no GPU requested.
- A6000 Slurm accounting (`sacct`) shows one failed strict-load job at 95 seconds and one completed inference/throughput job at 55 seconds: 150 seconds of observed allocated elapsed time in total, or 0.0417 GPU-hours. Separately, the fresh cap receipt conservatively accounts 0.25 GPU-hours for the completed job’s 15-minute maximum plus 95 seconds for the earlier failed job, totaling 0.2764/0.5 GPU-hours. Both are below the cap; the two accounting figures are intentionally distinguished. Measured inference-body time was 2.708 seconds (0.000752 GPU-hours).
- No additional neural signal bytes, participant recordings, or datasets; no remote push; no locked data; no ICME/ICML change.

## Stage decisions

| Work package | Status | Decision |
|---|---|---|
| Pinned source, checkpoint identity, safe load, licensing basis | PASS | Preserve exact SwiFT pin and one acquired checkpoint. |
| Spatial/normalization input preparation | PASS as a documented adaptation | Retain for independent development only; not claim native preprocessing reproduction. |
| Batch-one independent frozen inference | PASS | Qualifies technical SwiFT output from the official backbone. |
| Batch-one throughput | PASS | Sufficient for small development feature extraction. |
| Batch-two parity/throughput | PARTIAL | Not qualified at frozen tolerance; use batch one until separately reviewed. |
| Synchronized cross-modal experiment | BLOCKED | Requires authoritative run-specific timing convention and separate stage authorization. |
| MM-2G overall | PARTIAL | Actual representation obtained; adaptation, runtime-version difference, no golden activation fixture, and batch-size parity limitation remain. |

**Exact next proposed work package:** MM-2T should resolve dummy-volume and scanner-event-to-retained-volume provenance using authoritative source/provider evidence, under a fresh narrowly scoped authorization before private signal access or external communication. Only after that timing gate, the first scientific study should be a participant-level, fixed-candidate cross-modal retrieval diagnosis across an authorized development cohort—not a claim from the current single participant. Freeze full 20-frame SwiFT context support, a corresponding physical-time CBraMod aggregation, candidate/exclusion rules, normalization split policy, R@1/MRR definitions and band-power plus 450-ROI conventional controls before scores are viewed. Use the provider-supported event/time convention rather than selecting lag from representation similarity. Add independent confirmation and multimedia/functional tasks when the initial verified finding identifies the claims they must support; estimate and seek bounded authorization for that expansion. Do not run any of this under MM-2G.
