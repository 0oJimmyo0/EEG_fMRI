# BrainFLORA version and artifact contract

**Status:** source-qualified, numerical reproduction remains partial. Metadata inspected 2026-12-13. No data or weight payloads were downloaded.

## Version correspondence

| Artifact | Version / immutable identifier | What is supported | Reproduction class |
|---|---|---|---|
| ACM MM proceedings | *BrainFLORA: Uncovering Brain Concept Representation via Multimodal Neural Embeddings*, ACM MM 2025, DOI `10.1145/3746027.3754996`, pp. 5577–5586 | v3 identifies this DOI as the proceedings paper. Proceedings PDF was not retrievable in this audit; v1 is a paper-era source proxy, not a verified byte-for-byte proceedings copy. | PARTIAL |
| Original arXiv | `2507.09747v1`, submitted 2025-07-13 | Table 1 has the target retrieval values. Its implementation section says CLIP ViT-L-14; it also describes retrieval as cosine similarity. | Paper-era reference, not enough to identify current artifacts |
| Updated arXiv | `2507.09747v3`, 2026-11-30 | Adds validation and unseen-concept fMRI analysis and identifies the proceedings DOI. It says OpenCLIP ViT-H-14 for retrieval, retains Table 1 values, and gives released-checkpoint results separately. | Updated author account; not a replacement for the proceedings artifact |
| Original author code release | GitHub history begins 2025-07-12 (`1ee9dd8` / `5d80688`; early code changes continue July 13–21) | Initial public code postdates the proceedings acceptance and predates later data/checkpoint release and code reorganization. Exact proceedings training tree is not established from the current branch. | Historical source available, no matching numerical artifact verified |
| Public processed data/checkpoint upload | HF commit `93393d206e56ef8ea0e18d77c117d9413978b392`, 2025-12-21 for the fMRI checkpoint; fMRI response arrays were uploaded 2025-07-19 | Metadata identifies the fMRI file and size/hash. It does not prove which code/training run produced it. | Author-released artifact evaluation candidate |
| June 2026 code organization | BrainFLORA Git commits `628b65ca...` and `5cd3cd0a...`, 2026-06-19 | Reorganizes evaluation/training entry points. HF June 2026 commits concern caption/reconstruction assets; the fMRI retrieval checkpoint file still points to its Dec 2025 upload. | Updated code, older retrieval checkpoint |
| Current pinned code | `531a97f0f761452596e93fc3bf6650b4cc706098`, detached local checkout, commit date 2026-11-30 | Contains `eval/reproduce_retrieval.py`, updated configs, validation/zero-shot protocol, and reproduction notes. Clean tree at inspection. | Official current-code checkpoint evaluation |
| New validation / concept-disjoint split | Introduced in Nov 2026 code history; configs and split lists at the pinned revision | Split definitions are verified at source level; no clean-split fMRI retrieval checkpoint is listed in the public HF tree. | New protocol; training reproduction would be required |

## Supported claims and limits

- The pinned repository is author-linked and has an MIT code license. The HF dataset card lists Apache-2.0 for the repository, but this does not override the THINGS stimulus restrictions.
- `checkpoints/fmri_01-18_01-35_150.pth` is described by the HF card as the single-modality fMRI retrieval encoder. Its HF LFS SHA-256 is recorded in `brainflora_fmri_acquisition_manifest.json`.
- The code README reports the released checkpoint at 24.67% Top-1 / 53.33% Top-5 for fMRI 100-way retrieval; the proceedings-era Table 1 reports BrainFLORA-uni at 26.33% / 57.33%. Therefore the released checkpoint is not numerically interchangeable with the table row.
- The current evaluator hard-codes paper comparison values, even when the evaluated file is the released checkpoint. Its `paper_pct` field is a reference value, not a validated expectation for the current checkpoint.
- The current source and v3 paper agree on ViT-H-14 for retrieval; v1 says ViT-L-14. The proceedings PDF was not directly checked, so historical visual-target equivalence remains unresolved.
- v1/v3 describe cosine similarity. At the pinned evaluator, retrieval logits are `logit_scale * neural_features @ selected_image_features.T`; the evaluator performs no L2 normalization at that point. The model forward uses a projection head with LayerNorm but no explicit unit normalization, and cached image features are documented by `data_preparing/common.py` as unnormalized. This source-level mismatch blocks an “exact historical reproduction” claim without further author clarification or proof that the published run used equivalent norms.
- This proposal is an **author-supported updated-code checkpoint evaluation**, not a proceedings-era exact reproduction, new training reproduction, or project-matched adaptation.

## Retrieval checkpoint inventory at pinned HF revision

| HF path | Bytes | LFS SHA-256 | File commit | Purpose / first-run relevance |
|---|---:|---|---|---|
| `checkpoints/eeg_01-06_01-46_150.pth` | 79,718,708 | `3faa5f06e0fd651a8bef48a2ad58722508b25fc4408e10537bead26798c7b0ec` | `7e37bf37a835330741d9a873797ae8e268fc36cb` | EEG single encoder; not needed for F2. |
| `checkpoints/meg_01-11_14-50_150.pth` | 71,605,492 | `045633d3e0de6787e279dac04c6e05e6039d7f9b58b5124d3e2ea86bdb9c2d19` | `165be94007749fc54b83bfeae3a63520d4831181` | MEG single encoder; not needed for F2. |
| `checkpoints/fmri_01-18_01-35_150.pth` | 482,197,094 | `600066fc59544fce312a95c17f3747f55e0d4ea919f78135b9c61a1e106d9347` | `93393d206e56ef8ea0e18d77c117d9413978b392` | Single fMRI encoder; only model checkpoint for F2. |
| `checkpoints/Unified_EEG+MEG+fMRI_EEG_01-27_02-32_60.pth` | 662,960,041 | `97ca6944473eb947a2f4e8a0ebbf1efb2c2f75e90d9bd675f4ce787b0999f46a` | `88e8e359b2e9540edfa5cd84aff0cbfdd76c1c2e` | Unified checkpoint, not needed for F2; code constructor also requires the three single-modality weights. |

The HF card is Apache-2.0 at repository level. It does not give a per-weight training-run or paper-lineage manifest. The listed fMRI checkpoint was committed Dec 21, 2025. The current source README's broad June 2026 “checkpoint weights updated” note maps to caption/reconstruction checkpoint uploads in HF history; the fMRI single file still has its Dec 2025 file commit. This supports the file's existence and provenance path, not an exact original-paper training claim.

## Stop condition

Use the pinned source and checkpoint only for a clearly labeled current-code artifact evaluation. Before calling it numerical reproduction, resolve the checkpoint-to-paper lineage and the paper cosine versus current raw-dot scoring difference. Do not patch the official evaluator to erase either discrepancy.
