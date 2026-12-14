# MM-2G exact SwiFT checkpoint acquisition manifest

**Manifest status:** FROZEN FOR THE SINGLE APPROVED CHECKPOINT OBJECT. No other model or spatial asset is included.

| Field | Exact value |
|---|---|
| Repository | `Transconnectome/SwiFT` |
| Source revision | `0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c` |
| Repository file | `pretrained_models/contrastive_pretrained.ckpt` |
| Pinned raw object URL | `https://raw.githubusercontent.com/Transconnectome/SwiFT/0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c/pretrained_models/contrastive_pretrained.ckpt` |
| GitHub API identity | Git blob SHA-1 `b7a2ef4021d61e07e7874a8c0e783b79459d5ee3` |
| Expected bytes | `52,998,337` |
| Repository license | Apache-2.0 at the same pinned revision; the checkpoint is listed in the repository's pretrained-model directory and no separate checkpoint exception or subdirectory license was found. |
| Stated checkpoint purpose | Contrastive pretraining over HCP, ABCD and UKB, as documented by the pinned README. Do not acquire those datasets. |
| Intended use | Noncommercial academic research and frozen feature extraction, subject to Apache-2.0 terms and applicable institutional/cluster policy. |
| Provider SHA-256 | Not published by the GitHub object API. |
| Local SHA-256 | To be recorded only in the private acquisition receipt after transfer. |
| Destination | Approved persistent project storage under the private `natview-mm2a2/mm2g-swift-assets` area; outside all Git worktrees. |
| Transfer method | One direct HTTPS request to the revision-pinned `raw.githubusercontent.com` object. No Git clone, Git pack, archive, or other checkpoint. |
| Maximum approved new asset payload | `52,998,337` bytes for this manifest; stage ceiling remains `500,000,000` bytes. |

The repository README identifies this file as the contrastively pretrained model and separately identifies `hcp_sex_classification.ckpt` as a task-specific model. The latter, all other checkpoint objects, and the split file are excluded. Root Apache-2.0 covers the repository's Work in source or object form; the pinned tree contains no checkpoint-specific license notice or exclusion. The checkpoint's training-corpus provenance is retained as a pretraining-overlap uncertainty for NATVIEW and any future evaluation.

The Git blob SHA-1 will be recomputed using the Git blob object convention after download and compared with the pinned GitHub API object ID. A local SHA-256 will separately establish the acquired file's future local identity. Neither hash is described as a provider-authenticated SHA-256 signature.

Before transfer, generate a fresh private MM-2G receipt binding this file allowlist to the committed manifest, exact worktree revision, prior signal and spatial-asset receipts, license basis, approved destination, transfer command, and byte/storage limits. Verify response size before accepting the file; quarantine any mismatch. Do not deserialize until the checkpoint passes identity verification and the approved isolated safe-loading check.

**Acquisition state:** pending receipt-gated transfer. This public manifest is the exact single-file allowlist; it must not be expanded in place. Any change requires a separately authorized manifest revision.
