# MM-1.1F verification report

**Date:** 2026-12-13
**Scope:** F0 documentation freeze and F1 BrainFLORA fMRI reproduction preflight.
**Status:** F0 PASS. F1 PARTIAL. No experiment or data access was performed.

## Repository, recovery, and skills

- Verified repository root: the nested `eeg-fmri` repository within the outer `EEGxPlore` workspace. Isolated branch `codex/acmmm-mm11`; registered worktree `.work/acmmm-mm11`.
- Starting worktree HEAD for F0: `1b7f4653ca6fad117757b3a4f809affd3dfac753`; after F0 commit: `559201cea08b5d3ee702a57b6a096a22ee384770`.
- All three repo-local skills were read from `.agents/skills/`: `source-driven-development`, `verification-before-completion`, `systematic-debugging`. Applied manually; automatic skill activation is not claimed. `skills-lock.json` contains corresponding pins.
- F0 documentation-only local commit is `559201cea08b5d3ee702a57b6a096a22ee384770` (`Preserve ACM MM research recovery and benchmark qualification`). It contains 27 `acmmm/` Markdown files, 984 insertions, no unrelated staged changes. The staged diff and public-safety scan were reviewed before commit. No remote push.
- F1 documentation-only commit is `9619a2844e2eef5645f62121b85f464d9e5fc53a` (`Pin BrainFLORA retrieval reproduction contract and acquisition plan`), limited to 15 ACM MM files. It was committed after the arithmetic, scope, safety and whitespace checks passed; no remote push.
- Existing main, ICME files, guards, and other worktrees were not modified. No Git cleanup/reset/stash/rebase/merge or force-push occurred.

## Source audit record

- Authorized official BrainFLORA clone inspected at detached revision `531a97f0f761452596e93fc3bf6650b4cc706098`; working tree clean. Read pinned README, `docs/REPRODUCTION.md`, `eval/reproduce_retrieval.py`, fMRI and other modality loader imports, config/split files, model encoder, preprocessing splitter, loss and feature-cache helpers, environment files and checkpoint constructor.
- Read-only Hugging Face tree/API metadata was inspected at repo revision `697e09930aaa1bfdcda995b8079f72dfe0be743c`; pagination was followed. No data/weight payload was fetched or opened. Current remote file commits and hashes appear in the JSON manifest.
- Cloned source code only, at shallow current revisions, for LaBraM (`c431221e...`), CBraMod (`b9e96100...`), Brain-JEPA (`b1dfa93e...`), Brain-OF (`4b6f4e11...`) and Universal Brain (`8bb91c7d...`) to inspect official input contracts. No checkpoint files were fetched.
- Official sources distinguish BrainFLORA v1 paper text (ViT-L-14, cosine description), v3 text (OpenCLIP ViT-H-14 for retrieval, cosine description), current evaluator (raw scaled dot products), and the older HF retrieval checkpoint. Exact proceedings PDF and checkpoint training lineage remain unresolved.
- Current evaluator functions and exact paths are documented in the metric contract. `build_unified_model()` checks every EEG, MEG and fMRI single checkpoint plus the unified checkpoint. F2 therefore selects only the single fMRI checkpoint.
- fMRI splitter groups 12 test responses per image and the pinned loader averages that 12-response axis into 100 test query rows per subject, then constructs a 100-class image gallery. Payload shape/order and label alignment remain future F2 gates.
- Current fMRI score targets are confirmed from v1/v3 Table 1 and pinned source constants. Current reproduction docs separately show the released fMRI checkpoint result 24.67/53.33 versus paper 26.33/57.33. These are not interchangeable.
- Retrieval candidate sampling is per-query, one draw per k using global Python RNG. k<100 is sampled k-way; k=100 covers all gallery labels. `batch-size` does not alter candidate draw sequence; metric/model/modality/subject order can. Full multimodal README order and fMRI-only order have different smaller-k candidates.
- Current split configs confirm BF-NATIVE test-concept overlap and the separate fMRI-only `fmri_unseen` and global `clean` splits. No clean retrieval checkpoint was found in current HF listing. Do not label the released checkpoint as clean/zero-shot.
- HF metadata lists exact products, bytes, LFS SHA and file commit IDs; the manifest totals were recomputed from the 100 image files, test response files, cache and fMRI weight metadata. No full HF clone or payload download occurred.
- THINGS image upstream restrictions specify academic/research use and no redistribution. HF's Apache-2.0 dataset card does not supersede image rights. Future use must remain research-only under applicable terms.
- The official runtime imports multiple modality modules even for fMRI-only mode. Current shell: Python 3.11.4, Torch 2.12.1+cu132, torchvision 0.27.1, CUDA unavailable; required packages Transformers, Diffusers, OpenCLIP, OmegaConf and reformer-pytorch are missing. No package was installed.
- The evaluator resolves requested CUDA to CPU if CUDA is unavailable; any future F2 launch must enforce CUDA availability outside the script and verify the actual device.
- BrainFLORA fMRI release contains averaged selected-visual-ROI beta response vectors (historical splitter selects the union of 12 named visual ROIs; per-subject model voxel counts 6036/5944/5238; config's 1280 is not actual response width). These do not directly satisfy listed continuous time-series/atlas/CIFTI contracts for candidate foundation encoders. Original THINGS acquisition and model-native processing remain necessary.

## Verification checks

| Check | Result | Evidence / limit |
|---|---|---|
| Correct nested repo and worktree | PASS | `git rev-parse`, `git worktree list`, branch, HEAD and status from the isolated worktree. |
| F0 safe local commit scope | PASS | Commit contains exactly ACM MM documentation; no push; main/ICME left untouched. |
| Required local skills | PASS | All three skill files and lock entries read; manual use accurately described. |
| BrainFLORA pinned source present | PASS | Official clone detached at requested SHA; clean source tree. |
| Reference values | PASS | v1/v3 Table 1 and pinned evaluator constants agree for uni/multi values. |
| Current evaluator semantics | PASS | Source-level inspection of candidate generation, score, top-k, loops, aggregation and checkpoint loads. No runtime execution. |
| Split semantics | PASS (source) | Configs and count manifests inspected; checkpoint training lineage unresolved. |
| Acquisition manifest sums | PASS | Metadata-only arithmetic: 100 test images; F2a 550,426,623 bytes; F2b 657,774,151 bytes. JSON has per-product provider hashes and file commits. |
| Exact paper numerical reproduction | PARTIAL | Checkpoint lineage and normalization/cosine mismatch unresolved; published values remain reference only. |
| Native foundation-model bridge | PARTIAL | Released beta data incompatible as-is; original-data source path exists but the permitted full preprocessing/input route is not demonstrated. |
| Payload/label/gallery alignment | NOT RUN | Requires later approved acquisition and isolated validation. |
| Environment | PARTIAL | Current environment is incompatible; isolated lock not yet created or installed. |
| Restricted/locked data | PASS (not accessed) | No locked evaluation or private signals were accessed. |
| F2 evaluator, preprocessing, GPU/Slurm | PASS (not executed) | No model imports/inference from project, no evaluator run, no jobs. |
| ICME changes / remote push | PASS (none) | Diff limited to isolated ACM MM worktree; no push. |

## Failures, corrections, and residual issues

- The first documentation patch used a stale `/panfs` path rejected by the patch helper; a subsequent explicit worktree check established that `/data/...` is the helper's canonical path. The patch was reapplied to the verified worktree. No content was lost or written to another branch.
- A requested skill-discovery and source-location failure in earlier work is documented in F0 audit files. For this task, all skills were read manually. Shell initialization emits an Lmod `check_vm` diagnostic, but inspection commands completed; it is not a source-verification signal.
- An early high-limit HF API metadata query returned an error; pagination was corrected and completed without retrieving blobs.
- During contract review, an initial reading incorrectly described the 12-repeat averaging as upstream of the loader. Tracing `split_fmri.py` output shape through `load_data()` showed the test response block retains the 12-repeat axis and the loader averages it. All affected documents were corrected and the distinction is now recorded. This source-level correction does not verify the serialized payload itself.
- Residual: proceedings PDF and training/checkpoint provenance are not exact; BF-native official evaluator differs from paper-described cosine; image copyright restrictions must be observed; HF scans do not make Python serialized files trusted; payload alignment and environment remain future gates.

## Scope confirmation and next gate

F0 is **PASS** because recovered planning records are locally committed and preserved. Historical MM-1.1 remains **PARTIAL**. F1 is **PARTIAL**: a precise source/checkpoint/data/command contract exists, but exact historical reproduction and the foundation-model bridge are unresolved. No F2 was run.

Exact next proposed task: obtain explicit approval for F2a only, then stage the manifest's F2a assets and pinned isolated environment, verify hashes/rights/path isolation, run the one-subject command in `FIRST_REPRODUCTION_PROPOSAL.md`, and stop for review before F2b. F2b requires a separate go-ahead after F2a technical verification. GPU cap proposal for both combined: 2 aggregate A6000 GPU-hours; current actual GPU use: zero.
