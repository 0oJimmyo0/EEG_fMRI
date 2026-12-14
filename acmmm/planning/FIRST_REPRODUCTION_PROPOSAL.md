# F2 proposal: official BrainFLORA fMRI retrieval checkpoint evaluation

> **Status update (2026-12-13): PAUSED.** This F2a/F2b proposal remains preserved as the historical BrainFLORA preflight. The researcher is reviewing the revised simultaneous physiological direction and publication-scope matrix. No command below is authorized now. BrainFLORA remains a conditional semantic benchmark, not the selected primary physiological experiment.

**Proposal only. Not run or authorized by this document.** This proposes a bounded current-code checkpoint evaluation, not an exact proceedings-era numerical reproduction and not a NeuroPlatonic experiment.

## Frozen source and protocol

- **Code:** author repository `https://github.com/ncclab-sustech/BrainFLORA`, exact revision `531a97f0f761452596e93fc3bf6650b4cc706098` (detached inspection checkout; no source edits).
- **Paper target:** ACM MM 2025 BrainFLORA-uni fMRI, Table 1: 2-way 91.33%, 4-way 79.00%, 10-way 63.00%, 100-way top-1 26.33%, 100-way top-5 57.33%. Table values are confirmed in arXiv v1 and v3.
- **Protocol:** BF-NATIVE only. Three subjects, 100 queries per subject, 100-image gallery. The source splitter groups 12 test repetitions per image; the official loader averages those 12 responses into one query. Do not call this concept-zero-shot or participant-generalization.
- **Checkpoint:** `checkpoints/fmri_01-18_01-35_150.pth`, 482,197,094 bytes, LFS SHA-256 `600066fc59544fce312a95c17f3747f55e0d4ea919f78135b9c61a1e106d9347`, HF file commit `93393d206e56ef8ea0e18d77c117d9413978b392` (2025-12-21). This is the only checkpoint needed for single/fMRI, but its exact paper checkpoint lineage is not established. The current code README reports the released checkpoint at 24.67% / 53.33% 100-way top-1/top-5. Keep that distinct from paper Table 1.
- **Evaluator:** `eval/reproduce_retrieval.py`. Official CLI supports `--device`, `--models`, `--modalities`, `--subjects`, `--batch-size`, `--seed`, `--k-values`, `--output-dir`, modality data/gallery paths and checkpoint paths. Use official default k sequence `[2,4,10,50,100,200]`; fMRI filters out k=200. Do not edit source.
- **Known source discrepancy:** paper says cosine similarity; this evaluator ranks with `logit_scale * neural @ image.T` without explicit L2 normalization. Therefore the run can be an official current-code artifact evaluation, but paper numerical reproduction remains PARTIAL pending resolution. Do not tune or patch around the discrepancy.

## Required products and sequence

Use exact products listed in [`BRAINFLORA_ACQUISITION_MANIFEST.md`](BRAINFLORA_ACQUISITION_MANIFEST.md) and the file-by-file JSON. F2a requires the fMRI checkpoint, one subject's test responses, the 100 test images, and cached fMRI OpenCLIP ViT-H-14 test features. F2b adds the other two subjects' test-response files. No training response arrays, EEG/MEG data, unified weights, reconstruction/caption checkpoints, or full HF clone are needed.

Source layout under the pinned code root:

```text
data/fmri_dataset/Preprocessed/sub-01/test_responses.pkl
data/fmri_dataset/images/test_images/<concept>/<image>.jpg
data_preparing/fMRI_ViT-H-14_features_test.pt
checkpoints/fmri_01-18_01-35_150.pth
```

F2b additionally has `sub-02/test_responses.pkl` and `sub-03/test_responses.pkl`. The loader uses cached visual and text features; the text cache only contributes to reported loss, not retrieval rank. It still imports `open_clip`, Transformers and Diffusers at module import, but with the feature cache present it should not need to generate features or fetch model weights. Stop if it attempts network or cache generation.

The THINGS image files are academic/research-use material, not unrestricted Apache-licensed content. Use only under applicable research terms and do not redistribute.

## Future commands

F2a is a one-subject smoke check, not the three-subject published macro score:

```bash
python eval/reproduce_retrieval.py \
  --device cuda:0 \
  --models single \
  --modalities fmri \
  --subjects sub-01 \
  --batch-size 128 \
  --seed 42 \
  --fmri-data-path data/fmri_dataset/Preprocessed \
  --fmri-image-dir data/fmri_dataset/images/test_images \
  --fmri-checkpoint checkpoints/fmri_01-18_01-35_150.pth \
  --output-dir outputs/fmri_single_smoke
```

F2b evaluates the three default fMRI subjects under the same official evaluator:

```bash
python eval/reproduce_retrieval.py \
  --device cuda:0 \
  --models single \
  --modalities fmri \
  --batch-size 128 \
  --seed 42 \
  --fmri-data-path data/fmri_dataset/Preprocessed \
  --fmri-image-dir data/fmri_dataset/images/test_images \
  --fmri-checkpoint checkpoints/fmri_01-18_01-35_150.pth \
  --output-dir outputs/fmri_single_reproduction
```

All command arguments were checked against the parser at the pinned source. No explicit feature-cache flag exists; the loader uses `features.cache_dir` in the config and requires the file at `data_preparing/fMRI_ViT-H-14_features_test.pt`. The script seeds Python, NumPy and Torch once. The fMRI-only command is intentionally scoped; candidate samples for k<100 will not match the README's full EEG+MEG+fMRI run because preceding modality evaluations consume Python RNG draws. k=100 is the full gallery (except possible tied-score ordering). Batch size 128 is the README example; Python candidate samples are invariant to batch size because rows are traversed in the same order. Keep the official metric order/defaults. The script silently falls back to CPU when CUDA is unavailable, so run an external fail-closed CUDA check and verify the execution device before accepting an F2 result.

## Verification and acceptance plan

### F2a — technical smoke, one subject

Before loading: confirm isolated environment, network-disabled/no-credential execution context, all file sizes and SHA-256 values, and expected paths. During the run: confirm strict checkpoint `load_state_dict`, actual model identity, 100 queries and 100 candidate classes, finite outputs, and no feature-generation fallback. Record peak GPU memory/runtime. This score is not compared to a three-subject paper mean.

### F2b — current-code three-subject artifact evaluation

After F2a passes and if separately authorized, evaluate the 3 official subjects, preserving subject macro aggregation. Independently check labels/gallery ordering and reproduce metric calculations on identical model outputs/candidate lists without editing the official source. Compare full-gallery k=100 to an all-100-class computation; smaller sampled k values require the recorded candidate lists and seed/loop ordering.

### Acceptance labels

- **TECHNICAL PASS:** exact source revision and asset hashes verified; strict expected checkpoint loads; data/gallery counts and ordering verified; finite outputs; independent metric implementation agrees on identical outputs and candidates.
- **NUMERICAL REPRODUCTION:** additionally requires checkpoint lineage, split, scoring normalization and candidate protocol to match the historical paper protocol. Declare tolerances before results. Current evidence does not satisfy these prerequisites; numerical status is expected to remain PARTIAL unless resolved.
- **PARTIAL:** current official artifacts run correctly but historical checkpoint/scoring/split lineage remains unresolved.
- **BLOCKED:** essential access, source, checkpoint, environment or rights is unavailable.

A score mismatch is not by itself implementation failure, and a score match is not proof of implementation correctness.

## Resources and stop conditions

- **F2a staged inputs:** 550,426,623 bytes, including the one response file, shared gallery, feature cache and fMRI checkpoint.
- **F2b staged inputs:** 657,774,151 bytes total; F2b adds 107,347,528 bytes to F2a. See JSON manifest for exact per-file sizes/hashes.
- **GPU proposal:** at most 2 aggregate A6000 GPU-hours for F2a and F2b combined, only after separate approval; this is a cap, not a measured runtime.
- **Actual use in F0/F1:** no data/checkpoint payloads, no GPU, no Slurm, no preprocessing, no evaluator execution.
- Stop at any hash/identity mismatch, incorrect query/gallery mapping, non-finite output, cache regeneration/network attempt, source change, unexpected dependency/model download, ambiguous stimulus rights, locked-data path exposure, or 2 GPU-hour cap. Preserve logs and classify rather than adjusting the method or evaluator.

## Scientific boundary

BrainFLORA's beta-vector retrieval supports stimulus-semantic retrieval against image features. The released fMRI inputs are not native inputs for LaBraM, CBraMod, Brain-JEPA, Brain-OF or UBM. Original THINGS raw signals and a verified model-native path remain a separate feasibility gate. This checkpoint evaluation would qualify only the task-native semantic parent; it would not establish independent EEG/fMRI foundation alignment, simultaneous physiological correspondence, or a new method contribution.
