# BrainFLORA fMRI acquisition manifest

**Metadata-only; no payload was acquired or deserialized.** Counts below come from the HF tree API at dataset revision `697e09930aaa1bfdcda995b8079f72dfe0be743c` on 2026-12-13. Full file-level paths, byte sizes, HF LFS SHA-256, provider Xet identifiers and last file commit IDs are in [`brainflora_fmri_acquisition_manifest.json`](brainflora_fmri_acquisition_manifest.json).

## Exact required products

| Product | Exact pinned HF path(s) | Bytes | Purpose / provenance |
|---|---|---:|---|
| fMRI test responses (F2a) | `fmri_dataset/Preprocessed/sub-01/test_responses.pkl` | 57,945,764 | One subject's preprocessed test response array; splitter groups 12 repeats per test image and source loader averages them into 100 rows. |
| fMRI test responses (additional F2b) | `fmri_dataset/Preprocessed/sub-02/test_responses.pkl`; `.../sub-03/test_responses.pkl` | 107,347,528 | Add to reach all three paper subjects. |
| Test stimulus gallery | 100 individual files under `fmri_dataset/images/test_images/<concept>/<image>.jpg` (full exact list in JSON) | 9,463,358 | Loader builds the sorted path list and uses it to map labels and cached image features. Although the current cache avoids decoding pixels, preserve the official gallery files and directory structure. THINGS original images are for academic/research use; do not redistribute them. |
| Cached OpenCLIP features | `features/data_preparing/fMRI_ViT-H-14_features_test.pt` | 820,407 | Loader resolves this to `data_preparing/fMRI_ViT-H-14_features_test.pt`; contains `img_features` and `text_features`. Avoids feature generation/OpenCLIP model download if it is present and verified. |
| Single fMRI retrieval checkpoint | `checkpoints/fmri_01-18_01-35_150.pth` | 482,197,094 | Strict state-dict load for `--models single --modalities fmri`. HF describes it as the fMRI single-modality retrieval encoder. |

## Staged storage

- F2a one-subject smoke, including the shared gallery, feature cache and checkpoint: **550,426,623 bytes** (about 525.0 MiB / 550.4 MB).
- F2b full three-subject evaluation, same shared assets: **657,774,151 bytes** (about 627.2 MiB / 657.8 MB).
- F2b adds **107,347,528 bytes** to the F2a set. The figures exclude source checkout, Python environment, output files, filesystem overhead and any temporary extraction/cache space. Use no full-repository HF clone.

## Metadata and trust

- HF tree revision is pinned; each product's file commit may predate that repo revision and is recorded per row in JSON.
- Checkpoint LFS SHA-256: `600066fc59544fce312a95c17f3747f55e0d4ea919f78135b9c61a1e106d9347`. Checkpoint file commit: `93393d206e56ef8ea0e18d77c117d9413978b392` (2025-12-21).
- HF's metadata scanner marked the checkpoint, response pickles and cache as safe at inspection and listed only ordinary tensor/NumPy reconstruction imports; VirusTotal was unscanned. This is not a security guarantee. The official checkpoint loader calls `torch.load(..., weights_only=False)` (with a compatibility fallback), while response files use Python `pickle.load`. Treat both as untrusted serialized inputs.
- Before authorized use: download only listed products; verify exact byte size and SHA-256 against the frozen manifest; use a disposable isolated account/container without credentials, network access, private research mounts, or unrelated data; then record actual downloaded hashes and storage. Do not deserialize outside that isolation.
- The HF card declares Apache-2.0 for the bundle. The included THINGS image files retain upstream image restrictions: the THINGS project describes the original image database as academic/research use and points to THINGSplus CC0 for publication-safe replacement images. The exact BF gallery images are not established as CC0. Research use may proceed only under applicable institution/project terms; do not publish or redistribute them. A replacement gallery would change the benchmark and is not authorized here.
- No training response files are required by `train=False`; exclude all `train_responses.pkl`, reconstruction/caption assets, EEG/MEG products and additional feature caches.

## Required path layout for a future run

From the pinned BrainFLORA code root, restore the official relative layout:

```text
data/fmri_dataset/Preprocessed/sub-01/test_responses.pkl
data/fmri_dataset/Preprocessed/sub-02/test_responses.pkl  # F2b
data/fmri_dataset/Preprocessed/sub-03/test_responses.pkl  # F2b
data/fmri_dataset/images/test_images/<concept>/<image>.jpg
data_preparing/fMRI_ViT-H-14_features_test.pt
checkpoints/fmri_01-18_01-35_150.pth
```

The pinned source expands symlinks and supports `BRAINFLORA_DATA_DIR`, but F2 paths should be recorded explicitly in the run manifest. The feature cache path follows `features.cache_dir` in `configs/config.yaml`, not the source HF prefix `features/data_preparing/`.
