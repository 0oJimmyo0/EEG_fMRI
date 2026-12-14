# BrainFLORA split contract

Pinned source: `531a97f0f761452596e93fc3bf6650b4cc706098`. Relevant files: `configs/config.yaml`, `configs/fmri_unseen.yaml`, `configs/clean.yaml`, `splits/fmri_test_concepts.txt`, `splits/val_concepts.txt`, `splits/clean_exclude_concepts.txt`, `data_preparing/common.py`, and `docs/REPRODUCTION.md`.

| Identifier | fMRI training concept exposure | Test set | Claim supported |
|---|---|---|---|
| **BF-NATIVE** (`configs/config.yaml`, split `paper`) | 720 concepts per source config; the 100 test image concepts are among those concepts, so other images of the same concepts occur in training. Current validation config holds 45 fMRI concepts out for checkpoint selection unless `--no-validation`; paper used fixed epochs without validation. | 100 test images / 100 concepts; paper and v3 state each image has 12 repeated presentations averaged for evaluation. | Retrieval of new images for concepts seen in training, across the three fMRI subjects. It is not concept-disjoint or zero-shot concept generalization. |
| **BF-CLEAN** (for fMRI, use `configs/fmri_unseen.yaml`; split `fmri_unseen`) | Removes the 100 test concepts from the fMRI training set, reducing 720→620 nominally. The 45 validation concepts are additionally withheld for model selection in current default training, leaving 575; `--no-validation` leaves 620. | Same 100 test images/concepts. | Unseen-concept fMRI retrieval, if the checkpoint was trained with this split and validation protocol. |
| `configs/clean.yaml` (distinct global control) | Union of the EEG, MEG, fMRI test concepts (372) is removed from all modality training sets; fMRI reports 461 nominal training concepts, 416 after the 45 validation concepts. | Each modality retains its own original test set. | Cross-modality global concept-disjoint control; not interchangeable with fMRI-only BF-CLEAN. |

## Checkpoint lineage

The fMRI single checkpoint was uploaded in Dec 2025, before the Nov 2026 validation and unseen-concept code. The current HF file list contains no checkpoint labeled or otherwise documented as `fmri_unseen`/BF-CLEAN. Current source README says zero-shot checkpoints “will be released”; it does not establish one is presently available. The released checkpoint must therefore be evaluated only under BF-NATIVE labels, with unknown exact training configuration and paper lineage. Do not change the loader/config split at evaluation time and call the checkpoint concept-disjoint.

For F2a/F2b, use only BF-NATIVE and label the result “current pinned evaluator on the author-released fMRI checkpoint.” Do not run BF-CLEAN under this authorization. A BF-CLEAN experiment would require an approved training protocol and a corresponding checkpoint.

## Exposure accounting

- Training concept exposure: BF-NATIVE includes test concepts; BF-CLEAN excludes all 100 fMRI test concepts.
- Training image exposure: BF-NATIVE test images are described as held-out images, while other instances of their concepts are in training. Exact image overlap must be checked from source manifests before a run.
- Participant exposure: train and test are joint-subject fMRI data from the same three participants; this split does not hold participants out.
- Validation: current code selects checkpoints on 45 held-out fMRI training concepts; the released fMRI retrieval checkpoint predates that protocol. Its validation exposure is unknown.
- Final evaluation: same 100 official test images for all three participants. Do not use test scores to select checkpoints or hyperparameters.
