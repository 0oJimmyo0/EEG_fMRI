# MM-1.1R independent verification report

**Status: PARTIAL.** Source qualification supports a credible semantic task parent, but this does not establish a numerical reproduction or a native fMRI foundation-model pipeline. Date: 2026-12-13.

## Independent checks performed in this pass

1. Read current official BrainFLORA repository README. It labels ACM MM 2025, links THINGS data sources and exposes `eval/reproduce_retrieval.py` command with `--models`, `--modalities`, batch and output flags. The README describes checkpoint evaluation separately from training, reconstruction and captioning.
2. Opened the evaluator and inspected its argument parser: modalities include `eeg`, `meg`, `fmri`; model choices include `single`, `unified`; `--subjects`, `--k-values`, per-modality data/image paths and checkpoint paths exist. The opened code samples `k-1` labels from remaining gallery labels for each query, appends the true label, computes `acc@k` and top-5 metrics and aggregates scores across subjects.
3. Compared official BrainFLORA arXiv v1 and v3 records. V1 identifies the 2025 paper; v3 explicitly says it was published at MM '25 and records a 2026-11-30 update, including additional analyses and zero-shot fMRI appendix. The current code README documents later reorganization/checkpoint changes, so proceedings-to-current-code identity remains a gate.
4. Opened the official CineBrain repository. It lists `train_video_fmri.py`, `finetune_multi_gpus.sh`, `inference.sh`, `get_metric.py`, `sample_brain_va.py`, and describes CogVideo v1.0, separate CogVideo-5B and CineBrain weights, and a dataset route. This supports a generation code path, not a standalone retrieval evaluator.
5. Opened the official Brain-OF repository. It documents frozen probing/full tuning/LoRA and a multimodal LEMON age-group classification command. It does not by itself establish simultaneous paired EEG/fMRI or a cross-modal retrieval task. LEMON's role and pretraining overlap remain as recorded in the model audit.
6. Recovered prior source audits contain exact source SHAs, dataset/checkpoint metadata and code paths for BrainFLORA, CineBrain, Brain-OF, UBM and CBrain. This pass did not independently re-fetch every Git blob, model card or dataset manifest; those inherited details remain attributed to the earlier source review and should not be elevated beyond the status matrix.

## Acceptance checks

| Requirement | Result | Qualification |
|---|---|---|
| NeuroSync removed from mandatory experiments | PASS | Retained as related work; no claim its findings are invalid. |
| At least one published source-backed benchmark candidate | PASS (candidate qualification) | BrainFLORA is ACM MM 2025 with official evaluator and public data routes. Exact numerical reproduction is not established. |
| Training vs evaluation distinguished | PASS | BrainFLORA checkpoint evaluator is distinct from single/unified training; CineSync video generation is not represented as retrieval. |
| Pairing regimes separated | PASS | Semantic THINGS, simultaneous CineBrain and nonsimultaneous LEMON are documented distinctly. |
| Candidate dataset and model claims traceable | PARTIAL | Existing registries record links/revisions; current independent check covers selected primary paths. Dataset-level manifests/licenses and all model-input code were not exhaustively re-audited. |
| Credible native fMRI foundation path | PARTIAL/BLOCKED | UBM native-space contract is described in prior audit; no selected benchmark product was header/ordering-verified or run through its official processor. |
| Exact next baseline proposal | PASS as proposal | One-modality BrainFLORA retrieval with explicit preflight and stop conditions; no execution. |
| No unauthorized access or compute | PASS by action record | No data/checkpoints, inference, preprocessing, training, GPU or Slurm. |

## Required corrections/limits

- BrainFLORA's retrieved retrieval evaluator uses sampled candidate sets, so its k-way accuracy is not all-gallery retrieval.
- The script has separate modality choices; the README's combined command is illustrative, not a requirement to run all modalities.
- Existing current-code SHA and checkpoint mappings remain from the recovered source audit. They are not claimed as independently rechecked from all git objects in this pass.
- “Public data route” does not establish permission, exact files, complete modality coverage or local readiness. No licensing review of every product is complete.
- No successful native fMRI foundation inference is claimed.

## Final status

MM-1.1R remains **PARTIAL**. MM-1.0 recovery is verified. MM-1.1 remains its historical PARTIAL status. Stop here; no MM-1.2, data acquisition, environment install or model run is authorized.
