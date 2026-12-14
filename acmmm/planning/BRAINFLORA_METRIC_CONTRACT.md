# BrainFLORA fMRI retrieval metric contract

**Target table:** ACM MM 2025 paper, Table 1, THINGS-fMRI, BrainFLORA-uni. Source: [arXiv v1 Table 1](https://arxiv.org/html/2507.09747v1), independently retained in [v3 Table 1](https://arxiv.org/html/2507.09747v3). Values are also hard-coded in the pinned official evaluator at `eval/reproduce_retrieval.py`.

| Metric | Published value | Official script key |
|---|---:|---|
| 2-way top-1 | 91.33% | `acc@2` |
| 4-way top-1 | 79.00% | `acc@4` |
| 10-way top-1 | 63.00% | `acc@10` |
| 100-way top-1 | 26.33% | `acc@100` |
| 100-way top-5 | 57.33% | `top5@100` |

These are the paper's BrainFLORA-uni reference values, not expected current released-checkpoint scores. The current `docs/REPRODUCTION.md` separately records 24.67% / 53.33% for the released fMRI checkpoint.

The paper's unified BrainFLORA-multi reference values, also verified from Table 1 and the pinned `PAPER_RETRIEVAL_METRICS`, are 2-way 92.33%, 4-way 84.67%, 10-way 70.67%, 100-way top-1 28.33%, and 100-way top-5 63.33%. They are not part of F2: `build_unified_model()` strictly requires all three single-modality checkpoints plus the unified checkpoint, and the current reproduction notes explicitly say the released unified checkpoint is not the paper BrainFLORA-multi model.

## Protocol semantics at pinned source

- **Task:** brain-response-to-image semantic retrieval. Each query is one fMRI image-response example, and the positive target is the matching image-class feature. This is not cross-modal brain-to-brain retrieval.
- **Independent subjects:** three official fMRI subjects. The paper reports the mean across subjects; current `aggregate()` takes an unweighted mean of each subject metric (subject macro), not a pooled-query score.
- **Queries:** loader code constructs 100 query rows per subject and 100 target labels; total 100 per subject / 300 across all three. The preprocessing source `utils/split_fmri.py` groups each image's responses along a 12-repeat axis. In test mode the current loader selects the 12-response block for each of 100 images and averages that axis before forwarding one query per image. The 12 presentations are not scored as separate queries.
- **Gallery:** 100 image classes, one cached target feature per class. Candidate class labels are indices 0–99. The file-to-cache order and response-label alignment must be verified from payload metadata before acceptance; source code constructs both lists in sorted directory order but no payload was opened in this task.
- **Candidate rule:** for each query and each valid k, construct `possible = all_labels - {positive}`, use Python `random.sample(possible, k-1)`, then append the positive. It is sampled k-way classification for k < 100. There is one sampled candidate set per query per k; no candidate-resampling repetitions.
- **100-way:** because the gallery has exactly 100 classes, selecting 99 of 99 negatives plus the positive includes every gallery class. It is mathematically a full-gallery ranking for non-tied scores (candidate order is randomized); this equivalence does not hold for k=2,4,10,50.
- **Ranking score in the pinned evaluator:** `logit_scale * neural_features[row] @ selected_features.T`. There is no explicit L2 normalization in this retrieval block. `logit_scale` is the loaded model parameter. The evaluator also computes a contrastive loss, but the loss does not determine the retrieval ranking.
- **Top-k:** top-1 is `argmax`; for k≥5, top-5 is `torch.topk(logits, 5)` and counts whether the positive label is among those five.
- **Subject aggregation:** per-subject accuracy first, then arithmetic mean across subjects; CSV/JSON preserve per-subject values and the macro summary.
- **Seed and RNG:** default seed 42; `set_seed()` seeds Python `random`, NumPy, Torch CPU, and CUDA once before evaluation. Python candidate sampling consumes one stream across metrics, models, modalities, and subjects. No resampling count is specified in paper/code.
- **Default k order:** `[2, 4, 10, 50, 100, 200]`; invalid k>100 is filtered for fMRI, leaving `[2,4,10,50,100]`. The table does not report k=50. Preserve the default order for first official-code run because changing `--k-values` order changes subsequent sampled sets. `--batch-size` does not change Python candidate draws because evaluation visits the same query rows in order, although floating point batched inference could vary slightly.
- **Other order dependencies:** modality order, model order, and subject order affect which RNG draws are assigned to which later query/condition. An fMRI-only invocation therefore does not share smaller-k candidate sets with the README's EEG+MEG+fMRI invocation under the same initial seed. The fMRI-only run is a valid scoped official-evaluator run, not a seed-identical reproduction of a full-modality invocation.
- **Image/text feature cache:** fMRI loader reads precomputed OpenCLIP ViT-H-14 `img_features` and `text_features` from `fMRI_ViT-H-14_features_test.pt`. The text feature participates only in the reported contrastive loss; retrieval ranks image features. Cached image embeddings are unnormalized according to the cache encoder helper.
- **Output contract:** `write_outputs()` writes per-subject rows and subject-macro summaries to CSV and JSON, plus a paper-comparison JSON by default. Paper comparison values are constants in source; they are not computed from a lineage-verified expected checkpoint.
- **Historical sampling details:** paper versions specify the candidate counts but do not report the evaluator's random seed or number of candidate-resampling repetitions. The pinned code uses one candidate draw per query/k and default seed 42.

## Paper-to-code discrepancy and acceptance

The current paper (v3) says retrieval uses cosine similarity. The pinned official evaluator uses scaled raw dot products and does not normalize neural or image features in its ranking path. Treat paper-value comparison as a diagnostic only until the model/cache norms and historical scoring implementation are resolved. Do not modify the evaluator or declare numerical reproduction from matching values alone.

Future independent metric verification must use identical saved neural outputs and candidate lists, calculate the official raw-dot ranking independently, and also calculate cosine ranking as a diagnostic. Declare the comparison before observing scores. Preserve query-level candidate lists for k<100; k=100 can be checked against all-gallery ranking.
