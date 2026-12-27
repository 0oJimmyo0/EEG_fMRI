# A3-8E External Feasibility Report — Image–Text Benchmarks and Cached CoMM Fallback

**Date:** 2026-12-27  
**Starting HEAD:** `95ca6ba973f7822f4d3177d90455e6f48fa65b49`  
**Source audit receipt:** `receipts/A3_8E_SOURCE_FALLBACK_RECEIPT.json` (`A3_8E_SOURCE_FALLBACK_AUDIT_VERIFIED`)  
**Independent verification:** `receipts/A3_8E_VERIFY_RECEIPT.json` (`A3_8E_VERIFY_VERIFIED`)  
**No scores downloaded, no inference, no training, no datasets/model weights accessed.**

## 1. Winoground (arXiv:2204.03162v2; official HF dataset)

- **Provenance:** Official Meta dataset `facebook/winoground` on Hugging Face, revision `b400e173549071916ad1b3d449293bc8d8b4b763`; 400 examples, 800 images/captions, task/test split. Metadata saved from Hugging Face API (`winoground_hf_api.json`) and tree listing (`winoground_hf_tree_main.json`).
- **Per-example score artifacts:** The official dataset tree contains `statistics/model_scores/` with **20 JSONL files** (~76–85 KB each): 19 model score files (`clip`, `flava_itm`, `flava_zero_shot`, `lxmert`, `unit`, `uniter_base`, `uniter_large`, `vilbert`, `villa_base`, `villa_large`, `vilt`, `vinvl`, `visualbert`, `vse_coco_resnet_ft`, `vse_coco_vgg_ft`, `vse_f30k_resnet_ft`, `vse_f30k_vgg_ft`, `vsrn_coco`, `vsrn_flickr`) plus `human.jsonl`. File names/sizes were read from API metadata only; **no score JSONL was downloaded or inspected**.
- **Format:** JSONL per example; exact field schema/score type (similarity vs probability) is **unverified** because the repository is gated. Must confirm schema/license before any A3-8F use.
- **Official scorer:** `statistics/compute_statistics.py` (21,656 B) exists in the same gated tree; direct raw GET of README/scorer returned HTTP 401 Unauthorized due `gated: auto`; no gated bytes were read and no gate bypass attempted. Public Winoground paper equations (Sec. 3.2) were read, and the official EqBen reimplementation (`Wangt-CN/EqBen` `evaluate_eqben_locally.py`, commit `ab6c79a…`) was read and independently matches Text/Image/Group formulas.
- **License/evaluation restrictions:** API card metadata has no SPDX license field; `cardData.extra_gated_prompt` states that by accessing the dataset the user agrees to use it **solely for research purposes**, and the full license agreement is inside the gated dataset (`license_agreement.txt`, 13,959 B). Full terms are not readable without authorized acceptance. Dataset images/captions and statistics files are gated; do not redistribute.
- **Usability conclusion:** Score artifacts exist and would require no new model inference, but are legally/technically blocked until an authorized user accepts the gated research license and confirms terms/schema. Moreover they are **retrieval similarities**, not calibrated binary logits: they can validate Group-score equivalence, additive row/column bias sensitivity, double-centering/C, and possibly cross-fitted calibration/ranking diagnostics, but cannot directly validate raw binary NLL/logit utility without a predeclared leakage-safe calibration protocol.

## 2. EqBen (arXiv:2303.14465v2; `Wangt-CN/EqBen`)

- **Pin/license:** commit `ab6c79a3c34656f6a882b4e49439febd6fe313f8`; repository LICENSE Apache-2.0.
- **Scorer:** `evaluate_eqben_locally.py` read completely; computes Winoground-compatible Text/Image/Group metrics over four scores per example (`c0i0`, `c0i1`, `c1i0`, `c1i1`). Exact Group formula matches Winoground.
- **Artifacts/data:** README releases annotation and image links (~200 MB randomized annotation; full images ~100G, light ~23G, 10% subset ~10G) via external Drive links; evaluator expects a single `src_file/prediction.json` or `.npy` submission array. Repo contains one `src_file/prediction.npy` plus `private_info.json`/`private_random_idx.json`; this is a single template/submission artifact, not per-model released scores, and was not downloaded/inspected.
- **Format:** full annotation is 251,048 visual-minimal-change 2×2 examples across 7 subset keys (`eqbenag` 195,872; `eqbenyoucook2` 45,849; `eqbengebc` 1,814; Kubric loc/attr/cnt 2,000 each; `eqbensd` 1,513); four scores per example.
- **Conclusion:** no multi-model per-example score artifacts released; obtaining model scores requires external inference (and large image downloads/data licenses); not ready.

## 3. SugarCrepe and ARO (equivalent compositionality benchmarks)

- **SugarCrepe** (`RAIVNLab/sugar-crepe` commit `0047054b243992f0fad63d6f64f7544862daf846`, MIT code/data card; COCO images governed by COCO terms): 7 subsets with one image + positive caption + hard negative caption; metric is binary pos>neg accuracy. `gpt-4v-results/` contains per-prompt binary GPT-4V choices for positive-first/negative-first prompts, not continuous 2×2 pair-score matrices; no multi-model 2×2 score artifacts. Would require inference/reformulation.
- **ARO** (`mertyg/vision-language-models-are-bows` commit `81fdd20dc5b6f434aa5a4a971717bc80d1cedb0d`, MIT code; datasets subject to VG/COCO/Flickr30k terms): VG-Relation/Attribution use one image + two caption choices; COCO/Flickr30k Order require retrieval images and models; no released per-example 2×2 score files. `--save-scores` generates scores locally, not released.
- **Recent 2025–2026 works audited:** Winoground failure analysis (2211.00768), Hard Positive Truth (2409.17958), BiVLC (2406.09952), SUGARCREPE++ (2406.11171), CompoSET (2610.41118), inference/structure studies (2506.09691, 2504.16801, 2604.11496, 2608.15971, 2611.00784), probe-vs-retrieval (2610.40124), latent semantic stress (2612.01531), Winoground Group decomposition/mean-erasure (2611.30538), double-centering ANOVA interaction recovery (2608.22432). No official/author multi-model per-example 2×2 score artifact was identified beyond Winoground's gated `statistics/model_scores`.

## 4. Cached CoMM fallback feasibility

Cached CoMM Trifeature assets: `acmmm-data/paper_a-a2s4/features/seed{42,1042,...,9042}/resnet18_imagenet1k_v1_pooled_features.npz` (10 cached seeds; 47,903,772 B total). Attributes: shape/texture/color (10 categories each), filenames; single 512-D image feature per image.

- **Split isolation:** each seed has 2,400 train / 200 test unique images with **0** filename overlap. Across all 10 seeds, union train = **3,000** unique images, union test = **893** unique images, and **global train/test overlap = 0**; each seed's test images are absent from every seed's train. However, many images recur across seeds within the same role (union < 10× per-seed sizes), so seeds are **resampled split cohorts over shared image pools, not independent replicates**; use union pools/global split and cluster by image/shape, never treat seeds as independent data.
- **Quartet fallback definition:** same-shape nuisance group; four distinct cached images; two color categories c0,c1; rows/columns are two independent image-feature slots (single-modality feature paired as two inputs); diagonals share color (congruent y=0), off-diagonals differ (mismatch y=1). Exact analogue of strict 2×2 quartet structure, but **not image-text/cross-modal**, so it tests binary-logit interaction math/training rather than visio-linguistic compositionality.
- **Feasible counts (exact maximum disjoint):**
  - Per cached seed train: **583–588** color same-shape quartets; test: **33–38**.
  - Union pools: **750** train / **206** test color same-shape quartets (4× = 3,000/824 rows); **750/210** for texture-class same-shape; stronger same shape+texture color quartets **500 train / 0 test**. No clip reuse in constructed greedy feasibility; all 10 shapes covered; stronger variant not feasible in held-out test.
- **Cost:** metadata/attribute scan + exact count construction took `0.119` wall-s CPU (~`0.10` CPU-s), no feature-array decompression/new features; cached feature payload 47.9 MB; future A3-8F small-model training on union pools 5 arms×5 seeds×2 lr conservatively ~0.2–0.5 CPU core-h plus one-time feature load (I/O on network FS should be budgeted; no GPU; <50 MB private output). No downloads/installs/inference now.

## 5. Classification

**`EXISTING_COMM_FALLBACK_PREFERRED`.**

Reason: (i) Winoground official score artifacts are gated research-only with unreadable full license and unverified score schema; even if authorized, they contain retrieval similarities, not binary logits, so they cannot directly validate NLL/U/calibration claims; (ii) EqBen/ARO/SugarCrepe require external inference and/or large external data, and SugarCrepe/ARO lack 2×2 score matrices; (iii) CoMM cached features are immediately accessible, globally split-isolated, fully support binary logit-training/utility tests and controls, and are inexpensive. Winoground score validation is a useful conditional secondary if an authorized researcher accepts the license and restricts claims to ordinal/group/additive/double-centering or a separately predeclared leakage-safe calibration analysis.
