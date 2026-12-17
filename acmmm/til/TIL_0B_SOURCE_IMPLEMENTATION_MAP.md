# TIL-0B: Official Source Implementation Map & Pinned Upstream Manifest

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`9ca600e`)  
**External Reference Clones (Outside Git):** `acmmm-data/til-refs/` (`96.5 MB`) + `acmmm-data/gt0-refs/` (`114 MB`)

---

## 1. Pinned Upstream Source Manifest

| Repository | URL | Pinned Commit SHA | License | Local Path (Outside Git) |
|---|---|---|---|---|
| **MMDG-Benchmark** | `https://github.com/lihongzhao99/MMDG_Benchmark` | `82180e88b18004c8a21de79c02d7044424b0cbb9` | Repo-attributed (VGGSound sub-license in `Action recognition/VGGSound/LICENCE.txt`) | `acmmm-data/til-refs/MMDG_Benchmark` |
| **MultimodalResidualOptimization (MRO)** | `https://github.com/twoertwein/MultimodalResidualOptimization` | `937c9ca6cf20c2ae125b7402c47ab68d79982656` | BSD 3-Clause (`Copyright (c) 2023, Torsten Wörtwein`) | `acmmm-data/til-refs/MultimodalResidualOptimization` |
| **EMAP_EMNLP2020** | `https://github.com/jmhessel/EMAP_EMNLP2020` | `b14bed3dbb4b2bba417fa4974f113506e596483c` | Repo-attributed (research release) | `acmmm-data/til-refs/EMAP_EMNLP2020` |
| **LSMI_Estimator** | `https://github.com/GeWu-Lab/LSMI_Estimator` | `13e4db2e033a3721d5ea7c0e31c540b3445a5532` | Repo-attributed (research release) | `acmmm-data/til-refs/LSMI_Estimator` |
| **MultiBench** | `https://github.com/pliang279/MultiBench` | `49f9be224f342de005b7f001281f33df4301eb22` | MIT (`Copyright (c) 2021 Paul Liang`) | `acmmm-data/gt0-refs/MultiBench` |
| **CMU-MultimodalSDK** | `https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK` | `4f2eadcd7e7b9e20e83b868cdad385b41830285c` | MIT (`Copyright (c) 2023 CMU-MultiComp-Lab`) | `acmmm-data/gt0-refs/CMU-MultimodalSDK` |

---

## 2. Component-to-Source Mapping

### 2.1 `MMDG_Benchmark` (`82180e88...`)
- **HUST Motor (`HUSTmotor/`):**
  - Preprocessing & loaders: `HUSTmotor/utils/HUST_preprocess.py` (`parse_txt_file`, `create_samples`, `fuse_triaxial_vibration`) and `HUSTmotor/utils/data_loader_1d.py` (`Motor_Vib.mat`, `Motor_Aud.mat`, domains `D1..D4`).
  - ERM & validation: `HUSTmotor/train_HUST_EMR.py` (`build_train_val_loaders_from_source` holding out `200` samples/class/domain from source domains, `ERM_Model`, cross-entropy, accuracy/macro-F1).
- **MMSA (`MMSA/`):**
  - Loaders & domains: `MMSA/utils/dataloader.py` (`SUPPORTED_DATASETS = {"mosi", "mosei", "sims"}`, `GLOBAL_DOMAIN_TO_ID`, expects `regression_labels`, `text`, `audio`, `vision` in MMSA `.pkl` format).
  - ERM: `MMSA/train_MMSA_ERM.py` (`--backbone latefusion/earlyfusion/mlp`, `--source_datasets`, `--target_dataset`, `--stage dg_train/dg_test`).
- **Action Recognition (`Action recognition/`):**
  - Loaders & domains: `Action recognition/dataloaders/dataloader_HAC.py` (`HACDOMAIN`, `HAC_Splits/HAC_{split}_only_{dom}.csv`, `get_spectrogram_piece`, modalities `rgb`, `flow`, `audio`), `dataloader_EPIC.py`, `train_ERM.py`.
- **Incompatibility / Guard Note:** `MMDG_Benchmark/MMSA` `.pkl` files (`mosi.pkl`: BERT-768, COVAREP-5, OpenFace-20, `regression_labels`) are **not** interchangeable with `MultiBench` `mosi_raw.pkl` (GloVe-300, COVAREP-74, FACET-35, `labels`). Never silently substitute one for the other.

### 2.2 `MultimodalResidualOptimization` (`937c9ca6...`, BSD 3-Clause)
- **Files & Symbols:** `routing.py :: MMRouting` (capsule routing across unimodal, bimodal, and trimodal subsets `tfns`), `train.py :: RoutingTFN` (creates separate unimodal MLPs `(input_sizes[0],)` and `(input_sizes[1],)` plus joint `(input_sizes[0], input_sizes[1])` branch, routed to `out_capsules`).
- **Adaptation Contract:** `train.py` depends on external `python_tools` (`python_tools.ml.neural.LossModule`) not installed in `venv-nifti`. In `TIL-0`, we **directly reuse** `routing.py :: MMRouting` (pure PyTorch!) and wrap it in a minimal `TIL` adapter (`MROAdaptedClassifier`) matching our `(A, B) -> logits` contract, explicitly labeled as an **adapted MRO implementation**.

### 2.3 `EMAP_EMNLP2020` (`b14bed3d...`)
- **File & Symbol:** `emap.py :: emap(idx2logits)` — pure NumPy exact additive projection $\hat{f}_{\text{add}}(a_i, b_j) = \mathbb{E}_b[f(a_i, b)] + \mathbb{E}_a[f(a, b_j)] - \mathbb{E}_{a,b}[f(a,b)]$ over any joint predictor $f(a,b)$ evaluated on the Cartesian product $(a_i, b_j)$ of held-out samples.
- **Direct Reuse:** Imported/reused directly for `N <= 300` evaluation grids (feasible in `TIL-0` smoke tests & synthetic fixtures; $O(N^2)$ forward passes noted for larger `TIL-1` splits).

### 2.4 `LSMI_Estimator` (`13e4db2e...`)
- **Files & Symbols:** `main_lsmi.py` (`RUS_adjustment`, `get_entropy`), `entropy_estimation.py` (`MargKernel`).
- **Contract & Semantics:** Estimates information-theoretic redundancy/uniqueness/synergy (RUS) via kernel density / variational entropy estimation on paired representations. **Not** equivalent to operational predictive-risk differences $G_e = R_e(f_{\text{add}}) - R_e(f_{\text{int}})$; deferred to later-stage diagnostic comparison (`TIL-1`+) rather than primary `TIL-0` risk metrics.
