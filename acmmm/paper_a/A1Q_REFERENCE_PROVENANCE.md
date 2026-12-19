# A1-Q Reference Provenance — Official Repositories, Licenses, Dependencies, and Qualification Commands

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Expected Base HEAD:** `3ca3b50e587ee2b94593a724d6becab763a99b52`  
**Frozen Contract:** `A1Q_REVISED_RESEARCH_CONTRACT.md` SHA-256 `0f5cb04416af2b34a1c07b4c70fd3cc958e3f984978897e85bd994c0636bf2cf` (freeze commits `e0f00c9` + pre-run correction `2805189`)  
**Status:** Reference inspection/qualification complete within scope. No package installation, dataset/checkpoint payload download, or new literature review. Official PID CVXPY execution is **BLOCKED_DEPENDENCY**; official LSMI bounded CPU functions **EXECUTED_PASS** with a disclosed import-only `hydra` decorator stub.

## 1. Pinned Reference Resolutions

| Reference | Repository URL | Pinned commit | License evidence | External reference clone/store | Transfer accounting |
|---|---|---|---|---|---|
| **PID** | `https://github.com/pliang279/PID` | `a4d9eef88a389da8ac75bd6376c76404988332d0` (2024-10-28) | `LICENSE` MIT, SHA-256 `f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da` | `acmmm-data/paper_a-a1q/refs/PID` (new shallow clone) | `3,521,817` apparent source bytes (from clone tree; within `<=100 MB` reference budget) |
| **LSMI** | `https://github.com/GeWu-Lab/LSMI_Estimator` | `13e4db2e033a3721d5ea7c0e31c540b3445a5532` (2025-06-05) | No license file in clone; README/citation attributes repository to GeWu-Lab/ICML 2025 authors; license terms unresolved | Existing `acmmm-data/til-refs/LSMI_Estimator` reused read-only | `0` new bytes |
| **EMAP** | `https://github.com/jmhessel/EMAP_EMNLP2020` | `b14bed3dbb4b2bba417fa4974f113506e596483c` (2020-12-11) | No GitHub license file; research-release provenance from pinned clone; terms unresolved | Existing `acmmm-data/til-refs/EMAP_EMNLP2020` reused unchanged | `0` new bytes |
| **SynIB** | `https://github.com/kkontras/SynIB` | `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` (2026-06-22) | `LICENSE` MIT, SHA-256 `ba0e9cae79facc8854909e98760950df88962163fc94a517ff47446028c83e34` | `acmmm-data/paper_a-a1q/refs/SynIB` (new shallow clone) | `16,268,785` apparent source bytes (within `<=100 MB` budget) |

Total new reference source-code transfer is ~`19.8 MB` apparent (`<100 MB` ceiling). No benchmark payload, media, or model checkpoint bytes were transferred.

## 2. PID (`pliang279/PID`)

**Official files/hashes (verified in formal Q1 script):**

- `LICENSE` `f0c79bda...35da`
- `README.md` `6974abec...944d`
- `synthetic/rus.py` `03dc6782...d9`
- `bounds/bounds.py` `8b1865bb...18e82`
- `estimators/ce_alignment_information.py` `5b66e55d...f7d36`

**README/paper-linked setup and commands (quoted from pinned README):** conda environment `environment.yml` (Python 3.9.6, `numpy=1.21.2`, `scipy=1.7.1`, `cvxpy==1.4.1`, `torch=1.11.0`, etc.). Synthetic generation command: `python synthetic/generate_data.py --num-data 20000 --setting redundancy --out-path synthetic/experiments`. PID estimator usage: obtain discrete/clustered representation, call `convert_data_to_distribution` in `synthetic/rus.py`, then `get_measure`; example in `synthetic/experiments/clustering.ipynb`. Bounds/synergy usage in `bounds/bounds.py` with examples in `bounds/bounds_synthetic.ipynb`.

**Official synthetic definitions inspected:** `synthetic/rus.py::gen_binary_data` defines binary bitwise datasets `and`, `or`, `xor`, uniqueness/redundancy variants; `solve_Q_new(P)` uses CVXPY variables/constraints and `get_measure` computes redundancy/unique/synergy. `bounds/bounds.py` also imports CVXPY/SCS and implements lower/upper-bound helper functions.

**Qualification attempt and blocker (fail-closed):**

- Environment inventory confirmed `cvxpy` and `scs` are absent from system Python 3.11.4 and checked existing environments; **no package installation was performed**.
- Formal script invoked the pinned official `synthetic/rus.py` import/execute path in a subprocess; it failed on missing `cvxpy` (`missing_dependencies: ["cvxpy", "scs"]`). Failure logs are preserved under versioned paths (`q1_pid_official_blocked__v0001.log`, `__v0002.log` in external `logs_v1/`; SHA-256 of first log `c137c5bf...`).
- Status: **`BLOCKED_DEPENDENCY`**. No official PID CVXPY estimator output is claimed.
- Independent exact discrete oracle (not official execution) was computed and replayed in `A1Q_ORACLE_DIAGNOSTIC_REPORT.md`: closed-form product-conditional maximum-entropy coupling matching the objective in `solve_Q_new` (`Q` preserves `P(X1,Y)`/`P(X2,Y)`, maximizes `H(X1,X2,Y)`), plus exact Shannon quantities and additive/saturated predictive-risk optima. Independent replay imports no production `acmmm` modules. This provides exact mathematical comparisons while preserving the official dependency blocker.

## 3. LSMI (`GeWu-Lab/LSMI_Estimator`)

**Official files/hashes (verified):**

- `README.md` `abe6acd7...f9b`
- `requirements.txt` `9d0a4137...093c`
- `main_lsmi.py` `74218e5d...49431`
- `entropy_estimation.py` `c82de686...576b`
- `utils.py` `6dd7065c...ad4`
- `gaussian_data.py` `3431a088...d3f5e`

**README/setup/commands:** README specifies Python 3.8, `pip install -r requirements.txt` (`torch==1.9.1`, `torchvision==0.10.1`, `torchaudio==0.9.1`, `numpy`, `hydra-core`), demo `python main_lsmi.py`; `.pt` data keys `train_modal_1_features`, `train_modal_2_features`, `train_targets`, `val_modal_1_features`, `val_modal_2_features`, `val_targets`; `gaussian_data.py` demonstrates mixed Gaussian generation; `main_lsmi.py` config in `cfgs/train.yaml`.

**Qualification execution (bounded CPU official synthetic example):**

- `hydra-core` is absent and no package was installed. A documented **import-only compatibility stub** provided only `hydra.main` as a no-op decorator (the decorator only wraps CLI entrypoint; estimator functions are unchanged). No official estimator/algorithm code was modified; `hydra_stub_used=true` is recorded in the public receipt and private metadata.
- Official function bodies executed unchanged: `gaussian_data.generate_gaussian_data(64, 16, rho=0.5, noise_degree=0.5, n_class=2)` with seed 0; `utils.feature_dataset`/`cls_network`/`setup_seed`; `entropy_estimation.MargKernel`; `main_lsmi.obtain_discriminator`, `obtain_entropy_estimator`, `LSMI_estimation`, `get_entropy`, `get_mutual_info`, `RUS_adjustment`.
- Frozen bounded config: CPU, single thread, seed 0, `n_train=64`, `n_test=16`, `rho=0.5`, `noise_degree=0.5`, `n_class=2`, feature dims 2, `embed_size=8`, `batch_size=16`, discriminator/entropy epochs 1.
- Results (public receipt `A1Q_ORACLE_RECEIPT.json`): train `(R=0.0151105290, U1=0.0013516536, U2=0.0, S=0.0052542938)`; val `(R=0.0, U1=-0.0439925455, U2=-0.0266778953, S=0.0334198959)`; two identical-seed runs differ by `0.0`; MargKernel forward finite. Negative validation-split unique values are retained as returned by the official `RUS_adjustment` rule (it prioritizes non-negative `R`/`S`, not all components); no clipping or reinterpretation was applied.
- Independent Q1 replay recomputed pointwise decomposition and RUS adjustment from stored official component arrays and re-implemented MargKernel forward from saved state: `104` core checks, max abs diff `2.6968693323e-07` (`tol 1e-6`), max identity error `2.2204e-16`; LSMI estimates deterministic exact (`0.0` diff). Replay imports no production `acmmm` modules (AST-tested).
- Interpretation boundary: LSMI is a continuous/discriminator-based sample-level estimator; this bounded 1-epoch smoke qualifies execution, source fidelity, determinism, algebra, and replay only. It is not equated with exact discrete PID or A1-P predictive-risk interaction utility.

## 4. EMAP (`jmhessel/EMAP_EMNLP2020`)

Pinned clone commit `b14bed3dbb4b2bba417fa4974f113506e596483c`; no GitHub license file; `README.md` SHA-256 `e2553723062ac0c3e5ff64e5bb2dacd66d54f29183ddae2686c3c8fc3862f0a6`; official `emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e` remains unchanged under external `acmmm-data/til-refs/EMAP_EMNLP2020/`. A1-P adapter/replay reuse this exact hash-pinned official operator; Q0 adds EMAP subset identity/variability support and Q3 replays EMAP projection provenance. No new transfer or modification.

## 5. SynIB (`kkontras/SynIB`, MIT)

**README/docs/file hashes verified:**

- `LICENSE` `ba0e9cae...e34`
- `README.md` `606439cf...2f8`
- `docs/REPRODUCE.md` `9ce02186...e136`
- `docs/WHERE_IS_WHAT.md` `8a5c258d...9f06`
- `run/configs/cremad/default.json` `2d012e7f...d890`
- `run/configs/hateful_memes/default_config_hm.json` `b5c417ba...0635`
- `src/synib/mydatasets/Irony_Cremad/dataloader.py` `1f365274...3d16`
- `src/synib/mydatasets/HatefulMemes/HM_CodeBook.py` `4bfb61f0...ceb5`
- `src/synib/mydatasets/HatefulMemes/HM_CB.py` `13a77bf4...6c3b`
- `src/synib/mydatasets/HatefulMemes/HMDataset.py` `f3889737...3c01`
- `src/synib/mydatasets/HatefulMemes/hm_utils.py` `0c37e489...834c`
- `scripts/compute_synergy_subset.py` `d0ec0650...72f0`

**Official documentation/commands inspected:**

- `docs/REPRODUCE.md`: uniform entry point `PYTHONPATH=src python -m synib.entrypoints.train --config <method> --default_config <dataset> --fold <k> [flags]`; CREMA-D-Irony commands with `--ironic_rate` sweep `{0.1,0.3,0.5,0.8,1.0,2.0}` and folds `0,1,2`; Hateful Memes wrapper `./run/hateful_memes/train.sh` with tier `small_tf_deberta` and methods `synib_u`/baselines etc, seeds 109/27/3407, `--fold {0,1,2}`; cache build `./run/multibench/...` / `./run/hateful_memes/build_cache.sh`; synthetic XOR commands (`scripts/analysis/xor_spurious_pub.py`, `Xor_PID3Main_MaskSynIB_Search.py`, `Xor_PIDExamineNTK.py`, `figs_pid_ntk_dynamics.py`).
- `docs/WHERE_IS_WHAT.md`: SynIB objective in `src/synib/models/vlm/synib_mask_model.py`; methods/baselines in `src/synib/models/crema_d/crema_backbone_fusion_models.py`; dataset loaders; CLI entrypoints; synergy-subset CEU eval at `scripts/compute_synergy_subset.py`.
- Synergy-subset script inspected: strict subset = test examples misclassified by **ALL six** unimodal predictors (3 seeds × 2 modalities); majority sensitivity = per-modality majority across seeds wrong and both modalities wrong; persists masks `artifacts/synergy_subset_masks.pkl`. This is distinct from A1-P U/I/M, PID synergy, and EMAP gap.
- CREMA-D-Irony loader inspected: base class dict `NEU=0,HAP=1,SAD=2,FEA=3,DIS=4,ANG=5`, ironic label `SAR` id 6; `IronyCremadDataset` default splits `inclusive`/`non_inclusive`; official metadata `train.csv`/`test.csv`/`data_splits_val.pkl` are speaker-disjoint across roles per fold (see acquisition manifest); `_apply_ironic_pairs_if_enabled` selects donor candidates by `contradiction_map` `{0:[],1:[2,3,4,5],2:[1],3:[1],4:[1],5:[1]}` and marks label 6; config defaults `ironic_modes=["train","val","test"]`, `ironic_rate=1.0`, `return_data={"video":true,"spectrogram":true,"audio":false,"face":false}` (cremad method configs set `num_classes=7`, `d_model=512`, `fc_inner=64`, `sampling_rate=22050`, `num_frame=3`). Backbones referenced in configs: `Audio_ResNet`, `Video_ResNet`, `FusionTrunkLinear`, `LinearHead`, `MLPHead`.
- HM loader/cache/config inspected: `HM_CodeBook` caches frozen `openai/clip-vit-base-patch16` `CLIPVisionModel` + `microsoft/deberta-v3-base` `AutoModel` encoder (CLS pooling for encoder kind, hidden states and pool vectors, token masks); `HM_CB`/`HM_MemmapDataloader` reads sharded cached features, default train/`dev_unseen`/`test_seen`; `HMDataset` raw loader requires `img_clean`/`img` layout and JSONL splits; `hm_utils` declares `SPLITS=("train","dev_seen","dev_unseen","test_seen","test_unseen")`, labelled splits except `test_unseen`, recommends `img_clean` and warns `img` bakes text into pixels and leaks OCR. **Discrepancy recorded:** `default_config_hm.json` sets `dataset.image_subdir="img"`, and `phase_a_small_tf_deberta.sh`/`pipeline_smoke.sh` pass `--image_subdir img`, whereas `HM_CodeBook` default is `img_clean` and `hm_utils` warns against `img`. Paper A must freeze `img_clean` or separately preregister an OCR-sensitivity arm; no silent `img` use.

## 6. Dependency and Compliance Summary

- Missing packages found: `cvxpy`, `scs`, `hydra` (system/checked environments). **No packages installed.**
- PID official solver: fail-closed dependency blocker, preserved logs. LSMI official estimator: bounded CPU execution via disclosed import-only hydra decorator stub; no algorithm change. EMAP/SynIB references: read-only inspection/reuse.
- No benchmark media/payload or checkpoint download; no real-data fitting/scoring; no new architecture; no literature review; public-safe aggregate receipts only.
