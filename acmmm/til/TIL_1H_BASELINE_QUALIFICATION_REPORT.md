# TIL-1H H2.2 — Official HAC RGB+Audio ERM Baseline Qualification Report

**Date:** 2026-12-18
**Official Implementation:** `MMDG_Benchmark/Action recognition/train_ERM.py` + `dataloaders/dataloader_HAC.py` + `configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py` + `VGGSound/model.py` + `VGGSound/models/resnet.py`; pinned revision `82180e88b18004c8a21de79c02d7044424b0cbb9`
**Dataset:** `hdong51/Human-Animal-Cartoon` revision `799cccce4d335a6ff44654ee7d18220802edefb4`
**Decision:** **GATE H2 PASS — faithful single-seed official-recipe RGB+Audio ERM reference baseline executed for all three LODO configurations after amended CPU authorization (`D-093`) and verified (`D-094`).** Original resource-stop pre-amendment sections below are preserved as historical evidence; final execution/results are in Section 4. H3 may proceed; TIL-2 remains blocked.

---

## 1. Exact Official Recipe (Pinned Source Audit)

| Recipe component | Official implementation |
|---|---|
| Modality configuration | RGB (`--use_video`) + Audio (`--use_audio`); optical flow **not** used for this approved positive control |
| RGB encoder | `init_recognizer(slowfast_r101_8x8x1_256e_kinetics400_rgb, checkpoint 0dd54025..., use_frames=True)`; Kinetics-400 SlowFast R101 (`2304-D` head feature); replace `model.cls_head.fc_cls = nn.Linear(2304, 7)` (random new head, official line 318) |
| Audio encoder | `AVENet(get_arguments())`; VGGSound checkpoint `6d89897c...` strict load; stays `.eval()` and forward is under `torch.no_grad()` in both train/eval steps; **not** passed to optimizer |
| Audio classification branch | `AudioAttGenModule()` loaded from same checkpoint with `strict=False`: **27 missing keys** (`25` `layer4.*` tensors + `fc.weight`/`fc.bias`) and **122 unexpected** `audnet.*` keys; then `fc = nn.Linear(512, 7)` (random new linear). Its entire parameter set (`8,397,319` params) is trainable, including randomly initialized `layer4` and new `fc`. This 512-D branch is **official ERM only**; it is not the approved frozen 256-D pretrained primary feature used for TIL comparisons |
| Fusion classifier | `Encoder` MLP `2816 -> 512 -> ReLU -> Dropout(0.5) -> 7` (`1,445,895` params); concatenated feature `v_emd (2304-D from SlowFast head) + a_emd (512-D from AudioAttGenModule)` = `2816-D` |
| SlowFast trainable parameter groups | `fast_path.layer4` (`318,208`), `slow_path.layer4` (`21,125,120`), `cls_head` (`16,135` incl. replaced `fc_cls`); earlier SlowFast layers are forward under `torch.no_grad()` and excluded from optimizer, but `model.train(True)` is called on the full model in the train split so BatchNorm running statistics/devices follow official behavior; all default `requires_grad=True` |
| Optimizer / scheduler | `torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)` over MLP + SlowFast fast/slow layer4 + cls_head + AudioAttGenModule; **no scheduler** |
| Loss / batch / epochs | `CrossEntropyLoss`; default `bsz=16`, `nepochs=20`, `seed=0`, `num_workers=4`; train DataLoader `shuffle=True, drop_last=True`; val/test `shuffle=False, drop_last=False`; seeds set via `np.random.seed(0)`, `torch.manual_seed(0)`, `random.seed(0)`; `cudnn.deterministic=True`, `cudnn.benchmark=False` |
| Trainable parameter total | `31,302,677` unique optimizer parameters (`mlp_cls 1,445,895` + `slowfast_slow_layer4 21,125,120` + `fast_layer4 318,208` + `cls_head 16,135` + `audio_attgen 8,397,319`) |
| Preprocessing (train split) | Official `HACDOMAIN(split='train', source=True)`: official train CSV rows of all source domains concatenated; `iio.imread(..., plugin="pyav")`; official train pipeline `SampleFrames(clip_len=32, frame_interval=2, num_clips=1, test_mode=False)` random clip offset, `RawFrameDecode`, `Resize(-1,256)`, `RandomResizedCrop`, `Resize(224,224)`, `Flip(0.5)`, `Normalize(mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], to_bgr=False)`, `FormatShape(NCTHW)`, `Collect`, `ToTensor`; audio `soundfile.read`, `get_spectrogram_piece(..., training=True)` adds uniform ±0.05 noise and random 9-bin spectrogram zero band, official timing `frame_inds/24.0`; train loader shuffles each epoch |
| Evaluation protocol | Official loop `for epoch: for split in ['train','val','test']`; `val = HACDOMAIN(split='test', source=True)` = official **source-domain test** split (deterministic val pipeline); `test = HACDOMAIN(split='test', source=False)` = **target official test + target official train concatenated** (official `__getitem__`/CSV append behavior); both val/test run every epoch; reports `acc/loss` on all three splits; `BestAcc`/`BestEpoch` updated on source-val accuracy `>=`; `save_best` optional stores full model/audio/MLP/optimizer state at most val improvements. Official code therefore **does not** use the frozen TIL `source_train/source_select/source_assess/target_assess` restriction (target train is included in official target test); its numbers are a separate protocol and must not be presented as frozen-feature TIL baselines |
| Official reported reference performance | Official benchmark paper `https://arxiv.org/html/2605.06643` Table 1, ERM Video+Audio HAC row (accuracy %): `A,C->H 75.91`, `H,C->A 77.48`, `H,A->C 53.40`, **Mean 68.93** (paper hyperparameter-selection/3-seed protocol; not a reproduction claim) |
| Official repo search protocol | `README.md`/`tools/search_hparams.py`: default configuration + `10` random configurations with different seeds, select best source-domain validation configuration, rerun selected config with 2 new seeds, report mean/std of 3 target results; `configs/hparam_search/erm.json` has empty search space, so ERM trials differ by seeds/random runs; this multiplies runtime relative to one default run |

### 1.1 Official Code/Runtime Compatibility Notes (Confirmed)

- `train_ERM.py` calls vendored `model.module.backbone.get_feature/get_predict` and expects tuple-returning `SlowFastHead`; installed `mmaction==0.13.0` lacks those methods and returns only `cls_score`. The throughput harness reproduces the pinned vendored `get_feature`/`get_predict`/head logic exactly with installed layers without changing the official recipe.
- Official `HACDOMAIN` has the already-documented `np.int`, in-memory `RawFrameDecode`, and `Compose` return incompatibilities under installed runtime; minimal adapter (same as H1) is needed before a faithful run. Throughput harness uses official train pipeline transforms and official audio function directly.
- Single-GPU throughput harness omits `DataParallel` (single device); parameter groups, forward/backward compute, optimizer, and batch size are preserved. It uses loss-only dummy labels only for timing and **does not** train, select, or score assessment partitions.

---

## 2. Measured Throughput (Bounded Slurm Job `15426046`, A6000)

Job `15426046`: `1× NVIDIA RTX A6000`, `2` CPUs, `32G`, `00:00:17`, `COMPLETED`, exit `0:0`. Private receipt: `acmmm-data/til1h-hac/derived/official_erm_throughput_v1.json`; public summary: `acmmm-data/til1h-results/hac_official_erm_baseline_audit_v1.json`. Timing used `16` deterministic `source_train` clips spanning `human`, `animal`, `cartoon` (no assessment scoring).

| Measurement | Value |
|---|---|
| GPU train step, batch `16` (forward + backward + Adam) | `0.32996 s/step` (`3` repeats: `0.33096, 0.32885, 0.33007`) |
| GPU eval step, batch `16` (official `validate_one_step` forward/no-grad) | `0.26798 s/step` (`3` repeats: `0.26771, 0.26787, 0.26837`) |
| GPU peak memory | train `2.664 GB`, eval `2.666 GB` |
| CPU training-pipeline preprocessing, sequential | `0.30464 CPU-s/clip` mean (`max 0.76018`; 16 clips wall `5.295 s`; official pyav decode + official train transforms + official `training=True` spectrogram) |

### 2.1 Extrapolated Full Official Baseline Runtime (Default 20 Epochs, All 3 LODO Configs)

Official loop touches `3,381` samples per epoch in every config (official source train + source official-test val + target test [official test + train] sums to the full 3,381 dataset rows each epoch). `20` epochs → `67,620` sample passes per config.

| Config | Source train / val rows | Target test rows (official test+train) | Train / eval steps per epoch | GPU compute hours | CPU data-loading core-hours | Est. wall hours (4 workers overlap) |
|---|---:|---:|---:|---:|---:|---:|
| `HAC_LODO_AC_TO_HUMAN` | `1,600 / 394` | `1,387` | `100 / 112` | `0.35006` | `5.72219` | `1.43055` |
| `HAC_LODO_HC_TO_ANIMAL` | `1,981 / 494` | `906` | `123 / 88` | `0.35649` | `5.72219` | `1.43055` |
| `HAC_LODO_HA_TO_CARTOON` | `1,841 / 452` | `1,088` | `115 / 97` | `0.35522` | `5.72219` | `1.43055` |
| **Total (default single seed ×3)** | — | — | — | **`1.06176` GPUh** | **`17.16656` CPU-coreh** | **`4.29164` wall h** |

**Budget comparison at measurement:**
- Remaining authorized GPU: `~3.86` aggregate A6000 GPUh (of `4` cap) — GPU compute estimate `1.06` h fits the GPU cap.
- Remaining authorized CPU: `~6.9` CPU-core-hours (of `8` cap; conservative total usage so far `~1.1` h) — **CPU data loading alone requires `~17.17` core-hours for the default 3-config run**, which exceeds both remaining and full `8` CPU-core-hour authorization. A single default config (`5.72` core-hours) would consume nearly all remaining CPU budget; the official paper protocol (default + 10 random seed/config trials + 2 final seeds) multiplies this by ~13 runs and would vastly exceed the CPU budget.
- Storage: `save_best` checkpoints include full SlowFast/Audio/MLP state + optimizer at val-improvement epochs (multiple × ~0.5+ GB potential), further risking the remaining `~14 GiB` storage budget.
- **Conclusion:** faithful official RGB+Audio ERM baseline **exceeds the authorized CPU budget**; per resource and H2.2 policy, **do not launch** and stop for researcher review. A faithful run would require a resource amendment (CPU-core-hour cap increase / optimized official-compatible data loading that preserves exact official recipe) and/or explicit researcher approval of a separately labeled bounded alternative.

### 2.2 Proposed Bounded Alternative (Proposal Only — Not Executed)

Do **not** present a weaker implementation as the official baseline. If the researcher wants an ERM-style positive control within the current frozen-feature budget, a separately labeled **frozen-feature ERM/MLP positive control** (using verified `2304-D RGB + 256-D Audio` features, source_train-only fitting, source_select selection) could be defined later with explicit approval, clearly distinguished from the published end-to-end official ERM result and never reported as reproducing Table 1 (`68.93%`). Until approval/resource amendment, official baseline execution remains **blocked**; no H3/H4 assessment scoring was started.

---

## 3. Protocol/Resource Gate Status

- **H2.1 protocol freeze:** COMPLETE — `acmmm/til/TIL_1H_PRE_SCORE_PROTOCOL_FREEZE.md` records dataset/feature hashes, manifests, splits, groups, revisions, checkpoint digests, 7 approved model families, 5 seeds, hyperparameters, comparator/metric/calibration/intervention definitions, H3/H4 gates, and ceilings before any assessment scoring.
- **H2.2 baseline qualification observability:** COMPLETE audit/recipe verification/throughput estimate/reference performance; **full official baseline NOT launched** because estimated CPU budget is exceeded.
- **Gate H2:** Protocol frozen and baseline observability established; **STOP FOR RESEARCHER REVIEW** under resource ceiling/additional-resources rule. H3, H4, H5 are **not started**; TIL-2 remains blocked; no HAC qualification decision is issued at this stopped milestone.


---

## 4. Post-Amendment Official Baseline Execution and Gate H2 Closure (`D-093`/`D-094`)

**Status:** **COMPLETE — GATE H2 PASS.** The researcher amended the cumulative TIL-1H CPU ceiling from `8` to `48` CPU-core-hours (`D-093`), authorizing the faithful default single-seed official 20-epoch recipe for all three LODO configurations. No training hyperparameter, epoch count, optimizer, loss, modality, or data split semantics were shortened or replaced.

### 4.1 Compatibility Adapter and Source Fidelity

- Private working copy under `acmmm-data/til1h-hac/official_erm/code/` was copied unmodified from pinned `MMDG_Benchmark/Action recognition` (`82180e88...`); verified SHA-256 of copied files equals pinned reference (`train_ERM.py` `dd0fdb99...`, `dataloader_HAC.py` `dd844436...`). Official training loop was executed directly via `python train_ERM.py`; no training implementation rewrite.
- Runtime compatibility only (`acmmm/til/adapters/hac_official_erm_compat.py` + private `compat_site/sitecustomize.py`): NumPy `np.int` alias compatibility; restored pinned vendored SlowFast `get_feature`/`get_predict` methods and tuple-returning `SlowFastHead.forward` on installed `mmaction==0.13.0`; replaced `HACDOMAIN` at runtime with `CompatHACDOMAIN` preserving official CSV split logic (including target `source=False` test+train concatenation), pyav decode, official transform pipelines, official `get_spectrogram_piece` timing/noise and return tuple. Added missing official script dependency `tqdm==4.70.2` local wheel (`+386,807` B in isolated env; within package cap).
- Execution command template (per config): `python -u train_ERM.py --dataset hac --num_class 7 -s <src1> <src2> -t <target> --use_video --use_audio --datapath <HAC_ROOT> --num_workers 16 --save_checkpoint --seed 0 --lr 1e-4 --bsz 16 --nepochs 20 --run_name <run_name>`. `num_workers=16` (official CLI default 4) is the only runtime-parallelism deviation, changed solely to fit Slurm/GPU wall-time ceilings; `--save_checkpoint` overwrote the official final-epoch checkpoint each epoch and was used only for the predeclared final-epoch TIL-compatible diagnostic; no optimization/training/evaluation recipe change.

### 4.2 Preflight Implementation Fidelity (Job `15436502`, A6000, `00:01:30`, PASS)

Preflight receipt: `acmmm-data/til1h-results/hac_official_erm_preflight_v1.json` (`all_assertions_passed=true`).
- SlowFast pretrained `1254/1254` keys loaded exact before replacing `cls_head.fc_cls` with random `nn.Linear(2304,7)`; AVENet `122/122` keys strict exact.
- `AudioAttGenModule` state has `32` module entries: `27` missing from checkpoint (**all `25` layer4 parameter/BN-stat tensors + `fc.weight/bias`**) and `5` `num_batches_tracked` default counters not checkpoint-derived; `122` unexpected `audnet.*` keys; **zero checkpoint tensors loaded into `AudioAttGenModule`** — downstream `layer4` + `fc` are fully newly initialized (previous “partial” phrasing clarified).
- Optimizer membership exactly `31,302,677` unique params (`mlp 1,445,895`, `slow layer4 21,125,120`, `fast layer4 318,208`, `cls_head 16,135`, `audio_attgen 8,397,319`); AVENet and non-layer4 SlowFast excluded.
- Official train step on a real source_train batch (train mode applied as official loop): SlowFast slow/fast layer4 (`30/30` each) and `AudioAttGenModule.layer4` (`15/15`) and MLP (`4/4`) received finite nonzero gradients and changed after Adam step; **SlowFast `cls_head.fc_cls` (`2` params) and `AudioAttGenModule.fc` (`2` params) received no gradients/remained unchanged** because their auxiliary prediction outputs are unused in the official main loss (`mlp_cls(cat(v_emd,audio_emd))`); documented official-code behavior, not altered. Non-layer4 SlowFast params unchanged (`0` gradients) but `564` BatchNorm buffers changed because official loop calls `model.train(True)`; AVENet unchanged (`max_abs_diff=0.0`), eval/no-grad.
- Dataset split semantics verified exact against official CSV logic: counts `(source_train/source_val_official_test/target_official_test_plus_train)` = `(1600/394/1387)`, `(1981/494/906)`, `(1841/452/1088)` for the three configs.

### 4.3 Official Execution Results (Single-Seed Default 20-Epoch Recipe; Metric = Overall Top-1 Accuracy, Not Balanced Accuracy)

All three jobs completed `20/20` epochs with exit `0:0`; checkpoints/logs verified by `til1h_hac_erm_eval.py` and `til1h_hac_erm_completion.py`: `checkpoint_loaded_states_exact=true`; final-epoch checkpoint combined evaluation exactly matches official log final epoch row (`abs_diff=0.0` accuracy and loss); all completion checks passed (`gate_h2_passed=true`). Completion receipt: `acmmm-data/til1h-results/hac_official_erm_baseline_completion_v1.json`.

| Config | Official-protocol best source-val epoch / val acc | Official-protocol target combined (test+train) acc at best val epoch | TIL-compatible final-epoch target-test-only acc / balanced acc / CE loss | Final-epoch combined acc (matches official log) | Published Table 1 reference acc (%) |
|---|---|---|---:|---:|---:|
| `HAC_LODO_AC_TO_HUMAN` | `17` / `0.913706` | **`0.702235`** | **`0.677536`** / `0.677535` / `1.381434` (`N=276`) | `0.705840` | `75.91` |
| `HAC_LODO_HC_TO_ANIMAL` | `13` / `0.904858` | **`0.771523`** | **`0.715909`** / `0.696981` / `1.274752` (`N=176`) | `0.708609` | `77.48` |
| `HAC_LODO_HA_TO_CARTOON` | `16` / `0.929204` | **`0.494485`** | **`0.495413`** / `0.464878` / `1.931183` (`N=218`) | `0.465993` | `53.40` |
| **Mean (3 configs)** | — | **`0.656081`** | **`0.629619`** | — | **`68.93`** |

- Published reference ordering verified from official paper Table 1 (`A,C→H`, `H,C→A`, `H,A→C`) corresponds to our config order; official script metric is overall top-1 accuracy (`(argmax==label)/count`), **not** balanced accuracy. Published values are multi-trial/3-seed protocol means; our single-seed default-recipe execution is reported separately and is **not** claimed as exact reproduction; no post-hoc reproduction tolerance was invented.
- Official-protocol targets combine official target test+train (`source=False`); TIL-compatible result uses predeclared final-epoch checkpoint and official target test only, avoiding target-selected checkpointing. Official script selects `BestEpoch/BestAcc` using source-domain validation accuracy; target accuracy does not select checkpoints (verified and documented). Logs record this selection semantics.
- Evaluation fidelity checks: job `15437877` (config1 `3:35`), `15438006` (config2 `3:00`), `15438007` (config3 `1:38`); all state load exact, combined final accuracy/loss matches official log `abs_diff=0.0`; target-test-only and combined eval samples exact expected counts.
- Remaining deviations/limitations explicitly documented: single seed/default recipe not multi-trial published protocol; `num_workers=16` runtime setting; runtime compatibility shims; official unused auxiliary heads (`cls_head.fc_cls`, `AudioAttGenModule.fc`) receive no gradients; official target combined evaluation includes target train (reference protocol distinct from frozen TIL); `AudioAttGenModule` downstream random initialization; official code hardcoded 24fps timing assumption unchanged.

### 4.4 Gate H2 Decision and Resource Accounting

- **Gate H2 PASS:** official baseline execution complete (`3/3` configs, 20 epochs, deterministic/correct checkpoints), implementation fidelity verified (preflight + eval exact log parity), baseline observability established and separated from frozen-feature TIL, remaining protocol differences documented, no target-informed model selection entered TIL experiment.
- **Slurm jobs/resources (H2.3):** preflight failures `15436410` `11s` + `15436473` `18s`; preflight pass `15436502` `90s` (`2` CPUs each); train `15436569` `40:13`, `15437983` `40:02`, `15438005` `39:37` (`16` CPUs, `1` A6000, `128G`); eval `15437877` `3:35`, `15438006` `3:00`, `15438007` `1:38` (`4` CPUs, `1` A6000, `48G`). H2.3 GPU device-hours `2.1678` h; cumulative TIL-1H GPU `2.3128` h of `4` h cap (`1.6872` h remaining). H2.3 allocated Slurm CPU-core-hours `(2×119 + 16×(2413+2402+2377) + 4×(215+180+98)) / 3600 = 32.579` coreh; cumulative Slurm-allocated ~`33.098` coreh (plus ~0.6 interactive/analysis; ~`33.75` of `48` cap; ~`14.25` remaining). HAC payload unchanged exact; package addition total `19,925,524 + 386,807 = 20,312,331` B of `500 MB`; persistent storage added official_erm working checkpoints/code `1,754,990,925` B (~`1.63 GiB`); cumulative private storage ~`17.3 GiB` of `30 GiB`; no historical deletions.
