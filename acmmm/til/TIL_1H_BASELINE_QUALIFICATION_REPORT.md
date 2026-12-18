# TIL-1H H2.2 — Official HAC RGB+Audio ERM Baseline Qualification Report

**Date:** 2026-12-18
**Official Implementation:** `MMDG_Benchmark/Action recognition/train_ERM.py` + `dataloaders/dataloader_HAC.py` + `configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py` + `VGGSound/model.py` + `VGGSound/models/resnet.py`; pinned revision `82180e88b18004c8a21de79c02d7044424b0cbb9`
**Dataset:** `hdong51/Human-Animal-Cartoon` revision `799cccce4d335a6ff44654ee7d18220802edefb4`
**Decision:** **STOP FOR RESEARCHER REVIEW — faithful official baseline not launched; estimated CPU data-loading requirement exceeds remaining/authorized CPU-core-hour budget.** Protocol freeze (`TIL_1H_PRE_SCORE_PROTOCOL_FREEZE.md`) and baseline observability are complete; H3/H4/H5 were **not started** because additional CPU resources or researcher approval of a bounded alternative is required by `D-091`/resource policy. No weaker official baseline was silently substituted.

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
