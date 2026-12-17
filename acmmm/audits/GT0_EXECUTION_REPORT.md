# GT-0 Execution Report — Granularity-Aware Cross-Modal Transfer: Implementation Qualification

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`)  
**Decision (`D-082`):** **GT-0 COMPLETE (Synthetic Qualification)** — Source-first benchmark, Task D verification, and 5-seed × 5-corruption × 2-condition matrix executed (`0` GPUh, `0.0384` CPUh, `109.3 MB` storage).

---

## 1. Component-to-Source Mapping & Verification Summary

- **Source Mapping:** Recorded in [GT0_SOURCE_MAPPING_AND_PROTOCOL.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/audits/GT0_SOURCE_MAPPING_AND_PROTOCOL.md), pinning `Gray-OREO/MST-Distill` (`053c9154...`, MIT), `GeWu-Lab/DMIL` (`a5d51ed1...`), `MeganTj/multimodal_alignment` (`f71239e7...`), and `pliang279/MultiBench` (`49f9be22...`, MIT).
- **Task D Independent Verification ([test_gt0.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/tests/test_gt0.py)):**
  - `test_ground_truth_recovery_and_snr_asymmetry`: verified shared latent `z_shared` > 0.90 linear separability, teacher `x_t` > student `x_s` by > 0.15, and nuisance < 0.35.
  - `test_partition_disjointness_and_exact_corruption_rates`: verified zero `event_id` / `instance_id` overlap across all 5 partitions and exact `0%, 25%, 50%, 75%, 100%` corruption rates.
  - `test_official_mst_distill_kd_parity`: verified `0.0` numerical diff against `MST-Distill/KD_methods/KD.py :: distillation_loss` (`T=4.0`).
  - `test_gradients_updates_capacity_and_teacher_conditions`: verified finite losses, nonzero gradients, actual parameter updates, matched `1,860`-parameter student MLPs, and teacher SNR (`> 0.85` informative vs `< 0.35` uninformative).

---

## 2. Complete Synthetic Result Matrix (`5` seeds, `N_train=160`, `N_val=240`, `N_test=400`)

### 2.1 Informative Teacher Condition (`teacher_val_acc = 0.9833`)

| Corruption $p$ | `unimodal` | `exact_pair_kd` | `event_level_kd` | `task_level_kd` | `within_class_shuffled_kd` | `label_smoothing` | `random_teacher_kd` | `oracle_val_granularity` |
|---|---|---|---|---|---|---|---|---|
| **0.00** | `0.5615±0.0560` | `0.5580±0.0337` (`-0.0035`, `3/5` neg) | `0.5600±0.0416` (`-0.0015`, `1/5` neg) | `0.5480±0.0470` (`-0.0135`, `4/5` neg) | `0.5445±0.0447` (`-0.0170`, `4/5` neg) | `0.5590±0.0538` (`-0.0025`, `2/5` neg) | `0.5550±0.0423` (`-0.0065`, `3/5` neg) | `0.5520±0.0416` (`-0.0095`, `4/5` neg) |
| **0.25** | `0.5615±0.0560` | `0.5480±0.0494` (`-0.0135`, `4/5` neg) | `0.5600±0.0416` (`-0.0015`, `1/5` neg) | `0.5480±0.0470` (`-0.0135`, `4/5` neg) | `0.5445±0.0447` (`-0.0170`, `4/5` neg) | `0.5590±0.0538` (`-0.0025`, `2/5` neg) | `0.5495±0.0469` (`-0.0120`, `3/5` neg) | `0.5570±0.0459` (`-0.0045`, `2/5` neg) |
| **0.50** | `0.5615±0.0560` | `0.5665±0.0420` (`+0.0050`, `1/5` neg) | `0.5600±0.0416` (`-0.0015`, `1/5` neg) | `0.5480±0.0470` (`-0.0135`, `4/5` neg) | `0.5445±0.0447` (`-0.0170`, `4/5` neg) | `0.5590±0.0538` (`-0.0025`, `2/5` neg) | `0.5475±0.0375` (`-0.0140`, `4/5` neg) | `0.5570±0.0459` (`-0.0045`, `2/5` neg) |
| **0.75** | `0.5615±0.0560` | `0.5435±0.0485` (`-0.0180`, `3/5` neg) | `0.5600±0.0416` (`-0.0015`, `1/5` neg) | `0.5480±0.0470` (`-0.0135`, `4/5` neg) | `0.5445±0.0447` (`-0.0170`, `4/5` neg) | `0.5590±0.0538` (`-0.0025`, `2/5` neg) | `0.5595±0.0374` (`-0.0020`, `2/5` neg) | `0.5570±0.0459` (`-0.0045`, `2/5` neg) |
| **1.00** | `0.5615±0.0560` | **`0.5180±0.0492`** (`-0.0435`, `5/5` neg) | `0.5600±0.0416` (`-0.0015`, `1/5` neg) | `0.5480±0.0470` (`-0.0135`, `4/5` neg) | `0.5445±0.0447` (`-0.0170`, `4/5` neg) | `0.5590±0.0538` (`-0.0025`, `2/5` neg) | `0.5570±0.0476` (`-0.0045`, `2/5` neg) | `0.5570±0.0459` (`-0.0045`, `2/5` neg) |

### 2.2 Uninformative Teacher Condition (`teacher_val_acc = 0.2717`)

| Corruption $p$ | `unimodal` | `exact_pair_kd` | `event_level_kd` | `task_level_kd` | `within_class_shuffled_kd` | `label_smoothing` | `oracle_val_granularity` |
|---|---|---|---|---|---|---|---|
| **0.00** | `0.5615±0.0560` | `0.5470±0.0605` (`-0.0145`, `2/5`) | `0.5565±0.0413` (`-0.0050`, `2/5`) | `0.5450±0.0372` (`-0.0165`, `3/5`) | `0.5540±0.0425` (`-0.0075`, `4/5`) | `0.5590±0.0538` (`-0.0025`, `2/5`) | `0.5395±0.0366` (`-0.0220`, `2/5`) |
| **0.50** | `0.5615±0.0560` | `0.5505±0.0390` (`-0.0110`, `3/5`) | `0.5565±0.0413` (`-0.0050`, `2/5`) | `0.5450±0.0372` (`-0.0165`, `3/5`) | `0.5540±0.0425` (`-0.0075`, `4/5`) | `0.5590±0.0538` (`-0.0025`, `2/5`) | `0.5430±0.0371` (`-0.0185`, `2/5`) |
| **1.00** | `0.5615±0.0560` | `0.5565±0.0417` (`-0.0050`, `3/5`) | `0.5565±0.0413` (`-0.0050`, `2/5`) | `0.5450±0.0372` (`-0.0165`, `3/5`) | `0.5540±0.0425` (`-0.0075`, `4/5`) | `0.5590±0.0538` (`-0.0025`, `2/5`) | `0.5455±0.0403` (`-0.0160`, `3/5`) |

---

## 3. Evidence on Supervision-Granularity Hypothesis & Controls

1. **No mean accuracy gain over `unimodal` or `label_smoothing` when all student samples already have clean class labels:** On `N_train=160` labeled student samples, a `0.9833`-accurate teacher's logit KD (`exact_pair_kd = 0.5580`, `event_level_kd = 0.5600`) does not exceed `unimodal` (`0.5615`) or `label_smoothing` (`0.5590`).
2. **Coarse event-level supervision prevents corruption-induced collapse:** Under `100%` instance-pairing corruption, `exact_pair_kd` degrades to `0.5180` (`-0.0435`, `5/5` negative transfer), whereas `event_level_kd` stays at `0.5600` (`+0.0420` above `exact_pair_kd`, `1/5` negative transfer, lower SD `0.0416` vs `0.0560` unimodal).
3. **Task-level & within-class shuffled controls do not outperform label smoothing:** `task_level_kd` (`0.5480`, `4/5` neg) and `within_class_shuffled_kd` (`0.5445`, `4/5` neg) perform slightly worse than `label_smoothing` (`0.5590`, `2/5` neg).
4. **Limitation:** Because all `160` `student_train` samples had ground-truth labels `y` and the teacher had near-ceiling (`0.9833`) confidence, teacher logits offered minimal dark-knowledge margin over `CE(s, y)`. Semi-supervised student settings (unlabeled student samples with event/task-level teacher pseudo-labels) were not tested in GT-0.

---

## 4. Actual Resource Consumption

- **GPU-hours:** `0.0` (`0` limit).
- **CPU-core-hours:** `138.19s` (`0.0384` CPUh) for full 50-cell sweep + `11.54s` (`0.0032` CPUh) for Task D tests = **`0.0416` CPUh** (`<= 4` CPUh limit).
- **Additional Persistent Storage:** `109 MB` (`gt0-refs` shallow clones) + `288 KB` (`gt0-results/gt0_results.json`) = **`~109.3 MB`** (`<= 500 MB` limit).
- **Dataset downloads / real-data / foundation-model runs:** `0`.
