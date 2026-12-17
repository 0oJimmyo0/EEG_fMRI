# GT-2 Pre-Score Protocol Freeze — Real-Data Qualification on CMU-MOSI

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`5b44e82f23de6c4d6602db633403e966eeb56d5d`)  
**Stage:** `GT-2` — Real-Data Qualification of Hierarchical Cross-Modal Transfer (CPU Only)

---

## 1. Official Source Reuse & Dataset Preflight (Task A)

- **Official Dataset:** `MultiBench` processed CMU-MOSI (`mosi_raw.pkl`, `357,186,706` bytes = `340.6 MiB`, SHA-256 `5b8a29b2a603ce37611117d088570369c35246f843dade8865ff59cc5ee6f338`, downloaded from `pliang279/MultiBench` Google Drive `1szKIqO0t3Be_W91xvf6aYmsVVUa7wDHU`). Direct `CMU-MultimodalSDK` HTTP/HTTPS endpoints at `immortal.multicomp.cs.cmu.edu` were unreachable (`HTTP_FAIL`/`HTTPS_FAIL`).
- **Official Loader & Convention Reuse:**
  - `pliang279/MultiBench` (`49f9be22...`, MIT): `datasets/affect/get_data.py :: drop_entry`, `audio[audio == -np.inf] = 0.0`, and `_get_class` binary sentiment convention (`y = 1` if `label > 0`, `y = 0` if `label <= 0`, explicitly grouping neutral `0.0` with non-positive `0`).
  - `Gray-OREO/MST-Distill` (`053c9154...`, MIT): `KD_methods/KD.py :: distillation_loss` (`T = 4.0`, mandatory, no fallback).
  - `MeganTj/multimodal_alignment` (`f71239e7...`): `get_norm_stats` / `norm_with_stats` train-only feature standardization.

---

## 2. Frozen Partitions, Labels & Positive Controls (Tasks B & C)

- **Official Test Split Sealed:** `mosi_raw['test']` (`31` videos) is **never** opened or accessed.
- **Held-Out Qualification Split:** Official `mosi_raw['valid']` (`9` videos, `214` opinion segments).
- **Video-Disjoint Development Splits from `mosi_raw['train']` (`52` videos, `1,283` segments):** Sorted video IDs assigned deterministically by modulo-10 (`i % 10 in {0..4}` -> `teacher_train` `26` videos; `i % 10 in {5..7}` -> `student_train` `16` videos; `i % 10 in {8, 9}` -> `dev_val` `10` videos). Zero video/speaker overlap across `teacher_train`, `student_train`, `dev_val`, and `valid`.
- **Temporal Instances & Segment Aggregation:** Valid word-aligned steps `{t in 0..49 : |text[s,t]|_1 > 0}`. Teacher features: `300-D` GloVe; Student features: `74-D` COVAREP. All evaluation metrics (balanced accuracy, macro-F1) are aggregated and scored **at the opinion-segment level** (mean of instance probabilities/logits per segment).
- **Label Scarcity (`20%` / `80%`):** `5` prespecified label-selection seeds (`0, 1, 2, 3, 4`) selecting `20%` of `student_train` segments as labeled (stratified by class) and masking the remaining `80%` to `-1`. Plus a `100%` (`full_labeled`) control.
- **Task C Positive-Control Gate (Required before Task D/E):** On `valid` (without `valid` influencing training), Teacher (`text`) balanced accuracy must exceed `0.50` by `>= 0.15` (`>= 0.65`) and Student (`audio`) balanced accuracy must exceed `0.50` by `>= 0.05` (`>= 0.55`).

---

## 3. Perturbations, 12 Matched Methods & Progression Gate (Tasks D, E, F)

- **Class-Agnostic Perturbations (`p in {0.00, 0.50, 1.00}`):** `within_segment_mismatch`, `cross_segment_mismatch` (**Primary at `p = 0.50`**), `corrupted_segment_membership`, generated without sentiment labels.
- **12 Matched Student Methods (`MLP(74 -> 64 -> 2)`, `4,930` params, `Adam(lr=1e-3, wd=1e-4)`, `60` epochs, `dev_val` selection):**
  `labeled_only`, `labeled_only_ls`, `self_training`, `student_event_pseudo`, `student_event_consistency`, `supervised_event_agg`, `exact_pair_hard`, `exact_pair_soft`, `event_level_hard`, `event_level_soft`, `deterministic_pair_repair`, `shuffled_event_teacher`.
- **Task F Progression Gate (Primary: `20%` labeled, `50%` `cross_segment_mismatch`, `valid` segment balanced accuracy):**
  1. `event_level_soft` exceeds strongest `dev_val`-selected nonprivileged student baseline (`labeled_only`, `labeled_only_ls`, `self_training`, `student_event_pseudo`, `student_event_consistency`, `supervised_event_agg`) by **`>= 0.02`** (`2` pp) with **`>= 4/5` seed wins**.
  2. `event_level_soft` exceeds `exact_pair_soft` by **`>= 0.01`** (`1` pp).
  3. `event_level_soft` exceeds `shuffled_event_teacher`.
  4. At least one informative teacher method improves over the strongest student baseline under clean correspondence (`p = 0.00`).
