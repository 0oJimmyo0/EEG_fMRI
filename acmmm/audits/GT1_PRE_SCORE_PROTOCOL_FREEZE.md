# GT-1 Pre-Score Protocol Freeze — Label-Scarce Cross-Modal Transfer Under Hierarchical Pairing Uncertainty

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`87032eb9ac094f9c951283fb75e168f60be5dae1`)  
**Stage:** `GT-1` — Label-Scarce Cross-Modal Transfer Under Hierarchical Pairing Uncertainty (Synthetic Only)

---

## 1. Source Reuse & Resolution of GT-0 Discrepancies (Task A)

1. **Official KD Requirement (No Silent Fallback):** `GT-1` directly imports and executes `MST-Distill/KD_methods/KD.py :: distillation_loss` (`Gray-OREO/MST-Distill`, commit `053c9154f763e29e9ec33bb743cc6c82ca3bda9a`, MIT License, `T=4.0`). Execution fails closed if the pinned upstream file is absent. Described explicitly as generic logit KD from `MST-Distill`, not full `MST-Distill`.
2. **Frozen Generator Parameters:** Reuses `gt0_benchmark.py` hierarchical `(task, event, instance)` generator with `n_classes=4`, `d_s=8`, `d_u=4`, `d_n=8`, `d_feat=24`, `instances_per_event=4`, `prototypes=2.40`, `u_proto_s=0.90`, `u_proto_t=1.25`, `sigma_ev=0.55`, `sigma_inst=0.35`, `sigma_s_irr=1.80`, `sigma_t_irr=0.35`, `rho=0.70`, `feat_s = 0.70*z + 0.45*u_s + 0.75*nuis + eps_s`, `feat_t = 1.35*z + 0.90*u_t + 0.75*nuis + eps_t`.
3. **Uninformative-Teacher Measurement:** Uninformative teacher (`teacher_train` labels randomly permuted) is evaluated on **original unshuffled `teacher_val.y` labels** (`~0.25` chance accuracy).
4. **Fixture vs Experimental Seed Separation:** Verification tests use seeds `0, 1, 2`; experimental evaluation uses ten fresh prespecified seeds **`10..19`**.
5. **Independent Reference (`gt1_reference.py`):** Independently computes accuracy, macro-F1, paired transfer gain, SD, SE, negative-transfer count, seed wins, and verifies target construction & hidden-label isolation without importing runner aggregation helpers.

---

## 2. Label-Scarce Benchmark & Pairing Conditions (Task B)

- **Partitions (event-disjoint):** `teacher_train` (`240` events / `960` obs), `teacher_val` (`60` events / `240` obs), `student_train` (`40` events / `160` obs), `student_val` (`60` events / `240` obs), `student_test` (`100` events / `400` obs).
- **Label Budgets:**
  - **Primary (`label_scarce`):** `2` complete labeled events per class (`8` events = `32` labeled observations), `32` events = `128` unlabeled observations (ground-truth labels masked to `-1` before any learning method).
  - **Secondary Control (`full_labeled`):** All `40` events (`160` labeled observations).
- **Explicit Teacher Observation Bank & Metadata:** All teacher methods receive the exact same `teacher_bank_x_t` (`160` observations), `inst_ptr` (instance-assignment index into `teacher_bank_x_t`), and `event_ptr` (event-membership index into `teacher_bank_x_t` events).
- **Three Pairing Conditions × Corruption Rates `p in {0.00, 0.50, 1.00}`:**
  1. `within_event_mismatch`: `event_ptr` intact; `round(p * 160)` rows have `inst_ptr` shifted to another instance in the same event.
  2. `cross_event_mismatch` (**Primary at `p = 0.50`**): `event_ptr` intact; `round(p * 160)` rows have `inst_ptr` redirected to an instance in a different event (and different class when available).
  3. `corrupted_event_membership`: `round(p * 160)` rows have both `event_ptr` and `inst_ptr` redirected to a wrong event.

---

## 3. Matched Comparisons & Feasibility Gates (Tasks C & E)

- **Matched Architecture & Budget:** `MLPNet(24 -> 64 -> 4)` (`1,860` parameters), `Adam(lr=3e-3, weight_decay=1e-4)`, `80` epochs, `student_val` early stopping and hyperparameter selection (`alpha in {0.25, 0.50, 0.75}`, label smoothing `eps in {0.1, 0.2}`).
- **Nine Methods:** `labeled_only`, `labeled_only_ls`, `self_training`, `exact_pair_hard`, `exact_pair_soft`, `event_level_hard`, `event_level_soft`, `shuffled_event_teacher`, `uninformative_teacher`.
- **Feasibility Gates (Primary: `label_scarce`, `50%` `cross_event_mismatch`, `informative` teacher):**
  1. `event_level_soft` improves over the strongest validation-selected nonprivileged student baseline (`max` per-seed of `labeled_only`, `labeled_only_ls`, `self_training` selected on `student_val`) by **`>= 0.02` (`2` pp)** with **`>= 7/10` seed wins**.
  2. `event_level_soft` exceeds `exact_pair_soft` by **`>= 0.01` (`1` pp)** (and `event_level_hard` vs `exact_pair_hard` reported separately).
  3. `event_level_soft` exceeds `shuffled_event_teacher`.
  4. At least one informative teacher method produces positive mean transfer under clean correspondence (`p = 0.00`).
- **Outcome Labels:** `SUPPORTED FOR REAL-DATA QUALIFICATION`, `NEGATIVE`, or `BLOCKED/INCONCLUSIVE`.
