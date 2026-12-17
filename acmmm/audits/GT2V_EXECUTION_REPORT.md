# GT-2-V Execution Report — Implementation Fidelity & Transfer Observability Audit

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`)  
**Recommendation (`D-085`):** **`CLOSE CURRENT FORMULATION`** (preserves `D-084` `NEGATIVE`; `mosi_raw['valid']` not rescored; `mosi_raw['test']` remains sealed).

---

## 1. Task A — 9-Item Source-First Fidelity Audit

| # | Audit Item | Classification | Evidence |
|---|---|---|---|
| 1 | Frozen `wd=1e-4` vs actual `wd=1e-2` | **PROTOCOL DEVIATION** | `GT2_PRE_SCORE_PROTOCOL_FREEZE.md` & `gt2_mosi_data.py` specified `1e-4`; `gt2_runner.py` used `1e-2` across all 12 student methods. |
| 2 | Hard aux loss (unlabeled only) vs soft aux loss (all obs) | **CONFIRMED DEFECT** | `gt2_runner.py::_train_student_hard_unlab` used `~inst_labeled_mask` (`80%`); `_train_student_soft_kd` used `x_tr` (`100%`). |
| 3 | Empty `conf_unlab` silent fallback in `self_training` | **CONFIRMED DEFECT** | `_train_student_hard_unlab` fell back to `x_tr`/`pseudo_all` when `np.any(unlab_mask)` was `False`, though `empty_conf_counts = 0/5` in `wd=1e-2`. |
| 4 | Official loader parity, padding, word alignment, text-derived audio support | **DESIGN LIMITATION** | Matches `MultiBench` `drop_entry` / `_get_class` (`>0 -> 1, <=0 -> 0`) / `-inf -> 0`, but derives audio validity from `text != 0` and omits string `raw_id` on `MOSISplit`. |
| 5 | Segment vs instance weighting in losses | **DESIGN LIMITATION** | Instance-level CE/KD weights segments proportionally to word length (`1..50`), whereas `supervised_event_agg` weights segments equally. |
| 6 | Labeled-segment budgets & label accounting | **PASS** | `20.19%` (`64/317` segs) labeled, `79.81%` (`253/317`) masked to `-1`; strict teacher/student/val separation. |
| 7 | Video & speaker disjointness | **PASS** | `0` overlapping `video_id`s across `teacher_train` (`27`), `student_train` (`15`), `dev_val` (`10`), `valid` (`9`). |
| 8 | Actual corruption rates & singleton segment (`seg_len=1`) | **PASS** | `1/317` singleton segment yields `0.9997` (`3855/3856`) in `within_segment` `p=1.0`; `cross_segment` `0.5000/1.0000` (`seg_corr=0`); `corrupted_seg` `0.5000/1.0000`. |
| 9 | Gate replay coverage | **INSUFFICIENT VERIFICATION** | `independent_replay_gt2` replayed `valid_bacc`/`valid_f1` (`0.000e+00`) but did not replay Gate 1–4 diffs or win counts. |

---

## 2. Task B — Controlled Repairs & Extended Gate Replay

- Implemented in [gt2v_repair.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/qa/gt2v_repair.py) and verified in [test_gt2v.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/tests/test_gt2v.py) (`3/3` pass, `4.949s`):
  - Restored `weight_decay = 1e-4`, matched `~lab_mask` across hard and soft auxiliary losses, disabled auxiliary loss when `aux_mask` is empty (verified exact parameter equality to `train_student_ce_repaired`), enforced label-isolation `ValueError` checks, and replayed all 4 historical GT-2 gates (`max_diff < 1e-12`).

---

## 3. Task C — Development-Only Transfer Observability (`dev_diag`, `139` segs / `5` videos)

Internal video-disjoint splits from `mosi_raw['train']`: `teacher_train` (`27` vids, `704` segs), `student_train` (`15` vids, `317` segs), `dev_sel` (`5` vids, `123` segs), `dev_diag` (`5` vids, `139` segs).

| Readout | Teacher (`text`) `dev_diag` | Student (`audio` 100%) `dev_diag` |
|---|---|---|
| `inst_lr` | `inst_bacc=0.5413`, `seg_bacc=0.6331` (`err0=0.640, err1=0.094`) | `inst_bacc=0.4934`, `seg_bacc=0.4211` (`err0=0.686, err1=0.472`) |
| `inst_mlp` | `inst_bacc=0.5468`, `seg_bacc=0.6738` (`err0=0.558, err1=0.094`) | `inst_bacc=0.4802`, `seg_bacc=0.4924` (`err0=0.430, err1=0.585`) |
| `seg_lr` | `seg_bacc=0.7014` (`err0=0.465, err1=0.132`) | `seg_bacc=0.3767` (`err0=0.907, err1=0.340`) |
| `seg_mlp` | `seg_bacc=0.6803` (`err0=0.488, err1=0.151`) | **`seg_bacc=0.5759`** (`err0=0.395, err1=0.453`) |

- **Unlabeled `student_train` (`80%` pool, `5` seeds) Teacher Pseudo-Label Reliability (post-training):** `inst_acc = 0.5444` (`inst_bacc = 0.5381`), `seg_acc = 0.7315` (`seg_bacc = 0.7158`); `conf_correct = 0.6037` vs `conf_wrong = 0.5773` (`acc_conf_ge_065 = 0.6611`, `acc_conf_ge_080 = 0.7867`).
- **Teacher–Student Segment Agreement (`dev_diag` MLP):** `0.4029`.
- **Empty Confidence Mask Frequency (`wd=1e-2`, `5` seeds):** `0/5` at `tau=0.55` and `0/5` at `tau=0.65`.

---

## 4. Task D — Minimal Corrected Transfer Comparison (`dev_diag`, `20%` budget, `5` seeds)

| Method (`wd=1e-4`, matched `~lab_mask`) | `p = 0.00` Clean (`bAcc` / `F1`) | `p = 0.50` `cross_segment` (`bAcc` / `F1`) |
|---|---|---|
| `strongest_student` (`self_training`) | **`0.5168±0.0940`** / `0.4896` | **`0.5168±0.0940`** / `0.4896` |
| `student_event_pseudo` | `0.5151±0.0770` / `0.4452` | `0.5151±0.0770` / `0.4452` |
| `labeled_only_ls` / `labeled_only` | `0.5133±0.1166` / `0.5098±0.1109` | `0.5133±0.1166` / `0.5098±0.1109` |
| `exact_pair_soft` | `0.5108±0.1232` / `0.4894` | `0.5028±0.1279` / `0.4821` |
| `event_level_soft` | `0.5053±0.1300` / `0.4788` | `0.5053±0.1300` / `0.4788` |
| `event_level_hard` | `0.4988±0.1055` / `0.4197` | `0.4988±0.1055` / `0.4197` |
| `shuffled_event_teacher` | `0.4890±0.1363` / `0.4594` | `0.4890±0.1363` / `0.4594` |
| `seg_pooled_event_soft` (diagnostic) | `0.4900±0.0881` / `0.4393` | `0.4900±0.0881` / `0.4393` |

- **Reference Gate Diffs (`p = 0.50`):** `g1_vs_student = -0.0115 ± 0.0246` SE (`3/5` wins), `g2_vs_exact = +0.0025 ± 0.0027` SE (`3/5` wins), `g3_vs_shuffled = +0.0163 ± 0.0098` SE (`3/5` wins).

---

## 5. Conclusion, Limitations & Resources

- **Conclusion:** Confirmed defects (`gt2_runner.py` mask mismatch & fallback) did **not** mask a positive cross-modal transfer effect. Even after full repair, weak word-level teacher SNR (`0.5381` `inst_bacc`), class-0 teacher error (`0.5581`), and low cross-modal agreement (`0.4029`) prevent cross-modal KD from beating student-only baselines (`strongest_student = 0.5168`). **Recommendation: `CLOSE CURRENT FORMULATION`.**
- **Resources:** `0.0` GPUh; `183.16s` (`0.0509` CPUh) + `4.95s` tests = **`0.0522` CPUh** (`<= 2` CPUh); `152 KB` storage (`gt2v-results/gt2v_results.json` `<= 200 MB`); `0` downloads, `0` checkpoints, `mosi_raw['test']` sealed.
