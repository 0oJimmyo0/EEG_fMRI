# GT-2 Execution Report — Real-Data Qualification of Hierarchical Cross-Modal Transfer (`CMU-MOSI`)

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`)  
**Decision (`D-084`):** **`NEGATIVE`** (Gates 1 & 2 failed on `CMU-MOSI` `valid` qualification; `test` split remained sealed; independent replay passed with `max_diff = 0.000e+00`).

---

## 1. Task C Positive Controls (`valid`, `214` segments across `9` videos)

Video-disjoint splits from `mosi_raw['train']`: `teacher_train` (`27` videos, `704` segs, `7,932` instances), `student_train` (`15` videos, `317` segs, `3,856` instances), `dev_val` (`10` videos, `262` segs, `3,189` instances), `valid` (`9` videos, `214` segs, `2,373` instances). `mosi_raw['test']` remained **sealed**.

| Control | Split | Balanced Acc (`bAcc`) | Macro-F1 | Gate |
|---|---|---|---|---|
| `teacher_lr` (`text` `300-D`) | `valid` | **`0.7016`** | `0.7048` | `>= 0.65` (**PASS**) |
| `teacher_mlp` (`text` `300-D`) | `dev_val` / `valid` | `0.6956` / **`0.6908`** | `0.6678` / `0.6936` | `>= 0.65` (**PASS**) |
| `student_inst_lr` (`audio` `74-D`) | `valid` | **`0.5833`** | `0.5654` | `>= 0.55` (**PASS**) |
| `student_inst_mlp` (`audio` `74-D`) | `valid` | `0.5094` | `0.5082` | — |
| `student_seg_lr` (pooled `audio`) | `valid` | `0.5300` | `0.5037` | — |
| `label_shuffled` (`text`) | `valid` | `0.5429` | `0.5344` | — |
| `identity_len` (segment length) | `valid` | `0.5023` | `0.4527` | — |

---

## 2. Task F Progression Gate Outcome (`scarce_20`, `50%` `cross_segment_mismatch`, `5` seeds `0..4`)

| Gate | Comparison (`valid` segment `bAcc`) | Result | Threshold | Status |
|---|---|---|---|---|
| **Gate 1** | `event_level_soft` (`0.5301`) vs strongest `dev_val`-selected nonprivileged student baseline | **`+0.0055 ± 0.0110` SE** (`3/5` wins, `2/5` neg) | `>= +0.0200`, `>= 4/5` wins | **FAIL** |
| **Gate 2** | `event_level_soft` (`0.5301`) vs `exact_pair_soft` (`0.5353`) | **`-0.0052 ± 0.0039` SE** (`1/5` wins, `4/5` neg) | `>= +0.0100` | **FAIL** |
| **Gate 3** | `event_level_soft` (`0.5301`) vs `shuffled_event_teacher` (`0.5203`) | **`+0.0098 ± 0.0066` SE** (`4/5` wins) | `> 0.0000` | **PASS** |
| **Gate 4** | Clean (`p = 0.00`) informative teacher vs strongest student | `exact_pair_soft +0.0076`, `event_level_soft +0.0055`, `exact_pair_hard -0.0179`, `event_level_hard -0.0106` | `>= 1` method `> 0` | **PASS** |

---

## 3. Complete Real-Data Comparison Matrix (`valid` segment `bAcc`, `5` seeds `0..4`)

### 3.1 Primary Budget (`scarce_20`: `20%` labeled / `80%` unlabeled)

| Method | `within_seg` `p=0.50` | `cross_seg` `p=0.00` | **`cross_seg` `p=0.50` (Primary)** | `cross_seg` `p=1.00` | `corrupt_seg` `p=1.00` |
|---|---|---|---|---|---|
| `labeled_only` | `0.5299±0.0413` | `0.5299±0.0413` | `0.5299±0.0413` (`f1=0.5166`) | `0.5299±0.0413` | `0.5299±0.0413` |
| `labeled_only_ls` | `0.5128±0.0327` | `0.5128±0.0327` | `0.5128±0.0327` (`-0.0171`) | `0.5128±0.0327` | `0.5128±0.0327` |
| `self_training` | `0.5258±0.0229` | `0.5258±0.0229` | `0.5258±0.0229` (`-0.0041`) | `0.5258±0.0229` | `0.5258±0.0229` |
| `student_event_pseudo` | `0.5397±0.0246` | `0.5397±0.0246` | `0.5397±0.0246` (`+0.0098`) | `0.5397±0.0246` | `0.5066±0.0233` |
| `student_event_consistency` | `0.5230±0.0411` | `0.5230±0.0411` | `0.5230±0.0411` (`-0.0069`) | `0.5230±0.0411` | `0.5271±0.0410` |
| **`supervised_event_agg`** | **`0.5499±0.0162`** | **`0.5499±0.0162`** | **`0.5499±0.0162`** (`+0.0200`, `1/5` neg) | **`0.5499±0.0162`** | **`0.5499±0.0162`** |
| `exact_pair_hard` | `0.5067±0.0172` | `0.5067±0.0168` | `0.5076±0.0132` (`-0.0223`) | `0.5117±0.0166` | `0.5284±0.0304` |
| `exact_pair_soft` | `0.5299±0.0284` | `0.5322±0.0336` | `0.5353±0.0322` (`+0.0054`) | `0.5366±0.0349` | `0.5269±0.0351` |
| `event_level_hard` | `0.5140±0.0433` | `0.5140±0.0433` | `0.5140±0.0433` (`-0.0159`) | `0.5140±0.0433` | `0.5303±0.0298` |
| `event_level_soft` | `0.5301±0.0284` | `0.5301±0.0284` | `0.5301±0.0284` (`+0.0002`) | `0.5301±0.0284` | `0.5255±0.0286` |
| `deterministic_pair_repair` | `0.5299±0.0284` | `0.5322±0.0336` | `0.5229±0.0252` (`-0.0070`) | `0.5301±0.0284` | `0.5269±0.0351` |
| `shuffled_event_teacher` | `0.5203±0.0257` | `0.5203±0.0257` | `0.5203±0.0257` (`-0.0096`) | `0.5203±0.0257` | `0.5147±0.0203` |

### 3.2 `full_100` Control (`cross_segment_mismatch`)

- `labeled_only = 0.5501±0.0302` (`p=0.00..1.00`); `exact_pair_soft`: `0.5521` (`p=0.00`) -> `0.5366` (`p=0.50`) -> `0.5312` (`p=1.00`); `event_level_soft`: `0.5444` (`-0.0057`); `deterministic_pair_repair`: `0.5521` (`p=0.00`) -> `0.5436` (`p=0.50`) -> `0.5444` (`p=1.00`).

---

## 4. Key Findings, Limitations & Resource Consumption

1. **Student-only segment aggregation outperformed all teacher transfer methods:** `supervised_event_agg` (`0.5499±0.0162`, `+0.0200`) and `student_event_pseudo` (`0.5397±0.0246`, `+0.0098`) exceeded `event_level_soft` (`0.5301`), `exact_pair_soft` (`0.5353`), and `deterministic_pair_repair` (`0.5229`).
2. **Real-data modality & teacher-SNR gap:** Unlike GT-1's synthetic teacher (`0.9838` acc), the CMU-MOSI text teacher achieved `0.6908` `bAcc` on `valid`, so hard teacher pseudo-labels (`0.5076`–`0.5140`) injected ~30% label noise and caused negative transfer, while soft KD provided negligible gain over `labeled_only` (`+0.0002` to `+0.0054`).
3. **Verification & Replay:** `test_gt2.py` (`3/3` pass); independent replay `independent_replay_gt2` passed with `max_diff = 0.000e+00`.
4. **Resources:** `0.0` GPUh (`0` limit); `2053.40s` (`0.5704` CPUh) + `1.32s` tests = **`0.571` CPUh** (`<= 4` CPUh); `357,186,706` B (`341M`) transfer (`<= 1 GB`); `428.3M` persistent storage (`426M` `gt2-mosi` + `2.3M` `gt2-results` `<= 2 GB`); `0` checkpoints, `0` raw media downloads, `mosi_raw['test']` sealed.
