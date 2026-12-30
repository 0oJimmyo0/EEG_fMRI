# A3-11C1-R Report — Independent 680-Checkpoint Verification & Fit-Only Acquisition Audit

- **Stage:** `A3-11C1-R` (branch `codex/acmmm-audit`, starting HEAD `f3865a34a8b6ee29d38fefff35423195b51655c2`, **pre-diagnostics freeze commit `37c34937d169cbd60f85970258a30c9a6096f5d4`**, date `2026-12-30`)
- **Status:** **`A3_11C1_R_COMPLETE_VERIFIED_STOP_AFTER_A3_11C1_R`**
- **Scope:** Existing fit data and `680` saved checkpoints (`200×3 + 40×2`) ONLY. Zero training, zero optimizer steps, zero dev/eval access, zero downloads, zero historical overwrites. `C0` confirmatory protocol preserved unchanged (`SHA-256 e1bad456...`).

---

## 1. Errata & Omissions Documented

1. **Mechanism `u120` omission:** `A3-11C1` saved mechanism checkpoints at `u40` and `u80` only (no `u120`). `A3-11C1-R` audits `u40`/`u80` without extending training.
2. **Original one-matching mechanism diagnostic erratum:** `A3-11C1` `eval_blocks` evaluated mechanism checkpoints on a single matching (`st_A` for `AA/AB`, `st_B` for `BB/BA`). `A3-11C1-R` preserves the original receipt and evaluates **every mechanism checkpoint on BOTH `A` and `B`, equal-mixture `A/B`, and actual exposure-weighted support**.
3. **Preprocessing persisted privately:** Independently reconstructed `B600` raw `PCA128` + video standardization (`paper_a-a3_11c1_r/b600_preprocessing_private.npz`, SHA-256 `7035fef7...`).

---

## 2. Fit-Only Acquisition Summary at Primary `u80` (`A3_11C1_R_AUDIT_RECEIPT.json`)

Full per-run tables emitted to [A3_11C1_R_PRIMARY_TABLE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C1_R_PRIMARY_TABLE.csv) (`600` rows), [A3_11C1_R_MECHANISM_TABLE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C1_R_MECHANISM_TABLE.csv) (`80` rows), and [A3_11C1_R_GRAD_TABLE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C1_R_GRAD_TABLE.csv) (`680` rows).

### Primary Factorial (`u80` mean across targets, directions, and 5 seeds)

| Condition | `bg` Acc | `bg` Comp. Agree | `sel` Dist Acc | `unsel` Dist Acc | `sel − unsel` Gap |
|---|---:|---:|---:|---:|---:|
| `k20_a0` (`α=0.01`) | `0.9955` | `0.9955` | `0.5186` | `0.5008` | `+0.0178` |
| `k20_a1` (`α=0.01`) | `0.9952` | `0.9952` | `0.5228` | `0.5005` | `+0.0223` |
| `k20_a2` (`α=0.01`) | `0.9955` | `0.9955` | `0.5197` | `0.5003` | `+0.0194` |
| `k200` (`α=0.01`) | `0.9955` | `0.9955` | `0.5020` | `0.5003` | `+0.0017` |
| `k600` (`α=0.01`) | `0.9955` | `0.9955` | `0.5008` | `—` | `—` |
| **`k20_a0` (`α=0.10`)** | `0.9908` | `0.9908` | **`0.9564`** | `0.5115` | **`+0.4449`** |
| **`k20_a1` (`α=0.10`)** | `0.9905` | `0.9905` | **`0.9528`** | `0.5096` | **`+0.4432`** |
| **`k20_a2` (`α=0.10`)** | `0.9912` | `0.9912` | **`0.9552`** | `0.5097` | **`+0.4454`** |
| **`k200` (`α=0.10`)** | `0.9926` | `0.9926` | `0.5729` | **`0.5309`** | `+0.0420` |
| **`k600` (`α=0.10`)** | `0.9931` | `0.9931` | `0.5437` | `—` | `—` |

### Mechanism Arms (`u80`, `α=0.10`, evaluated on BOTH `A` and `B`)

| Schedule | `bg` Acc | `A` Acc | `B` Acc | Equal `A/B` Acc | Exposure-Wt Acc |
|---|---:|---:|---:|---:|---:|
| `AA` | `0.9937` | `0.5464` | `0.5452` | `0.5458` | `0.5464` |
| `BB` | `0.9938` | `0.5463` | `0.5469` | `0.5466` | `0.5469` |
| `AB` | `0.9936` | `0.5461` | `0.5461` | `0.5461` | `0.5461` |
| `BA` | `0.9937` | `0.5463` | `0.5461` | `0.5462` | `0.5462` |

---

## 3. Frozen-Checkpoint Full-Stream Gradient Diagnostics (`u80`, no updates)

| Group | `mean ||g_bg||` | `mean ||g_dist||` | `mean cos(g_bg, g_dist)` | `mean α||g_dist|| / ((1−α)||g_bg||)` |
|---|---:|---:|---:|---:|
| `k20_a0` | `0.0990` | `1.5658` | `-0.1101` | `0.3870` |
| `k200` | `0.1302` | `1.8931` | `-0.1810` | `0.4228` |
| `k600` | `0.1307` | `1.8949` | `-0.0956` | `0.4163` |
| `AA` | `0.1877` | `1.3384` | `-0.1250` | `0.5483` |
| `BB` | `0.1876` | `1.3373` | `-0.1197` | `0.5482` |
| `AB` | `0.1876` | `1.3359` | `-0.1196` | `0.5465` |
| `BA` | `0.1878` | `1.3380` | `-0.1171` | `0.5478` |

Finite-difference gradient check (`head.weight[0,0]`): **`abs_err = 1.01e-5`** (float32 centered FD).

---

## 4. Independent Verification, Resources & Stop Boundary

- **Audit parity:** All **`680/680`** checkpoints verified finite, hash-bound, **`max_bg_acc_err_vs_c1_stored = 0.0`**.
- **Single-entrypoint verifier (`A3_11C1_R_VERIFY_RECEIPT.json`):** **`A3_11C1_R_VERIFY_PASS`**, zero production imports, **`10/10` exact intended mutation matches** (`CONDITION_SWAP`, `CKPT_TENSOR_CORRUPT`, `WRONG_ALPHA`, `WRONG_ENDPOINT`, `LABEL_MISMATCH`, `ROW_MASK_INVALID`, `SCHEDULE_VISIT_INVALID`, `MATCHING_ALTERNATION_INVALID`, `DIST_METRIC_MISMATCH`, `INCOMPLETE_AB_BA_EVAL`).
- **Resources:** `32.86 s` A6000 (`≤ 2` GPU-h cap), `3.8 MiB` private storage (`≤ 3 GiB` cap), `0` downloads.
- **Discrepancies / blockers:** Initial FD check index typo (`-66` vs `head.weight[0,0]`) diagnosed and fixed before closeout (`fd_err = 1.01e-5`). No causal claims made from frozen-checkpoint gradients.
- **Stop boundary:** **STOP after A3-11C1-R.** No redesign, literature review, dev/eval access, ICME, or Paper B.
