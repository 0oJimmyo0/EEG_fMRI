# A3-11C2B Report — Exploratory Development Transfer & Common-Support `E` Verification

- **Stage:** `A3-11C2B` (branch `codex/acmmm-audit`, starting HEAD `6d7efd56b616cf5c7160c9018d22c79614a73be8`, **pre-outcomes freeze commit `ba9bbb3b95cc58b88a5f5cb3a853f386834ba19d`**, date `2026-12-30`)
- **Classification:** **`EXPLORATORY_DEV_TRANSFER`** (preserves `C0` confirmatory protocol, historical artifacts, and sealed evaluation untouched)
- **Status:** **`A3_11C2B_COMPLETE_VERIFIED_STOP_AFTER_A3_11C2B`**
- **Scope:** `140` uninterrupted `480`-update runs (`120` `α ∈ {0.10, 0.50}` + `20` `α=0` controls, `1,120` snapshots) on `B600` fit + unchanged 3-speaker dev (`s13, s18, s28`). **Zero sealed evaluation access, zero downloads, zero extraction.**

---

## 1. Exact Reproduction Parity Checks

- **`C1` `α=0.10` parameter parity (`u40/u80/u120`):** **`max_c1_alpha010_param_parity_diff = 0.0`** (bit-exact).
- **`C2A` trajectory metric parity (`1,120` snapshots):** **`max_c2a_metric_parity_diff = 0.0`** (bit-exact).

---

## 2. Common-Support `E = B600 \ B200` (`400` Blocks) — `cmd_mismatch` at `u480`

`E` verified strictly disjoint from all `k20_a0` and `k200` distinguishing supervision (`trained` for `k600`).

| `α` | `k20_a0` `E` Acc | `k200` `E` Acc | `k600` `E` Acc (trained) | `k200 − k20` | Required Analytical Bound | Result |
|---|---:|---:|---:|---:|---:|---|
| `0.10` | `0.0189` | **`0.5810`** | `0.9985` | **`+56.21 pp`** | `≥ +55.33 pp` | **PASS** |
| `0.50` | `0.3034` | **`0.9453`** | `1.0000` | **`+64.19 pp`** | `≥ +51.04 pp` | **PASS** |

---

## 3. Unseen 3-Speaker Development Transfer (Target-Separated, Descriptive Only)

Full tables: [A3_11C2B_DEV_TRAJ.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2B_DEV_TRAJ.csv), [A3_11C2B_E_COMMON.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2B_E_COMMON.csv), [A3_11C2B_DEV_PER_SPEAKER_U480.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2B_DEV_PER_SPEAKER_U480.csv).

### `cmd_mismatch` Distinguishing Support (speaker-macro, 5 seeds × 2 directions)

| `k` Level | `α` | `u80` Acc (`AUROC`, `U`) | `u480` Acc (`AUROC`, `U`) | `u480` `bg` Acc | `u480` `s13 / s18 / s28` Acc |
|---|---:|---:|---:|---:|---:|
| `alpha0_ctrl` | `0.0` | `0.1236` (`0.0647`, `-3.617`) | `0.1191` (`0.0635`, `-7.125`) | `0.8785` | `0.0260 / 0.1323 / 0.1990` |
| `k20_a0` | `0.1` | `0.1580` (`0.0966`, `-2.592`) | `0.1618` (`0.1057`, `-6.770`) | `0.8608` | `0.0604 / 0.1437 / 0.2813` |
| `k20_a0` | `0.5` | `0.4347` (`0.4416`, `-0.787`) | `0.3566` (`0.3202`, `-3.214`) | `0.8542` | `0.2760 / 0.2865 / 0.5073` |
| **`k200`** | `0.1` | `0.1903` (`0.1463`, `-1.092`) | **`0.5847`** (`0.6111`, `-1.601`) | `0.8080` | `0.4885 / 0.5927 / 0.6729` |
| **`k200`** | `0.5` | **`0.7937`** (`0.8767`, **`+0.190`**) | **`0.7733`** (`0.8586`, `-0.402`) | `0.7833` | `0.7354 / 0.7812 / 0.8031` |
| **`k600`** | `0.1` | `0.1983` (`0.1513`, `-0.987`) | **`0.7639`** (`0.8445`, `-0.512`) | `0.7965` | `0.7052 / 0.7667 / 0.8198` |
| **`k600`** | `0.5` | **`0.8174`** (`0.9016`, **`+0.270`**) | **`0.8014`** (`0.8824`, `-0.311`) | `0.7983` | `0.7562 / 0.8052 / 0.8427` |

### `col_mismatch` Distinguishing Support
- Remains **`0.8764–0.8858`** (`AUROC 0.9337–0.9418`, `u80 U = +0.307..+0.350`, `u480 bg = 0.8802–0.8837`) across every `k` and `α`.

---

## 4. Verification, Resources & Stop Boundary

- **Single-entrypoint verifier (`A3_11C2B_VERIFY_RECEIPT.json`):** **`A3_11C2B_VERIFY_PASS`**, zero production imports, **`9/9` exact intended mutation matches** (`VALID_BINARY_LABEL_FLIP`, `WRONG_DIRECTION`, `CKPT_SUBSTITUTION`, `WRONG_ALPHA`, `ROW_MAPPING_INVALID`, `SCHEDULE_CORRUPT`, `E_CONTAMINATION`, `LOGIT_CORRUPT`, `TABLE_METRIC_ALTERED`), `sample_acc_err = 1.11e-16`, `summary_err = 0.0`.
- **Resources:** `227.13 s` (`3.79 min`) A6000 (`≤ 4` GPU-h cap), `67 MiB` private (`≤ 5 GiB` cap), `0` downloads.
- **Discrepancies / blockers:** None.
- **Stop boundary:** **STOP after A3-11C2B.** No confirmatory claims, redesign, literature review, ICME, Paper B, or sealed evaluation access.
