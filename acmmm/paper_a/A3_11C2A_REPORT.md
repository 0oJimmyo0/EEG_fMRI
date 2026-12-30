# A3-11C2A Report — Exploratory Fit-Only Competing-Interaction Acquisition Trajectories

- **Stage:** `A3-11C2A` (branch `codex/acmmm-audit`, starting HEAD `012a0d64e77665555b2b7613728b3b9bd08a0da8`, **pre-outcomes freeze commit `2aa919f127cbdeb7cf46c1ebf18e8e958416b78d`**, date `2026-12-30`)
- **Classification:** **`EXPLORATORY_FIT_ONLY`** (preserves `C0` confirmatory protocol, `C1` checkpoints, and sealed evaluation unchanged)
- **Status:** **`A3_11C2A_COMPLETE_VERIFIED_STOP_AFTER_A3_11C2A`**
- **Scope:** Fit-only `B600` (`260` uninterrupted `480`-update trajectories = `240` `α ∈ {0.10, 0.20, 0.30, 0.50}` + `20` `α = 0` controls). Zero dev/eval access, zero downloads, zero extraction.

---

## 1. Key Scientific Finding: Strong `col_mismatch` Inductive Preference (`α = 0` Control)

Under **`α = 0.0` (background-only training)**, **both** `cmd_mismatch` and `col_mismatch` models converge to the **`col_mismatch`** rule on `B600`:
- `cmd_mismatch` (`α=0.0`, `u480`): `bg = 1.0000`, **`common_dist_acc = 0.0058`** (99.42% following `col_mismatch`)
- `col_mismatch` (`α=0.0`, `u480`): `bg = 1.0000`, **`common_dist_acc = 0.9944`** (99.44% following `col_mismatch`)
- Paired same-seed `cmd` vs `col` prediction agreement (`u480`): `bg_agree = 1.0000`, **`dist_agree = 0.9980`**.

---

## 2. Target-Separated Acquisition Trajectories (Common `B600` Dist Acc)

Fixed training-background competing rule verified exact: **`max_comp_identity_err = 1.11e-16`** (`dist comp_agree == 1 − dist acc` on all `2,080` rows). `α = 0.10` parity vs saved `C1` checkpoints (`u40/u80/u120`): **`max_alpha010_c1_param_parity_diff = 0.0`**.

### `cmd_mismatch` (fights the `col_mismatch` background prior)

| `k` Level | `α` | `u80` Dist (`bg`) | `u240` Dist | `u480` Dist (`bg`) |
|---|---:|---:|---:|---:|
| `alpha0_ctrl` | `0.0` | `0.0166` (`0.9952`) | `0.0065` | `0.0058` (`1.0000`) |
| `k20_a0` | `0.1` | `0.0679` (`0.9857`) | `0.0545` | `0.0518` (`1.0000`) |
| `k20_a0` | `0.2` | `0.1062` (`0.9888`) | `0.0761` | `0.0701` (`1.0000`) |
| `k20_a0` | `0.3` | `0.1818` (`0.9881`) | `0.1278` | `0.1144` (`1.0000`) |
| `k20_a0` | `0.5` | `0.4487` (`0.9668`) | `0.3456` | `0.3232` (`1.0000`) |
| **`k200`** | `0.1` | `0.1016` (`0.9890`) | **`0.6762`** | **`0.7207`** (`1.0000`) |
| **`k200`** | `0.2` | `0.6199` (`0.9685`) | **`0.8325`** | **`0.8500`** (`1.0000`) |
| **`k200`** | `0.3` | **`0.8682`** (`0.9548`) | **`0.9304`** | **`0.9386`** (`1.0000`) |
| **`k200`** | `0.5` | **`0.9187`** (`0.9412`) | **`0.9601`** | **`0.9635`** (`1.0000`) |
| **`k600`** | `0.1` | `0.0984` (`0.9898`) | **`0.9272`** | **`0.9987`** (`1.0000`) |
| **`k600`** | `0.2` | `0.7023` (`0.9595`) | **`0.9990`** | **`1.0000`** (`1.0000`) |
| **`k600`** | `0.3` | **`0.9101`** (`0.9474`) | **`0.9998`** | **`1.0000`** (`1.0000`) |
| **`k600`** | `0.5` | **`0.9449`** (`0.9443`) | **`1.0000`** | **`1.0000`** (`1.0000`) |

### `col_mismatch` (aligned with the `col_mismatch` background prior)
- Every single `k` and `α` (`0.0..0.5`) stays at **`0.9819–0.9967`** (`u80`) → **`0.9941–1.0000`** (`u480`), `bg = 1.0000`.

### Paired Same-Seed `cmd` vs `col` Agreement (`u480`)
- `alpha0_ctrl`: `bg=1.0000`, `dist=0.9980`
- `k20_a0`: `bg=1.0000`, `dist=0.8619`
- `k200`: `bg=1.0000`, `dist=0.1343`
- `k600`: `bg=1.0000`, **`dist=0.0003`**

---

## 3. Gradient Conflict & Cancellation Ratio (`A3_11C2A_GRAD_TABLE.csv`)

- Where `cos < 0` (`k200/k600 α=0.1 u80`), `cancel_ratio` drops to **`0.549–0.551`** (strong conflict).
- Once `k600` transitions to the true target (`α=0.3/0.5 u80`), `cos` flips strongly positive (**`+0.551 / +0.801`**) and `cancel_ratio` jumps to **`0.887–0.949`**.
- `k20_a0` stays weakly aligned/conflicting throughout (`u480`: `cos=-0.019..+0.199`, `cancel=0.728..0.810`).

---

## 4. Verification, Artifacts, Resources & Stop Boundary

- **Public tables:** [A3_11C2A_TRAJ_FULL.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2A_TRAJ_FULL.csv) (`2,080` rows), [A3_11C2A_GRAD_TABLE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2A_GRAD_TABLE.csv), [A3_11C2A_PAIR_AGREE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2A_PAIR_AGREE.csv), [A3_11C2A_C1R_TARGET_CORRECTED.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C2A_C1R_TARGET_CORRECTED.csv).
- **Single-entrypoint verifier (`A3_11C2A_VERIFY_RECEIPT.json`):** **`A3_11C2A_VERIFY_PASS`**, zero production imports, **`7/7` exact intended mutations rejected**, `max_comp_err = 1.11e-16`, `summary_err = 0.0`, `C1 α=0.10` parity **`0.0`**.
- **Resources:** `417.53 s` (`6.96 min`) A6000 (`≤ 5` GPU-h cap), `~1.1 MiB` private (`≤ 5 GiB` cap), `0` downloads.
- **Discrepancies / blockers:** None.
- **Stop boundary:** **STOP after A3-11C2A.** No research redesign, publication verdict, literature review, ICME, Paper B, or sealed evaluation.
