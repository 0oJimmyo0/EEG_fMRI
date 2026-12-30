# A3-11C0 Report — Outcome-Blind Construction, Verification & Confirmatory Protocol Freeze

- **Stage:** `A3-11C0` (branch `codex/acmmm-audit`, starting HEAD `84c46138701b692feab2b8168775a46cf9f39dd2`, **pre-solving rules freeze commit `94ddcbf7763a3eb4e9f668be2042e4dd135421b9`**, date `2026-12-29`)
- **Status:** **`A3_11C0_COMPLETE_VERIFIED_STOP_AFTER_A3_11C0`**
- **Protocol SHA-256:** **`e1bad456625ad5e2d360bb4dce66ad6bda10753279b2cc7efc7292fdbd1a132e`** ([A3_11C0_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A3_11C0_FROZEN_PROTOCOL.json))
- **Scope:** CPU-only (`0` GPU, `0` downloads, `0` training, `0` model scoring, `0` sealed eval access).

---

## 1. Inherited Verification Gaps Closed (`A3_11C0_VERIFY_RECEIPT.json`)

- Finite metric error on historical `B5B` dev metrics: **`max_metric_err = 9.714e-16` (`≤ 1e-12`)**, gates derived from recomputed values.
- Shortcut-control metrics recomputed directly from saved logits: **`max_ctrl_err = 1.110e-16` (`≤ 1e-12`)**.
- Verified artifact SHA-256 hashes, feature ID/tensor binding, canonical OOF `row_id` (`0..19199`), and exact speaker-grouped `fold_id`.
- **`7/7` genuinely corrupted copies rejected with exact intended reason codes:** `HASH_MISMATCH`, `FEATURE_ID_MISMATCH`, `ROW_PERMUTATION`, `WRONG_FOLD_ID`, `NONFINITE_LOGITS`, `ALTERED_METRIC`, `GATE_DECISION_MISMATCH`.

---

## 2. Joint Exposure-Matched Pairing MILP (`A3_11C0_BUILD_RECEIPT.json`)

- **Stage 1 (maximize `D = sum_b XOR(A_b, B_b)`):** **`D* = 598 / 600` (`99.67%`)**, `HiGHS Status 7: Optimal` (`mip_gap = 0.0`, **`7.168 s`**).
- **Stage 2 (maximize `min_s d_s` at fixed `D=598`):** Hit `60 s` time limit (`Status 13: Time limit reached`); retained `Stage 1` solution achieving **`min_spk_D = 28` (`s16`), `max_spk_D = 30` (`19/20` speakers at ceiling `30/30`)**. No fallback needed; `0.03` threshold never relaxed.
- **Joint pairing artifact:** `paper_a-a3_11c0/joint_pairing_ab_v1.json` (`SHA-256 6c2a28e7...`).

| Schedule | Total Pres. | Unique Dir. Pairs | Per-Rec A/V | Self / `q0` Overlap | `ln(2)` Cert | Worst Nuisance (`exact`) | `≤ 3/100` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`AA`** | `19,200` | `9,600` | `[4]` | `0 / 0` | `true` | `prep 01: 2112/9600 (3/100 = 0.03000)` | **PASS** |
| **`BB`** | `19,200` | `9,600` | `[4]` | `0 / 0` | `true` | `let 01: 672/9600 (3/100 = 0.03000)` | **PASS** |
| **`AB`** | `19,200` | **`19,168`** | `[4]` | `0 / 0` | `true` | `let 01: 670/9600 (143/4800 = 0.02979)` | **PASS** |
| **`BA`** | `19,200` | **`19,168`** | `[4]` | `0 / 0` | `true` | `let 01: 670/9600 (143/4800 = 0.02979)` | **PASS** |

Exact identity confirmed: `9,600 + 16 × 598 = 19,168` unique directed pairs for `AB` / `BA`.

---

## 3. Frozen Planned Runs (`240` Unique Runs, `SHA-256 95a9b4ba...`)

- **Primary GRID replication (`200` unique runs):** `5` distinguishing levels (`k20_a0, k20_a1, k20_a2, k200, k600`) × `2` targets (`cmd_mismatch, col_mismatch`) × `2` directions (`q0_bg_q1_dist, q1_bg_q0_dist`) × `2` alphas (`0.01, 0.10`) × `5` seeds (`[42, 1027, 3407, 67, 666]`).
  - `80` primary updates (`40/120` secondary trajectory diagnostics); `3` complete blocks/spk/stream/upd (`60` blks × `16` rows = `960` rows/stream); `(1-alpha)*CE_bg + alpha*CE_dist`.
  - Exact per-block visits at update `80`: `k20 = 240` (`3×` within-update repetition recorded explicitly), `k200 = 24`, `k600 = 8`.
- **Mechanism design (`40` unique runs):** `4` schedules (`AA, BB, AB, BA`) × `2` targets × `5` seeds (`q0` bg, `q1` dist, `B600`, `alpha = 0.10`, `8` visits/block at update `80`: `4+4` alternating for `AB`/`BA`).

---

## 4. Analysis Verification & Sealed Evaluation Policy

- **Synthetic analysis suite (`all_passed = true`):** known `+0.12` effect (`p_signflip = 0.001953125`), exact null (`p_sf = 1.0`), negative reversal (`mean = -0.0834`), assignment duplication invariance (`OK`), Holm-4 monotonicity (`[0.004, 0.06, 0.06, 0.5]`).
- **Sealed evaluation policy frozen in `A3_11C0_FROZEN_PROTOCOL.json`** without accessing any sealed speakers: `1,000/1,000` bijection reconstruction + `2×2×2` natural block packing + exact `≤ 3/100` nuisance + `ln(2)` cert; exclude only physically truncated/unreadable source files via pre-check receipt.

---

## 5. Resources, Discrepancies & Stop Boundary

- **Resources:** CPU `~2.1 min` (`≤ 20` core-h cap), `0` GPU, `< 1 MiB` private storage (`≤ 2 GiB` cap), `0` downloads.
- **Discrepancies / caveats:** Stage 2 max-min solver hit `60 s` time limit (`Status 13`), but `Stage 1` (`mip_gap = 0.0`, `D* = 598/600`) already achieved `min_spk_D = 28, max_spk_D = 30` (`19/20` speakers at `30/30`).
- **Stop boundary:** **STOP after A3-11C0.** No training, evaluation access, literature review, research redesign, ICME, or Paper B.
