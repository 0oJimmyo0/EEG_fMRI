# A3-11C1 Report — Independent Construction Verification & Fit-Only Confirmatory Training

- **Stage:** `A3-11C1` (branch `codex/acmmm-audit`, starting HEAD `c6203b1bdd6caabded052f8912922be79c9ed20b`, **pre-training milestone push `a43f82f1ceed2624f82a0de9d36f8803dd725f28`**, date `2026-12-30`)
- **Status:** **`A3_11C1_COMPLETE_VERIFIED_STOP_AFTER_A3_11C1`**
- **Protocol SHA-256:** `e1bad456625ad5e2d360bb4dce66ad6bda10753279b2cc7efc7292fdbd1a132e` (`A3_11C0_FROZEN_PROTOCOL.json`)
- **Scope:** Fit-only training of all `200` primary + `40` mechanism = **`240` confirmatory runs** (`680` checkpoints). **Zero development scoring, zero sealed evaluation access, zero downloads, zero extraction.**

---

## 1. Pre-Training Independent Reconstruction & Preflight (`A3_11C1_PREFLIGHT_RECEIPT.json`)

- **Status:** **`A3_11C1_PREFLIGHT_PASS`** (pushed at `a43f82f` **before** submitting training).
- **Analytical optimality proof (no MILP rerun needed):** Every speaker has `30` blocks with exact `15 M0 + 15 M1` in both `A` and `B`, so `D_s = 15 + 15 - 2·sum_{b∈s}(A_b·B_b)` is strictly even for all `20` speakers. Since `D = 600` is infeasible and Stage 1 attained `D* = 598` (`mip_gap = 0.0`), `min_s D_s ≤ 28`. Attaining `min_s D_s = 28` (`19` speakers at `30`, `s16` at `28`) proves **`min_s D_s = 28` is analytically optimal**.
- **Schedules reconstructed from raw `alignments.zip` + `v2 B600` + `A/B`:**
  - `AA` / `BB`: `9,600` unique directed pairs, multiplicity `{2: 9600}`, exact `3/100` (`PASS`).
  - `AB` / `BA`: **`19,168`** unique directed pairs, multiplicity `{1: 19136, 2: 32}`, exact `143/4800` (`PASS`).
  - Exact `240`-condition Cartesian product verified field-by-field.
  - Visits at `u80`: `k20 = 240` (`3×` within-update repetition), `k200 = 24`, `k600 = 8`; mechanism `AB`/`BA` exact `4+4` per-block successive-visit alternation across all `5` seeds.
  - Schedule archive SHA-256: `5d9673d5a0fd36989a19d3433df9538245814da208d505534c584272e2311fd5`.
- **Reference loss/gradient & corruptions:** `(1−α)·CE_bg + α·CE_dist` **`loss_ref_diff = 0.0`**, **`grad_ref_diff = 0.0`**; **`6/6` corrupted schedule/fixture inputs rejected**.

---

## 2. Fit-Only Training Summary (`A3_11C1_TRAIN_RECEIPT.json`)

All **`240` unique runs** completed in **`114.29 s`** on 1× A6000 (`97.05 MiB` peak GPU, `680` checkpoints saved, `nonfinite = 0`, `301 MiB` private storage).

### Mean Fit-Only Diagnostics at Primary `u80` (zero dev/eval access)

| Condition Group | `n` Runs | Mean `bg` Acc | Mean `dist` Acc (selected) | Mean Unselected Fit-Block Acc |
|---|---:|---:|---:|---:|
| `k20_a0` | `40` | `0.9931` | `0.7375` | `0.5062` |
| `k20_a1` | `40` | `0.9929` | `0.7378` | `0.5051` |
| `k20_a2` | `40` | `0.9933` | `0.7374` | `0.5050` |
| `k200` | `40` | `0.9940` | `0.5374` | **`0.5156`** |
| `k600` | `40` | `0.9943` | `0.5223` | `—` |
| `mech_AA` | `10` | `0.9937` | `0.5464` | `—` |
| `mech_BB` | `10` | `0.9938` | `0.5469` | `—` |
| `mech_AB` | `10` | `0.9936` | `0.5461` | `—` |
| `mech_BA` | `10` | `0.9937` | `0.5461` | `—` |

---

## 3. Independent Verification & Replay (`A3_11C1_REPLAY_RECEIPT.json`, `A3_11C1_VERIFY_RECEIPT.json`)

- **Replay (`8` representative runs across targets/directions/k/alphas/schedules):** **`A3_11C1_REPLAY_EXACT`**, **`max_param_abs_diff = 0.0`**, `n_nonfinite = 0`.
- **Zero-production-import verifier:** **`A3_11C1_INDEPENDENT_VERIFICATION_PASS`**:
  - All **`240` conditions** and all **`680` checkpoints** verified complete, finite, and hash-bound.
  - Pure-NumPy `FUSE2` forward reconstruction from saved weights + independently recomputed `B600` raw `PCA128`: **`max_numpy_fwd_acc_err = 0.0`**.
  - Synthetic end-to-end `240`-condition analysis suite (`H1–H4`, Holm-4, paired `t` CIs, exact `1,024` sign-flips, LOSO): positive effects all `p_holm4 < 0.01`, exact nulls `p_sf = 1.0`, direction reversals `ci_hi < 0`, missing & duplicate conditions rejected.

---

## 4. Resources, Discrepancies & Stop Boundary

- **Resources:** `~126.8 s` A6000 (`97.05 MiB` peak, `≤ 5` GPU-h cap), `~1.3 min` CPU (`≤ 30` core-h cap), `301 MiB` private storage (`≤ 10 GiB` cap), `0` downloads.
- **Discrepancies / blockers:** None.
- **Stop boundary:** **STOP after A3-11C1.** Ready for confirmatory evaluation on sealed speakers when separately authorized. No dev/eval scoring, literature review, redesign, ICME, or Paper B performed.
