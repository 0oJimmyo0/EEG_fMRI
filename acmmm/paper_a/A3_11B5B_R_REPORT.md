# A3-11B5B-R Report — Independent Verification Repair & Exposure-Matched Pairing Feasibility

- **Stage:** `A3-11B5B-R` (branch `codex/acmmm-audit`, starting HEAD `f9f39a9177a514e4049d011fc6530a1cdd5bb68d`, **pre-execution protocol freeze commit `0b49211682229e5f889eab2f51b2cfb1c47dff36`**, date `2026-12-29`)
- **Status:** **`A3_11B5B_R_COMPLETE_VERIFIED_STOP_AFTER_A3_11B5B_R`**
- **Scope:** Full candidate `B600` 5-fold CV replay + single-entrypoint zero-import verifier repair + outcome-blind `q1` pairing feasibility on repaired `v2` `B600`. Zero model outcomes computed for alternate pairings; zero distinguishing-budget training or evaluation access.

---

## 1. Original B5B Freeze Provenance & Task 1 Full CV Replay (`A3_11B5B_R_CV_REPLAY_RECEIPT.json`)

- **Original B5B freeze provenance:** `acmmm/paper_a/A3_11B5B_FROZEN_PROTOCOL.json` (`SHA-256 8d7653d0...`) was written on disk before CV/training and hash-bound inside `A3_11B5B_RECEIPT.json`, but committed in the final closeout commit `f9f39a9` rather than a separate pre-execution commit. `A3-11B5B-R` enforces a separate pre-execution freeze-and-push commit (`0b49211`).
- **Full candidate `B600` 5-fold CV replay (`105.15 s`, `129.62 MiB` peak A6000, `4.05 MiB` private `.npz`, SHA-256 `820ebe72...`):**
  - Saved all **`50` candidate OOF logit arrays** (`2` targets × `5` seeds × `5` candidate updates `[20, 40, 80, 120, 160]`) with explicit per-row `row_id`, `fold_id`, `spk`, `a_code`, `v_code`, `state`, `cmd_mismatch`, `col_mismatch` (`19,200` rows each).
  - Exact `1×` OOF coverage verified on every array (`all_oof_covered_exactly_once = true`).
  - Exact complete-block schedule verified in all `5` folds: `16` train speakers × `3` blks/spk/upd = `48` blks / `1,536` rows/upd, `16` exact full cycles/spk (`min=max=16`, `remainder=0`, `245,760` presentations).
  - Cross-node FP32 agreement vs historical `B5B` selected (`upd=80`) OOF logits: **`max_diff = 5.722e-6`** (`gpu0300` vs historical node).
  - Independent metric reconstruction across all `5` candidate updates × `5` folds × `5` seeds × `2` targets: **`max_cv_err = 4.340e-8`**; selected duration confirmed **`80` updates**.
  - Primary/secondary metrics & gate parity: **`max_metric_err = 9.714e-16`**, **`max_temp_err = 0.0`**.

---

## 2. Task 2 Repaired Single-Entrypoint Verifier (`A3_11B5B_R_VERIFY_RECEIPT.json`)

- **Status:** **`A3_11B5B_R_REPAIRED_VERIFIER_PASS`** (`11/11` exact intended reason matches).
- Zero production imports; **single validation entrypoint `validate_bundle(bundle)`** executed on both the clean authoritative bundle and **`11` genuinely corrupted artifact copies** (no tautological Booleans):
  - `FOLD_ASSIGNMENT_INVALID`, `CV_SCORE_MISMATCH`, `CV_LOGITS_MISMATCH`, `ROLE_LEAK_SEALED_EVAL`, `NESTING_BROKEN`, `K20_OVERLAP_NONZERO`, `LABEL_MISMATCH`, `NUISANCE_EXCEEDS_03`, `TEMPERATURE_MISMATCH`, `GATE_DECISION_MISMATCH`, `FEATURE_ROW_MAPPING_INVALID`.
- Historical `A3_11B5B_VERIFY_RECEIPT.json` (`7/7`) is preserved unmodified with explicit qualification that it used standalone Boolean checks rather than routing corrupted copies through a single `validate_bundle()` entrypoint.

---

## 3. Task 3 Outcome-Blind `q1` Pairing Feasibility (`A3_11B5B_R_PAIRING_FEAS_RECEIPT.json`)

Zero model outcomes computed. Evaluated strictly on repaired `v2` `B600` (`600` blocks, `20` fit speakers, `30` blks/spk), `q1` states `01`/`10` (both orientations):

| Schedule | Total Pres. | Unique Dir. Pairs | Per-Rec A/V Inc. | `ln(2)` Cert (`max \|grad\|`) | Worst Nuisance (`exact`) | `≤ 3/100` Exact |
|---|---:|---:|---:|---:|---:|---|
| `M0` single (`16` row/blk) | `9,600` | `9,600` | `[2]` | `0.0` (`true`) | `let` `10`: `48/4800` (`3/100 = 0.03000`) | **PASS** |
| `M1` single (`16` row/blk) | `9,600` | `9,600` | `[2]` | `0.0` (`true`) | `let` `01`: `340/4800` (`37/1200 = 0.03083`) | **FAIL** (`+0.00083`) |
| `M0/M0` repeated (`32` row/blk) | `19,200` | `9,600` | `[4]` | `0.0` (`true`) | `let` `10`: `96/9600` (`3/100 = 0.03000`) | **PASS** |
| `M1/M1` repeated (`32` row/blk) | `19,200` | `9,600` | `[4]` | `0.0` (`true`) | `let` `01`: `680/9600` (`37/1200 = 0.03083`) | **FAIL** (`+0.00083`) |
| `M0/M1` diverse (`32` row/blk) | `19,200` | **`19,200`** | `[4]` | `0.0` (`true`) | `let` `01`: `674/9600` (`29/960 = 0.03021`) | **FAIL** (`+0.00021`) |
| **`MILP_counterbalanced` (`300 M0 + 300 M1`)** | `9,600` | `9,600` | `[2]` | `0.0` (`true`) | `let` `10`: `48/4800` (`3/100 = 0.03000`) | **PASS** (`0.31s` Opt.) |

- **Exposure-matched parity verified** across `M0/M0`, `M1/M1`, and `M0/M1`: identical total presentations (`19,200`), state counts (`01: 9,600, 10: 9,600`), label counts (`yC/yK: 9,600/9,600`), per-recording audio/video incidence (`[4]`), zero self-pairs, exact `q0` disjointness, abstract `16`-rule risk `ln(2)`, and exact additive `ln(2)` convexity certificates.
- **`q0` state `00` structural limitation:** Every `(cmd, col)` cell in a `2×2×2` block contains exactly `2` recordings `{r0, r1}`, so state `00` has **only one** unordered distinct pair `{r0, r1}` (two directed rows `(r0,r1)` and `(r1,r0)`). No distinct alternative same-cell pairing exists without breaking recording disjointness or increasing cell cardinality above `2`.

---

## 4. Resources & Stop Boundary

- **Resources:** `105.15 s` A6000 (`129.62 MiB` peak, `≤ 2` GPU-h cap), `~30 s` CPU (`≤ 20` core-h cap), `5.3 MiB` private storage (`≤ 2 GiB` cap), `0` downloads.
- **Stop boundary:** **STOP after A3-11B5B-R.** No model outcomes for alternate pairings, distinguishing-budget training, `C0` freeze, or evaluation.
