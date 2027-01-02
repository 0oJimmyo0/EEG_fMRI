# A5-2C-R — Within-Target Transfer Validity Audit (EXPLORATORY)

- **Stage:** `A5-2C-R` (branch `codex/acmmm-audit`, pre-execution freeze `aeb089683cb5f7ff9a3807b2b1c8eebf1dee6901`)
- **Status:** `A5_2C_R_AUDIT_COMPLETE` / `A5_2C_R_VERIFY_PASS` (SLURM `15606830`, `00:02:31`, `0:0`)
- **Scope:** CPU-only **EXPLORATORY** audit reusing A5-1C2 `u0`, A5-2A `REPLAY128` `{u80, u160}`, and A5-2B `K4_N64` `{u80, u160}` checkpoints. Zero training, downloads, new splits, hyperparameter sweeps, or sealed access.

## 1. Exact Reproduction of A5-2C & Swapped-Wording Semantic Validity

- **A5-2C parity:** `u80 INIT_FAIL diff = 3.38e-09`, `u160 INIT_FAIL diff = 2.21e-08`, `u80 INIT_MAST diff = 2.60e-07`. Explicit `np.bool_` regression test passed (`0.5 * (float(True) + float(True)) == 1.0`).
- **Swapped-wording metadata audit (`3 × 256 = 768` draw-pair records):**
  - `UNCERTAIN_OP_DIFF = 0` (`100%` identical semantic operation sequences).
  - `VALID_DIFF_INTERROGATIVE = 324` (`42.2%`), `VALID_SAME_OPS_INTERROGATIVE = 172` (`22.4%`).
  - `CAUTION_TOKEN_PRESENT = 272` (`35.4%`; `on|s = 138`, `in|s = 121`, `of|s = 12`, `wearing|o = 1` — lexical caution tokens such as `"any"`, `"same"`, `"not"` flagged transparently without outcome-dependent exclusion).

## 2. `local − distant` (`same_comp_unsel − mean(comp_absent)`) Across Cohorts, Wording & Scoring

| Update | Cohort | Scoring | Mean (SD) | Sign (`+/−/=`) | 95% Comp-Clustered CI (`59` clusters, `1,980` obs) |
|---|---|---|---|---|---|
| **`u80`** | **`INIT_FAIL`** | **`orig_full`** | **`+0.047614`** (`0.016435`) | **`5+ / 0− / 0=`** | **`[+0.030591, +0.067483]`** |
| **`u80`** | **`INIT_FAIL`** | **`swap_full`** | **`+0.032950`** (`0.012141`) | **`5+ / 0− / 0=`** | **`[+0.019564, +0.047198]`** |
| `u80` | `INIT_FAIL` | `orig_yn` | `+0.047669` (`0.016987`) | `5+ / 0− / 0=` | `[+0.030655, +0.067240]` |
| `u80` | `INIT_FAIL` | `swap_yn` | — | — | `[+0.019382, +0.046717]` |
| `u80` | `JOINT_FAIL` | `orig_full` / `swap_full` | `+0.047028` / `+0.039640` | `5+/0−` / `5+/0−` | — |
| **`u80`** | **`ALL_256`** | **`orig_full` / `swap_full`** | **`+0.028386` / `+0.020443`** | **`5+/0−` / `5+/0−`** | — |
| `u160` | `INIT_FAIL` | `orig_full` / `swap_full` | **`+0.055826` / `+0.038299`** | `5+/0−` / `5+/0−` | `[+0.037902, +0.075912]` / `[+0.020557, +0.056710]` |
| `u160` | `ALL_256` | `orig_full` / `swap_full` | `+0.029948` / `+0.022396` | `5+/0−` / `5+/0−` | — |

**Wording DiD** `(local_orig − distant_orig) − (local_swap − distant_swap)` on `INIT_FAIL`: `u80 = +0.014664 ± 0.014606 (4+/1−/0=)`, `u160 = +0.017527 ± 0.027087 (4+/1−/0=)`. Roughly **`69%`** of the `u80` effect persists under swapped wording.

## 3. `V / Q / I` Decomposition (`local − distant`, `u80 INIT_FAIL`)

- **`V` (wording-averaged visual contrast):** **`+0.043004 ± 0.010223`** (`[+0.031127, +0.058818]`, **`5+ / 0− / 0=`**).
- `Q` (question wording): `+0.000897 ± 0.008073` (`2+ / 3− / 0=`).
- `I` (interaction): `+0.000988 ± 0.002404` (`2+ / 3− / 0=`).

## 4. Prevalence-Weighted Transition Accounting (`u80 orig_full`, `ALL_256`, mean across 5 seeds × 3 draws)

| Role | `repaired` | `regressed` | `retained` | `persist_fail` | `net_pairs` (`net_rate`) |
|---|---|---|---|---|---|
| `direct` | `96.7` | `0.0` | `124.0` | `35.3` | `+96.7` (`+0.3779`) |
| **`local`** | **`17.3`** | **`9.0`** | **`115.0`** | **`114.7`** | **`+8.3` (`+0.0326`)** |
| `distant` | `11.0` | `10.0` | `114.0` | `121.0` | `+1.1` (`+0.0042`) |
| `replay` | `8.9` | `7.0` | `117.0` | `123.1` | `+1.9` (`+0.0073`) |

## 5. Leave-One-Predicate-Out Sensitivity (`u80 INIT_FAIL`)

| Dropped Predicate | `orig_full` | `swap_full` |
|---|---|---|
| `in|s` | `+0.045882` | `+0.034401` |
| `of|s` | `+0.068238` | `+0.041015` |
| `on|s` | `+0.048082` | `+0.028981` |
| `wearing|o` | `+0.052246` | `+0.036699` |

## 6. Independent Verification, Limitations & Resources

- **`A5_2C_R_VERIFY_PASS`** (`0.02s`, `zero_production_imports = true`): verified all 3 CSV SHA-256s, exact A5-2C reproduction (`max_diff = 2.60e-07`), all `240` transition rows (`max_err = 0.0`), `1,350` cohort-contrast rows, bootstrap CI ordering, explicit `np.bool_` guard, and **`8/8` exact mutation rejections** through `validate_bundle`.
- **Limitations:** All analyses are exploratory. `35.4%` of Tier B pairs contain lexical caution tokens (`on|s`/`in|s`), though LOPO confirms the positive transfer persists when dropping either predicate.
- **Resources:** CPU `00:10:04` (`0.17 / 30.0` core-h), GPU `0`, private storage `80 KiB / 5.0 GiB`.
- **Public Artifacts:** `A5_2C_R_{COHORT_CONTRASTS,TRANSITIONS,PREDICATE_HET}.csv`, `receipts/A5_2C_R_{AUDIT,VERIFY}_RECEIPT.json`.
