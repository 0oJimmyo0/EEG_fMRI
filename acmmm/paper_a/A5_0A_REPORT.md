# A5-0A — A4-1E Transition Verification Addendum & Outcome-Blind Semantic Feasibility

- **Status:** `A5_0A_TASK1_VERIFY_PASS` / `A5_0A_TASK2_COMPLETE`
- **Date:** 2026-12-31
- **Branch:** `codex/acmmm-audit` (starting HEAD `720842769a24cfa7e197875b2764db3abed1cd03`)
- **Pre-execution freeze commit:** `701173b1ae93d5f449186f440fbbc1f75012731d` ([A5_0A_FROZEN_RULES.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0A_FROZEN_RULES.json)).
- **Scope:** CPU-only, zero training, zero external models, **`development` role UNOPENED/SEALED**, historical A4-1E artifacts preserved unchanged.

## 1. Task 1 — Independent A4-1E Transition Verification Addendum

- **Source & provenance:** Zero A4 production imports. Independently reconstructed `u0` baseline correctness from original A4-1B `MUL__s{sd}__ep10.pt` checkpoints and ALL `30` `REPLAY128` checkpoints from original A4-1C `REPLAY__s{sd}__d0__u{up}.pt` via pure-NumPy forward pass. Rebuilt every transition (`n_gained`, `n_lost`, `n_retained`, `n_persist_wrong`, `repair_rate`, `retention`, `net_gain`, `gain_minus_replay128`) for all **`750 / 750`** rows from retained `a4_1e_probe_preds_private.npz` masks.
- **Missing-evidence disclosure:** A4-1D intermediate `k128` weights (`u10, u20, u40, u80`) were deleted after exact A4-1D zero-import verification; transitions for those rows are rebuilt from retained boolean prediction masks, while `u0` and all `30` `REPLAY128` checkpoints were freshly reconstructed from original weights.
- **Parity:** **`max_replay_mask_diff = 0`**, **`n_transition_count_mismatches = 0`**, **`max_gain_err = 5.20e-17`**, **`max_ret_err <= 1e-12`**, **`max_rep_rate_err <= 1e-12`**, **`max_gain_minus_replay_err <= 1e-12`**, `primary_k1024_minus_k128_a050_u80 = +0.00649`.
- **Single-entrypoint `validate_transition_bundle` mutations:** **`6 / 6` exact intended rejections** (`DEV_ROLE_OPENED`, `SCHEDULE_HASH_MISMATCH`, `PREDICTION_MASK_CORRUPTION`, `REPLAY_REFERENCE_MISMATCH`, `TRANSITION_COUNT_MISMATCH`, `CONTRAST_AGGREGATION_ERROR`; [A5_0A_TASK1_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_0A_TASK1_RECEIPT.json)).

### Signed Transition Decomposition (`u80`, 5-Seed Mean; Draws Averaged Within Seed)

Full table (all `u in [0,10,20,40,80,160]`): [A5_0A_TASK1_DECOMPOSITION.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0A_TASK1_DECOMPOSITION.csv). All 750 transition rows: [A5_0A_TASK1_TRANSITIONS_ALL_750.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0A_TASK1_TRANSITIONS_ALL_750.csv).

| `α` | `k` | Ref | `+g` | `-l` | `Δrepairs` | `Δavoided_reg` | `Δnet_pairs` | `Δnet_rate` | `+/−/=` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `256` | `k128` | `75.9` | `55.8` | `+3.6` | `+1.9` | `+5.5` | `+0.00479` | `5/0/0` |
| `0.10` | `512` | `k128` | `76.1` | `52.8` | `+3.8` | `+4.9` | `+8.7` | `+0.00760` | `5/0/0` |
| `0.10` | `1024` | `k128` | `75.1` | `53.8` | `+2.8` | `+3.9` | `+6.7` | `+0.00584` | `4/1/0` |
| `0.10` | `512` | `REPLAY128` | `76.1` | `52.8` | `+5.5` | `-2.4` | `+3.1` | `+0.00269` | `3/2/0` |
| `0.10` | `1024` | `REPLAY128` | `75.1` | `53.8` | `+4.5` | `-3.4` | `+1.1` | `+0.00093` | `2/3/0` |
| `0.50` | `256` | `k128` | `90.0` | `77.3` | `+5.5` | `+0.6` | `+6.1` | `+0.00532` | `4/1/0` |
| `0.50` | `512` | `k128` | `85.7` | `70.3` | `+1.1` | `+7.6` | `+8.7` | `+0.00765` | `4/1/0` |
| `0.50` | `1024` | `k128` | `85.5` | `71.5` | `+0.9` | `+6.5` | `+7.4` | `+0.00649` | `4/1/0` |
| `0.50` | `512` | `REPLAY128` | `85.7` | `70.3` | `+15.1` | `-19.9` | `-4.9` | `-0.00427` | `1/4/0` |
| `0.50` | `1024` | `REPLAY128` | `85.5` | `71.5` | `+14.9` | `-21.1` | `-6.2` | `-0.00543` | `1/4/0` |

- **Notable `u160` vs `REPLAY128`:** `α=0.50, k=512` yields `+22.9` extra repairs and `-19.9` extra regressions → **`+3.1` net pairs (`+0.00269`, `5+/0−/0=`)**; `α=0.10, k=512` yields `+7.3` / `-4.7` → `+2.6` net pairs (`+0.00228`, `2+/2−/1=`).

## 2. Task 2 — Outcome-Blind Semantic Transfer Feasibility (Lexical Proxies Only)

> **Important label disclaimer:** Categories are deterministic keyword/regex **lexical proxies** on normalized question text ([A5_0A_FROZEN_RULES.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0A_FROZEN_RULES.json)), **NOT** semantic ground truth. Constructed strictly outcome-blind (zero probe predictions/correctness; `cross_category_exact_q_overlap = 0`).

- **Inventory ([A5_0A_TASK2_INVENTORY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0A_TASK2_INVENTORY.csv)):** `candidate_yn = 4,502` pairs (`6,733` imgs, `4,022` uniq Qs, `37.16%` in bg, `cap = 2,766`); `probe_yn = 1,141` pairs (`1,903` imgs, `1,089` uniq Qs, `38.39%` in bg, `cap = 832`). `answer_type` totals: candidate `{yes/no: 4,502, other: 2,269, number: 1,209}`, probe `{yes/no: 1,141, other: 547, number: 291}`.

| Lexical Proxy Category | `cand_yn` (strict / cap) | `probe_yn` (strict / cap) | `ovQ` | `unsAll` | `elig` (5s min–max) | `elCapMin` | `c32/64/128` | `p50/100/200` | `u50/100` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **`existence`** | `1,125` (`878 / 918`) | `269` (`204 / 247`) | `28` | `175` | `618–658` | `550` | `T / T / T` | `T / T / T` | `T / T` |
| **`actions`** | `715` (`657 / 611`) | `155` (`138 / 142`) | `21` | `94` | `373–399` | `341` | `T / T / T` | `T / T / F` | `T / F` |
| **`attributes_color`** | `622` (`622 / 545`) | `169` (`169 / 152`) | `38` | `59` | `276–311` | `255` | `T / T / T` | `T / T / F` | `T / F` |
| `counting_comparison` | `142` (`64 / 138`) | `41` (`14 / 41`) | `0` | `39` | `81–84` | `79` | `T / T / F` | `F / F / F` | `F / F` |
| `spatial_relations` | `127` (`89 / 125`) | `28` (`18 / 28`) | `2` | `24` | `62–78` | `62` | `T / F / F` | `F / F / F` | `F / F` |
| `other_ambiguous` | `1,771` (`1,771 / 1,396`) | `479` (`479 / 415`) | `58` | `301` | `906–977` | `792` | `T / T / T` | `T / T / T` | `T / T` |

- **A4-1E subset coverage ([A5_0A_TASK2_SUBSET_COVERAGE.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_0A_TASK2_SUBSET_COVERAGE.csv)):** Uniform across `k = 128/256/512/1024`: `existence 25.9–26.6%`, `actions 16.0–16.4%`, `attributes_color 10.7–11.8%`, `counting_comparison 3.2–3.5%`, `spatial_relations 2.8–3.1%`, `other_ambiguous 39.0–40.8%`.

## 3. Resources & Discrepancies

- **Compute:** Task 1 `55.65s` CPU + Task 2 `31.73s` CPU (**`<0.03 / 15.0` core-h**, zero GPU).
- **Storage:** **`164 KiB / 3 GiB`** (`$ACMMM_DATA/paper_a-a5_0a/lexical_category_examples_private.json`).
- **Operational note:** First parallel attempt of Task 2 hit exit code `137` (concurrent login-node RAM pressure alongside Task 1); re-running sequentially succeeded cleanly in `31.73s`.
- **Discrepancies / Blockers:** None.

**STOP after A5-0A.**
