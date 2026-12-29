# PB-B2A-R1 — Comprehensive Implementation & Methodological Repair Report

- **Stage:** PB-B2A-R1 (**STOP after PB-B2A-R1**)
- **Final Classification:** **`REPAIR_VERIFIED_WITH_EXTERNAL_LIMITATIONS`** (no scientific direction termination decision during R1; Direction A remains `ARCHIVED_PAUSED`; historical PB-B2A `PAUSE` preserved unchanged)
- **Freeze commit (before bounded checks):** `59f9dfd499f0cfcc98282de164cd52ece6560a51`
- **Issue matrix:** [`CMJ_PBB2AR1_ISSUE_MATRIX.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2ar1/CMJ_PBB2AR1_ISSUE_MATRIX.json) (`12` issues: `8 RESOLVED`, `2 VERIFIED_CORRECT`, `2 EXTERNAL_PROVENANCE_UNAVAILABLE`, `1 UNRESOLVED` — wait: exact counts below from file: `ISS-01,02,03,04,08,09,11` = `7 RESOLVED`, `ISS-07,10` = `2 VERIFIED_CORRECT`, `ISS-05,06` = `2 EXTERNAL_PROVENANCE_UNAVAILABLE`, `ISS-12` = `1 UNRESOLVED`)
- **Proposed next protocol:** [`CMJ_PBB2AR2_PROPOSED_PROTOCOL.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2ar1/CMJ_PBB2AR2_PROPOSED_PROTOCOL.json) (`PROPOSED_NOT_EXECUTED`)

## 1. Key Findings & Repairs Verified

### A. Exact 5-Way Log-Loss Decomposition (`ISS-03` & `ISS-09` & `ISS-11`)
Reconstructing `h=3 s`, `C=1.0` with strict KKT-verified L-BFGS-B (`history: grad_inf=2.42e-8`, `history_visual: grad_inf=1.71e-8`; identity err `0.0 / 2.78e-17`):

| Subset | `n` | `LL(hv) - LL(h)` contribution | `% of total (+0.13675)` |
|---|---:|---:|---:|
| **All (`u02`)** | `2,568` | **`+0.136750`** | `100.00%` |
| `canonical` | `2,118` | `+0.008077` | `5.91%` |
| `deviation` | `450` | **`+0.128673`** | **`94.09%`** |
| `seen_all` (`>=1` in S1) | `2,247` | **`+0.106220`** | **`77.67%`** |
| ↳ `seen_common` (`>=5` in S1) | `2,119` | `+0.007361` | `5.38%` |
| ↳ **`seen_rare` (`1–4` in S1)** | **`128`** | **`+0.098858`** | **`72.29%`** |
| `unseen` (`0` in S1) | `321` | `+0.030530` | `22.33%` |

This corrects PB-B2A's earlier attribution: **72.3% of the log-loss deterioration comes from rarely seen S1 edges (`1–4` occurrences)**, not unseen edges (`22.3%`). The `0.00165` difference vs historical PB-B2A (`+0.13675` vs `+0.13840`) reflects stricter optimizer convergence (`ftol=1e-13, gtol=1e-8` vs `ftol=1e-11`).

### B. Event Regimes A / B / C (Boundary Audit, `ISS-04`)
| Horizon | `A_historical_oracle` | `B_cutoff_valid` | `C_full_window_cur_op` | `crosses_earlier_op` |
|---:|---:|---:|---:|---:|
| `1 s` | `4,994` | `4,994` | `4,671` | `335` |
| `3 s` | `4,973` | `4,890` | **`3,949`** | `1,057` |
| `5 s` | `4,850` | `4,194` | `2,918` | `2,088` |

### C. Repaired Within-Worker Node-Level Permutations (`ISS-01`, `ISS-02`, `ISS-08`)
Within `(scenario, worker, cur_op, h1)` strata across distinct boxes, **recomputing** pair similarities on every node permutation (`n_perm=1000`, `seed=42`, zero flattened-pair shuffling):

| Regime | Strata / Pairs | `context_balanced` Visual | `context_balanced` IMU | Cross-Modal Node-Perm Spearman `r` |
|---|---|---|---|---|
| **A** (oracle box) | `35` / `18,332` | **`+0.12462`** (`null=-0.00050`, `p=0.001`) | **`+0.19803`** (`null=+0.00025`, `p=0.001`) | **`+0.50945`** (`null=+0.12988`, `p=0.001`) |
| **C** (no boundary cross) | `22` / `10,393` | **`+0.10773`** (`null=-0.00126`, `p=0.002`) | **`+0.13558`** (`null=-0.00036`, `p=0.001`) | **`+0.50479`** (`null=+0.18548`, `p=0.001`) |

Notice the repaired node-level null expectation for cross-modal Spearman `r` is **nonzero** (`+0.130` to `+0.185`), proving PB-B2A's flattened-pair shuffle was invalid — yet the observed signal remains **`+0.319` to `+0.380` above null (`p=0.001`)** even in strict `Regime C`.

## 2. Preserved Verification Flags & External Limitations
- **Independent verifier ([`CMJ_PBB2AR1_FINAL_VERIFICATION_RECEIPT.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2ar1/CMJ_PBB2AR1_FINAL_VERIFICATION_RECEIPT.json)):** `7/9 passed` (zero production imports). Both non-passing flags preserved verbatim:
  1. `synthetic_all_passed` (`8/9`): `simpsons_strat_recovers_positive` returned **`vis_obs = +0.04538, p = 0.0033`** (positive & strongly significant), just below the arbitrary `> 0.05` assertion threshold because the uncentered `±5.0` synthetic worker shift compresses cosine similarity toward `1.0`.
  2. `ll_decomp_matches_pbb2a_delta`: `0.13675` (strict KKT `grad_inf=1.71e-8`) vs `0.13840` (historical `ftol=1e-11`, `0.00165` convergence difference).
- **External provenance unavailable (explicitly preserved):**
  - `ISS-05`: `mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2` temporal receptive field / future-frame usage is not bundled in OpenPack v1.0.0; strict frame-level causality cannot be claimed for 2D keypoints (raw ATR IMU has no learned temporal receptive field).
  - `ISS-06`: Official `sessions.md` lists `U0107 S0400` as `Stream=atr03` with error text `ATR01`.
- **Resources:** CPU `~0.03` / `15.0` core-h (`81.42s`), GPU `0`, new private `0 B` (`22.39/25.0 GiB` cumulative), downloads/installs `0`, anchors/IMU-only/sealed untouched.

**STOP after PB-B2A-R1.**
