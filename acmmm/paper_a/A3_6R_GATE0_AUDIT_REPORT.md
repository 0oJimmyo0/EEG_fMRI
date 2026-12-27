# A3-6R Gate 0 — Independent Implementation Audit of A3-5 and A3-4R

**Status:** `A3_6R_GATE0_VERIFIED` (14/14 checks)  
**Date:** 2026-12-27  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `9e0355ce697157584deb79f492e7617014f01fbd` (local = remote; tracked worktree clean; no concurrent Paper A jobs; unrelated active job array `pbp1b-r-correct` noted and not Paper A).  
**Script (zero production imports):** [a3_6r_gate0_audit.py](a3_6r_gate0_audit.py) · **Receipt:** [A3_6R_GATE0_AUDIT_RECEIPT.json](receipts/A3_6R_GATE0_AUDIT_RECEIPT.json)  
**Material implementation defects found:** **None.** Corrected training may proceed. Gate-0 audit itself made two script-side corrections during development (squeue classification of unrelated `pbp1b` jobs; A3-4 saved-vs-strict temperature tolerance `4.22e-6` matching historical Gate-1 audit), neither a production defect; both are preserved in the receipt/logs.

## 1. A3-5 audit (`350` cells; 19,683/18,138-task history)

- **Protocol/official fidelity chain:** A3-5 protocol SHA `2fa30119…` matches Gate 3/Gate 4 receipts; Gate-1 official MSCR fidelity `15/15`; Gate-4 verification `13/13`; A3-6 Gate-4 `14/14`; all historical files preserved.
- **Label/index/split alignment:** all `350` cells reconstructed from corrected A3-2R `perm_no_self` and A3-4 manifests; `max_label_mismatch = 0`; prepared CoMM `val_sel`/`val_cal` partition overlap `0`, `img_overlap = 0`, `n_vs/n_vc` match every file; all cells present, `0` extra/stale files, all metadata (`lr, pen, epoch`) inside frozen grids.
- **Calibration & metrics:** strict temperature refit from saved `val_cal`/`source_assess` logits matches saved temperature `max_err = 9.26e-8`; raw NLL/accuracy reconstruct `2.22e-16`; calibrated NLL/accuracy reconstruct `2.22e-16`; Gate-3 receipts newer than all run files and Gate-4 newer than Gate-3.
- **Primary inference reconstruction:** CoMM `B1026` raw `MSCR_FULL` vs `VANILLA`: `G_A +0.0022`, `G_B -0.0059`, `D_method -0.0081`; signs `G=NLL(VANILLA)-NLL(METHOD)`, `D=G_B-G_A` verified; Bonferroni CIs/p/TOST and branch-5 verdict `MIXED_OR_INCONCLUSIVE` reproduce to `0.0` max error.
- **Historical cache-key correction verified:** current `a3_5_run.py` (hash = committed `e1cf32d` version) indexes `cremad_speaker_nll[(k, s, mp, t, arm, scale)]` **with task**; corrected analysis distinguishes CREMA-D Task A/B (e.g., `MSCR_FULL` raw NLL difference `3.52e-3`), no stale pre-correction receipt.
- **Official MSCR audit semantics:** `A3-5` core implements detached `z1,z2,u1,u2` FSR routing, gate/anti-dominance/synergy formulas with loss/gradient/optimizer parity `0.0` (Gate-1 verified); no defect found. Known limitations remain performance/design caveats (gate scale, frozen upper grid, schedule, L2 gradient-routing difference), addressed by new sensitivity protocol.

## 2. A3-4R audit (`420` A3-4 + `90` Gate 2 CREMA-D + `120` Gate 2 CoMM + `200` Gate 3 noise files)

- **A3-4 primary:** all `420` files present; `0` label mismatches; saved-temp raw NLL error `2.22e-16`; saved-temp cal NLL error `2.22e-16`; strict-refit temp differs by `4.22e-6` (expected historical optimizer tolerance, `0` non-converged/bounds); cal `D_arch` speaker-level `+0.0124 [+0.0047,+0.0200]`, `p_bonf=0.00256` reconstructed exactly (`0.0` error).
- **A3-4R Gate 2:** `90` CREMA-D/`120` CoMM files present; `0` label mismatches; CoMM `val_sel`/`val_cal` overlap `0`; CREMA-D speaker raw/cal `M_B` means `-0.000383/-0.004398` and TOST reproduce receipt (`<=1e-9`); CoMM seed-level `M_B` reproduce.
- **A3-4R Gate 3 noise audit (`200` files, all sigmas):** `0` label mismatches; saved NLL reconstruction `<=1e-12`; `D_arch` means `sigma 0/0.5/1/1.5/2 = .29565/.24993/.16945/.08576/.03070`; paired slope **`-0.138813 / sigma`**, drop **`-0.264949`** reproduce receipt (`<=1e-9`).
- **Noise code semantics:** historical A3-4R adds independent Gaussian `N(0,sigma^2)` per **occurrence row** in clean-train-standardized units, with seed `20263500 + seed*97 + int(sigma*100) + mapping_offset` (depends on `sigma`: independent draws not nested/shared across sigma); marginal feature variance inflates by `1+sigma²`; evaluation uses independent test features standardized by clean train stats.
- **Optimization inspection for Gate 4 (sigma 0/1/2, all 40 cells each):**

| sigma | mean/median selected epoch | epoch-1 selected frac | max epoch | lr 1e-3 / 3e-3 | mean eval acc |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 9.05 / 6.5 | 0.000 | 50 | 13 / 27 | 0.894 |
| 1.0 | 2.33 / 2.0 | 0.050 | 4 | 2 / 38 | 0.800 |
| 2.0 | 1.33 / 1.0 | **0.675** | 2 | 0 / 40 | 0.609 |

*Interpretation for Gate 4 (pre-new-outcome observation):* at high noise `sigma=2`, early stopping selects epoch 1 in `67.5%` cells (max trained epoch 2) and learning rate `3e-3` in `40/40` cells; optimization/convergence degradation co-occurs with attenuation and must be separated from variance/noise-semantics effects in new controlled sensitivity runs.

## 3. Disposition

`A3_6R_GATE0_VERIFIED` — no material implementation defect; historical outcomes preserved; proceed to **Gate 1 protocol freeze** before any new training outcomes.
