# A3-6R Gate 3 — Controlled Recovery Report

**Status:** `A3_6R_GATE3_RECOVERY_VERIFIED`  
**Scope:** bounded sensitivity analysis of exposed A3-5 outcomes (not a new confirmatory claim). Historical A3-5 artifacts preserved unmodified.  
**Receipt:** [A3_6R_GATE3_RECOVERY_RECEIPT.json](receipts/A3_6R_GATE3_RECOVERY_RECEIPT.json)  
**Design:** 350 new cells = 5 seeds × 14 cells/seed/arm × 5 arms (`MSCR_UNGATED`, `MSCR_RELEASED`, `MSCR_EXT`, `L2_FUSION_EP`, `L2_FUSION_ALL`), matched architecture/supervision/batches/early stopping/calibration/lr grid; `MSCR_EXT` adds scales 32 and 64 (18 fits/cell) plus a pre-specified restricted-7 selection sensitivity; 70 seed-42 weights (`+14` restricted-7).

## 1. Integrity and parity checks

- 350/350 new `.npz` present; 0 missing; 210 historical A3-5 reference files reused unchanged.
- **Restricted-7 parity:** `70/70` `MSCR_EXT` restricted-first-7 selections reproduce historical `MSCR_FULL` **exactly** (`max_logits_diff = 0.0`, `0` epoch/lr/pen mismatches, all 70 match).
- Zero-penalty parity and official MSCR loss parity verified in Gate 1 (loss/grad/AdamW step differences `0.0`).
- Gate-5 independent reconstruction: labels `0` errors; strict temperature refit `max_diff = 6.04e-8`; raw/cal metrics `max_err = 2.22e-16`; selection grid mismatches `0`; 70 family contrasts reconstructed with `max_err = 0.0`; 84 checkpoint forwards `max_err = 7.15e-6`.

## 2. Primary family contrasts (Bonferroni families F1–F6)

Sign convention: `G_t = NLL(VANILLA)_t − NLL(METHOD)_t`; `D = G_B − G_A`; `R_NLL_B = NLL(HIST_MSCR)_B − NLL(METHOD)_B`; `R_D = D(METHOD) − D(HIST_MSCR)` (positive = method better). Units: CoMM 5 seeds (df=4), CREMA-D 14 speakers (df=13).

| Family | Contrast | mean | Bonf 95% CI | p_two_bonf | TOST p_bonf (margin .01) | equiv |
|---|---|---:|---|---:|---:|---|
| F1 CoMM B1026 raw `MSCR_EXT` | G_B vs VANILLA | −0.0114 | [−0.0634,+0.0406] | 1 | 1 | NO |
| | D vs VANILLA | −0.0110 | [−0.0800,+0.0579] | 1 | 1 | NO |
| | R_NLL_B vs HIST_MSCR | −0.0055 | [−0.0563,+0.0453] | 1 | 1 | NO |
| | R_D vs HIST_MSCR | −0.0030 | [−0.0665,+0.0605] | 1 | 1 | NO |
| F2 CoMM B1026 raw `MSCR_UNGATED` | G_B vs VANILLA | −0.0049 | [−0.0439,+0.0341] | 1 | 1 | NO |
| | D vs VANILLA | −0.0149 | [−0.0532,+0.0233] | 0.6706 | 1 | NO |
| | R_NLL_B vs HIST_MSCR | +0.0010 | [−0.0199,+0.0218] | 1 | 0.2701 | NO |
| | R_D vs HIST_MSCR | −0.0069 | [−0.0408,+0.0271] | 1 | 1 | NO |
| F3 CREMA-D raw `MSCR_EXT` | G_B vs VANILLA | **+0.0051** | [+0.0030,+0.0072] | **3.71e-05** | 2.92e-05 | YES |
| | D vs VANILLA | +0.0004 | [−0.0021,+0.0028] | 1 | 6.77e-08 | YES |
| | R_NLL_B vs HIST_MSCR | **+0.0037** | [+0.0021,+0.0053] | **5.71e-05** | 7.23e-08 | YES |
| | R_D vs HIST_MSCR | +0.0002 | [−0.0016,+0.0020] | 1 | 1.74e-09 | YES |
| F4 CREMA-D raw `MSCR_UNGATED` | G_B vs VANILLA | **+0.0073** | [+0.0027,+0.0119] | **0.00211** | 0.2160 | NO |
| | D vs VANILLA | −0.0051 | [−0.0122,+0.0020] | 0.2351 | 0.1342 | NO |
| | R_NLL_B vs HIST_MSCR | **+0.0058** | [+0.0017,+0.0100] | **0.00507** | 0.02427 | YES |
| | R_D vs HIST_MSCR | −0.0053 | [−0.0120,+0.0014] | 0.1605 | 0.1246 | NO |
| F5 CoMM B1026 raw L2 routing | L2_FUSION_EP G_B vs VANILLA | +0.0425 | [−0.1029,+0.1879] | 1 | 1 | NO |
| | L2_FUSION_EP D vs VANILLA | +0.0392 | [−0.0748,+0.1533] | 1 | 1 | NO |
| | L2_FUSION_ALL G_B vs VANILLA | +0.1480 | [−0.0317,+0.3277] | 0.0996 | 1 | NO |
| | L2_FUSION_ALL D vs VANILLA | +0.1152 | [−0.0799,+0.3103] | 0.2980 | 1 | NO |
| | L2_FUSION_EP R_NLL_B vs HIST_INTACT_L2 | −0.0571 | [−0.3122,+0.1980] | 1 | 1 | NO |
| | L2_FUSION_EP R_D vs HIST_INTACT_L2 | −0.0397 | [−0.2576,+0.1783] | 1 | 1 | NO |
| | L2_FUSION_ALL R_NLL_B vs HIST_INTACT_L2 | +0.0484 | [−0.0658,+0.1626] | 0.7667 | 1 | NO |
| | L2_FUSION_ALL R_D vs HIST_INTACT_L2 | +0.0363 | [−0.1451,+0.2177] | 1 | 1 | NO |
| | L2_FUSION_ALL R_NLL_B vs L2_FUSION_EP | +0.1055 | [−0.1597,+0.3706] | 0.8991 | 1 | NO |
| | L2_FUSION_ALL R_D vs L2_FUSION_EP | +0.0760 | [−0.1847,+0.3367] | 1 | 1 | NO |
| F6 CoMM B1026 raw `MSCR_RELEASED` | G_B vs VANILLA | −0.0025 | [−0.0144,+0.0094] | 1 | 0.1067 | NO |
| | D vs VANILLA | +0.0063 | [−0.0492,+0.0618] | 1 | 1 | NO |
| | R_NLL_B vs HIST_MSCR | +0.0033 | [−0.0318,+0.0385] | 1 | 0.9176 | NO |
| | R_D vs HIST_MSCR | +0.0143 | [−0.0450,+0.0737] | 1 | 1 | NO |

## 3. Secondary families

- **F7 CoMM B8190 raw (20 contrasts):** all non-significant (all `p_two_bonf = 1`); estimates wide (e.g. `MSCR_EXT R_NLL_B +0.0048 [−0.148, +0.158]`; `MSCR_UNGATED +0.0435 [−0.086, +0.173]`; `L2_FUSION_ALL vs INTACT_L2 +0.0290 [−0.065, +0.123]`).
- **F8 CREMA-D `cal_nll`:** every EXT/UNGATED contrast is TOST-equivalent within ±0.01 (`tost_p_bonf ≤ 4.4e-8`) and non-significant; e.g. EXT `R_NLL_B = +0.0002 [−0.0005,+0.0009]`, UNGATED `R_NLL_B = −0.0014 [−0.0035,+0.0006]`.
- **F9 CREMA-D L2 raw/cal (12 prespecified):** all non-significant. Calibrated `L2_FUSION_EP vs INTACT_L2` is TOST-equivalent on `R_NLL_B` (`+0.0012`, TOST p=0.0258) and `R_D` (`+0.0009`, TOST p=0.0088); other L2 contrasts not equivalent. Exploratory `D vs VANILLA` (unadjusted): raw `L2_FUSION_EP −0.0035 p=0.708`, `L2_FUSION_ALL −0.0050 p=0.632`; cal `+0.0025 p=0.596`, `+0.0052 p=0.443`.

## 4. Selection diagnostics and grid behavior

- **`MSCR_EXT` selects upper extra scale:** `scale ≥32` selected in **70%** CoMM B1026 Task_A/Task_B, **20%/60%** CoMM B8190 Task_A/B, **100%** CREMA-D Task_A/B; CREMA-D selects `pen=64` in **15/15** cells for both tasks (all at `lr=1e-3`); CoMM B1026 selects 64 in `7/10` (Task_A) and `6/10` (Task_B).
- **`MSCR_UNGATED`:** CREMA-D selects `pen=16` in 15/15 both tasks (all epoch 1, lr `1e-3`); comm B1026 mixed `0.25/16/4/1/2/8`.
- **`MSCR_RELEASED`:** CREMA-D selects `pen=0.25` in 15/15 both tasks (all epoch 1, lr `1e-3`); comm mixed.
- **`L2_FUSION_EP/ALL`:** comm B1026 mostly interior `0.01–1.0`; `L2_FUSION_ALL` CREMA-D Task_B median epoch `2.0` with 20% epoch-1 selections.
- **Restricted-7 EXT selection** (`r7`) exactly matches historical `MSCR_FULL` (`70/70`, `max_logits_diff = 0.0`), so the full-grid difference is attributable solely to grid expansion, not implementation.

## 5. Formal decision verdicts (frozen rules) and interpretation

| Criterion | Formal verdict | Numeric basis | Qualification |
|---|---|---|---|
| Implementation defects | **NO_IMPLEMENTATION_DEFECT** | Gate 0 14/14; Gate 1 7/7; Gate 5 verified all parities incl. r7 `0.0` | — |
| Gate underutilization | **GATE_UNDERUTILIZATION_RECOVERS** | CREMA-D raw `MSCR_UNGATED R_NLL_B = +0.0058` (CI `[+0.0017,+0.0100]`, p_bonf=`0.0051`); CoMM B1026 null (`+0.0010`, p=1); `R_D = −0.0053` ns | Effect only on CREMA-D Task_B raw NLL, very small (~0.006 nats), no selectivity gain, disappears on calibration |
| Grid limitation | **GRID_LIMITATION_RECOVERS** | CREMA-D raw `MSCR_EXT R_NLL_B = +0.0037` (CI `[+0.0021,+0.0053]`, p_bonf=`5.71e-05`); CoMM null (`−0.0055`, p=1); `R_D = +0.0002` ns | Tiny effect (~0.004 nats), simultaneously TOST-equivalent within ±0.01, no selectivity gain, vanishes on calibration; upper scale 32/64 selected often |
| Routing / schedule effects | **NO_SIGNIFICANT_ROUTING_SCHEDULE_EFFECT** | all 10 F5 contrasts p_bonf ≥0.0996; no TOST equivalence (wide comm CIs) | Not proven equivalent; confidence intervals wide with n=5 pools |
| Calibration | **CALIBRATION_EXPLAINS_RAW_GAIN** | both significant raw recovery contrasts vanish on `cal_nll`: EXT `+0.0037 raw → +0.0002 cal` (p=1); UNGATED `+0.0058 raw → −0.0014 cal` (p=0.317); all F8 cal contrasts TOST-equivalent | Raw tiny gains are calibration-fragile |
| Optimization degradation | **OPTIMIZATION_DEGRADATION_DOCUMENTED** | CREMA-D all MSCR/VANILLA arms select epoch 1 (100%; 15/15 per task/arm); EXT pen64 15/15, UNGATED pen16 15/15, RELEASED pen0.25 15/15; `L2_FUSION_ALL` CREMA-D Task_B median epoch 2.0; all lr=1e-3 on CREMA-D | Descriptive; per-epoch train/val curves were recorded in Gate 2/4, not persisted for Gate 3 training fits (documented limitation) |

**Bottom line:** formal protocol rules flag small raw-NLL recovery on CREMA-D only for both ungated and extended-grid MSCR; no CoMM recovery, no selectivity (`D`/`R_D`) recovery, no calibrated-NLL recovery, and no significant L2 routing/schedule effect. These are bounded sensitivity findings on exposed outcomes, dominated by tiny effect sizes, calibration fragility, and CREMA-D epoch-1/upper-grid/hyperparameter collapse.
