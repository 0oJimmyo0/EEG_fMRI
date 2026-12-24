# A2-S7C-R2 Versioned Erratum — CoMM Supervised PCA Correction and R1 Prose Correction

**Status:** `A2S7CR2_COMM_V2_CORRECTED`  
**Supersedes for A2-S7C CoMM supervised and dependent projection reporting:** historical A2-S7C and A2-S7CR (D4-v2) CoMM supervised outputs, selections, flags and all dependent summaries. Non-CoMM A2-S7CR A2-S5 outputs are unchanged.
**Starting HEAD:** `36c85dcee5d827bf2f20429374c756605971b89d`  
**Correction version:** `a2s7cr2_comm_v2`

## 1. Verified defect and root cause

Historical `a2s7c_core.py:load_comm_seed_data()` line 88 used
`pf["Z1_train_all"][p_va[:, 1]]` for inner-validation modality-2 features instead of
`pf["Z2_train_all"][p_va[:, 1]]`. Modality-2 validation images were transformed through the modality-1 inner-PCA basis/mean. Source scan found the defect at the reported line; `a2s7cr_core.py:117` contains an intentional audit-only replica used by A2-S7CR, and all shared A2-S4/A2-S5/A2-S6B/A2-S7C production paths use modality-matched transforms. The new additive loader `a2s7cr2_comm_v2.load_comm_seed_data_v2` differs from historical only at line 46 (`Z2_train_all`); historical code was untouched.

## 2. Task 1 qualification and selection gate

- Independent zero-production-import reconstruction of source-image identities, pair pools, labels, PCA fit populations, coordinates, centering and split isolation across all 10 generation seeds matched production corrected arrays with **0.0 max feature/PCA parity error** (tolerance 1e-10); historical-vs-corrected Z2 validation basis difference was at least 17.51 max abs. Sentinel modality-swap, basis-substitution, PCA sign/rotation, pair-permutation and evaluation-leakage controls were all detected. Gate receipt `A2S7CR2_TASK1_PREPROCESSING_QUALIFICATION_RECEIPT.json`.
- Selection gate (`A2S7CR2_TASK2_SELECTION_GATE_RECEIPT.json`): **140/140** CoMM selection records exposed; same-platform corrected vs historical-buggy control changed **120/140** (all 120 non-U1 records: 20 each for U2, ADD, CONCAT, RES, LRTF, MIF). **U1 negative control: 0/20 changed; exact metadata/grid equality** because U1 ignores modality 2. Against stored historical GPU metadata, U1 also matched exactly in hp/epochs for all 20 records (mean val NLL diff ~6.7e-9 numerical precision).
- Historical stored vs corrected R2 selection changes: ADD 19/20 any config change, CONCAT 19/20, RES 18/20, LRTF 20/20, MIF 18/20, U2 19/20, U1 0/20; all 140 records were recomputed.

## 3. Corrected numerical results

- Recomputed 420 corrected CoMM outer models and 420 D4-v2 cases (preserving S7C-R outer-coordinate teacher-target correction and fixed student inner validation basis). Non-CoMM outputs identical R1→R2 (max diff 0.0 in cells, D4 contrasts, metrics, KL, teacher quality and strata).
- Prediction logit changes historical A2-S7C → R2 over 420 CoMM cases (all architectures, seeds, init seeds):
  - FULL: changed 379/420; max abs 281.414, mean abs 2.140, median case max 3.306.
  - D1: 372/420; max 59.447, mean 1.849. D2: 372/420; max 61.147, mean 1.874. D3: 371/420; max 172.114, mean 2.235. D4: 416/420; max 201.024, mean 2.228.
- Global primary counts (historical A2-S7C / R1 D4-v2 / R2 final):
  - strict simultaneous disagreement cells: **12 → 12 → 16 /96**
  - practical-both cells: **12 → 12 → 16 /96**
  - opposite-direction cells: **0 → 0 → 0**
  - practical positive G: **47 → 47 → 47 /96**; negative G **0 → 0 → 0**
  - D4 contrasts: **7 reductions → 7 reductions**; **3 increases → 5 increases** (72 cells, remainder inconclusive).
- Ten A2-S7C primary cell classification changes R1→R2 (all CoMM; non-CoMM unchanged):
  - 4 newly strict/practical-both reliance–utility disagreement cells: `comm_share LRTF D3/D4`, `comm_share MIF D3/D4`.
  - 3 `comm_synergy LRTF D1/D2/D3` changed G classification from practical-positive to inconclusive.
  - 3 `comm_synergy MIF D1/D2/D4` changed G classification from inconclusive to practical-positive.
- Four CoMM D4 contrast classification changes: `comm_share MIF D4−D1` and `D4−D2` inconclusive→practical increase; `comm_synergy LRTF D4−D3` inconclusive→practical increase; `comm_synergy MIF D4−D3` increase→inconclusive.
- Teacher-quality flags changed in 14 CoMM task×arch rows: competitive instance counts changed in 3 rows (`comm_share RES 4→6`, `comm_share U1 10→0`, `comm_synergy MIF 2→5`); unstable counts changed in 3 rows (`comm_share ADD 10→9`, `comm_share RES 10→9`, `comm_synergy MIF 10→9`). R2 stratum counts: competitive 0 strict/practical (64/96 empty); noncompetitive 15 strict/practical (4 empty); stable 0 (80 empty, 8 insufficient); unstable 15 (0 empty).
- KL decomposition R2 CoMM rows: 56/56 rows positive KL distortion; 38/56 rows negative teacher-error alignment; all identities residual ≤1e-10 (max KL identity error global 3.16e-14).
- **R1 prose correction (Task 4):** A2-S7CR prose incorrectly described MIF K=20 centered-logit rank bound as 2. Correct reconstruction: MIF K=20 has `fusion_output_dim=3`, so bound `min(3+1, 19)=4`. Binary K=2 scalar heads (`output_dim=1`, K−1=1, bound 1) are not multiclass bottlenecks; MIF K=6 and K=10 scalar `output_dim=1` are multiclass bottlenecks (bounds 2 and 2 vs 5 and 9); MIF K=20 bound 4, LRTF K=20 bound 6, CONCAT K=20 bound 12 are multiclass low-dimensional bottlenecks. Architecture specs unchanged. Task 4 receipt: `A2S7CR2_TASK4_ARCHITECTURE_AUDIT_RECEIPT.json` (param counts all match, optimizer coverage all, finite gradients, finite-difference max error ≤3e-10).

## 4. Reporting rule

Use R2 corrected values for all CoMM supervised/selection/projection/full/D1–D4/strata/classification claims. Historical A2-S7C and R1 A2-S7CR CoMM outputs remain archived as historical records. Non-CoMM A2-S7CR corrected outputs remain valid and unchanged.
