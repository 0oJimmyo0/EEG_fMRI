# PB-NEURO-3A Report — Disagreement-Only Selective Correction with Asymmetric Risk

**Classification:** `PB-NEURO-3A COMPLETE_VERIFIED — PRIMARY SEL_M_A−B AND ALL FOUR MECHANISM CONTRASTS INCLUDE ZERO ON BOTH GRU AND TCN`

- **Base HEAD:** `d5cd232e10d8ed7ab89714ab46bb677d4bd96fda` (`codex/acmmm-robust-fusion`).
- **Pre-execution freeze commit:** `92a76232d0c93c76c96e040d21d67890382442d7`; protocol `PB_NEURO3A_PROTOCOL_FROZEN.json` SHA-256 `536decf92e30ab9d72bbbe64e702f763d17542fcf6eae717e474abe285ee6cbe` (`PB_NEURO3A_PROTOCOL_FREEZE_VERIFICATION.json`).
- **Scope:** full nonsealed HMC `90/20/20` (117,227 epochs; 21 sealed untouched); 3 checkpoints `[2027,2028,2029]` × 5 paired seeds `[42,1027,3407,67,666]` (15 runs/arm). Reused 2C final calibrated `C`, `H`, `mod`, `B` (`WAVG`), and `A` (`MG add_dis_conf`) with exact `0.0` F1 parity; reused 2C fold-disjoint outer OOF expert probabilities; refit `B_f` and `A_f` strictly inside outer 3-fold training folds (60 subjects; zero outer-held-out labels).
- **Disclosure (head-level cross-fitting only):** Frozen upstream CMJ-0B encoders saw `source_train` during historical training; validation informed historical checkpoint selection.

## 1. Disagreement headroom diagnostics (calibrated, mean per run)

| Family | Split | Pair | Disagree | (+) J-only | (−) B-only | Both Wrong (diff) | Stable Dis | Trans Dis | Oracle ΔF1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| GRU | validation | A vs B | 458.5 | 223.1 | 189.9 | — | — | — | +0.0143 |
| GRU | validation | C vs B | 1,700.3 | 589.9 | 915.9 | — | — | — | +0.0391 |
| GRU | dev_test | A vs B | 451.1 | 221.6 | 186.7 | — | — | — | +0.0139 |
| GRU | dev_test | C vs B | 1,584.7 | 596.0 | 824.5 | — | — | — | +0.0396 |
| TCN | validation | A vs B | 531.5 | 254.2 | 215.1 | — | — | — | +0.0166 |
| TCN | validation | C vs B | 1,709.5 | 613.2 | 901.1 | — | — | — | +0.0402 |
| TCN | dev_test | A vs B | 506.8 | 242.3 | 215.2 | — | — | — | +0.0152 |
| TCN | dev_test | C vs B | 1,555.3 | 585.4 | 816.5 | — | — | — | +0.0384 |

Full participant coverage, both-wrong, and stable/transition counts are in `PB_NEURO3A_HEADROOM_TABLE.csv`.

## 2. Main comparison (`dev_test`, 20 participants, 15 paired runs)

Compact 3-class selective MLP (`82 → 64 → 32 → 3`, **7,491 params** matched across fused and multimodal; fused `[0:61]`, 2C `dis_conf` `[61:82]` zero-masked for `SEL_F`). Score `s = q+ − λ q−`, switch only when `argmax(J) != argmax(B)` and `s > τ` (validation-selected `τ`, ties favor higher `τ`).

| Arm | GRU F1 [95% CI] | GRU NLL | GRU poolECE | GRU partECE | GRU FCR | TCN F1 [95% CI] | TCN NLL | TCN poolECE | TCN partECE | TCN FCR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H | 0.7533 [0.7239, 0.7801] | 0.5081 | 0.0233 | 0.0553 | 10.28 | 0.7552 [0.7292, 0.7801] | 0.5142 | 0.0130 | 0.0559 | 10.93 |
| C | 0.7393 [0.7114, 0.7660] | 0.5359 | 0.0119 | 0.0564 | 14.74 | 0.7393 [0.7114, 0.7660] | 0.5359 | 0.0119 | 0.0564 | 14.74 |
| B (`WAVG`) | 0.7545 [0.7257, 0.7812] | 0.5036 | 0.0207 | 0.0551 | 10.65 | 0.7570 [0.7306, 0.7822] | 0.5061 | 0.0127 | 0.0558 | 11.24 |
| A (`add_dis_conf`) | 0.7560 [0.7278, 0.7824] | **0.4963** | 0.0170 | 0.0527 | 10.98 | 0.7571 [0.7305, 0.7825] | **0.5008** | 0.0121 | 0.0543 | 11.27 |
| CONF_A | 0.7561 [0.7278, 0.7827] | 0.5025 | 0.0204 | 0.0556 | 10.89 | 0.7569 [0.7301, 0.7824] | 0.5059 | 0.0128 | 0.0564 | 11.24 |
| SEL_F_A | 0.7558 [0.7272, 0.7822] | 0.5026 | 0.0205 | 0.0556 | 10.72 | 0.7574 [0.7313, 0.7823] | 0.5056 | 0.0126 | 0.0562 | 11.02 |
| **SEL_M_A** | 0.7559 [0.7273, 0.7825] | 0.5025 | 0.0203 | 0.0556 | 10.77 | 0.7572 [0.7307, 0.7825] | 0.5059 | 0.0128 | 0.0562 | 11.06 |
| SEL_M_A (λ=1.5) | 0.7557 [0.7271, 0.7823] | 0.5026 | 0.0205 | 0.0557 | 10.80 | 0.7576 [0.7311, 0.7829] | 0.5058 | 0.0126 | 0.0561 | 11.09 |
| SEL_M_A (λ=2.0) | 0.7558 [0.7273, 0.7823] | 0.5026 | 0.0205 | 0.0557 | 10.76 | 0.7575 [0.7310, 0.7828] | 0.5058 | 0.0126 | 0.0560 | 11.09 |
| CONF_C | 0.7544 [0.7256, 0.7811] | 0.5038 | 0.0207 | 0.0551 | 10.68 | 0.7569 [0.7306, 0.7820] | 0.5062 | 0.0127 | 0.0559 | 11.25 |
| SEL_F_C | 0.7545 [0.7256, 0.7814] | 0.5040 | 0.0216 | 0.0555 | 10.52 | 0.7569 [0.7304, 0.7825] | 0.5069 | 0.0132 | 0.0558 | 10.83 |
| SEL_M_C | 0.7553 [0.7269, 0.7817] | 0.5037 | 0.0215 | 0.0554 | 10.58 | 0.7574 [0.7312, 0.7826] | 0.5070 | 0.0135 | 0.0555 | 10.79 |

## 3. Primary and mechanism contrasts (paired participant bootstrap, 10,000 draws; Holm-4)

| Contrast | GRU ΔF1 [95% CI] | Pos/Neg | raw p | Holm-4 | TCN ΔF1 [95% CI] | Pos/Neg | raw p | Holm-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SEL_M_A − B (primary)** | +0.0014 [-0.0003, +0.0032] | 12/8 | 0.1266 | — | +0.0003 [-0.0013, +0.0019] | 10/10 | 0.7231 | — |
| SEL_M_A − A | -0.0002 [-0.0012, +0.0007] | 9/11 | 0.7565 | 1.0000 | +0.0001 [-0.0008, +0.0011] | 9/11 | 0.7841 | 1.0000 |
| SEL_M_A − SEL_F_A | +0.0001 [-0.0003, +0.0005] | 11/9 | 0.6831 | 1.0000 | -0.0002 [-0.0009, +0.0005] | 11/9 | 0.6323 | 1.0000 |
| SEL_M_C − B | +0.0008 [-0.0013, +0.0031] | 12/8 | 0.4914 | 1.0000 | +0.0005 [-0.0012, +0.0020] | 12/8 | 0.5457 | 1.0000 |
| SEL_M_A − SEL_M_C | +0.0006 [-0.0004, +0.0016] | 11/9 | 0.2704 | 1.0000 | -0.0002 [-0.0010, +0.0006] | 9/11 | 0.6581 | 1.0000 |
| SEL_M_A − CONF_A | -0.0003 [-0.0009, +0.0003] | 10/10 | 0.3784 | — | +0.0003 [-0.0004, +0.0011] | 10/10 | 0.3710 | — |
| SEL_M_C − CONF_C | +0.0009 [-0.0012, +0.0032] | 12/8 | 0.4354 | — | +0.0006 [-0.0012, +0.0021] | 14/6 | 0.5071 | — |
| SEL_M_C − SEL_F_C | +0.0008 [-0.0002, +0.0018] | 12/8 | 0.1326 | — | +0.0005 [-0.0004, +0.0014] | 11/9 | 0.2770 | — |
| A − B | +0.0015 [-0.0009, +0.0043] | 12/8 | 0.2480 | — | +0.0002 [-0.0023, +0.0025] | 10/10 | 0.8861 | — |
| C − B | -0.0152 [-0.0233, -0.0068] | 5/15 | 0.0008 | — | -0.0176 [-0.0249, -0.0110] | 2/18 | 0.0002 | — |

## 4. Switch diagnostics (vs `B`, mean per run)

| Family | Arm | Disagree | Switched | Corrected | Introduced | Net | Switch Prec | Oracle Cap | Stable Net | Trans Net |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | A | 451.1 | 451.1 | 221.6 | 186.7 | +34.9 | 0.491 | 1.000 | +7.3 | +18.3 |
| GRU | CONF_A | 451.1 | 395.2 | 197.3 | 161.1 | +36.3 | 0.499 | 0.890 | +12.8 | +15.2 |
| GRU | SEL_F_A | 451.1 | 329.9 | 163.7 | 135.3 | +28.4 | 0.496 | 0.739 | +11.4 | +9.4 |
| GRU | SEL_M_A | 451.1 | 336.0 | 169.8 | 135.5 | +34.3 | **0.505** | 0.766 | +14.3 | +11.3 |
| GRU | CONF_C | 1,584.7 | 8.4 | 3.4 | 4.1 | -0.7 | 0.405 | 0.006 | -0.9 | +0.7 |
| GRU | SEL_F_C | 1,584.7 | 234.7 | 111.2 | 101.4 | +9.8 | 0.474 | 0.187 | +5.0 | -4.0 |
| GRU | SEL_M_C | 1,584.7 | 312.5 | 155.9 | 128.4 | +27.5 | 0.499 | 0.262 | +12.5 | +3.9 |
| TCN | A | 506.8 | 506.8 | 242.3 | 215.2 | +27.1 | 0.478 | 1.000 | +16.7 | +8.5 |
| TCN | CONF_A | 506.8 | 391.3 | 186.5 | 167.1 | +19.3 | 0.476 | 0.769 | +9.8 | +6.5 |
| TCN | SEL_F_A | 506.8 | 353.7 | 172.9 | 147.7 | +25.3 | **0.489** | 0.714 | +20.2 | +0.4 |
| TCN | SEL_M_A | 506.8 | 315.0 | 151.1 | 135.9 | +15.2 | 0.480 | 0.623 | +11.9 | +0.0 |
| TCN | CONF_C | 1,555.3 | 7.1 | 3.0 | 3.1 | -0.1 | 0.425 | 0.005 | -0.2 | +0.7 |
| TCN | SEL_F_C | 1,555.3 | 232.0 | 105.8 | 104.1 | +1.7 | 0.456 | 0.181 | +0.5 | -6.1 |
| TCN | SEL_M_C | 1,555.3 | 334.4 | 158.7 | 145.2 | +13.5 | 0.474 | 0.271 | +5.6 | -1.8 |

Full risk-coverage curves are in `PB_NEURO3A_RISK_COVERAGE_TABLE.csv`. The 2C pooled-vs-participant-mean ECE and exact transition-net clarification note is in `PB_NEURO2C_CLARIFICATION_NOTE.md`.

## 5. Verification & resources

- **Independent verification:** `PB_NEURO3A_VERIFY_RECEIPT.json` — **`all_passed: true`, `7/7` checks**, 0 failures, zero `pbneuro3a_*` imports (`pbneuro3a_verify.py`, job `15608693`, 18s total, `0:0`):
  - Protocol & code hashes: PASS (`bad_hashes=[]`).
  - Exact 2C final parity (`H`, `C`, `B`, `A`): PASS (`max_f1_parity_err=0.0`).
  - Outer 3-fold `B_f` disjoint replay: PASS (`max_oof_b_diff=0.0`).
  - Selector capacity (`7,491`), `q3` replay (`1.79e-7`), prefix/future perturbation (`feat=0.0`, `q3=0.0`), switch-rule exactness & never-switch endpoint (`tau=1.01`): PASS.
  - Metrics, bootstrap & Holm-4 replay: PASS (`max_metric_err=0.0`, `max_boot_err=0.0`).
  - Genuine mutation tests: PASS (`8/8` rejected). Public hygiene: PASS (`0` subject-ID leaks).
- **Resources** (`PB_NEURO3A_RESOURCE_ACCOUNTING.json`): `batch_gpu`/`neurogroup_acc`, max 2 A6000s, `794 s` = **`0.2206 / 35.0` GPU-hours**, `0.8822` Slurm CPU core-h, peak RSS **`2.60 / 64` GiB**, private storage **`516,400,388 B` (`0.481 / 35.0` GiB, 698 files)**. Zero failures, retries, downloads, installs, encoder retraining, or sealed access.

## 6. Limitations

- **Head-level cross-fitting only:** Frozen upstream CMJ-0B encoders saw `source_train` during historical training; validation informed historical checkpoint selection.
- **Null primary & mechanism contrasts:** Although disagreement headroom is real (`+0.014` to `+0.040` oracle F1) and `SEL_M_A` slightly increases GRU switch precision (`0.491 → 0.505`) and stable-interior net gain (`+7.3 → +14.3`), overall participant macro-F1 contrasts vs `B`, `A`, `SEL_F_A`, `CONF_A`, and `SEL_M_C` all include zero on both backbones. Hard-switching back to `B` also discards `A`'s NLL advantage (`0.4963 → 0.5025` GRU; `0.5008 → 0.5059` TCN).
- **Single cohort (20 dev participants):** Uncertainty is participant-bootstrap only; no external replication yet.
- **Minor unused files note:** Two unused scratch files (`pbneuro3a_clarify_2c.py`, `pbneuro3a_oof.py`) were committed in the freeze commit and are not imported or executed anywhere.

## 7. Stop state

STOP after PB-NEURO-3A. No automatic redesign or unauthorized subsequent stage executed.
