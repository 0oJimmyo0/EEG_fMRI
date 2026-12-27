# A3-8F Results Tables

**Protocol SHA-256:** `0e3f818a5743958e3cb0e2ec3b7d768d043416570fbd5350f97990d8f725f4d2`  
**Analysis receipt:** `receipts/A3_8F_ANALYSIS_RECEIPT.json`  
**Verification receipt:** `receipts/A3_8F_VERIFY_RECEIPT.json`  
**Evaluation:** 484 same-shape rectangles, 7,744 rows, 10 shapes, union-test only; shape-equal weights; 5 model seeds averaged within shape; 10 shape clusters (`df=9`).

## 1. Primary endpoints — raw `U(FUSE2) = ln2 − NLL` vs 0

One-sided shape t test, Bonferroni m=2 across the two primary tasks, meaningful margin `0.01` nats.

| Task | Mean U | SD | SE | t(9) | p_dir | p_Bonferroni | Sign-flip p | 95% CI | Bonferroni one-sided 95% CI | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| color_mismatch | 0.31894 | 0.19403 | 0.06136 | 5.198 | 0.000283 | 0.000566 | 0.001953 | [0.18014, 0.45774] | [0.18014, 0.45774] | `SUPPORTED_MEANINGFUL_U` |
| texture_mismatch | 0.29915 | 0.19742 | 0.06243 | 4.792 | 0.000492 | 0.000985 | 0.002930 | [0.15793, 0.44038] | [0.15793, 0.44038] | `SUPPORTED_MEANINGFUL_U` |
| combined (descriptive, equal task weight) | 0.30905 | 0.19531 | 0.06176 | 5.004 | 0.000368 | — | 0.002930 | [0.16933, 0.44877] | — | descriptive |

`ADD2` additive control (theoretical bound `U≤0`, `C=0`, strict ranking impossible): raw U = `−0.00000096` for both tasks (p_dir ≈ 1.0); NLL ≈ `0.693148`; AUROC `0.50046/0.50000`; balanced accuracy `0.50010/0.50144`; Exact4 `0`; strict rank `0`.

## 2. Arm metrics on evaluation (seed-averaged, shape-equal)

| Arm / phase | Task | NLL | U | AUROC | Bal. acc | Exact4 | Strict rank | C_bin | B=C/8 | M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FUSE2 raw | color | 0.37421 | 0.31894 | 0.97775 | 0.92887 | 0.80103 | 0.98664 | 43.44943 | 5.43118 | 5.11224 |
| FUSE2 raw | texture | 0.39399 | 0.29915 | 0.97031 | 0.92194 | 0.77928 | 0.93903 | 41.17603 | 5.14700 | 4.84785 |
| FUSE2 raw | combined | 0.38410 | 0.30905 | 0.97403 | 0.92541 | 0.79016 | 0.96283 | 42.31273 | 5.28909 | 4.98005 |
| FUSE2 calibrated | color | 0.20338 | 0.48977 | 0.97775 | 0.92887 | 0.80103 | 0.98664 | 14.77745 | 1.84718 | 1.35741 |
| FUSE2 calibrated | texture | 0.22037 | 0.47278 | 0.97031 | 0.92194 | 0.77928 | 0.93903 | 14.07906 | 1.75988 | 1.28710 |
| FUSE2 calibrated | combined | 0.21187 | 0.48127 | 0.97403 | 0.92541 | 0.79016 | 0.96283 | 14.42826 | 1.80353 | 1.32226 |
| ADD2 raw/calibrated | both | 0.69315 | −0.000001 | 0.500 | 0.501 | 0.000 | 0.000 | ≈0 | ≈0 | ≈0 |

Identity check `NLL = ln2 − C/8 + M`: max error `1.64e-16` for ADD2; exact per-orientation groups verified. Calibration (positive temperature, fit on calibration only) flattens overconfident FUSE2 logits, reducing magnitude penalty `M` from ≈5.1→1.36 and B from ≈5.4→1.85, increasing U; AUROC/balanced accuracy/Exact4/strict rank are monotone-invariant.

## 3. Paired FUSE2 − ADD2 contrasts

Shape-level paired t (`df=9`) on seed-averaged U, two-sided; secondary family (2 tasks × 2 phases = 4) Bonferroni reported.

| Phase | Task | Mean diff | SD | t(9) | p_two | p_Bonferroni(m=4) | 95% CI |
|---|---|---:|---:|---:|---:|---:|---|
| raw | color | 0.31894 | 0.19403 | 5.198 | 0.000566 | 0.002262 | [0.18014, 0.45774] |
| raw | texture | 0.29915 | 0.19742 | 4.792 | 0.000985 | 0.003939 | [0.15793, 0.44038] |
| raw | combined | 0.30905 | 0.19531 | 5.004 | 0.000735 | — | [0.16933, 0.44877] |
| calibrated | color | 0.48977 | 0.06762 | 22.904 | 2.74e-09 | 1.10e-08 | [0.44139, 0.53814] |
| calibrated | texture | 0.47278 | 0.07067 | 21.154 | 5.53e-09 | 2.21e-08 | [0.42222, 0.52334] |
| calibrated | combined | 0.48127 | 0.06861 | 22.182 | 3.64e-09 | — | [0.43219, 0.53036] |

## 4. Shape-stratified rectangle bootstrap (`B=2,000`, seed `20261227`) and leave-one-shape-out

Bootstrap resamples rectangles within shape; both tasks/orientations and all arms/seeds share resamples, preserving dependence.

| Endpoint | Task | Bootstrap mean | 95% percentile CI | One-sided 95% lower (p5) | LOSO full mean | LOSO min–max | LOSO all >0 |
|---|---|---:|---|---:|---:|---|---|
| FUSE2 raw U | color | 0.31859 | [0.22831, 0.40041] | 0.24461 | 0.31894 | 0.29730–0.36950 | yes |
| FUSE2 raw U | texture | 0.29893 | [0.20753, 0.38030] | 0.22478 | 0.29915 | 0.28090–0.34860 | yes |
| FUSE2 raw U | combined | 0.30875 | [0.21839, 0.39050] | 0.23483 | 0.30905 | 0.28920–0.35900 | yes |
| FUSE2 calibrated U | color | 0.48961 | [0.45797, 0.51779] | 0.46360 | 0.48977 | 0.48180–0.50720 | yes |
| FUSE2 calibrated U | texture | 0.47269 | [0.44036, 0.50195] | 0.44587 | 0.47278 | 0.46600–0.48920 | yes |
| FUSE2 calibrated U | combined | 0.48115 | [0.44905, 0.50968] | 0.45498 | 0.48127 | 0.47440–0.49820 | yes |
| FUSE2−ADD2 raw U | color/texture | same as FUSE2 vs 0 (ADD2 ≈ −1e-6) | [0.22831, 0.40041] / [0.20753, 0.38030] | 0.24461 / 0.22478 | 0.31894 / 0.29915 | all >0 | yes |
| FUSE2−ADD2 calibrated U | color/texture | 0.48961 / 0.47269 | [0.45797, 0.51779] / [0.44036, 0.50195] | 0.46360 / 0.44587 | 0.48977 / 0.47278 | all >0 | yes |

## 5. Controls

| Control | Result |
|---|---|
| Chance reference | NLL=ln2, U=0, AUROC/balanced/accuracy=0.5, independent Exact4=1/16, continuous iid strict-rank reference 1/6, constant-score strict=0 |
| Unimodal zero-slot (slot1 zero / slot2 zero, all arms) | Max shape U `−1.20e-05` (≤1e-6 bound); every arm/slot/task NLL≥ln2; FUSE2 zero-slot raw U −4.69 to −6.39; AUROC 0.5 |
| Nuisance-only metadata lookup (shape + unordered source-seed pair, Laplace+1, fit-only) | U `−0.00875` color, `−0.00890` texture; AUROC `0.5137/0.5143`; exact4 `0.0777/0.0765`; p_dir `0.968/0.961`; no positive advantage |
| Filename-token oracle audit (excluded) | Target attributes in filenames recover 100% labels; excluded from model input and legitimate controls |
| Slot-swap diagnostics | Manifest symmetric orientations; ADD2 mean |s(x,y)−s(y,x)| ≈0.000; FUSE2 raw mean gap 2.10–3.86 logits, max 14.3–26.0; orientation-0 vs orientation-1 U: color 0.3310 vs 0.3069, texture 0.3067 vs 0.2916 (both positive; primary averages both orientations equally) |
| Randomized orientation null (5 masks × 5 model seeds, FUSE2 raw) | color U `−5.0807` (NLL 5.774, AUROC 0.502, exact4 0.401, strict 0.496); texture U `−4.8154` (NLL 5.509, AUROC 0.504, exact4 0.393, strict 0.473); p_dir ≈1 |
| ADD2 algebraic checks | max per-group |C_q| `3.58e-07` ≤1e-5; max group NLL violation below ln2 `0.0`; max group U `−1.94e-11`; strict-rank count `0`; identity max error `1.64e-16` |

## 6. Selected models (`A3-8F` frozen protocol)

| Arm / seed | Selected lr | Selected epoch | Selection raw NLL | Temperature T |
|---|---:|---:|---:|---:|
| ADD2 / 42 | 0.003 | 23 | 0.693149 | 20.0855 (upper bound exp[3]) |
| ADD2 / 1027 | 0.001 | 46 | 0.693149 | 20.0855 |
| ADD2 / 3407 | 0.001 | 52 | 0.693148 | 20.0855 |
| ADD2 / 67 | 0.003 | 19 | 0.693148 | 20.0855 |
| ADD2 / 666 | 0.003 | 34 | 0.693147 | 20.0855 |
| FUSE2 / 42 | 0.003 | 28 | 0.210483 | 3.2746 |
| FUSE2 / 1027 | 0.003 | 12 | 0.268270 | 2.9487 |
| FUSE2 / 3407 | 0.003 | 17 | 0.209680 | 2.9968 |
| FUSE2 / 67 | 0.003 | 5 | 0.279593 | 1.8719 |
| FUSE2 / 666 | 0.003 | 20 | 0.244319 | 3.3257 |

20/20 candidates trained, 10/10 selected, encoder-initialization parity across arms true for every seed, parameter counts `ADD2=74,244`, `FUSE2=82,370`.

## 7. Gates and verdict

- All gate checks true: manifest/packing/split/certificates, metadata isolation, unimodal bound, nuisance-only null, orientation null, additive bounds.
- Verdict: **`A3_8F_PRIMARY_SUPPORTED_BOTH_TASKS`**; `meaningfully_extends_A3_8D = true` under the predeclared rule (gates pass, both primary tasks ≥0.01 with Bonferroni one-sided p<0.05, calibrated U>0 in both tasks).
- Scope limits: cached CoMM single-modality image features in two slots (not image-text/multimodal); all evaluation attribute combinations historically occur in union-train via other cached renders; only 10 shape clusters; no external evaluation/manuscript/ICME/Paper B.
