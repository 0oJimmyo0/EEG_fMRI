# A3-8D Scientific Report — Matched Quartet Training

**Date:** 2026-12-27  
**Branch/HEAD:** `codex/acmmm-audit` / starting `9a54e05089c96512681cb0dcc490e9e959fe1996`  
**Status:** `A3_8D_COMPLETE_VERIFIED_STOP_AFTER_A3_8D`  
**Scope:** cached CREMA-D quartet manifests/A3-8B architectures only; CPU-only; no downloads, installs, sealed access, expansion, manuscript, ICME, or Paper B work.

## 1. Preflight, freeze and analytical certification

- **Preflight:** `A3_8D_PREFLIGHT_VERIFIED`; exact A3-8C manifest hashes, weights, speaker/clip isolation; A3-8B architecture parameter counts and all 25 original checkpoint hashes preserved; SynIB pin `3f3d3b86…` preserved. Previous cached-feature development exposure documented before training (`A3_8D_PREFLIGHT_ANALYTICAL_DIAGNOSTICS.md`).
- **Freeze:** `A3_8D_FROZEN_PROTOCOL.json` (`0d848fc5bf50150d0317f498d849da5ba2b7899dd78797d6a2362c946111e3d8`) frozen before training outcomes. Roles fixed: `source_train=fit`, `source_select=selection`, `source_assess=calibration`, `development_assess=evaluation`.
- **Exact diagnostic identities** for `C=s01+s10−s00−s11`: `NLL=ln2−C/8+mean(logcosh(s/2))`, `U=ln2−NLL=C/8−mean(logcosh(s/2))`, and `U=B−M` with interaction benefit `B=C/8` and magnitude penalty `M=mean logcosh(s/2)`. Analytical verification max identity error `4.44e-16`.
- **Additive bounds certified:** additive binary logits have `C=0`, `NLL>=ln2`, `U<=0`; strict ranking `min(s01,s10)>max(s00,s11)` is impossible (would imply `C>0`); max accuracy ≤75%. Trained ADD2 empirically obeyed per-speaker `U<=0` on all 385 speaker-role-seed combinations (max U `−1.94e-5`, 0 violations).

## 2. Training execution

50 deterministic candidate fits (5 arms × 5 seeds × 2 learning rates) were run; 25 checkpoints selected by weighted `source_select` raw binary NLL, and temperatures fitted on `source_assess` only. Encoder initialization parity across arms per seed passed; representative training replays matched histories/states exactly (`0.0`). All new checkpoints are under private stage `paper_a-a3_8d`; A3-8B/artifacts untouched.

## 3. Results on development primary quartets

Speaker-equal, seed-averaged over 14 speakers; primary family four interaction-capable arms with one-sided Bonferroni m=4 and meaningful margin 0.01 nats (full table in `A3_8D_RESULTS_TABLE.md`):

| Arm | Raw U | one-sided p_bonf / decision | Raw NLL | AUROC | Bal. acc | Exact4 | Strict | C_bin | B / M | Cal. U |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADD2 | −0.0002 | baseline | 0.6934 | .502 | .505 | .000 | .000 | 0.000 | .000/.000 | −0.000 |
| ADD7 | 0.0490 | .182; NOT_SUPPORTED | 0.6442 | .709 | .653 | .225 | .330 | 1.461 | .183/.134 | 0.0572 |
| ADD7_BIN | 0.0535 | .0545; NOT_SUPPORTED | 0.6396 | .697 | .651 | .197 | .327 | 1.124 | .141/.087 | 0.0511 |
| FUSE2 | **0.0735** | **.00125; SUPPORTED_MEANINGFUL_U** | 0.6197 | .734 | .669 | .270 | .357 | 0.987 | .123/.050 | 0.0670 |
| FUSE7 | 0.0649 | .0678; NOT_SUPPORTED | 0.6283 | .720 | .647 | .228 | .340 | 1.341 | .168/.103 | 0.0618 |

- **Interaction presence:** all four interaction-capable arms have positive raw U, positive `C_bin` (Bonferroni m=5 p<0.001), non-zero strict-ranking rates (.327–.357 vs ADD2 exactly .000), and 95% CIs above zero for calibrated U (.051–.067). Under the strict predeclared primary family (m=4, one-sided), **only FUSE2 is SUPPORTED_MEANINGFUL_U**; ADD7, ADD7_BIN, FUSE7 are positive trends below the m=4 threshold. ADD2 confirms the additive ceiling (`U<=0`, class contrast zero, strict ranking 0).
- **Predictive utility is modest:** best arm FUSE2 reduces NLL from chance .6931 to .6197 (U .0735), AUROC .734, balanced/quartet accuracy .669, exact4 .270, strict ranking .357; all arms remain far from solving quartets (exact4 ≤.270, strict ranking ≤.357).
- **Taxonomy:** additive binary ADD2 has zero `C_bin` and zero class contrast; additive seven-class arms ADD7/ADD7_BIN have zero class-wise mixed contrast (`4.77e-7`) yet probability-sum collapse produces positive binary `C_bin` (+1.46/+1.12), demonstrating nonlinear collapse creates an interaction-capable binary decision from additive class logits. Nonlinear fusion FUSE2/FUSE7 also have non-zero class contrasts (max abs 2.60/2.42) and best U/calibration. FUSE2's advantage comes from both benefit `B=.123` and the smallest magnitude penalty `M=.050`.
- **Supervision:** ADD7 vs ADD7_BIN identical seven-logit architecture shows no significant difference in raw/calibrated U (raw `ADD7−ADD7_BIN=−0.0045`, Bonferroni m=10 p=1; calibrated `+0.0061`, p=1). FUSE2 vs FUSE7 raw difference `+0.0086` is not Bonferroni significant (p=1) though FUSE2 is the only arm clearing primary m=4. No claim that extra class supervision is necessary for the observed interaction signal.
- **Arm contrasts:** calibrated U shows all four interaction-capable arms significantly above ADD2 after exploratory m=10 (all p_bonf≤.020); raw U shows only FUSE2−ADD2 significant after m=10 (p=.006); pairwise differences among interaction-capable arms are all not detected.
- **Variants:** sentence-matched and intensity-token-matched evaluations preserve positive U for all interaction arms (sentence U .046–.082; intensity .032–.053; ADD2 ≤0), with limitations (sentence 13/13 speakers/only `IEO`; intensity 62/14 speakers/only `XX`; non-XX zero-feasible). Negative-emotion-equal weights leave results unchanged (|ΔU|<3e-4).
- **Collapse/optimization:** hard argmax gives accuracy .636–.646/exact4 .139–.185 for seven-logit arms; linear collapse is near chance (AUROC .495–.582, exact4 0, calibrated U ~0). ADD2 optimization stalls late (selected epoch mean 83.4) near ln2 with tiny logits (`rms_s` near zero); interaction arms select early (mean 1.2–4.2 epochs) and show large train→dev gap (train U .275–.408 vs dev .049–.074), indicating overfitting/feature finite-sample limits rather than failure to optimize the training objective.

## 4. Controls and negative controls

- **Chance:** p=0.5 gives NLL .6931, U 0, AUROC/balanced .5, exact4 0 (independent random reference .0625), strict ranking 0 (iid continuous reference .1667).
- **Unimodal ablations (video-only/audio-only zero modality):** every trained arm has AUROC=balanced=.500, exact4=0, strict=0, U negative (`−0.116..−0.007`). This matches exact unimodal chance and shows the learned interaction is not a one-modality artifact.
- **Metadata controls:** all source-train lookup cues (same speaker/recording/sentence/intensity/donor reuse/combined) have AUROC/balanced .500 and negative U (`−2.375..−0.008` on primary); target emotion-token leakage is flagged/excluded.
- **Within-quartet randomized orientation negative control:** across 25 model-seed × orientation-mask combinations per arm, raw U is negative for every arm (`−0.0002` ADD2, `−0.0425..−0.1180` interaction arms), AUROC ~.51–.52, exact4 .108–.140, strict ranking ~.185–.193. True orientation alignment is therefore necessary for the positive U/ranking signal.

## 5. Frozen A3-8B checkpoint controls: prevalence vs calibration vs ranking vs retraining

All controls fit only on matched `source_assess` primary quartets (and source_assess prevalence), never on evaluation labels. Source_assess prevalence shifts from original `0.1664` to matched `0.5` (`Δlogit=+1.6113`). Full 25-model table is in `A3_8D_RESULTS_TABLE.md`.

- **Original calibration** on matched development gives NLL .870–.995, U −.177..−.301 for interaction arms (AUROC .583–.626, strict .029–.115, exact4 0).
- **Prior-odds correction** alone reduces NLL by .127–.242 (paired speaker CIs exclude 0 for every arm) and raises U to −.050..+.020; **temperature+intercept recalibration** reduces NLL by .199–.300 (e.g. ADD7 .870→.671, FUSE7 .916→.669) and yields small positive U for ADD7/ADD7_BIN/FUSE2/FUSE7 (.0097–.0237), but **AUROC and strict ranking are exactly invariant across positive-slope calibrations (max Δ=0.0)** and exact4 remains ≤.044.
- Thus prevalence/calibration explains much of the frozen-model NLL gap, **ranking does not change under recalibration**, and **retraining** produces the larger ranking/interaction gains (AUROC .697–.734, strict .327–.357, exact4 .197–.270 vs frozen recalibrated exact4 ≤.044). Retraining effects are separable from prevalence/intercept effects.

## 6. Separate conclusions

1. **Interaction presence:** `PARTIAL_SUPPORT` — FUSE2 is `SUPPORTED_MEANINGFUL_U` under the frozen primary family; ADD7, ADD7_BIN, FUSE7 have positive raw/calibrated U, positive interaction contrast, and strict ranking above ADD2 but do not pass m=4 primary threshold. ADD2 additive ceiling confirmed.
2. **Predictive utility:** `MODEST_POSITIVE` — all interaction-capable arms improve over chance/additive, but exact quartet and strict-ranking rates remain modest; no near-perfect interaction solver.
3. **Taxonomy:** `SUPPORTED` — additive binary cannot rank/beat ln2 or strict-rank; additive seven-class logits have zero class-wise mixed contrast yet nonlinear probability-sum collapse yields binary interaction; nonlinear fusion yields nonzero class interactions and the strongest primary arm.
4. **Supervision:** `NO_SIGNIFICANT_DIFFERENCE` between ADD7 and ADD7_BIN on matched quartets; seven-class supervision is not proven necessary relative to binary supervision with identical seven logits.
5. **Distribution shift:** `SEPARABLE_PREVALENCE_AND_RANKING_EFFECTS` — frozen A3-8B recalibration is dominated by prevalence/intercept/slope NLL calibration while ranking is invariant; new training improves ranking/quartet order. These are frozen-model distribution-shift sensitivities, **not causal proof of shortcut exploitation**; cached features were historically exposed.

## 7. Independent verification and resources

`a3_8d_verify.py` (zero production imports) passed **10/10 checks**: protocol/preflight pins; independent manifests/weights/isolation; analytical identities/additive bounds/strict-ranking impossibility; candidate selection and hashes/init parity; independent forward predictions/calibration for all 25 selected models (max forward error `0.0`, max T error `0.0`); **5 representative full training replays exact `0.0`**; metrics/uncertainty/contrasts/decomposition/controls/orientation-null reconstruction; frozen A3-8B recalibration reconstruction; **11 tamper tests rejected** (all booleans). Failures preserved in `A3_8D_FAILURE_LOG.md`.

Resources: CPU-only **≤0.053/12 core-h** conservative (timed main runs ~142 CPU-s; failed/superseded attempts included), GPU `0`, private stage `26,857,394` B (`44M` du) of `2 GiB`, public new files `1,201,794` B excluding resource receipt, 0 downloads/installs/new datasets/sealed access; no expansion/manuscript/ICME/Paper B. **STOP after A3-8D.**
