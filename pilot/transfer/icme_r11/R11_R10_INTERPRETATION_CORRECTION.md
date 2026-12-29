# ICME-R11 Task 1 — R10 Interpretation Correction and Reversal Verification

**Status:** additive correction; frozen R10 protocol/report/decision/config remain byte-unchanged (`FINAL_R10_REPORT.md` SHA-256 `85ed5d29973f56b61263efd777066b1cf1869c5d1ffbf63cf2d80c629ef597f8`, `R10_EXTERNAL_PROTOCOL_V1.md` SHA-256 `73462f2f2ab119269c8ffbf6d9a43f090ae77eb15ac6124509a7b32e2005121a`).

## Correct definitions (NMSE lower is better)

- `G_r = NMSE_r(N3) − NMSE_r(N9)`. **G > 0 means N9 improves performance** (lower NMSE than N3).
- `I_r = G_r − G_ref`. **I > 0 means representation r has a greater N9/diversity gain than the reference**; I < 0 means smaller.
- `J_G = G_pretrained − mean_seed(G_random)`. **J_G > 0 means pretrained has a larger diversity gain than matched random**; J_G < 0 means smaller.
- Decomposition: `MSE(y,p) − MSE(y,0) = E[p²] − 2E[yp]`; normalized by common-reference ROI variance this gives additive energy and target-alignment components.

## R10 interpretation errors corrected (no R10 files modified)

R10 `FINAL_R10_REPORT.md` line 23 stated “Negative G means N9 better than N3; negative I means a larger N9/participant-diversity gain than C1,” and R10 protocol line 51 stated “negative I means … relatively larger N9/participant-diversity advantage.” Both are reversed relative to the defined subtraction. Corrected reading:

- ds007216 R10 `I_F1(C1)=+0.00449` means **F1 has a larger N9/diversity gain than C1**, not smaller.
- NeuroBOLT historical `I_F1(C1)=−0.01164` means **F1 has a smaller N9/diversity gain than C1**. The cross-dataset sign reversal remains real; only R10's verbal sign interpretation was reversed.
- R10 `J_F1=+0.00399` means F1 pretrained has a **larger** N9/diversity gain than random R1, while R10's frozen classification rule expected J<0 for “supported” and thus output `CONTRADICTORY_OPPOSITE_DIRECTION` for a sign-specification reason. Under corrected semantics the direct F1 evidence favors a positive pretraining allocation-gain direction; F2 `J=-0.00341` favors a smaller diversity gain than random R2. Frozen R10 labels/results remain preserved as historical artifacts; R11 records this additive correction without rewriting R10.

## Verified B360 F1-vs-C1 interactions

| Dataset / Arm | A | H | C |
|---|---:|---:|---:|
| NeuroBOLT (public P6-B1 aggregates) | -0.01164 | -0.01142 | -0.00393 |
| ds007216 (R10 participant arrays recomputed) | 0.00449 | 0.00428 | -0.00392 |

Both data sources and algebra were independently recomputed; table check = `True`. Cross-dataset comparability is descriptive only (matched B360/N3-N9/common-reference/readout/draw contracts; different cohorts, training-fold designs, ES/task residualization and target scale; no formal between-dataset test and no new NeuroBOLT access).

## Paired ds007216 Arm A-minus-C interaction difference (n=13 participants)

`D_p = I_A,p − I_C,p` for F1 vs C1: mean **0.00840**, 95% t CI [0.00553, 0.01128], p=3.542e-05, positive 13/13. H−C mean 0.00820 (CI [0.00542, 0.01098]); A−H mean 0.00020 (CI [0.00005, 0.00036]). Historical aggregate A−C = -0.00771 (public aggregates; no paired participant replay available without new NeuroBOLT access).
