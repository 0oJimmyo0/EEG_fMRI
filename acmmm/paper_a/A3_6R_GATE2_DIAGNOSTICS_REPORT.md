# A3-6R Gate 2 — Actual Utilization Diagnostics Report

**Status:** `A3_6R_GATE2_DIAGNOSTICS_VERIFIED`  
**Non-confirmatory:** diagnostic / parity instrumentation only; no new efficacy hypotheses.  
**Receipts:** [Diagnostics](receipts/A3_6R_GATE2_DIAGNOSTICS_RECEIPT.json) · [GPU Checkpoint](receipts/A3_6R_GATE2_CHECKPOINT_RECEIPT.json) · [Preserved CPU Attempt Failure](receipts/A3_6R_GATE2_CHECKPOINT_CPU_ATTEMPT_FAILED_RECEIPT.json)  
**Parity tolerances (frozen):** lr/pen/epoch exact; logits ≤1e-5; temp ≤1e-6; raw/cal NLL & acc ≤1e-6; val NLL ≤1e-6.

## 1. Baseline and instrumentation parity (exact)

- **20 plain replays** (historical selected lr/pen, unmodified production path): max metric/logit error = **`0.0`** vs A3-5 historical outputs; selected epoch/lr/pen mismatches = `0`.
- **20 instrumented replays** (per-batch/epoch gradients, routing, gate/hinge terms): max error = **`0.0`**; selected epoch/lr/pen mismatches = `0`.
- **200 penalty-response runs** (`20 cells × 10 scales {0, .25, .5, 1, 2, 4, 8, 16, 32, 64}`): at the historical scale, **20/20** match the historical A3-5 output exactly (`max_err = 0.0`, `0` mismatches).
- **16 batch diagnostic runs** (seed42 × 4 representative cells × {alt batch order 1, alt batch order 2, batch size 128, batch size 512}).
- **Gradient routing:** FSR gradient outside fusion parameters is **exactly `0.0`** in every batch/epoch (`fsr_grad_outside_fusion_max ≤ 1e-12`), confirming detached-representation fusion-only routing. The Gate-1 fidelity receipt additionally verified official MSCR loss parity (`0.0`), zero-penalty parity (`0.0` loss/grad/AdamW step), and fusion-only L2 routing.

## 2. Training-time utilization diagnostics (selected checkpoints)

All 20 historical selected checkpoints (5 seeds × 2 domains × 2 tasks; CoMM `B1026 M0_contig`; CREMA-D `B_full G0`):

| Domain | n | mean selected epoch | mean gate | fraction gate > 0.5 | hinge active frac | grad dom/task ratio | grad syn/task ratio | cos(task, dom) | cos(task, syn) | update fusion | update other | leak max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CoMM | 10 | 19.5 (4–57) | 0.025 | 0.009 | 0.125 | 0.0015 | 0.0071 | −0.147 (range −0.465..0.000) | 0.217 (0..0.687) | 0.050 | 0.146 | 0.0 |
| CREMA-D | 10 | 1.0 | 0.051 | 0.015 | 0.598 | 0.0029 | 0.0259 | −0.616 (range −0.718..−0.530) | 0.198 (0.144..0.271) | 0.065 | 0.117 | 0.0 |

*CoMM selected epochs >20 in some cells have FSR inactive at the selected epoch (exact zero dominance/synergy gradients); earlier epochs show active nonzero routing.*

- **Gates are near-closed:** mean training-time gate is `~0.026` (CoMM) / `~0.033` (CREMA-D) across all epochs; selected-checkpoint gate means are `~0.025` / `~0.051`; gate >0.5 occurs in only `<1–2%` of examples. Dominance and synergy penalty gradients are tiny relative to task gradients (dominance ratio `~0.002–0.003`; synergy ratio `~0.007–0.026` at selected epochs; all-epoch means `~0.0014–0.0073` dominance, `~0.013–0.030` synergy).
- **Hinge active fraction is appreciable** (`~0.36` CoMM all-epoch / `~0.57` CREMA-D selected; per-epoch mean `~0.52–0.67` in CREMA-D), but is suppressed by the gate (mean gate ~0.02–0.07).
- **Gradient geometry:** dominance gradients frequently oppose task gradients (mean cosine `−0.147` CoMM and `−0.616` CREMA-D at selected checkpoints); synergy gradients align positively (`+0.217` CoMM, `+0.198` CREMA-D).
- **Penalty-response curves** (20 cells × 10 scales; fixed historical lr):
  - CoMM `Task_B` mean validation NLL `0.6004 → 0.5954` at scale 16, then `0.5968/0.6009` at 32/64; raw NLL decreases slightly at high scale (`0.7568 → 0.7445` at 64). Mean selected epoch stays `~25.4`.
  - CoMM `Task_A` validation NLL `0.5857 → 0.5849/0.5835` at 16/64; raw NLL `0.6900 → 0.6866/0.6910`; mean epoch `13.6 → 14.8`.
  - CREMA-D validation NLL is essentially flat over the entire scale range (`Task_A 1.0417 → 1.0370`; `Task_B 1.0487 → 1.0407` at 64), raw NLL improves slightly (`1.0021 → 0.9981`; `1.0098 → 1.0029`), **selected epoch is 1 in 100% of cells**, and optimal penalties collapse to the extreme scale (64 for EXT; 16 for ungated; 0.25 for released) — consistent with gradient signals too weak to move the bottleneck regularization trajectory at scale, while early stopping freezes epoch 1.
- **Batch sensitivity:** seed42 historical lr/pen diagnostics show raw NLL deltas ranging **−0.124 to +0.160** (mean `+0.022`) across batch-order/batch-size variants; per-batch gradient coefficient of variation is high (gate CV mean `0.69`; dominance grad CV `1.14`; synergy grad CV `2.11`; task grad CV `0.99`; train loss CV `0.21`).
- **CREMA-D Task-B epoch-1 selection:** 5/5 seeds select epoch 1 (both tasks); selected gate `0.038–0.050`, hinge active `~0.63–0.67`, gate >0.5 fraction `~0.02–0.04`; checkpoint gate `0.066` (eval) and hinge `0.455`. The freeze is present already at epoch 1 and persists for patience 20 epochs; learning rate grid selection on CREMA-D is `lr=1e-3` in all new-arm cases (historical MSCR/VANILLA also epoch 1).

## 3. Checkpoint-vs-training separation

Independent checkpoint diagnostics were computed from the frozen selected checkpoints on clean features (labels used only for diagnostic NLL/accuracy/gate terms; no selection):

| Domain | split | mean gate | mean hinge active fraction | mean NLL | mean acc |
|---|---|---:|---:|---:|---:|
| CoMM | val_sel | 0.0629 | 0.205 | 0.5900 | 0.759 |
| CoMM | val_cal | 0.0676 | 0.241 | 0.7259 | 0.725 |
| CoMM | eval | 0.0712 | 0.244 | 0.7217 | 0.715 |
| CREMA-D | val_sel | 0.0730 | 0.455 | 1.0435 | 0.527 |
| CREMA-D | val_cal | 0.0636 | 0.437 | 0.9836 | 0.546 |
| CREMA-D | eval | 0.0666 | 0.455 | 1.0045 | 0.532 |

Gate/hinge underutilization is therefore a **training-time / optimization phenomenon**, not an evaluation-checkpoint artifact; split-level values are stable across selection/calibration/evaluation.

**CPU-attempt note (preserved failure):** an initial CPU re-derivation of non-seed42 checkpoints produced different weights/logits (`max_err = 14.17`, status `A3_6R_GATE2_CHECKPOINT_FAILED`) because CPU vs GPU float32 trajectories diverge during training. This is a numerical-environment mismatch of the diagnostic re-derivation, **not** a production defect; the attempt and receipt are preserved, and the GPU re-derivation reproduced all 20 checkpoints with **max logit error `0.0`** (`A3_6R_GATE2_CHECKPOINT_VERIFIED`, 20/20).
