# A3-8A Certification Report — Identical-Example CREMA-D Seven-Class, Direct Binary, and Collapsed Seven-Class Decisions

**Status:** `A3_8A_CERTIFICATION_VERIFIED` (11/11 checks)  
**Protocol SHA-256:** `b6a2871c984a390f6f8387df28dea0a38038313c815400acb526c213247483a9`  
**Receipt:** [A3_8A_CERTIFICATION_RECEIPT.json](receipts/A3_8A_CERTIFICATION_RECEIPT.json)  
**Label:** deterministic CPU-only certification; no training, no datasets/installs/sealed access; historical artifacts preserved.

---

## 1. Identical-example supports and label maps

Six base CREMA-D emotions `NEU/HAP/SAD/FEA/DIS/ANG = 0..5`. Supports:
- **`A3P14`**: 6 diagonal cells + 8 A3-P contradiction-map off-diagonals (`contradiction_map={0:[];1:[2,3,4,5];2:[1];3:[1];4:[1];5:[1]}`).
- **`CACHED19`**: actual cached role-manifest/construction support = 6 diagonal + 13 off-diagonal, adding the five neutral-base cells `(0,1)…(0,5)` produced by the official SynIB NEU fallback. All four roles share exactly these 19 cells; counts match `construction_joint_counts_private_v1.npz` exactly.
- **`CARTESIAN36`**: full 6×6 grid.

All three label maps use **identical examples/rows** in every role:
1. **`seven_class`** ($K=7$): diagonal cell $(i,i)\mapsto i$; off-diagonal $(i,j)\mapsto6$ (irony).
2. **`direct_binary`** ($K=2$): $(i,i)\mapsto0$; off-diagonal $\mapsto1$.
3. **`collapsed seven-class`**: (a) label-level collapse $\{0..5\}\mapsto0,\{6\}\mapsto1$ is identical to direct binary; (b) output-level collapse of 7-class additive logits via `linear_logit_group` $L_{\rm lin}=f_6-\frac16\sum_{i=0}^5 f_i$, `logsumexp_group` $L_{\rm lse}=f_6-\log\sum_{i=0}^5e^{f_i}$, `max_group` $L_{\max}=f_6-\max_i f_i$, and `mean_probability_group` $P_6-\frac16\sum_i P_i$.

## 2. LP/Farkas certificates on identical examples

Strict additive-logit separability: $a_{i,y}+b_{j,y}-a_{i,k}-b_{j,k}\ge1$ on support; LP HiGHS; tolerances `1e-9`.

| Support | Task | LP status | Witness / residual | Certificate |
|---|---|---|---|---:|
| `A3P14` | seven-class | **FEASIBLE** | primal min margin `1.000` | verified |
| `A3P14` | direct binary | **INFEASIBLE** | Farkas $\max|A^\top\mu|=0.0$, support `4` | verified |
| `A3P14` | collapsed label collapse | **INFEASIBLE** | identical to direct binary, residual `0.0` | verified |
| `CACHED19` | seven-class | **FEASIBLE** | primal min margin `1.000` | verified |
| `CACHED19` | direct binary | **INFEASIBLE** | Farkas residual `0.0`, support `4` | verified |
| `CACHED19` | collapsed label collapse | **INFEASIBLE** | identical to direct binary, residual `0.0` | verified |
| `CARTESIAN36` | seven-class | **FEASIBLE** | primal min margin `1.000` | verified |
| `CARTESIAN36` | direct binary | **INFEASIBLE** | Farkas residual `1.39e-17`, support `12` | verified |
| `CARTESIAN36` | collapsed label collapse | **INFEASIBLE** | identical to direct binary, residual `1.39e-17` | verified |

**Explicit seven-class construction:** $a_{i,6}=b_{j,6}=0$; for $k\in\{0,\dots,5\}$, $a_{i,k}=+1$ if $k=i$ else $-10$ (and analogous $b$). Diagonal margin `+2`, off-diagonal irony margin `+9`; min margin **`2.0`** on all supports; scaled $t=50$ stable log1p NLL mean `1.17e-44` (`CACHED19`), max `3.72e-44` (no cancellation issue).

**Neutral-donor reconciliation:** A3-P's 14-cell map is a strict subset of actual `CACHED19`, missing the five NEU-base cells `(0,1)..(0,5)` (counts per role: `source_train 26,13,8,9,17`; `source_select 3,4,6,4,4`; `source_assess 3,3,3,5,4`; `development_assess 7,3,3,7,3`). Decisions are unchanged across 14/19/36, but empirical support/weights change; official clone uses NEU fallback (row-uniform over non-neutral rows) and `round(alpha*mean)` vs Appendix's `floor(alpha*Nbar)`; details in [Novelty Matrix](A3_8A_NOVELTY_MATRIX.md).

## 3. Additive NLL and supervision effects (no training)

For deterministic targets, $M_{\min}=0$ exactly when LP feasible (`seven_class` all supports); direct binary is LP infeasible so $M_{\min}>0$:

| Support / weighting | Direct-binary additive NLL (nats) | Optimizer check |
|---|---:|---|
| `A3P14` uniform cells | **0.484437** | converged, grad `4.8e-10` |
| `CACHED19` uniform cells | **0.356954** | converged, grad `2.4e-9` |
| `CARTESIAN36` uniform cells | **0.450561** | converged, grad `1.6e-13` |
| `CACHED19` source_train empirical | **0.263141** | converged, grad `8.3e-10` |
| `CACHED19` source_select empirical | **0.245750** | converged, grad `3.7e-10` |
| `CACHED19` source_assess empirical | **0.257581** | converged, grad `3.7e-10` |
| `CACHED19` development_assess empirical | **0.290952** | converged, grad `1.6e-9` |

**Supervision effect:** on the same rows, additive-logit supervision with 7-class CE attains infimum `0` (LP feasible, margin≥1), whereas direct binary CE has infimum `>0` (`0.246–0.484` depending weights/support); coarsening the target from 7 labels to 2 labels makes the additive-logit problem *strictly harder*. Support differences change the NLL value (`0.4844` 14-cell vs `0.3570` 19-cell vs `0.4506` 36-cell uniform), so support must always be reported.

## 4. Collapsed seven-class output decisions and nonlinear aggregation

Using the explicit 7-class additive construction at scale $t$:

| Support | t | argmax collapse | logsumexp collapse | max-margin collapse | mean-prob collapse | **linear logit collapse** |
|---|---:|---:|---:|---:|---:|---:|
| `A3P14` | 0.5 | 1.000 | **1.000** | 1.000 | 0.571 | **0.571** |
| `A3P14` | 50 | 1.000 | **1.000** | 1.000 | 1.000 | **0.571** |
| `CACHED19` | 0.5 | 1.000 | **1.000** | 1.000 | 0.684 | **0.684** |
| `CACHED19` | 50 | 1.000 | **1.000** | 1.000 | 1.000 | **0.684** |
| `CARTESIAN36` | 0.5 | 1.000 | **1.000** | 1.000 | 0.833 | **0.833** |
| `CARTESIAN36` | 50 | 1.000 | **1.000** | 1.000 | 1.000 | **0.833** |

- **Nonlinear collapses (argmax, logsumexp, max-margin)** recover **100%** binary mismatch decision on every support; logsumexp min signed margin at `t=50` is `+100.0` on all supports; at `t=0.5` min signed margin `+1.00008`.
- **Mean-probability collapse** is exact only at sufficiently large scale (`t=50`: margin `+0.1667`); at `t=0.5` it fails on 14/19/36 support (`0.571/0.684/0.833`).
- **Linear logit-group collapse** is itself an additive scalar logit, thus bounded by the direct-binary optimum: it fails identically on every support (`0.571/0.684/0.833`; min signed margin `-8.17` at `t=0.5`, `-816.7` at `t=50`). This proves linear aggregation cannot exploit the seven-class additive solution; nonlinear probability/logsumexp/argmax aggregation can.

## 5. General k-category construction

For every $k\in\{2,3,4,5,6,10\}$ (k base classes + 1 contradiction class, full k×k support):
- Explicit construction $a_{i,y}=+1$ if $y=i$ else $-M$ for $y<k$, $a_{i,k}=0$ (same for $b$), $M=\lceil\log(2k)\rceil+5$: primal LP **feasible** (`min_margin_lp=1.0`), min argmax margin **`2.0`**, diagonal/off-diagonal margins `2` / `M-1`.
- Direct binary mismatch LP **infeasible** with Farkas residual `0.0` (`1.39e-17` at k=6), support witness embedded 2×2 XOR.
- Nonlinear logsumexp collapse of the $(k+1)$-class additive construction achieves **100%** binary decision for all tested k, min signed margin **`+2.0000001`**; linear collapse remains additive and cannot separate.
- Thus the general construction and the label-coarsening reversal hold for every tested category count; no claim of a new general theorem beyond Galla/Olbrich's non-monotone exponential-family/coarse-graining theory, only explicit finite-support certification.
