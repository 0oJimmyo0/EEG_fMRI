# A2-S7D Scientific Report — Cross-Modal Relationship Learnability and Supervision Audit

**Status:** `A2_S7D_COMPLETE_VERIFIED_STOP_AFTER_A2S7D`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `76a8e718793b48162ce4b53ac44558c9fe59f906`  
**Frozen Config:** `A2S7D_FROZEN_EXPERIMENT_CONFIG.json` SHA-256 `df7e29a56bf4fbd4585e24c4a306d0b13e32e23f7a1cc2a1a3f564644d31bb92`  
**Scope:** Existing qualified CoMM/Trifeatures cached ResNet-18 pooled features and source metadata only (`10` generation seeds `42..9042`, `41,182` total evaluation pairs, source-combo-disjoint splits). No new datasets, backbone training, feature extraction, sealed/reserve access, package installs, ICME execution, historical modification, or manuscript preparation.

## 1. Core Answer: Why CoMM Synergy Attributes Were Decodable While Frozen S7C Fusion Failed

A2-S7D cleanly separates **attribute supervision**, **known relation structure**, **pair-label sample size**, **representation loss**, **class imbalance**, **inductive bias / capacity**, and **optimization** across five supervision regimes (A–E) and three nested pair budgets (`{256, 1024, 4096}`, preserving exact historical A2-S4/R2 prefixes at `256` and `1024`).

**The historical S7C-R2 failure (`NLL 0.359–0.401`, `AUROC ~0.50`) was NOT caused by:**
1. **Label/evaluator defects** — oracle reconstruction is exact (`NLL 0.0000`, `BACC 1.0000`, `41,182/41,182` pairs).
2. **Knowing the official permutation rule** — once attributes are available, an unconstrained regularized `10×10` bilinear logistic table learns the exact bijection from pair labels alone (Regime B `n=1024`: `NLL 0.0022`, `BACC 1.0000`; Regime D `n=4096`: `d32` `NLL 0.0783` vs `C_SOFT 0.0676`, `raw` `NLL 0.0354` vs `C_SOFT 0.0283`).
3. **Raw representation insufficiency or severe PCA loss** — `raw` exceeds `d32` modestly (attribute probe test BACC: texture `0.9525` vs `0.8916`, color `0.9907` vs `0.9725`; `C_SOFT` `NLL 0.0283` vs `0.0676`), and **pair-only models succeed strongly on both `d32` and `raw` at `n=4096`**.

**The failure IS explained by the combination of:**
1. **Absence of explicit attribute factorization/supervision:** At the historical `n=1024` budget, replacing cross-fitted predicted attributes (Regime D `d32` `NLL 0.0901`, `AUROC 0.9804`) with raw cached features (Regime E `d32` `E_BILINEAR` `NLL 0.3145`, `AUROC 0.7345`) costs **`+0.2244` nats**.
2. **Sample-size phase transition (`n=1024` vs `n=4096`):** At `n=256`, every pair-only neural model is dead at chance (`AUROC 0.50–0.52`). At `n=1024` (the historical S7C budget), expressive neural models barely begin to separate (`MIF` natural `AUROC 0.5643`, `LRTF` balanced `0.5439`, `CONCAT`/`RES ~0.50`), whereas convex `E_BILINEAR` already reaches `AUROC 0.7345` (`NLL 0.3145`). At `n=4096`, pair-only multiplicative models break through strongly on **both** `d32` and `raw` (`AUROC 0.77–0.85`, `NLL 0.248–0.303`, exact EMAP reliance `L_D1 = +0.10..+0.20` nats).
3. **Inductive bias and capacity:** Parameter-matched historical R2 (`encoder width 11`, `n=1024`) stayed at `AUROC ~0.50` across all architectures. In the expressive regime (`H=64`, `H_fuse=128`, `LRTF rank=16`, `MIF out=16`), multiplicative/bilinear architectures (`E_BILINEAR`, `MIF`, `LRTF`) strongly exploit synergy at `n=4096`, `CONCAT` learns moderately under balanced training (`d32` `AUROC 0.6373`), and **`RES` remains completely trapped in its zero-residual additive initialization** (`AUROC 0.500–0.504`, `L_D1 ≈ 0.000`).
4. **Severe class imbalance (`~9.8%` positive):** Balanced class-weighted training with exact Bayes prior-offset correction substantially lifts `LRTF` and `CONCAT` ranking/reliance (`d32 n=4096 LRTF` `AUROC 0.7301 → 0.8088`, `NLL 0.3222 → 0.3029`, `L_D1 +0.1178 → +0.1717`; `raw n=4096 LRTF` `AUROC 0.5576 → 0.8220`, `NLL 0.3261 → 0.2800`, `L_D1 +0.000 → +0.1603`), while sometimes hurting `MIF` calibration (`raw n=4096 MIF` `AUROC 0.8064 → 0.8148`, `NLL 0.2925 → 0.3278`).

## 2. Supervision and Relationship Controls (Task 2, 10 Seeds)

Attribute-label budget (`4,800` image-attribute labels = `2,400` train images × texture & color) and pair-label budget (`{256, 1024, 4096}`) are reported separately. Official permutation is exposed **only** to Regimes A and C.

| Space | Budget (`n`) | Regime | Model | Attr Labels | Pair Labels | Perm? | NLL | BACC | AUROC | AUPRC | Pos Recall |
|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| d32 | 0 | A | `A_ORACLE` | GT | 0 | Yes | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| d32 | 0 | C | `C_SOFT` | 4,800 | 0 | Yes | 0.0676 | 0.9137 | 0.9908 | 0.9411 | 0.8383 |
| raw | 0 | C | `C_SOFT` | 4,800 | 0 | Yes | 0.0283 | 0.9692 | 0.9983 | 0.9886 | 0.9427 |
| d32 | 1024 | BASE | `PREV` | 0 | 1,024 | No | 0.3219 | 0.5000 | 0.5000 | 0.0983 | 0.0000 |
| d32 | 256 | B | `B_BILINEAR` | GT | 256 | No | 0.0715 | 0.9661 | 0.9325 | 0.9388 | 0.9322 |
| d32 | 1024 | B | `B_BILINEAR` | GT | 1,024 | No | 0.0022 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| d32 | 4096 | B | `B_BILINEAR` | GT | 4,096 | No | 0.0006 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| d32 | 256 | B | `B_PERM_PRIOR` | GT | 256 | No* | 0.0075 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| d32 | 256 | D | `D_BILINEAR` | 4,800 | 256 | No | 0.1718 | 0.8146 | 0.8945 | 0.7873 | 0.6424 |
| d32 | 1024 | D | `D_BILINEAR` | 4,800 | 1,024 | No | 0.0901 | 0.8929 | 0.9804 | 0.9120 | 0.7948 |
| d32 | 4096 | D | `D_BILINEAR` | 4,800 | 4,096 | No | 0.0783 | 0.9111 | 0.9849 | 0.9229 | 0.8322 |
| raw | 1024 | D | `D_BILINEAR` | 4,800 | 1,024 | No | 0.0438 | 0.9618 | 0.9947 | 0.9787 | 0.9269 |
| raw | 4096 | D | `D_BILINEAR` | 4,800 | 4,096 | No | 0.0354 | 0.9644 | 0.9958 | 0.9824 | 0.9322 |
| d32 | 256 | E | `E_BILINEAR` | 0 | 256 | No | 0.3578 | 0.5089 | 0.6154 | 0.1587 | 0.0252 |
| d32 | 1024 | E | `E_BILINEAR` | 0 | 1,024 | No | 0.3145 | 0.5597 | 0.7345 | 0.2766 | 0.1384 |
| d32 | 4096 | E | `E_BILINEAR` | 0 | 4,096 | No | **0.2477** | **0.6485** | **0.8455** | **0.4717** | **0.3208** |

*\*`B_PERM_PRIOR` / `D_PERM_PRIOR` are separately identified structural-prior sensitivities (Hungarian bijection learned from training pairs only, no ground-truth permutation). All additive/unimodal baselines (`B_ADD`, `D_ADD`, `E_ADD`, `U1`, `U2`) remain at chance (`NLL ~0.322–0.329`, `BACC 0.500`, `AUROC ~0.46–0.51`, `REC 0.000`).*

## 3. Expressive Pair-Only Fusion and Exact EMAP (Task 3, 120 Cases, 3 Init Seeds Each)

Historical corrected R2 matched (`d32`, `n=1024`, width `11`): `ADD 0.3588`, `CONCAT 0.4011`, `RES 0.3605`, `LRTF 0.3921`, `MIF 0.4002` (all `BACC ~0.500`, `AUROC ~0.50–0.52`).

Expressive regime (`H=64`, `H_fuse=128`, `LRTF r=16/o=32`, `MIF o=16`; `d32` params `ADD 13,316` / `CONCAT 46,338` / `RES 46,598` / `LRTF 79,730` / `MIF 80,690`; `raw` params `74,756–142,130`):

| Space | Budget | Regime | Arch | NLL | BACC | AUROC | AUPRC | Pos Recall | `U = NLL(ADD)-NLL(arch)` [adj CI] | `L_D1` [adj CI] | `L_D2` |
|---|---:|---|---|---:|---:|---:|---:|---:|---|---|---:|
| d32 | 4096 | nat | `ADD` | 0.3301 | 0.5000 | 0.5013 | 0.1027 | 0.0000 | — | — | — |
| d32 | 4096 | nat | `RES` | 0.3320 | 0.5000 | 0.5014 | 0.1035 | 0.0001 | -0.0019 | +0.0003 | +0.0003 |
| d32 | 4096 | nat | `CONCAT` | 0.3274 | 0.5059 | 0.5404 | 0.1296 | 0.0135 | +0.0027 | +0.0113 | +0.0112 |
| d32 | 4096 | bal | `CONCAT` | 0.3344 | 0.5299 | 0.6373 | 0.1879 | 0.0743 | -0.0033 | +0.0662 | +0.0686 |
| d32 | 4096 | nat | `LRTF` | 0.3222 | 0.5725 | 0.7301 | 0.2940 | 0.1675 | +0.0079 [-0.0106,+0.0264] | +0.1178 [+0.0198,+0.2158] | +0.1204 |
| d32 | 4096 | bal | `LRTF` | **0.3029** | **0.6029** | **0.8088** | **0.3729** | **0.2336** | +0.0282 (supported vs ADD)* | **+0.1717** | +0.1736 |
| d32 | 4096 | nat | `MIF` | **0.2778** | **0.6050** | **0.7980** | **0.3954** | **0.2298** | **+0.0522 [+0.0380,+0.0665]** | **+0.1232 [+0.0710,+0.1754]** | +0.1250 |
| d32 | 4096 | bal | `MIF` | **0.2885** | 0.5763 | 0.7713 | 0.3264 | 0.1719 | **+0.0426 [+0.0299,+0.0553]** | **+0.0988 [+0.0264,+0.1711]** | +0.1006 |
| raw | 4096 | nat | `MIF` | **0.2925** | **0.6154** | **0.8064** | **0.4068** | **0.2532** | +0.0379 [-0.0071,+0.0829] | **+0.2032 [+0.0048,+0.4017]** | +0.2054 |
| raw | 4096 | bal | `LRTF` | **0.2800** | **0.6101** | **0.8220** | **0.3769** | **0.2530** | **+0.0505 [+0.0315,+0.0694]** | **+0.1603 [+0.0549,+0.2657]** | +0.1627 |
| raw | 4096 | bal | `MIF` | 0.3278 | **0.6188** | **0.8148** | **0.4220** | **0.2595** | +0.0027 | (high cal drift) | — |

**Critical methodological warning revealed by exact EMAP:** At `n=256` and `n=1024`, `CONCAT` and `LRTF` occasionally achieve apparent practical-positive `U = +0.012..+0.025` against `ADD` despite **`AUROC ~0.50–0.54` and `L_D1 ≈ 0.000`**! That utility comes solely from lower variance / less overfitting relative to `ADD` (`NLL 0.335–0.351` vs `PREV 0.322`), **not** from learned cross-modal interactions. Checking `L_D1 > 0` alongside `U > 0` is essential to avoid mistaking regularization gains for genuine synergy exploitation.

## 4. Verification, Resources, and Stop Boundary

- **Independent zero-production-import verification (`A2S7D_INDEPENDENT_VERIFICATION_RECEIPT.json`):** `A2S7D_INDEPENDENT_VERIFICATION_VERIFIED`, **8/8 checks passed** (official refs pinned, historical R2 SHA-256 preserved `addc327a...`, `41,182` pairs/labels/oracle exact `0.0`, Regime B independent refit `0.0`, Task 4 all 93 Task 2 rows `0.0`, exact EMAP closed-form identity `1.78e-15`, tamper sentinels detected: PCA mismatch `16.49`, modality swap `16.9%`, wrong permutation `20.0%`).
- **Resources (all strictly within caps):** CPU **`4.2847` / `24.0`** core-h; GPU **`1.7450` / `10.0`** A6000 GPU-h (max 2 concurrent); storage **`0.0067` / `4.0`** GiB; official reference transfer **`0` / `100`** MB; `0` installs; `10` logged attempts (`3` failed preserved: Task 1 val-pool `512→1024` mismatch and two synthetic XOR control overfitting/sample-size checks).
- **Limitations:** Development-only synthetic CoMM benchmark (`10` seeds), linear attribute probes, finite HP grid / early stopping, `raw` full `512×512` bilinear logistic omitted as infeasible without factorization (covered by neural `raw` models).
- **Stop boundary:** **STOP after A2-S7D.** No A2-S7E, additional datasets, sealed/reserve access, or manuscript preparation.
