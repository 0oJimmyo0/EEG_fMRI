# A2-P P1 Additive Multiclass-Logit Certificate Report

**Date:** 2026-12-20  
**Base HEAD:** `29d0e02725df66b408259e4cc9354e5265787c4c` (branch `codex/acmmm-audit`)  
**Pre-Score Freeze Receipt:** `acmmm/paper_a/receipts/A2P_PRE_SCORE_FREEZE_RECEIPT.json` SHA-256 `6084949e56f6468c38bc94e97d52852fc7bc355a5bd93ede2a57ee9a0d2f019c`; contract `7e010e0f30495217a8b4b5186bc42f9de7485d575d5b58509f0d14a72d891571`. Pre-output harness amendments v2 (`9f9f84f8...a5b5b1`) and v3 (`6f7e13e4...4bb487`) preserve failed logs and unchanged scientific protocols.  
**P1 Public Receipt:** `acmmm/paper_a/receipts/A2P_ADDITIVE_CERTIFICATE_RECEIPT.json` SHA-256 `b07f5f623ee1047409705f582d49e89c526fe3a85331809af4de277194fd84e7`  
**Status:** **`A2P_ADDITIVE_CERTIFICATE_COMPLETED`**; independently replayed (`VERIFIED`, P1 max diff `0.0`). No population probabilities were inferred from empirical frequencies; observed support and unoccupied cells are reported separately.

## 1. Scope, Inputs, and Method

P1 uses only existing authorized construction metadata: the private Protocol R role manifest (`27e12281...adb55`, all 4,920 rows) and public A1E1C C2 construction receipt (`55ea6613...aa673`) for cell-count cross-checking; no raw signals, labels beyond metadata role files, new fitting, or downloads. Formal formula: for each role (and union of observed supports), additive multiclass logits `f_y(x1,x2) = b_y + U[x1,y] + V[x2,y]`, `y∈{0,...,6}`, variables ordered `b[7] + U[6,7] + V[6,7]` (91 variables). For every observed labeled cell `(x1,x2,y*)` and every competing class `k≠y*`, unit-margin linear feasibility requires `f_{y*}(x1,x2) - f_k(x1,x2) >= 1`, i.e. `A z >= 1` over observed support only. Primal certificates are checked directly by forward margins (`>=1-1e-8`); infeasibility certificates use Farkas multipliers `lambda>=0`, `A^T lambda=0`, `sum lambda=1`, residual `<=1e-9`; exact rational certificates are attempted with denominator bound `10^6`. Nominal full-36-cell support is evaluated only as an explicitly labeled nominal extension, never confused with observed support.

## 2. Independent Deterministic Map and Support Verification

All four roles were independently re-derived row by row from the manifest (4,920 rows; `source_train` 2,753, `source_select` 628, `source_assess` 661, `development_assess` 878). The deterministic construction rule (`y = original_emotion if original_emotion == donor_emotion else SAR(6)`, `is_ironic == (original_emotion != donor_emotion)`) has **0 violations** across all roles and cells; every role has **19/36 occupied xy-cells**, **19 occupied `(x1,x2,y)` triples**, **17 unoccupied cells**, complete class coverage `{0,...,6}`, original/donor emotion coverage `{0,...,5}`. Counts match public C2 exactly. Unoccupied cells are never assigned empirical probabilities.

## 3. Certificates

### 3.1 Observed-Support Role/Union Certificates

Every observed-support LP is feasible with a verified primal certificate achieving exact minimum margin `1.0` on all constraints (`min_constraint_margin_from_linear_system = min_direct_forward_margin = 1.0`), and exact rational coefficient verification passes (`max_denominator=10^6`):

| Certificate | Status | Cells | Constraints | Variables | Min unit margin | Exact rational |
|---|---|---:|---:|---:|---:|---|
| `source_train` | `FEASIBLE_PRIMAL` | 19 | 114 | 91 | 1.0 | true |
| `source_select` | `FEASIBLE_PRIMAL` | 19 | 114 | 91 | 1.0 | true |
| `source_assess` | `FEASIBLE_PRIMAL` | 19 | 114 | 91 | 1.0 | true |
| `development_assess` | `FEASIBLE_PRIMAL` | 19 | 114 | 91 | 1.0 | true |
| Union observed support | `FEASIBLE_PRIMAL` | 19 | 114 | 91 | 1.0 | true |
| Nominal full 36-cell map (labeled extension only) | `FEASIBLE_PRIMAL` | 36 | 216 | 91 | 1.0 | true |

Thus observed additive multiclass-logit support separation is certified by explicit primal parameters (not merely a solver status), and even the nominal full 36-cell deterministic construction map is additively unit-margin feasible. This construction-level statement says nothing about population probabilities or empirical finite-sample interaction magnitudes.

### 3.2 Synthetic Fixtures and Controls

| Fixture | Expected/Frozen Semantics | Observed Status | Certificate check |
|---|---|---|---|
| `OR` | deterministic binary, additive feasible | `FEASIBLE_PRIMAL` | forward min margin `>=1`, LP exact |
| `AND` | deterministic binary, additive feasible | `FEASIBLE_PRIMAL` | forward min margin `>=1`, LP exact |
| `XOR` | deterministic binary, additive infeasible | `INFEASIBLE_FARKAS` | `lambda=[1/4,1/4,1/4,1/4]`, `sum=1`, `max||A^T lambda||=0.0`, exact rational verified |
| `NOISY_XOR_0P1` | all cells interior `p1∈(0,1)` | `NOT_APPLICABLE_STOCHASTIC` | no hard-label observed support constructed from stochastic probabilities |
| `ADDITIVE_LOGIT_SYNERGY_BETA4` | stochastic additive log-odds identity | `ADDITIVE_LOG_ODDS_IDENTITY_CERTIFIED` | linear identity residual `8.88e-16 <=1e-12` |
| `ADDITIVE_MULTICLASS_SLOPE4` | 3-class additive cells `(0,0)->0,(0,1)->1,(1,0)->1,(1,1)->2` | `FEASIBLE_PRIMAL` | LP exact + frozen witness `b=[8,5,0]`, `U/V row1=[-4,0,4]` min margin `1.0` |

**Artifacts:** public aggregate receipt above; private certificate arrays/JSON under external `acmmm-data/paper_a-a2p/certificate_v1/` (never committed). Formal P1 CPU `0.339625 s` + child `0.0`, wall `0.120399 s`, GPU `0.0 h`. A pre-output key-name crosscheck failure was preserved (`logs_v1/a2p_additive_certificate_failed__v0001.log`) and counted; no partial result was used.
