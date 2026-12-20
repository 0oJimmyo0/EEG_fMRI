# A2-L L1 Synthetic Qualification Report

**Date:** 2026-12-20  
**Base HEAD / Resume:** `fdc7b06fe9baa2496d044230d4b1dcb42f286123`  
**Public Receipt (corrected canonical):** `acmmm/paper_a/receipts/A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT.json` SHA-256 `e48786a2a8f8dbb81844a86f76b63f03e8ce8f673b462e697ab7fda855ed5b39`  
**Private Results:** `acmmm-data/paper_a-a2l/synthetic_v1/synthetic_qualification_private_v1.json` SHA-256 `4229dbc98bbf9362fe36a6265a79ab6fd293d349b320961e2e9c9b5081afd82a`  
**Status:** **`A2L_L1_SYNTHETIC_QUALIFICATION_PASSED`** — all frozen hard gates passed. Official pinned `GeWu-Lab/LSMI_Estimator` commit `13e4db2e033a3721d5ea7c0e31c540b3445a5532` source unchanged; official functions reused; no source modification, downloads, packages, GPU work, or confirmation access.

## 1. Units, Objective Fidelity, Sampling, State Immutability, Reproducibility

- **Natural-log units probe:** deterministic perfect 2-class `Y=X1` probe official `get_mutual_info` mean `0.6931471824645996` nats vs `ln2=0.6931471805599453` (`abs diff 1.90e-09`; vs numeric 1.0 bit `0.306853`): natural-log nats verified.
- **RUS direct probes:** 3 frozen cases official `RUS_adjustment` vs independent NumPy implementation max abs diff `0.0 <=1e-6`; total/R+U1/R+U2 preservation errors `0.0 <=1e-6`.
- **Objective/sampling fidelity:** every synthetic case independently recomputed official log-score formula forward vs official per-sample values within tolerance `<=1e-4` (`all_obj_fidelity` true for all 30 controls, 10 adapted runs, 18 compression runs); loader concatenated `(a,b,y)` bitwise equals role input arrays; deterministic `shuffle=False`, `num_workers=0`, `drop_last=False`, batch32; class counts/priors recorded; `no-information` baselines verified in-step (`uniform` CE `ln2`/MI0 for binary synthetic; prior-constant formula same loader labels).
- **State immutability:** all cases state hashes before/after official evaluations unchanged (`state_unchanged` true); checkpoints captured at epochs `{5,10,20,30}` without mutating state/RNG.
- **Reproducibility:** full determinism repeat of representative `OR__n64__s0` through adapted path matched all returned means/pointwise summaries with max abs diff `0.0 <=1e-6`.

## 2. Existing Exact Fixtures / E0-E1C Control Parity

All **30** frozen E0/E1C synthetic controls (`OR`, `AND`, `XOR`, `NOISY_XOR_0P1`, `ADDITIVE_LOGIT_SYNERGY_BETA4` × `n_train∈{64,256}` × seeds `{0,1,2}`, `val=256`, D=2, H=64, wd=0, epochs 30/30) ran through the adapted checkpoint-capturing official path. Epoch-30 returned train/val decomposition matched the preserved official E0 reference with **max abs diff `0.0 <=1e-5` nats**; control train data hashes match E0; changes between E1C/E0 reference and E0 official reproducibility exactly verified; all finite/identity/state gates passed. This reproduces and qualifies the exact E0/E1C official reference behavior while adding checkpoint capture without RNG/state alteration.

## 3. Adapted Regularization / Checkpoint-Selection Path

All **10** adapted runs (`5 fixtures × H∈{16,64}`, D=2, wd=0.01, seed0, n=256, epochs 30/30) completed finite with identity/state immutability and deterministic checkpoint selection; all selected epoch `30`, selected = epoch-30. Representative returned validation estimates (nats; `R/U1/U2/S`):

| Run | `R` | `U1` | `U2` | `S` |
|---|---:|---:|---:|---:|
| `OR` H16 | 0.25083 | 0.00000 | 0.05849 | 0.17775 |
| `OR` H64 | 0.32127 | 0.00000 | 0.04827 | 0.30353 |
| `AND` H16 | 0.21122 | 0.00000 | 0.03047 | 0.23379 |
| `AND` H64 | 0.30834 | 0.04865 | 0.00000 | 0.31647 |
| `XOR` H16 | 0.00240 | 0.00282 | 0.00000 | 0.17879 |
| `XOR` H64 | 0.00186 | 0.00116 | 0.00000 | 0.64284 |
| `NOISY_XOR_0P1` H16 | -0.00034 | 0.00723 | 0.00000 | 0.08426 |
| `NOISY_XOR_0P1` H64 | -0.00292 | 0.01097 | 0.00000 | 0.28841 |
| `ADDITIVE_LOGIT_SYNERGY_BETA4` H16 | 0.08749 | 0.00000 | 0.02969 | 0.07771 |
| `ADDITIVE_LOGIT_SYNERGY_BETA4` H64 | 0.09693 | 0.00000 | 0.02350 | 0.16284 |

Negative components (small negative R/U) are preserved unclipped and identity-checked; no performance threshold was imposed on synthetic estimates (fidelity/identity/state gates only).

## 4. Representation Compression: Population Estimand Change vs Estimation Error

Using the existing exact `XOR` fixture (`X1,X2` independent fair binary; `Y=X1 xor X2`): univariate `Y` is independent of `X1` or `X2`, so the analytical Bayes-optimal uniform-prior log-score values are **`I_X1Y=0`, `I_X2Y=0`, `I_X12Y=ln2`** for `full` and `invertible_permutation`; lossy constant-collapse features are independent of `Y` so all three exact values are **`0`**. All 18 runs (3 representations × N `{64,256}` × seeds `{0,1,2}`, D=2,H=64,wd=0) passed finite/identity/state/objective-fidelity gates.

| Representation | Exact population `(X1Y, X2Y, X12Y)` nats | N=64 mean estimates `(X1Y, X2Y, X12Y)` | N=64 MAE vs exact | N=256 mean estimates `(X1Y, X2Y, X12Y)` | N=256 MAE vs exact |
|---|---|---|---|---|---|
| `full` | (0, 0, 0.693147) | (0.00718, 0.01447, 0.19584) | (0.00718, 0.01447, 0.49731) | (0.01003, 0.00587, 0.67143) | (0.01003, 0.00587, 0.02172) |
| `invertible_permutation` | (0, 0, 0.693147) | (0.00709, 0.01451, 0.19016) | (0.00709, 0.01451, 0.50299) | (0.01003, 0.00587, 0.67174) | (0.01003, 0.00587, 0.02141) |
| `lossy_collapse` | (0, 0, 0.000000) | (0.00211, 0.00211, 0.00211) | (0.00211, 0.00212, 0.00212) | (0.00245, 0.00245, 0.00245) | (0.00245, 0.00245, 0.00245) |

**Interpretation:** full and invertible permutation share the same exact population estimand `(0,0,ln2)`; their N=256 mean difference is `0.00031` nats on joint MI (finite-sample/optimization estimation error; joint estimate rises from `~0.19` at N=64 to `~0.67` at N=256 toward `ln2`). Lossy collapse changes the population estimand by exactly `-ln2` (`-0.693147` nats) on joint MI; its observed residual `~0.002` nats at N=64/256 is finite-sample/optimization error around exact `0`, far below the population shift. Univariate finite-sample positive biases `~0.006–0.015` nats around exact `0` are estimation error, not population information. This separates population-estimand changes caused by representation compression from finite-sample/solver estimation error.

## 5. Failures/Preserved Corrections and Resources

- **L1 v1 material failure preserved** (`A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_FAILED_V1.json`, private preserved dir, log `logs_v1/a2l_synthetic_qualification_formal_run__v0001.log`): E0 control parity max diff `0.174147 >1e-5`; root cause adapted path omitted pre-entropy discriminator CE evaluation DataLoader iterations before entropy estimator creation, shifting deterministic torch RNG/MargKernel initialization; fixed with `train_adapted_with_pre_entropy_eval` matching qualified E0/E1C call order; no scientific threshold/grid change.
- **Superseded wrong-XOR-reference L1 pass preserved** (`A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_SUPERSEDED_WRONG_XOR_REF_V1.json` SHA `4303a835...18381`, private preserved dir, formal log v0002): initial compression analytical reference incorrectly used `ln2` for univariate XOR MI; corrected to `(0,0,ln2)` for full/invertible and rerun corrected; no methodology/threshold change; corrected L1 is the canonical receipt reported here.
- **Resources:** formal corrected L1 CPU `41.607510 s` self + child `0.0` (reported child), wall `45.531 s`, GPU `0.0 h`; preserved failed/superseded attempts counted in final resource accounting. No downloads/packages/backbone training/confirmation.</br>
