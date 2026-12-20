# A2-P P2 Synthetic PID Sensitivity Qualification Report

**Date:** 2026-12-20  
**Base HEAD:** `29d0e02725df66b408259e4cc9354e5265787c4c`  
**Pre-Score Freeze Receipt:** `A2P_PRE_SCORE_FREEZE_RECEIPT.json` SHA-256 `6084949e...2f019c`; contract `7e010e0f...d891571` (amended pre-output harness v2/v3 only; scientific grid unchanged).  
**P2 Public Receipt:** `acmmm/paper_a/receipts/A2P_PID_SENSITIVITY_RECEIPT.json` SHA-256 `3e69de0c5235c34891f2cd6250c2ae4c0e588311a144913f77fabbf226b0a4c1`  
**Status:** **`A2P_SYNTHETIC_PID_SENSITIVITY_COMPLETED`**; independently replayed (`VERIFIED`, max P2/array reconstruction diff `7.25e-10`, max solver crosscheck diff `7.20e-8` nats). **Synthetic-only; no real-data features/labels read; no tuning of real-data discretizations against predictive interaction results; historical E1C estimates/code preserved unchanged.**

## 1. Frozen Design and Official Solver Reuse

The qualified E1C adapter `a1e1c_pid_information.py` (SHA `e867157d...af1077`) and pinned official `pliang279/PID` source (`synthetic/rus.py` SHA `03dc6782...d622d9`, etc.) were reused unchanged. All runs use explicit **ECOS primary (`max_iters=10000`)** and **CLARABEL crosscheck/fallback**; **SCS is never invoked**. Natural-log nats with bits = nats/ln2; negative components are retained unclipped. Frozen contract note: the pre-score freeze text says "123 official PID runs including 5 controls, 3 exact, 45 finite-sample, and 70 clustering/known-state runs"; actual implemented completed runs are exactly those `123` (`5 + 3 + 45 + 70`), all accounted.

Synthetic latent population: `A,B` iid uniform Bernoulli, `E1,E2` iid Bernoulli(`epsilon=0.125`), `A'=A xor E1`, `B'=B xor E2`, `Y=A xor B`; fine states `z1=2A+A'`, `z2=2B+B'`; coarse `mapA=floor(z/2)`, `mapAprime=z mod 2`. Exact population distributions are analytically enumerated (never estimated from empirical draws). Finite-sample study draws one iid fine latent sample of `N∈{64,256,1024}` for each seed `0..4` and maps the same draw to all three resolutions. Clustering study generates synthetic 2-D Gaussian square-corner features (`sigma=0.5`, centers `[-1,-1],[-1,1],[1,-1],[1,1]`, `N∈{256,1024}`, sample seeds `0..4`, k-means++/Lloyd `K=2`, init seeds `0..4`, deterministic empty-cluster rule) and compares known-state coarse maps vs KMeans-derived discretization. Existing five A1Q fixtures are rerun as controls and compared against stored official E0R references (`max abs diff = 5.55e-17` nats objective/components; all control gates pass; A1Q product-conditional distinct definition max difference `0.229574` bits preserved separately).

## 2. Exact Population Results and Discretization-Induced Changes (nats)

| Population | `R` | `U_cond_id_0` | `U_cond_id_1` | `S` | `I_P(X1,X2;Y)` |
|---|---:|---:|---:|---:|---:|
| `fine_4x4` | 4.61e-11 | ~0 | ~0 | 0.693147 | 0.693147 |
| `coarse_mapA_2x2` | 7.25e-10 | ~0 | ~0 | 0.693147 | 0.693147 |
| `coarse_mapAprime_2x2` | 7.25e-10 | ~0 | ~0 | 0.167826 | 0.167826 |

Exact discretization-induced differences (`mapA - fine`) are numerically ~0 for `S` (`-6.79e-10` nats solver-level), while **`mapAprime - fine` changes synergy `S` by `-0.525321320` nats (`-0.757878464` bits)** and `I_P` by the same amount, with `mapAprime - mapA` also `-0.525321320` nats. Thus the coarse map choice changes the discrete PID estimand dramatically even under identical underlying latent `(A,B,A',B',Y)`; this change is an exact population property, not finite-sample/solver error.

## 3. Finite-Sample Estimation Error (empirical point estimates vs exact population)

Finite-sample empirical PID is evaluated from exact discrete count distributions on the same draws; error statistics are descriptive synthetic summaries (no significance claims). For synergy `S` (nats), per resolution and `N` across seeds `0..4`:

| Population | `N` | Mean estimate | Mean bias | MAE | RMSE | Seed SD | Negative/positive seeds |
|---|---:|---:|---:|---:|---:|---:|---|
| `fine_4x4` (exact 0.693147) | 64 | 0.6542 | -0.0389 | 0.0389 | 0.0466 | 0.0256 | 0/5 |
| | 256 | 0.6763 | -0.0168 | 0.0168 | 0.0193 | 0.0094 | 0/5 |
| | 1024 | 0.6898 | -0.0034 | 0.0034 | 0.0036 | 0.0011 | 0/5 |
| `coarse_mapA_2x2` (exact 0.693147) | 64 | 0.6708 | -0.0223 | 0.0223 | 0.0291 | 0.0187 | 0/5 |
| | 256 | 0.6863 | -0.0068 | 0.0068 | 0.0095 | 0.0067 | 0/5 |
| | 1024 | 0.6919 | -0.0013 | 0.0013 | 0.0013 | 0.0005 | 0/5 |
| `coarse_mapAprime_2x2` (exact 0.167826) | 64 | 0.1825 | +0.0147 | 0.0564 | 0.0593 | 0.0574 | 0/5 |
| | 256 | 0.1654 | -0.0024 | 0.0137 | 0.0164 | 0.0162 | 0/5 |
| | 1024 | 0.1701 | +0.0022 | 0.0136 | 0.0148 | 0.0147 | 0/5 |

All remaining component statistics (`R`, `U0`, `U1`, `I_P`) and per-seed values are in the public receipt. Finite-sample estimation error can be of similar order to or larger than a small interaction component, and for low-synergy `mapAprime` the estimate's SD (`~0.015-0.057` nats) remains non-negligible at `N=1024`. Empirical estimates are never interpreted as population probabilities.

## 4. Clustering Variability and Discretization

Synthetic square-corner Gaussian clustering study (`25` sample×init combinations per `N`, plus matched known-state coarse baselines):

| `N` | Cluster `S` mean ± SD (nats) | Min–max | Between-sample SD of sample means | Mean within-sample init-seed SD | Max init-seed range | Init-seed mean SD | Known-state `mapA` S mean | Known-state `mapAprime` S mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.32509 ± 0.04418 | 0.27353–0.39034 | 0.04242 | 0.00937 | 0.05960 | 0.00506 | 0.68813 | 0.18061 |
| 1024 | 0.31029 ± 0.00595 | 0.29505–0.31626 | 0.00542 | 0.00191 | 0.01008 | 0.00110 | 0.69261 | 0.16914 |

KMeans accuracy vs latent bits is `0.92-0.95` (modality 1 vs `A` mean 0.9392/0.9275 at `N=256/1024`; vs `A'` 0.9405/0.9403), yet cluster-derived `S` is far below exact `mapA` `S=ln2` because clustering errors/noisy boundaries change the discrete effective estimand; both sample-seed and initialization-seed variability are quantified separately. All cluster runs converged. Negative components: `12` tiny entries (`U_cond_id_0`/`U_cond_id_1`, magnitudes `~1e-17` to `1e-26` nats) recorded and preserved without clipping; no `R/S` negative entries.

## 5. Solver Error Summary and Artifacts

All `123` runs: ECOS status `optimal` 123/123; CLARABEL `optimal` 123/123; accepted solver ECOS 123/123; `123/123` both-optimal crosschecked; maximum ECOS−CLARABEL objective/component absolute difference `7.1969e-8` nats (`<=1e-4`); max constraint residual `6.6623e-9` (`<=1e-5`); max identity error `6.6613e-16` nats (`<=1e-5`); SCS never invoked. Formal P2 CPU `3.393688 s` + child `0.005672 s`, wall `3.344639 s`, GPU `0.0 h`. A post-solve summary-stage key bug failed before writing outputs (`logs_v1/a2p_pid_sensitivity_failed__v0001.log`, preserved/counted, conservative `30 s` allocation); formal outputs were generated only by the corrected run.
