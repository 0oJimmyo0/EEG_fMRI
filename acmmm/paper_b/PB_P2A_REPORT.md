# PB-P2A — WEAR Real-Data Feasibility Report

**Status:** `PB_P2A_COMPLETE_VERIFIED` — CPU-only development-cohort feasibility completed under the frozen pre-scoring protocol; independent no-production-import verification VERIFIED (14/14 checks, failures=0).

- **Frozen protocol:** `acmmm/paper_b/pbp2a/CMJ_PBP2A_PROTOCOL_FROZEN.json` SHA-256 `3ca38c29fdf10ba7ad9ea5657b1104e76f8672999517d4cd514e15453bf94de2`; freeze commit `8af54958786d211897c61ca19d166143b18a5370`; pre-PB-P2A base HEAD `d9aa024aa96d93a16d4a7d11c5f8fb4c3b5e487a`. No real retrieval scoring occurred before freeze; Gate0 receipt SHA-256 `9a7e5441088d4d330b19c56d06c239b099b74d6f202c2cbe4d664feb0a9229f8`.
- **Authorized scope:** read-only WEAR development cache `sbj_1..sbj_17` only; no `sbj_0`, sealed/validation/test data, downloads, installations, external datasets, GPUs, backbone/JEPA training, PB-P1C/PB-P2B/PB-P3, or methodology redesign. Official pins retained: WEAR `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`, Platonic `214d2d8e9025b4cea17d89783381f972a8bfdb9d`, DSA `9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451`, lfmap `9371aa3e92859c690869d48a1a5a75ae96c17f9e`; corrected PB-P1B-R SOBI convention reused.
- **PB-P1B-R byte reconciliation (additive):** historical accounting `10,619,154` B vs actual `10,619,140` B at `d9aa024...` (difference `-14` B; root cause builder measured before rewriting decision/progress records); historical PB-P1B-R artifacts preserved unchanged; reconciliation record `acmmm/paper_b/pbp2a/CMJ_PBP2A_PBP1BR_BYTE_RECONCILIATION.json`.
- **Interpretation limit:** processed WEAR feature feasibility only, not a causal/real-time/wearable-energy/support/deployment or confirmatory-significance claim. I3D internal receptive-field/optical-flow boundary support and upstream normalization fit remain `UNVERIFIED`; processed features are used as given.

## 1. Protocol, data qualification, splits and selection coverage

- 17 cyclic rotations of ascending `sbj_1..sbj_17`; seeds `[42,1027,3407,67,666]`; positions 1–5 IMU-only unpaired training, 6–10 video-only unpaired training, 11–13 paired anchors, 14–17 held-out evaluation; roles disjoint/no cross-role reuse; opposite modality never loaded for unpaired fitting.
- Sampling every second original row gives a 1 s grid `[j,j+1]` center `j+0.5`; no trajectory-boundary crossing or gap bridging. Gate0 verified 34/34 feature arrays (hashes/sizes/shapes/dtype/finite) against PB-N3B; 0 NaN/Inf and 0 zero feature rows; annotation SHA-256 `83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793`.
- Strict full-containment nonbackground eligibility: `29,258 / 51,717` sampled rows (fraction range `0.420–0.796`, 17–18 activity classes per participant).
- Anchors: 85 rotation×seed manifests; nested `m=[4,8,16,32,64,128]`; participant-balanced ±1, minimum separation ≥4 s, label-blind; high-pair diagnostic budget `2048` available for every rotation/seed (fallback not needed).
- Retrieval manifests: 680 (17 rotations×5 seeds×4 eval participants×2 protocols); every manifest 256 queries (total 174080); candidate-set infeasible count 0; all 16 target positions populated; all candidates strict-eligible nonbackground, 16 unique, pairwise and true-match center separation ≥2 s. Same-activity min unique classes 1; mixed-activity min unique classes 5; target position randomized/shared across all directions/methods; labels used only for eligibility/candidate construction/activity balancing, never for fitting or scoring.
- Preprocessing fitted only on each rotation's unpaired modality pool: per-feature mean/std ddof=0, constant-drop threshold `1e-12` (no active dims dropped: inertial active dims 600, visual 2048), PCA d=16 with deterministic sign and rank guard (valid rank 600/2048; kept components 16/16), component standardization ddof=0. Component-scale ranges: inertial `2.3082–9.3939`, visual `4.1402–15.9930`; training feature-mean max abs ≤`2.24e-15`; static covariance max abs deviation from identity ≤`2.66e-15`.

## 2. Primary condition: IMU→video, same-activity, m=16

Equal-participant aggregate: each participant mean first over its 4 eval rotations × 5 seeds = 20 units, then unweighted across 17 participants. Standard deviation is across participant means. Chance levels: R@1 `0.06250`, R@5 `0.31250`, MRR `H_16/16=0.21130`. Exact float64 tie-adjusted metrics: zero-norm query/candidate rates `0.0` and exact-tie rate `0.0` in every arm/m/direction/protocol cell.

| Arm | Recall@1 mean±SD | Recall@5 mean±SD | MRR mean±SD |
|---|---:|---:|---:|
| A | 0.06253±0.00276 | 0.31463±0.00816 | 0.21137±0.00291 |
| B | 0.06263±0.00253 | 0.31483±0.00823 | 0.21152±0.00277 |
| C | 0.06301±0.00227 | 0.31411±0.00657 | 0.21212±0.00262 |
| D | 0.06336±0.00343 | 0.31531±0.00645 | 0.21270±0.00363 |
| E | 0.06371±0.00332 | 0.31451±0.00738 | 0.21270±0.00361 |
| F | 0.06319±0.00314 | 0.31590±0.00822 | 0.21245±0.00379 |
| G | 0.06392±0.00325 | 0.31576±0.00766 | 0.21286±0.00355 |
| H | 0.06295±0.00312 | 0.31595±0.00778 | 0.21222±0.00334 |
| I | 0.06247±0.00335 | 0.31515±0.00686 | 0.21153±0.00384 |
| L | 0.06218±0.00279 | 0.31380±0.00492 | 0.21118±0.00229 |
| GS | 0.06357±0.00274 | 0.31534±0.00794 | 0.21237±0.00302 |
| SC | 0.06263±0.00253 | 0.31483±0.00823 | 0.21152±0.00277 |

All 12 arms are near chance with small absolute spread (primary R@1 range `0.06218–0.06392`).

## 3. Primary paired G−X comparisons (m=16; 17 participant units; 10,000 paired bootstrap draws)

| Comparison | R@1 mean diff [95% CI] (pos/neg/zero) | R@5 mean diff [95% CI] (pos/neg/zero) | MRR mean diff [95% CI] (pos/neg/zero) |
|---|---|---|---|
| G-B | +0.00130 [-0.00069, +0.00324] (11/6/0) | +0.00093 [-0.00279, +0.00447] (10/7/0) | +0.00134 [-0.00027, +0.00293] (12/5/0) |
| G-A | +0.00139 [-0.00061, +0.00334] (11/6/0) | +0.00114 [-0.00308, +0.00507] (10/7/0) | +0.00150 [-0.00016, +0.00313] (11/6/0) |
| G-D | +0.00056 [-0.00079, +0.00190] (10/6/1) | +0.00045 [-0.00109, +0.00206] (10/7/0) | +0.00016 [-0.00088, +0.00114] (8/9/0) |
| G-E | +0.00022 [-0.00091, +0.00144] (10/7/0) | +0.00125 [-0.00031, +0.00293] (11/6/0) | +0.00017 [-0.00061, +0.00102] (7/10/0) |
| G-F | +0.00074 [-0.00011, +0.00165] (9/8/0) | -0.00014 [-0.00187, +0.00170] (8/8/1) | +0.00041 [-0.00028, +0.00111] (10/7/0) |
| G-H | +0.00098 [-0.00107, +0.00310] (10/7/0) | -0.00018 [-0.00276, +0.00233] (10/7/0) | +0.00064 [-0.00085, +0.00216] (10/7/0) |
| G-I | +0.00146 [+0.00009, +0.00277] (12/5/0) | +0.00061 [-0.00222, +0.00353] (8/9/0) | +0.00133 [+0.00026, +0.00246] (12/5/0) |
| G-L | +0.00175 [-0.00026, +0.00338] (13/4/0) | +0.00196 [-0.00137, +0.00537] (10/6/1) | +0.00168 [-0.00013, +0.00312] (16/1/0) |
| G-GS | +0.00036 [-0.00169, +0.00241] (10/7/0) | +0.00043 [-0.00221, +0.00303] (9/8/0) | +0.00049 [-0.00101, +0.00192] (11/6/0) |

- Only `G−I` Recall@1 CI (`+0.00146 [0.00009, 0.00277]`) and MRR CI (`+0.00133 [0.00026, 0.00246]`) exclude zero in the primary cell, a very small numerical difference vs random-basis control with no multiplicity or confirmatory claim; all other primary paired intervals include zero. G vs B/A/D/E/F/H/L/GS shows no robust advantage at m=16.

## 4. Secondary directions/protocols and paired-budget curves

Secondary m=16 Recall@1 participant-mean values (all arms):

| Arm | video→IMU same (d1p0) | IMU→video mixed (d0p1) | video→IMU mixed (d1p1) |
|---|---:|---:|---:|
| A | 0.06359 | 0.07710 | 0.07694 |
| B | 0.06380 | 0.07709 | 0.07717 |
| C | 0.06326 | 0.09808 | 0.09632 |
| D | 0.06378 | 0.09915 | 0.09141 |
| E | 0.06327 | 0.09724 | 0.09432 |
| F | 0.06336 | 0.09843 | 0.09385 |
| G | 0.06284 | 0.09939 | 0.09475 |
| H | 0.06173 | 0.08033 | 0.08454 |
| I | 0.06479 | 0.09651 | 0.09798 |
| L | 0.06240 | 0.06729 | 0.06427 |
| GS | 0.06325 | 0.08076 | 0.07952 |
| SC | 0.06380 | 0.07709 | 0.07717 |

Primary paired-budget Recall@1 mean differences `G−X` across nested anchor budgets `m` (equal-participant mean diff [95% bootstrap CI]):

| Comparison | m=4 | m=8 | m=16 | m=32 | m=64 | m=128 |
|---|---|---|---|---|---|---|
| G-B | -0.0005 [-0.0019, +0.0008] | +0.0013 [-0.0001, +0.0028] | +0.0013 [-0.0007, +0.0032] | +0.0007 [-0.0010, +0.0027] | +0.0002 [-0.0016, +0.0022] | +0.0012 [-0.0000, +0.0023] |
| G-A | -0.0005 [-0.0019, +0.0007] | +0.0013 [-0.0002, +0.0028] | +0.0014 [-0.0006, +0.0033] | +0.0008 [-0.0009, +0.0027] | +0.0003 [-0.0016, +0.0022] | +0.0012 [+0.0000, +0.0023] |
| G-D | -0.0004 [-0.0022, +0.0013] | -0.0003 [-0.0020, +0.0014] | +0.0006 [-0.0008, +0.0019] | -0.0004 [-0.0014, +0.0007] | -0.0003 [-0.0012, +0.0006] | -0.0005 [-0.0013, +0.0002] |
| G-E | +0.0002 [-0.0011, +0.0015] | +0.0004 [-0.0010, +0.0020] | +0.0002 [-0.0009, +0.0014] | -0.0008 [-0.0018, +0.0003] | +0.0004 [-0.0004, +0.0012] | +0.0001 [-0.0003, +0.0005] |
| G-F | -0.0002 [-0.0017, +0.0014] | +0.0000 [-0.0019, +0.0020] | +0.0007 [-0.0001, +0.0017] | +0.0005 [-0.0006, +0.0017] | -0.0001 [-0.0009, +0.0008] | +0.0001 [-0.0006, +0.0009] |
| G-H | -0.0005 [-0.0021, +0.0012] | +0.0012 [-0.0007, +0.0028] | +0.0010 [-0.0011, +0.0031] | +0.0002 [-0.0015, +0.0021] | +0.0003 [-0.0014, +0.0021] | +0.0008 [-0.0003, +0.0019] |
| G-I | -0.0008 [-0.0022, +0.0005] | -0.0004 [-0.0026, +0.0015] | +0.0015 [+0.0001, +0.0028] | +0.0009 [-0.0004, +0.0021] | +0.0012 [-0.0003, +0.0027] | +0.0012 [-0.0000, +0.0024] |
| G-L | +0.0004 [-0.0017, +0.0028] | +0.0009 [-0.0015, +0.0034] | +0.0017 [-0.0003, +0.0034] | +0.0028 [+0.0010, +0.0050] | +0.0019 [+0.0001, +0.0038] | +0.0030 [+0.0009, +0.0050] |
| G-GS | -0.0004 [-0.0016, +0.0008] | +0.0006 [-0.0013, +0.0024] | +0.0004 [-0.0017, +0.0024] | +0.0009 [-0.0008, +0.0028] | +0.0001 [-0.0018, +0.0021] | +0.0012 [-0.0000, +0.0023] |

Primary Recall@1 budget curves for every arm (descriptive means):

| m | A | B | C | D | E | F | G | H | I | L | GS | SC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.06278 | 0.06278 | 0.06219 | 0.06266 | 0.06206 | 0.06245 | 0.06226 | 0.06274 | 0.06309 | 0.06185 | 0.06264 | 0.06278 |
| 8 | 0.06218 | 0.06214 | 0.06241 | 0.06376 | 0.06304 | 0.06348 | 0.06348 | 0.06230 | 0.06391 | 0.06256 | 0.06291 | 0.06214 |
| 16 | 0.06253 | 0.06263 | 0.06301 | 0.06336 | 0.06371 | 0.06319 | 0.06392 | 0.06295 | 0.06247 | 0.06218 | 0.06357 | 0.06263 |
| 32 | 0.06458 | 0.06463 | 0.06394 | 0.06574 | 0.06618 | 0.06487 | 0.06537 | 0.06514 | 0.06452 | 0.06258 | 0.06448 | 0.06463 |
| 64 | 0.06526 | 0.06528 | 0.06458 | 0.06583 | 0.06515 | 0.06561 | 0.06551 | 0.06519 | 0.06434 | 0.06359 | 0.06538 | 0.06528 |
| 128 | 0.06428 | 0.06432 | 0.06500 | 0.06599 | 0.06543 | 0.06536 | 0.06549 | 0.06471 | 0.06428 | 0.06253 | 0.06432 | 0.06432 |

Secondary paired Recall@1 differences `G−X` at m=16 (all four direction×protocol cells):

| Comparison | d0p0 (primary) | d1p0 | d0p1 | d1p1 |
|---|---|---|---|---|
| G-B | +0.00130 [-0.00069, +0.00324] | -0.00095 [-0.00259, +0.00064] | +0.02230 [+0.01795, +0.02633] | +0.01758 [+0.01427, +0.02051] |
| G-A | +0.00139 [-0.00061, +0.00334] | -0.00075 [-0.00227, +0.00076] | +0.02229 [+0.01776, +0.02664] | +0.01781 [+0.01418, +0.02091] |
| G-D | +0.00056 [-0.00079, +0.00190] | -0.00093 [-0.00247, +0.00052] | +0.00024 [-0.00122, +0.00167] | +0.00334 [+0.00208, +0.00452] |
| G-E | +0.00022 [-0.00091, +0.00144] | -0.00043 [-0.00130, +0.00049] | +0.00215 [+0.00068, +0.00368] | +0.00043 [-0.00116, +0.00196] |
| G-F | +0.00074 [-0.00011, +0.00165] | -0.00052 [-0.00148, +0.00044] | +0.00097 [-0.00087, +0.00291] | +0.00090 [-0.00036, +0.00218] |
| G-H | +0.00098 [-0.00107, +0.00310] | +0.00111 [-0.00064, +0.00286] | +0.01906 [+0.01505, +0.02321] | +0.01021 [+0.00723, +0.01330] |
| G-I | +0.00146 [+0.00009, +0.00277] | -0.00194 [-0.00310, -0.00079] | +0.00288 [+0.00076, +0.00500] | -0.00323 [-0.00594, -0.00080] |
| G-L | +0.00175 [-0.00026, +0.00338] | +0.00045 [-0.00156, +0.00248] | +0.03210 [+0.02708, +0.03672] | +0.03048 [+0.02579, +0.03509] |
| G-GS | +0.00036 [-0.00169, +0.00241] | -0.00040 [-0.00205, +0.00132] | +0.01864 [+0.01448, +0.02268] | +0.01523 [+0.01257, +0.01775] |

- In mixed-activity cells, all methods rise above same-activity chance due to activity-class structure; G exceeds B/A/H/GS/L by about `0.015–0.032` Recall@1 (CIs excluding zero; see table), but absolute R@1 remains `~0.095–0.099` vs high-pair mixed-activity ceiling `~0.156–0.169`. In video→IMU same-activity, G is slightly below I (`-0.00194 [-0.00310,-0.00079]`) and below I in video→IMU mixed (`-0.00323 [-0.00594,-0.00080]`). G−L mixed-activity differences are the largest positive G−X gaps (`+0.03210` d0p1, `+0.03048` d1p1), reflecting L's weak SOBI arm, not strong absolute retrieval.

## 5. High-pair B diagnostic ceiling (budget 2048; never used for tuning)

| Direction/protocol | Recall@1 mean±SD | Recall@5 mean | MRR mean |
|---|---:|---:|---:|
| IMU→video same (d0p0) | 0.06625±0.00462 | 0.32361 | 0.21697 |
| video→IMU same (d1p0) | 0.06569±0.00459 | 0.32483 | 0.21662 |
| IMU→video mixed (d0p1) | 0.16861±0.03057 | 0.58971 | 0.35970 |
| video→IMU mixed (d1p1) | 0.15636±0.02455 | 0.55596 | 0.34269 |

- Same-activity high-pair ceiling is only `0.0662` (IMU→video) / `0.0657` (video→IMU), only `+0.00233` over G at m=16; mixed-activity ceiling `0.1686/0.1564` is materially higher than the m=16 arms but still far from high retrieval. This diagnostic is a separate matched-ridge ceiling, not a primary arm or tuning set.

## 6. Sensitivity grids at m=16 (descriptive only; no selection/tuning)

| Grid | Value | d0p0 R@1 | d1p0 R@1 | d0p1 R@1 | d1p1 R@1 |
|---|---:|---:|---:|---:|---:|
| G lambda | 0.01 | 0.06327 | 0.06276 | 0.08219 | 0.07947 |
| G lambda | 0.1 | 0.06288 | 0.06388 | 0.08923 | 0.08526 |
| G lambda | 1 | 0.06392 | 0.06284 | 0.09939 | 0.09475 |
| G lambda | 10 | 0.06298 | 0.06383 | 0.11068 | 0.10256 |
| G lambda | 100 | 0.06153 | 0.06371 | 0.10816 | 0.09741 |
| B gamma | 1e-05 | 0.06134 | 0.06299 | 0.07058 | 0.07274 |
| B gamma | 0.001 | 0.06263 | 0.06380 | 0.07709 | 0.07717 |
| B gamma | 0.1 | 0.06345 | 0.06366 | 0.09482 | 0.09679 |
| B gamma | 1 | 0.06291 | 0.06350 | 0.10232 | 0.10244 |
| B gamma | 10 | 0.06274 | 0.06426 | 0.10180 | 0.10021 |

- Same-activity grids stay flat near chance. Mixed-activity G improves descriptively with stronger operator weight (`lambda` 1→10/100) and B with stronger ridge (`gamma` 0.1→1/10), while primary defaults remain λ=1, γ=0.001; no grid value was selected or substituted for frozen defaults.

## 7. Operator spectra, K0 conditioning, SOBI convergence and reconstruction diagnostic

### 7.1 Operator spectral radii (mean across rotations × seeds; G/E/SC have 17 fits, H/I/GS 85; D aliases G h=1, F aliases G h=2)

| Modality | Family | h=1 radius | h=4 radius | h=8 radius | mean condition h=4 |
|---|---|---:|---:|---:|---:|
| inertial | E | 0.9661 | 0.8711 | 0.7589 | 118763263.69 |
| inertial | G | 0.9661 | 0.9264 | 0.8934 | 235.71 |
| inertial | H | 0.3498 | 0.3502 | 0.3515 | 802.62 |
| inertial | I | 0.9661 | 0.9264 | 0.8934 | 235.71 |
| inertial | GS | 0.0355 | 0.0351 | 0.0352 | 131.65 |
| inertial | SC | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| visual | E | 0.9615 | 0.8549 | 0.7312 | 66.89 |
| visual | G | 0.9615 | 0.9249 | 0.9085 | 5.35 |
| visual | H | 0.6728 | 0.6732 | 0.6732 | 1255.83 |
| visual | I | 0.9615 | 0.9249 | 0.9085 | 5.35 |
| visual | GS | 0.0346 | 0.0346 | 0.0350 | 146.09 |
| visual | SC | 1.0000 | 1.0000 | 1.0000 | 1.00 |

- Learned temporal operators G/E have spectral radii near 1 for h=1 and decay more slowly for G direct estimates; GS/H shuffles collapse spectral radius to ~0.03–0.67 (negative controls). SC static covariance equals identity after component standardization (`rho=1`, condition 1). E powered high horizons become ill-conditioned (inertial h=8 mean condition ~`1.20e9`; visual h=8 ~`5.31e3`); G direct operators are more moderate (inertial h=8 ~`167.7`, visual h=8 ~`6.87`).
- SOBI fits n=34: Jacobi sweeps min/mean/max `7/12.47/53`; zero fits hit 100-sweep limit; relative off-diagonal change max `9.14e-13`; orthogonality error max `6.00e-15`; whitening C0 condition range `1.000000–1.000000`.

### 7.2 K0 identification conditioning at m=16, direction 0 (full per-m/direction summary in `PB_P2A_RESULTS.json`)

| Arm | Rank range | Nullity range | Mean condition | Max condition | Mean smallest singular |
|---|---:|---:|---:|---:|---:|
| A | 256–256 | 0–0 | 430155.40 | 18230261.31 | 0.00041 |
| B | 256–256 | 0–0 | 430155.40 | 18230261.31 | 0.00041 |
| C | 256–256 | 0–0 | 430155.40 | 18230261.31 | 0.00041 |
| D | 256–256 | 0–0 | 141.99 | 593.04 | 0.05772 |
| E | 256–256 | 0–0 | 101.98 | 324.12 | 0.06244 |
| F | 256–256 | 0–0 | 156.77 | 528.04 | 0.04002 |
| G | 256–256 | 0–0 | 96.17 | 411.30 | 0.06910 |
| H | 256–256 | 0–0 | 2404.76 | 7789.15 | 0.00252 |
| I | 256–256 | 0–0 | 37.70 | 71.75 | 0.13139 |
| L | 256–256 | 0–0 | 96.17 | 411.30 | 0.06910 |
| GS | 256–256 | 0–0 | 2816.58 | 6594.30 | 0.00174 |
| SC | 256–256 | 0–0 | 430155.40 | 18230261.31 | 0.00041 |

- All K0 matrices are full-rank 256×256 at m=16; anchor-only arms A/B/C/SC have very poor conditioning (mean condition ~`4.3e5`, max ~`1.8e7`), H/GS are also high (~`2.4e3`/`2.8e3`), while commutator-constrained arms G/I/E/D/F are better conditioned (G mean `96.2`; I `37.7`). Conditioning alone does not yield strong retrieval scores.

### 7.3 Reconstruction diagnostic after scoring only (m=16; normalized MSE; mean-zero baseline exactly 1.0)

| Arm | d0 mapping | d0 persistence 1 s | d0 mean-zero | d1 mapping | d1 persistence 1 s | d1 mean-zero |
|---|---:|---:|---:|---:|---:|---:|
| A | 20.2144 | 0.5145 | 1.0000 | 17.9536 | 1.1298 | 1.0000 |
| B | 19.1817 | 0.5145 | 1.0000 | 16.3060 | 1.1298 | 1.0000 |
| C | 1.9193 | 0.5145 | 1.0000 | 1.9271 | 1.1298 | 1.0000 |
| D | 2.0425 | 0.5145 | 1.0000 | 2.5372 | 1.1298 | 1.0000 |
| E | 1.8187 | 0.5145 | 1.0000 | 2.0769 | 1.1298 | 1.0000 |
| F | 2.0740 | 0.5145 | 1.0000 | 2.3338 | 1.1298 | 1.0000 |
| G | 1.8049 | 0.5145 | 1.0000 | 2.0789 | 1.1298 | 1.0000 |
| H | 8.1873 | 0.5145 | 1.0000 | 6.2231 | 1.1298 | 1.0000 |
| I | 1.4478 | 0.5145 | 1.0000 | 1.4683 | 1.1298 | 1.0000 |
| L | 1.9838 | 0.5145 | 1.0000 | 1.9947 | 1.1298 | 1.0000 |
| GS | 9.8361 | 0.5145 | 1.0000 | 8.9581 | 1.1298 | 1.0000 |
| SC | 19.1817 | 0.5145 | 1.0000 | 16.3060 | 1.1298 | 1.0000 |
| HP_B | 0.9710 | 0.5145 | 1.0000 | 1.0088 | 1.1298 | 1.0000 |

- **Negative reconstruction finding:** no main arm's mapping reconstruction beats 1 s persistence or (except high-pair B d0 slightly below 1.0) the mean-zero baseline; unregularized/low-anchor A/B/SC mappings have huge normalized MSE (`16–20`). I random-basis mappings have lower MSE (~`1.45–1.47`) than G (~`1.80–2.08`) yet chance-level retrieval. Retrieval cosine geometry and raw reconstruction MSE are decoupled; no claim of useful reconstructability.

## 8. Runtime, memory, resources, failure preservation and erratum

- Corrected 17-rotation scoring workers (v2): CPU sum `509.87` s, wall sum `723.38` s; per-worker CPU mean/max `29.99/32.60` s; per-worker wall max `51.18` s; peak RSS max `1389002752` B (~`1.39` GB).
- Resources (all PB-P2A attempts including failures): CPU `1.2778` / `30.0` core-h (Slurm `0.9444` + local conservative `0.3333`); GPU 0 h; new private storage `571831438` B / `3000000000` B; public additions (excluding final receipt) `2706969` B / `12000000` B; downloads/installations/datasets/checkpoints/GPU runs/real-data accesses outside authorized read-only cache all 0.
- Failed attempt preserved/counted: independent verifier attempt 1 (job `15544539`, `297` s, `11/12` checks, exit 1) failed replay because frozen preprocessing v1 contained the scale-sentinel mask defect. No tolerance relaxation; frozen v1 module remains unchanged and pinned; corrected `pbp2a_preprocess_v2.py` (SHA `e7dd1add0538a1e418125254557848d2ff4016d4f42d5555179ae8c72bfa8f16`) implements the declared math exactly; all 17 rotations rescored in job `15544580`; attempt-1 private outputs/logs and public failed receipt `CMJ_PBP2A_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_RECEIPT.json` preserved. See `CMJ_PBP2A_ERRATUM_V1.json`.
- Manifest/accounting records: `CMJ_PBP2A_JOB_MANIFEST.json`, `CMJ_PBP2A_RESOURCE_LEDGER.json`, `CMJ_PBP2A_RESOURCE_ACCOUNTING.json`; all Slurm jobs/attempts/sacct records and private failure payloads are preserved under the authorized private root.

## 9. Independent verification summary

- PASS `no_production_imports`
- PASS `protocol_pins_gate0_hashes`
- PASS `historical_pb_p1br_preserved_and_byte_reconciliation`
- PASS `annotation_and_34_feature_hashes_schema_finite`
- PASS `temporal_grid_annotation_strict_eligibility`
- PASS `rotation_role_partition_isolation`
- PASS `anchor_manifests_independent_reconstruction_label_blind`
- PASS `candidate_manifests_independent_reconstruction`
- PASS `representative_replay_all_rotations_seed42_m16_methods_sobi_retrieval`
- PASS `coverage_timing_memory_caps_and_public_privacy`
- PASS `aggregate_main_summaries_reconstructed`
- PASS `high_pair_sensitivity_reconstruction_reconstructed`
- PASS `paired_10000_draw_participant_bootstrap_reconstructed`
- PASS `aggregate_csv_consistency`

- No production imports; tolerances retained `atol=1e-08`, `rtol=1e-06`; independent replay covers every rotation at seed 42/m=16 all methods, plus full aggregate/CSV/10,000-draw participant bootstrap and coverage/timing/memory/cap reconstruction. Verification receipt SHA-256 is bound in the final closeout receipt.

## 10. Negative outcomes, limitations and stopped scope

- Primary same-activity m=16 retrieval is near chance for every method (R@1 `0.0622–0.0639`, R@5 `~0.314–0.316`, MRR `~0.211–0.213`); raising m to 128 yields at most `~0.065–0.066` same-activity R@1. No method provides practically meaningful same-activity alignment at these budgets.
- G does not robustly beat B, A, D, E, F, H, L or GS in the primary cell; paired differences are tiny and CIs mostly include zero. The only primary CI excluding zero is a tiny G−I advantage for random-basis control (and G is worse than I in reverse-direction cells), not evidence for the proposed operator mechanism.
- Mixed-activity cells show modest above-chance retrieval (`~0.07–0.10` R@1 at m=16) with G higher than simple ridge/shuffle/SOBI controls, but absolute performance remains low and the high-pair mixed ceiling is still only `~0.16–0.17`; activity-label structure and class composition likely dominate.
- L corrected SOBI is consistently weakest (`0.0625` at m=128 primary; `0.0684/0.0665` mixed at m=128), and SC is numerically identical to B for retrieval because zero-lag covariance is identity after component standardization and its commutator is trivial.
- H/GS shuffled negative controls collapse temporal operator spectral radii to ~0.03–0.67 yet remain close to primary chance-level scores; I random conjugation can even score marginally above G in some reverse cells. These negative controls bound claims of temporal-dynamics identifiability.
- Mapping reconstruction is worse than persistence/mean-zero for all main methods; high-pair B d0 only mildly under 1.0 vs mean-zero but still far worse than persistence (`0.971` vs `0.514`). No shared-representation/reconstruction utility claim.
- I3D internal receptive field/optical-flow boundary support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability only; processed features used as given. Repeated development-cohort reuse and overlapping training pools across rotations induce dependence; participant bootstrap treats the 17 participant means as units rather than windows/seeds/rotations as independent.
- **STOP after verified PB-P2A closeout.** No PB-P1C, PB-P2B, PB-P3, `sbj_0`/sealed access, external data, downloads/installations, GPUs, backbone/JEPA training, methodology redesign or confirmatory claim.

