# P5-B0 — Source-Level Implementation Audit

Status: **completed before implementation/real fitting (2026-12-18)**. Scope:
read-only inspection of committed P0/P3/T1 source paths, feature/target
contracts, Ridge primitives, allocation algorithms, seed serialization, scoring
and independent replay code, plus authorized metadata-only inspection of the
existing verified training-role loader/manifests. No locked-test or development
signal/feature/target/prediction/outcome or private test manifest was opened;
no fit, extraction, GPU/SLURM job or historical-file modification occurred
during the source audit. Starting commit:
`cd5684a846a9b398dfa64b26b62e82c152bb8228`.

## 1. Inspected official/project source inventory and hashes

| Source file | SHA-256 (read-only inspected) | Role in P5-B0 |
|---|---|---|
| `pilot/transfer/p3/p3_config.py` | `6817de0d917b6a2661fab421f55905d67193c6c2a46c77963337d2c1291c2c61` | P3 constants: support 33–533, alpha grid, complexity, BIBD/seed conventions, audit tolerances |
| `pilot/transfer/p3/p3_common.py` | `9d1731c169cfa7d8c0622649621138ca739010c3f26c459787176c7f06d12aad` | P3 training-role loader and ordered folds |
| `pilot/transfer/p3/p3_sampling.py` | `e27c7501fb27fccb319fa92051a49abce229644ced7c2dfeb97956de9ade9799` | BIBD/quantile/seed implementation and P3 design checks |
| `pilot/transfer/p3/p3_fitting.py` | `4e990efe5f0093bbac2e538b8c2b9a068243941fc5c603ad8ce583572767a977` | Inner partitions, SVD Ridge, alpha selection and effective-df controls |
| `pilot/transfer/p3/p3_runner.py` | `96ee0a8e2820bd1b53b21f72f0d23392fa1277786dc01dc0a95b4ba40a82062b` | P3 readiness-gated matrix execution/archiving pattern |
| `pilot/transfer/p3/p3_verify.py` | `47092d1b3ac6969f11339db985671e05479e5e7ccc55e85cd857e26fd8705fef` | Readiness gates and independent post-verification reference |
| `pilot/transfer/t1/core.py` | `a9e63f7a428e44cbf1af5022ef1b98b1f278569aa5124ed6fd03b09764910cda` | Verified Ridge convention (`alpha_actual=alpha_norm*n_fit`), `training_scale`, `scan_metrics`, `participant_macro`, `outer_folds`, `Scan` contract |
| `pilot/transfer/t1/data.py` | `03004d847a3f207b98df35b8fa8a50e68b136f737f2095c26737db1b612addab` | Existing verified training-only role/source/cache/feature/target loader and provenance seals |
| `pilot/p0/guard.py` | `12eaa3e29cc54c6e586d3dce954a1f367abdb9e6bd4a4119e510492b2e0db014` | Historical P0 role/fold guard (not modified) |
| `pilot/p0/feature_registry.py` | `42f05b7c82bc17a7a9ed30c1cdde61abf33ea66a5417a34f79c4d8a64e705638` | Model-specific CBraMod cache dispatch identity |
| `pilot/p0/run_baselines.py` | `ec75507b1f368995c913e8d1021364c0ede70314695e4162c2ccd302222d63f6` | P0 feature/target loading convention (historical reference) |
| `pilot/extract.py` | `5ad9002f73870b0774d44ad1bb9aec217327b83c84a48a3738c42b94a458c3a5` | Release-direct DiFuMo-64 target construction, EEG trigger/resample semantics |
| `pilot/protocol.py` | `03840e5a0205f089f0e8200adfb29be84549a76a6e41a557f5277627c70c9421` | Historical window/index/role utilities (not modified) |
| `pilot/stage_d/tokens.py` | `3bd52c41ce6c3de979179aad68e315f58e7461cf6d2f86e005a0b28861359729` | Band-power plus LaBraM token extraction/pooling reference |
| `pilot/cbramod/model.py` | `ec4836f21063e5708690f6873bbd2520cb7cce976ceb1f4275f36c3c9e5a78ed` | Official CBraMod encoder wrapper: `proj_out=Identity`; pooling convention |
| `pilot/transfer/p4/P4B_SOURCE_AUDIT.md` | committed source-audit cross-check | Exact P0/P3 feature/target contract reconciliation |

Existing verified training-role artifacts inspected metadata-only before
implementation: P0 role manifest SHA-256
`dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120` (release
`dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, official code
`b51b966516a9b0c0a87e6ee6a7b997101a443394`, roles train15/dev6,
`locked_test_scan_count=8`), `feature-verification.json`, feature-identity-v2,
baseline-code-seal-v9, Stage-D extraction manifest, CBraMod-upstream/random
manifests and covariance manifest. The existing verified `t1/data.py` loader is
used only through the dedicated P5 stage guard with manifest output under the
P5 private root; it validates P0 role/source/cache/feature/target hashes and
materializes only the 15 training scans/12 participants (`access_flags`
development/locked_test false). P5-B0 adds no historical guard permissions and
does not read development/locked-test signal/feature/target arrays or any
private test allowlist/manifest.

## 2. Verified contracts against actual source code

1. **EEG preprocessing/inclusive endpoint centering:** `pilot/extract.py`
   resamples 250→200 Hz with MNE event remapping, selects 26 channels in locked
   order, converts to µV. `pilot/stage_d/tokens.py::waveforms(mode="upstream")`
   reads the 3201-sample extended window (`ends+1`), retains `extended[..., :-1]`
   (3200 samples), and subtracts the extended-window mean (`extended.mean(axis=-1,
   keepdims=True)`); full-scan 0.5-Hz FIR high-pass is applied upstream. This
   matches P5-A's inclusive-endpoint centered 16-s contract. Support frames are
   `33..533` inclusive (501 frames) at 200 Hz, TR 2.1 s / 420 trigger samples.
2. **Band-power flattening:** `pilot/stage_d/tokens.py::band_power` uses four
   ordered 4-s blocks (`reshape(n,26,4,800)`), SciPy `welch(nperseg=400)` five
   bands `(0.5–4,4–8,8–13,13–30,30–45 Hz)`, `log(max(sum,1e-12))`, layout
   `(n,26,4,5)`. `t1/data.py` applies
   `raw.transpose(0,2,1,3).reshape(len(raw), -1)` → `(n,4,26,5)` 520-d order
   `[time_block, channel, band]`. P5 uses this verified cache only; no
   re-flattening/order reinterpretation is introduced.
3. **Pretrained CBraMod:** `pilot/cbramod/model.py` loads official `CBraMod()`
   with `proj_out = nn.Identity()`; `pool(tokens)` expects `(n,26,16,200)` and
   returns channel mean → 4 ordered 4-s time-bin mean flatten → 800-d; encoder
   input scaled `/100`. `feature-verification.json` records official revision
   `b9e961003214326972c567eff390e75b0287e32a`, checkpoint SHA-256
   `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`,
   random seed `12345`, and pretrained/random encoder state digests. Historical
   older revision constant in one historical script was resolved by P0
   correction-v2/F0 replay; P5-B0 consumes only the verified cache and never
   re-extracts/retrains.
4. **Release-direct DiFuMo-64 targets:** `pilot/extract.py::read_run` reads the
   checksum-verified release pickle, drops the two global-signal columns,
   validates 64 ROI columns and equal trigger/ROI lengths, selects valid frames
   via `protocol.frame_indices` (history 3200, interval 420), and stores the
   64-ROI target. `t1/data.py` checks shape `(567,64)`, finite values, frame
   order contiguous, strictly increasing trigger order with spacing 420±2,
   and exact feature-context alignment. No extra target filtering/normalization
   is applied by P5-B0; target arrays are loaded only through the verified
   training-role loader.
5. **Role/time/fold semantics:** P0 role manifest is immutable/unmodified;
   `pilot/p0/guard.py` and `t1/data.py` enforce participant-disjoint roles and
   training-only materialization. P3/P5 `ordered_folds` sorts scan IDs and uses
   `np.random.default_rng(42).permutation(sorted_participants)` into four
   groups of three; P5 verifies that the P0 stored fold participant partitions
   match setwise. Observed **benign ordering difference:** P0 manifest stored
   fold scan-list ordering follows split-file order, while P3/P5 use sorted
   scan IDs; participant partitions are identical, so allocations/inner
   partitions/scan choices are unchanged. No protocol change is required.
6. **Seed serialization/byte order:** P3 `deterministic_seed` uses UTF-8
   pipe-joined decimal strings and the first 8 SHA-256 bytes interpreted
   big-endian as uint64; quantile is first 8 SHA-256 bytes big-endian /2^64;
   RNG is `np.random.default_rng(seed).permutation(list)`. P5 implements the
   approved new seed `20261221` with exact payloads
   `p5-fold-order|20261221|u`,
   `p5-start|20261221|u|d|participant`,
   `p5-inner3|20261221|`+pipe-joined sorted allocated participants; this is
   verified in unit tests against independent `hashlib` byte-order arithmetic.
7. **Allocation/BIBD/full-support:** P3 `bibd_blocks` implements AG(2,3):
   nine lines `y=m*x+b` + three vertical `x=c`, 12 blocks size 3, each point
   appears 4×, every pair exactly once; P5 implements the same block mapping
   with the P5 fold-order seed. P3 `segment_bounds(fullsup)` uses
   `floor(q*(501-L+1))`, end exclusive start+L over support positions 0..500;
   P5 implements identical full-support mapping for lengths 80/160/240/480
   and exhaustively verifies bounds/nesting. P3 canonical data key included
   fold/budget/N/frame counts/entries; P5 uses universe/budget/N/frame counts/
   entries and verifies 192 unique allocations (no cross-draw duplicates).
8. **Inner selection and Ridge primitives:** P3 `inner_fold_partitions` uses
   sorted participant set + seeded permutation split into 3 contiguous
   validation chunks (`N/3` participants) and fit complement (`2N/3`), returning
   sorted fit/val tuples; P5 implements same with P5 seed, inner fit/val frames
   exactly `2B/3` and `B/3`. P3 `prepare_svd` performs train-only mean/std
   (ddof=0, zero→1), SVD `np.linalg.svd(xs, full_matrices=False)`, intercept
   `y_mean`, `coef=Vt.T @ ((S/(S²+t))[:,None] * U.T @ yc)`. P3 Arm A computes
   inner validation normalized MSE `mean_roi(MSE_roi / var_inner_fit)`,
   participant-macro averages each validation participant, curve averages three
   folds, selects minimum with tie lowest alpha, refits outer at selected
   `alpha_norm * n_fit`. P5 primary implementation mirrors these exact formulas
   while caching coefficients per alpha per inner fold (mathematically
   identical, no protocol change).
9. **Effective df/C-fixed:** P3 `effective_df = Σ s²/(s²+t)` on standardized
   training features/intercept excluded; `complexity_mapping(rho)` sets
   `target_df = rho * n_train`, invert monotone curve by 300-step bisection on
   fitting partition singular values only, `alpha_norm=t/n_fit`; outer C-fixed
   uses `rho=0.01`, `n_fit=B` → target df **14.4 at B=1440 / 7.2 at B=720**.
   P5 primary implementation duplicates P3 formulas; independent Stage B uses
   a separate numerically stable SVD-inner/scikit-learn-Ridge implementation
   and independent bisection. P3 `complexity_mapping` target feasibility check
   `target < rank*(1−1e-9)` and convergence residual tolerance are retained.
10. **Scoring/common-reference:** verified `t1/core.py::training_scale` computes
    per-ROI mean/variance from concatenated training targets at support frames
    33..533 with variance floor `1e-12`; `scan_metrics` computes
    `normalized_mse = mean_roi(MSE_roi/train_variance)`; `participant_macro`
    averages scans within participant then participants equally. P5-B0 computes
    reference variances for each of the four 9-participant discovery universes
    from all scans of those universe participants on support 33..533 only
    (never locked-test/development/held-out discovery outcome); no discovery
    held-out outcome score is computed during P5-B0.
11. **Approved narrowing vs historical P3 scope:** P3 source implements 4 arms
    (A, B fixed-alpha10, C-selected, C-fixed), anchor/fullsup, random/BIBD and
    deduplicated 32-cell matrix; P5-A explicitly froze only **Arm A + Arm
    C-fixed**, **fullsup + BIBD**, 4 discovery universes ×12 draws ×2 budgets
    ×2 N ×2 families = **768 configurations**, with 1,152 Arm-A inner
    partitions. P5 implements the approved narrowed protocol only; it does not
    run Arm B, C-selected, anchor placement, random-triples, 32-cell sweep or
    discovery held-out evaluations.
12. **Independent reference requirement:** P3 `p3_verify.py` postverify replays
    P2/P3 archived results using shared data layout but independent math; P5-B0
    goes further: Stage B contains separately coded role/cache/feature/target
    loader, allocation/BIBD/full-support/inner-partition reconstruction,
    scikit-learn StandardScaler+Ridge outer refits all 768, standalone stable
    SVD Arm-A inner curves, independent effective-df inversion, and comparisons on
    scalers/coefs/intercepts/effective df/predictions using predeclared
    tolerances. It does not import P5-B0 fitting/sampling/common helpers and
    does not rely on archived metric replay.

## 3. Discrepancies and resolution status

| Item | Finding | Resolution |
|---|---|---|
| P5 seed vs P3 seed/prefixes | P5-A requires new seed `20261221` and `p5-*` payloads; P3 source uses seed `20261219` and `p3-*` payloads | **Implemented per approved P5-A**; P3 artifacts untouched; no silent reuse of P3 draw realization |
| P3 32-cell/4-arm code vs P5 approved subset | P3 source/runner executes four arms and placement/allocation policies; P5-A approves only Arm A/C-fixed, fullsup/BIBD, 768 configs/1,152 Arm-A inner partitions | **Approved narrowing implemented**; no additional representations, architectures, budgets, hypotheses or adaptive analyses; P5 fitter omits discovery held-out scoring |
| P0 stored fold scan order vs P3/P5 sorted scan IDs | P0 manifest fold scan lists are split-order; P3/P5 use sorted solve IDs; participant partitions match setwise | **Benign ordering difference recorded**; P5 uses P3 sorted-scan semantics and verifies P0 participant partitions setwise; scientific design unchanged, no stop required |
| Historical CBraMod revision/cache caveat | Historical extraction once used older fork revision; P0 correction-v2/F0 verified official revision/checkpoint cache identity | P5-B0 consumes only verified training-role caches through `t1/data.py` and checks seals; no inference or re-extraction |
| P5-B0 no discovery outcome scoring | P3 fitter computes outer held-out discovery metrics; P5-A/B0 restricts to training-only fitting/selection/reference and independent verification on training/synthetic inputs | P5 fitter does not compute discovery outer metrics; independent verification compares predictions only on allocated training feature inputs; no new discovery outcome scores |
| Future Stage C-E | P5-A requires separated future stages and fail-closed without P5-B1 authorization | Dedicated future guard requires authorization/readiness/allowlist hashes; production defaults absent -> PermissionError; synthetic fixture tests only |

**Source-audit verdict:** no unresolved source/documentation conflict requires
stopping for protocol review. Every implemented formula/seed/allocation/readout
matches the approved P5-A protocol and verified source primitives; the two
scope differences (new seed/prefixes and narrowed arms/single placement-policy)
are explicitly approved P5-A settings, not silent protocol changes.
