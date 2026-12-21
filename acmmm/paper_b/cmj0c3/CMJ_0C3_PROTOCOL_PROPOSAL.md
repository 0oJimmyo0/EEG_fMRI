# CMJ-0C3-E Protocol Proposal — Structured Cross-Modal Reliability Qualification

**Status:** `DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL`
**Schema:** `cmj0c3-protocol-proposal-v1`
**Machine-readable companion:** `CMJ_0C3_PROTOCOL_PROPOSAL.json`
**Unresolved decisions companion:** `CMJ_0C3_GAP_REPORT.md`
**Supporting analyses:** `CMJ_0C3_HISTORICAL_AUDIT.md`, `CMJ_0C3_LITERATURE_REVIEW.md`, `CMJ_0C3_MATHEMATICAL_ANALYSIS.md`

> **Execution is not authorized by this document.** It is a preparation-only proposal. No real-data feature extraction, predictor refitting, new validation scoring, dev_test/sealed access, backbone retraining, online adaptation, SIGReg or CM-JEPA-TTA implementation may occur until the researcher resolves all unresolved decisions and approves a separately frozen execution protocol. This proposal does not initiate CMJ-0C3-E, CMJ-0M or CMJ-1.

## 1. Objective and fixed constraints

CMJ-0C2 is accepted with historical outcomes **P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL**. Per researcher direction, **retain cross-modal reconstruction and retire independent 3-to-1 residual ranking as the primary reliability mechanism**.

CMJ-0C3-E proposes a validation-only controlled comparison of structured cross-modal reliability mechanisms using the existing three frozen CMJ-0B source checkpoints (seeds 2027/2028/2029), frozen source BN, the existing participant-disjoint source-role partition (fit 54 / select 18 / calibrate 18 from 90 source-training participants, 80,698 epochs) and the held-out 20 validation participants (18,242 epochs). Fixed requirements:

- No backbone retraining; no dev_test/sealed_final_test access; no online adaptation, SIGReg, CM-JEPA-TTA, CMJ-0M or CMJ-1.
- Primary predictor/attribution family is **ridge globally across all conditions**; no per-condition family selection; no MLP training in the primary execution budget.
- Source-only fitting/selection/calibration; validation labels are never loaded during extraction/operator QC/fitting/calibration/scoring and are read only by the post-score analyzer after scores are frozen.
- All arms, conditions and per-class metrics are reported, with collapse warnings, participant-paired bootstrap intervals and clean preservation; no synthetic corruption supervision is used in primary detection/localization.
- Public-safe aggregate artifacts only; private features/predictions/checkpoints/credentials never enter Git; failed logs and receipts are preserved.

## 2. Controlled arms C0–C5

All arms use the same seed organization, source-role split, participant-level metrics and matched-FPR policy below. **Quality-guided ridge** (C0 policy + predicted-latent ridge reconstruction) is the strongest internal baseline.

| Arm | Name | Proposed exact evidence definition |
|---|---|---|
| **C0** | Signal-quality detection | Existing nine per-modality CMJ-0C2 quality indicators (`zero_fraction`, `mean`, `std`, `mean_abs`, `rms`, `max_abs`, `excess_kurtosis` with constant-signal 0, `line_length`, `clipped_fraction_abs_ge_20`) computed from normalized inputs; calibrate-role clean per-indicator mean/std; modality evidence `E_0,m = RMS` of standardized indicators. |
| **C1** | Existing 3-to-1 residual ranking (historical comparator) | Existing CMJ-0C2 3-to-1 ridge predictors `f_m(z_{-m})` (384→128) with fit-role standardization, fixed λ grid and select-role participant-mean normalized MSE; residual `r_m = z_m - f_m(z_{-m})`; diagonal calibrate-role residual standardization; `E_1,m = RMS` standardized residual. Reuse existing CMJ-0C2 predictors after hash verification, or refit deterministically with identical frozen code/fixtures before scoring. **Retired as primary mechanism; comparator only.** |
| **C2** | Pairwise residual graph | Twelve directed pairwise ridge predictors `f_{i←j}` for ordered `i≠j` (target `i` from donor `j`, 128→128), fit role with fit-only standardization; shared λ grid `{0.01,0.1,1,10,100,1000}`, select-role participant-mean normalized MSE, ties within `1e-12` favor larger λ. Residual `r_{i←j}=z_i-f_{i←j}(z_j)`; diagonal calibrate standardization; edge score `e_{i←j}=RMS` standardized residual; node evidence `E_2,m = max` over the 6 incident directed edges `{e_{m←j}, e_{j←m}: j≠m}`. |
| **C3** | Structured joint residual attribution | Stack all 12 directed residuals; construct analytic affine fault dictionary `D=[D_1,D_2,D_3,D_4]` from frozen pairwise ridge weights: fault `δ_k` gives `+δ_k` on target-`k` blocks `(k←j)` and `-A_{i←k}δ_k` on donor-`k` blocks `(i←k)`, zero elsewhere. Solve block group-lasso over four modality blocks in calibrate-role diagonally standardized residual coordinates with a predeclared λ rule using source-calibrate clean diagnostics only; modality evidence `E_3,m` = fitted block norm/contribution for block `m` (ties canonical; multi-block active rates reported). Mandatory diagnostics: unwhitened/whitened dictionary rank, singular values and conditioning; exact/common-mode null-space diagnostic; residual covariance spectrum/shrinkage/conditioning; bootstrap support stability; clean/corrupted active-block counts; weights hash freeze. |
| **C4** | Quality + pairwise consistency | Per-modality normalized evidence ratios `R_{4,m}=max(R_{0,m},R_{2,m})`; same shared threshold calibration as every arm; ablation for incremental value of pairwise consistency over quality. |
| **C5** | Quality + joint attribution | Per-modality normalized evidence ratios `R_{5,m}=max(R_{0,m},R_{3,m})`; **primary structured policy** for proposed detection/localization/recovery gates; identical fusion rule to C4 pending `FUSE-01`. |

**Shared scoring and matched-FPR policy (proposed default `MATCH-FPR-01`, pending approval):** each arm produces nonnegative per-modality evidence `E_{p,m}(x,seed)`. Calibrate-role clean weighted 0.95 quantile `q_{p,m}` normalizes `R_{p,m}=E_{p,m}/q_{p,m}` (participant-equal epoch weights). Detection statistic `D_p=max_m R_{p,m}`; trigger iff `D_p > c_p` **strictly**. `c_p` is the source-calibrate clean quantile of `D_p` chosen so participant-equal-weighted clean rejection equals target `α` (proposed `α=0.05` primary; `α=0.01` sensitivity). Localization `m*=argmax_m R_{p,m}` with canonical first-occurrence tie. Thresholds/normalizers frozen before validation; realized validation clean FPR reported. **Guided recovery** uses CMJ-0C2 semantics: if triggered, replace predicted modality `m*`'s latent with ridge-predicted latent `f_{m*}(z_{-m*})` and compute frozen source logits; otherwise Source-Only logits. Clean-latent oracle replacement is a diagnostic only, not a theoretical upper bound.

## 3. Corruptions: existing + proposed operators, severities and invariance checks

**Existing eight conditions** (unchanged CMJ-0B laws): `{EEG,EOG,EMG,ECG}_{dropout,noise}`. Dropout persistently zero-fills selected modality; noise adds post-normalization Gaussian `σ=3.0` clipped to `[-20,20]` with exact CMJ-0B seed law `sha_seed("cmj0b_noise_v1|{subject_id}|{modality}")` PCG64. Total conditions = **59** (existing 8 + proposed 51).

| Proposed corruption | Applicable modalities & exact conditions | Operator / severity grid (proposed default, pending `CORR-*`) | Marginal-statistics preservation / checks |
|---|---|---|---|
| **Channel permutation** | EEG, EOG only (EMG/ECG have 1 channel; not fabricated). 3 conditions: EEG `single_swap`, EEG `full_derangement`, EOG `single_swap` (EOG full derangement equals swap; not duplicated). | Recording-persistent deterministic non-identity channel index permutation `x'[n,c,t]=x[n,π(c),t]`, seed `sha_seed("cmj0c3_channel_perm_v1|{subject_id}|{modality}|{severity}")` PCG64. `single_swap`: EOG swap `(0,1)`; EEG swap adjacent pair `k=seed mod 3`. `full_derangement`: PCG64 permutation of 4 channels, rotate if identity. | Per-channel sample multiset preserved (reindex error ≤`1e-6` float32); all nine **pooled** quality indicators exactly invariant (≤`1e-5`); π bijective/non-identity/persistent; no amplitude change. Quality C0 gets no systematic signal — tests cross-modal consistency. |
| **Temporal desynchronization** | All 4 modalities × signed lags `τ ∈ {-300, -100, +100, +300}` samples = **16** conditions (100 Hz: ±1 s, ±3 s). | Circular roll along 3000-sample epoch time axis, persisted for selected modality: `x'[n,c,t]=x[n,c,(t-τ) mod 3000]`. No seed; positive τ delays output. | Within-epoch per-channel sample multiset/moments/zero/clipped/kurtosis invariant ≤`1e-5`; FFT magnitude spectrum invariant ≤`1e-5`; `line_length` change attributable only to wrap-boundary difference; `τ mod 3000≠0`; non-identity/finite checks; cross-modal lag/embedding change verified on non-constant fixtures. Quality nearly invariant. |
| **Same-subject epoch substitution** | All 4 modalities × `p ∈ {0.5, 1.0}` = **8** conditions. | Recording-level deterministic derangement `π` of epoch indices (same subject only; same modality), seed `sha_seed("cmj0c3_epoch_sub_v1|{subject_id}|{modality}")` PCG64, no fixed points. `p=1.0`: every epoch `t` replaced by same-subject epoch `π(t)`. `p=0.5`: deterministic subset `S` of `ceil(0.5n)` epochs replaced by `π(t)≠t`; unsubstituted epochs bitwise clean. For `p=0.5`, corrupted-epoch mask marks only `t∈S`; only those epochs count as corrupted positives/localization denominator, unsubstituted epochs are clean negatives/diagnostics. | `p=1.0`: epoch pool and per-epoch quality-indicator multiset exact permutation (≤`1e-5`); pooled moments/quantiles match clean pool; subject identity preserved. `p=0.5`: exact copy of same-subject clean epochs; subset count exact; unsubstituted epochs bitwise clean; no cross-subject/multimodality mixing; mask exact. No fixed points; finite. Quality has no systematic marginal signal (`TPR≈FPR` distribution at `p=1`). |
| **Gradual gain drift** | All 4 modalities × `δ ∈ {0.10, 0.25, 0.50}` = **12** conditions. | Recording with `N` epochs indexed `e=0..N-1`: `g_e=1+δ(e+0.5)/N`; `x'_e=g_e x_e` across all channels/time; no clipping; all epochs have strictly nonzero drift. | Sample-wise ratio equals `g_e` ≤`1e-6`; mean/std/mean_abs/rms/max_abs/line_length scale by `g_e` ≤`1e-5`; `zero_fraction`, kurtosis, clipped fraction unchanged ≤`1e-5`; gain exact/positive/finite. Quality may detect scale changes; report incremental consistency value. |
| **Band-limited interference** | All 4 modalities × `α ∈ {0.5, 1.0, 2.0}` = **12** conditions. | Per subject/modality PCG64 noise shape `(n_epochs,C_mod,3000)` with seed `sha_seed("cmj0c3_band_interference_v1|{subject_id}|{modality}")`; per epoch/channel ideal FFT mask keeping `20 Hz ≤ |f| ≤ 30 Hz` (zero DC/Nyquist), inverse real signal, subtract residual mean, rescale each epoch/channel to RMS `α·σ_fit[modality,channel]` where `σ_fit` = fit-role source clean normalized-input channel std (source-only); add `x'=x+noise`, no clipping. | Added noise zero mean ≤`1e-5`, exact target RMS ≤`1e-5`, ≥0.99 added power in `[20,30]` Hz / out-of-band bins zero under mask ≤`1e-5`; no clipping; finite; fixture parity; covariance with clean reported; variance increases by design (not claimed preserved). |

All condition/operator details, seed strings and checks are also in `CMJ_0C3_PROTOCOL_PROPOSAL.json`. Exact new-corruption operators/severity grids are **proposed defaults**, not approved decisions.

## 4. Evaluation metrics, matched false positives and clean preservation

- **Primary unit:** participant-level seed-averaged equal participant weighting; pooled metrics secondary. Bootstrap: participant-paired cluster percentile bootstrap, 10,000 replicates, PCG64(2030) shared `(10000,20)` index matrix, seeds averaged within participant before bootstrap, two-sided linear percentile 95% exploratory CIs.
- **Detection:** participant-level AUROC/AUPRC primary (exact grouped-threshold ties), pooled AUROC/AUPRC secondary; matched-FPR TPR at `α=0.05` and `0.01`; realized clean FPR; CIs. Source-only thresholds must not use validation.
- **Localization:** `correct_localization`, `missed_detection`, `wrong_modality_intervention` partition corrupted epochs (missed detections included in denominator; for `p=0.5` substitution use exact corrupted-epoch mask); `clean_false_positive` on clean validation epochs. Report full decomposition per condition/arm.
- **Recovery:** guided predicted-latent-ridge arms for all policies; primary recovery F1 (same CMJ-0C2 subject-macro definition over true-present classes), accuracy, per-class F1, predicted/true class proportions and collapse warnings; clean deficit Source-Only minus guided arm. Report Source-Only, masked-fusion/mean-imputation simple arms, oracle controls (diagnostic only), quality-guided ridge (strongest internal baseline) and all policy-guided arms under identical controls; no collapse counted as recovery.
- **Latent/probe diagnostics:** retain CMJ-0C2 metrics (MSE/RMSE/MAE/cosine, `R²` fit-source-mean vs held-out-clean-mean separately, normalized MSE) where applicable.
- **Multiplicity:** exploratory feasibility qualification; no confirmatory multiplicity claims; all conditions/arms reported; no per-condition family selection; primary predictor family ridge globally.

## 5. Proposed exploratory scientific gates (pending `GATE-01`)

Define the pre-specified **quality-insensitive suite Q** = all 3 channel-permutation + all 16 temporal-desynchronization + all 8 same-subject epoch-substitution conditions = **27 conditions**. Quality C0 is expected to have no systematic marginal signal on Q.

| Gate | Proposed exact decision rule |
|---|---|
| **D3 — Structured detection on quality-insensitive corruptions** | Primary C5 mean participant-level seed-averaged AUROC across all Q conditions ≥ **0.80** AND matched-FPR TPR at `α=0.05` on Q exceeds C0 mean by ≥ **0.10** with paired 95% CI lower bound > 0. |
| **L3 — Structured localization on quality-insensitive corruptions** | Primary C5 mean correct localization across Q ≥ **0.80** AND each of four modality-family means within Q ≥ **0.70**; missed detections counted incorrect; wrong-modality/missed components and clean FP reported for every condition. |
| **I3 — Structured incremental value and attribution complexity** | On Q at `α=0.05`: (a) best of `{C2,C3,C5}` matched-FPR TPR gain vs C0 mean ≥ **0.10** with paired 95% CI lower > 0; (b) best of `{C3,C5}` mean correct-localization gain vs C1 mean ≥ **0.10** with paired 95% CI lower > 0; (c) to justify C3 over C2, report ΔC3−C2 mean AUROC and mean correct localization with paired 95% CIs and whether C3 improves ≥ **0.05** on at least one metric with CI lower > 0 — otherwise C3 is not claimed superior to C2. |
| **E3 — Detection-guided recovery and clean preservation (existing EEG conditions)** | Primary `predicted_latent_ridge_C5_guided` vs strongest matched control at matched-FPR policy: recovery primary F1 gain ≥ **0.03** on **both** `EEG_dropout` and `EEG_noise` AND clean deficit Source-Only minus arm ≤ **0.01**; controls include Source-Only, masked/mean simple controls, quality-guided ridge; collapse warnings never counted as recovery; all conditions reported. |
| **S3 — Recovery robustness across corruption families** | Primary `predicted_latent_ridge_C5_guided`: mean recovery gain vs strongest matched control ≥ **0.03** across EEG/EOG dropout/noise and every one of the existing eight conditions loses ≤ **0.02** vs its strongest matched control; on Q report mean guided recovery gain vs quality-guided ridge with paired CI and proposed requirement ≥ **0.03**, every condition loss ≤ **0.02**; all conditions/per-class metrics reported. |

All thresholds are proposed exploratory screens requiring researcher approval; they must not be changed after seeing validation results. Historical CMJ-0C2 gate outcomes remain P/R/D PASS, L/E/S FAIL.

## 6. Source-only ridge-grid expansion — separate substudy

The historical audit found all 12 CMJ-0C2 ridge predictors selected `λ=1000` at the grid boundary with strictly decreasing select curves. To avoid confounding predictor regularization with reliability mechanisms, **no expanded-λ predictor may enter the main C0–C5 reliability comparisons**. A separate, source-only ridge-grid expansion substudy (e.g., `λ ∈ {3000, 10000, 30000, 100000, 1000000}` on fit/select/calibrate roles, selection rule frozen separately) is proposed and tracked as unresolved `RIDGEGRID-01`; it may be run only as a separately approved/frozen substudy after reliability closeout.

## 7. Proposed execution resources, profiling and progression gates

**Preparation actual (CMJ-0C3-P):** documentation/public-file inspection and verification only; GPU **0 h**; dataset acquisition **0 bytes**; CPU well below **0.5 core-h** (conservative accounting **0.10 core-h** including all preparation/verification commands); public preparation artifacts < 1 MB. Final accounting is in `CMJ_0C3_PREPARATION_VERIFICATION.json`.

**Proposed CMJ-0C3-E execution caps:** max concurrent NVIDIA RTX A6000 GPUs **2**; aggregate GPU **≤2.0 h**; CPU **≤8.0 core-h**; storage **≤2.0 GB**; dataset/network acquisition **0 bytes**.

**Pre-profile planning projection** (must be replaced by measured synthetic profile before real data): GPU **0.20 h** (10% cap), CPU **3.0 core-h** (37.5%), storage **800,000,000 B** (40%), planned max concurrent GPUs **1** (cap 2). Basis: CMJ-0C2 actual profile/closeout (GPU 0.4594 h, CPU 0.5742 core-h, storage 1.298 GB including expensive MLP/classifier/supervised-detector training) minus unneeded training; adds 12 directed pairwise ridge fits per seed, 59 validation streams (8 existing + 51 new) with streaming corrupted-target branch forwards, source-only calibration and block-sparse diagnostics; no MLP/supervised-detector training for primary C0–C5; corrupted embeddings are streamed rather than densely persisted.

**Profile-first / progression gates:**
- **P0 — Synthetic workload profile before any real-data extraction:** run on target hardware; stop and report if projected GPU > **1.60 h**, CPU > **6.40 core-h**, storage > **1.60 GB**, or concurrency > **2 GPUs** (80% rule). After pilot timing, re-profile; never exceed caps.
- **P1 — Freeze & fixtures:** protocol/code/fixture hashes frozen; unit/parity tests for corruption invariants, ridge objective, pairwise dictionary algebra, group-lasso fixtures, normalization and metrics; failed logs preserved.
- **P2 — Source-only calibration & label-free scoring:** all fitting/selection/calibration frozen with receipt; validation labels not loaded; score freeze receipt and clean-latent oracle parity 0.0 before analyzer reads labels.
- **P3 — Independent replay:** separate Slurm job importing no production modules; independently verify provenance, corrupted-operator invariants, dictionary algebra, calibration isolation, matched-FPR thresholds, scoring semantics, metrics, gate decisions and resource accounting; `failure_count` must be 0.
- **P4 — Closeout & stop:** public-safe aggregate results/receipts/commit/push, local=remote verification, report all gates honestly, stop for researcher review before any CMJ-0M/CMJ-1 decision.

## 8. Verification plan summary

1. **Pre-freeze verification:** operator/invariance fixtures, ridge objective fixture, pairwise predictor/dictionary algebra fixture, group-lasso small-fixture reference, metric/tie tests, code-hash freeze.
2. **Execution guards:** frozen checkpoint/source-BN hashes; role-manifest hash; source-only standardization/calibration; labels not loaded during extraction/QC/fitting/calibration/scoring; state immutability; parity checks; no dev_test/sealed access; no dataset acquisition; streaming storage accounting.
3. **Score freeze:** all policy thresholds/normalizers frozen on source-calibrate clean only; validation scores/logits frozen before labels; clean-latent oracle parity 0.0.
4. **Independent replay:** separate job with no production imports; verifies provenance, operator parity and marginal invariants, pairwise dictionary formulas, calibration isolation, matched-FPR thresholds, recovery decision semantics, metrics/bootstrap, gate outcomes and resource accounting; preserves failed logs.
5. **Public-safe Git closeout:** aggregate safe files only; never commit private features/predictions/labels/checkpoints/credentials; verify remote HEAD.

## 9. Unresolved scientific decisions (not silently resolved)

All 12 decisions are `UNRESOLVED_PENDING_RESEARCHER_APPROVAL` in the proposal JSON and detailed with proposed defaults, alternatives and rationale in `CMJ_0C3_GAP_REPORT.md`:

`CORR-PERM-01`, `CORR-DESYNC-01`, `CORR-EPOCH-01`, `CORR-GAIN-01`, `CORR-BAND-01`, `MATCH-FPR-01`, `PAIR-GRAPH-01`, `ATTR-DICT-01`, `ATTR-SOLVE-01`, `FUSE-01`, `GATE-01`, `RIDGEGRID-01`.

No CMJ-0C3-E execution, validation scoring, real-data extraction, predictor refitting or CMJ-0M/CMJ-1 work may begin until researcher approval.

## 10. Primary literature basis

See `CMJ_0C3_LITERATURE_REVIEW.md` for full citations and preemption assessment: structured residuals/analytical redundancy (Chow & Willsky 1984; Lou et al. 1986; Gertler & Cao 2004), pairwise inconsistency (Kang et al. 2018), group/block-sparse recovery (Yuan & Lin 2006; Eldar & Mishali 2009; Zhang & Rao 2013), multimodal missing-modality/robust fusion (Baltrušaitis et al. 2019; Reza et al. 2024; Wu et al. 2024; MultiBench 2021), sensor desynchronization (Finkenzeller et al. 2025; Kuhse et al. 2026) and cross-modal reconstruction fault detection prior art (Jensen et al. 2026). No algorithm-level novelty is claimed for C0–C5 in isolation; novelty risk is high and must be judged after controlled results.
