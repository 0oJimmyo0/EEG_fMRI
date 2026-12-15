# MM-3A multi-participant scientific diagnostic report

**Date:** 2026-12-15
**Status:** authorized development diagnostics executed; scientific conclusions remain preliminary and inconclusive. The stage is **PARTIAL** because only two of four development roles met the paired technical criteria, timing remains Decision B, and the conditional confirmation gate was not met.
**Worktree:** `.work/acmmm-mm11`, branch `codex/acmmm-mm11`
**Analysis protocol:** `MM_3A_PRE_SCORE_PROTOCOL_FREEZE.md` (frozen before model scores).
**Analysis source:** local commit `cdf6330`; independent numerical verifier: `93baa6a`.

## Scope and records

The researcher-approved manifest was `b9a84567…58a68` (85 objects, 636,217,505 expected bytes). The initial acquisition included only its 51 development objects (382,041,187 bytes). No reserved payload, new checkpoint, dataset, atlas, stimulus product or signal was acquired during MM-3A. The two reserved participants remain unacquired and inaccessible. Locked NeuroBOLT data were not accessed; ICME and ICML permissions and artifacts were unchanged.

Per-run QA retained DEV-0 and DEV-1 for paired comparison. Their frozen galleries contain K=13 and K=8 disjoint observations. DEV-2 was excluded because required CBraMod channels were absent. DEV-3 was excluded for missing channels and an unresolved 98-sample event/urevent residual. No replacement was selected. The corrected 450-ROI observed-support spatial adaptations, input identities, C0/C5 candidate mappings, and full model-support windows were checked before scoring.

All comparisons use the exact same per-role candidate order under C0 and C5. C0 and C5 are source-supported timing sensitivity conventions, not verified synchronization or a necessarily exhaustive uncertainty set. No physiological lag was optimized. The 20-frame SwiFT representation is treated as dependent on its full 42-second support; the CBraMod centered view uses 30 seconds at +6 s, and its two-context view averages 30-second windows at +0 s and +12 s over the same 42-second union. Nonoverlap prevents direct input overlap but does not establish statistical independence; whole-run preprocessing and shared Inscapes stimulus timing remain possible dependencies.

The analysis is an offline participant-held-out development study. SwiFT's whole-recording normalization is retained and is not causal or prospective inference. All standardization and paired alignment transformations were fit on one development role and applied to the other. No fitting or selection used evaluation-role labels. The held-out participant folds are descriptive feasibility checks, not population inference.

## Feature extraction and verification

Frozen batch-one extraction used the previously pinned CBraMod (`b9e9610…`) and SwiFT (`0b07cb1…`) implementations and verified checkpoints. Strict loaded-state/tensor comparisons, official output axes, finite/noncollapsed features, and same-input repeatability passed. Random controls used actual randomly initialized pinned architectures with seed `20261215`; no random feature vectors were substituted. CBraMod outputs `[1,19,30,200]` were pooled to 200-D per view. SwiFT outputs `[1,288,2,2,2,20]` were pooled over the complete token grid to 288-D. The feature cache contains 13 DEV-0 and eight DEV-1 rows for the frozen feature families, with 84 D1 geometry comparisons.

An independent cache audit passed 57 identity, shape, key-set, finiteness, and no-score checks. A second independent NumPy implementation recomputed all D1 CKA values and cyclic-shift summaries, and all D2/D3 directional MRRs and per-query reciprocal ranks: **2,700 numeric checks passed**, maximum absolute discrepancy `7.8e-16`. The full repository suite passed **97 tests**. No method training occurred; D3 only fit the prespecified conventional mappings.

## D1 — Independent representation geometry

Values below average DEV-0 and DEV-1; ranges show the two role-specific descriptive values. The calibration column is observed CKA minus the mean of all nonzero cyclic row shifts. These finite shift values are descriptive null references, not p-values. Candidate counts are only K=13 and K=8, much smaller than feature dimensions.

| Timing | EEG feature | fMRI feature | CKA mean (role range) | CKA minus shift-null mean (role range) |
|---|---|---|---:|---:|
| C0 | Band power | ROI-450 | 0.331 (0.261–0.400) | −0.051 (−0.063–−0.040) |
| C0 | Band power | SwiFT | 0.394 (0.334–0.453) | +0.011 (−0.013–+0.035) |
| C0 | Band power + covariance | ROI-450 | 0.322 (0.245–0.399) | −0.053 (−0.067–−0.039) |
| C0 | Band power + covariance | SwiFT | 0.387 (0.320–0.454) | +0.012 (−0.013–+0.037) |
| C0 | CBraMod centered | ROI-450 | 0.179 (0.121–0.237) | −0.046 (−0.071–−0.020) |
| C0 | CBraMod centered | SwiFT | 0.326 (0.202–0.450) | +0.096 (+0.013–+0.178) |
| C0 | CBraMod two-context | ROI-450 | 0.174 (0.117–0.231) | −0.043 (−0.074–−0.011) |
| C0 | CBraMod two-context | SwiFT | 0.321 (0.203–0.439) | +0.103 (+0.011–+0.194) |
| C5 | Band power | ROI-450 | 0.297 (0.273–0.320) | −0.061 (−0.128–+0.006) |
| C5 | Band power | SwiFT | 0.377 (0.347–0.407) | +0.015 (+0.002–+0.028) |
| C5 | Band power + covariance | ROI-450 | 0.285 (0.271–0.299) | −0.068 (−0.129–−0.006) |
| C5 | Band power + covariance | SwiFT | 0.368 (0.331–0.405) | +0.011 (−0.004–+0.027) |
| C5 | CBraMod centered | ROI-450 | 0.181 (0.155–0.207) | −0.036 (−0.043–−0.029) |
| C5 | CBraMod centered | SwiFT | 0.332 (0.199–0.465) | +0.115 (−0.009–+0.239) |
| C5 | CBraMod two-context | ROI-450 | 0.200 (0.190–0.210) | −0.018 (−0.043–+0.008) |
| C5 | CBraMod two-context | SwiFT | 0.330 (0.231–0.430) | +0.110 (+0.016–+0.204) |

The full 84-entry matrix also includes standalone covariance, random CBraMod, random SwiFT, and all nonzero cyclic shifts. Only 2/84 observed values exceeded every cyclic shift. The positive CBraMod–SwiFT shift-adjusted geometry was concentrated in DEV-0; DEV-1 values were close to its shift means. Conventional band-power geometry was comparable to or stronger than the pretrained EEG geometry in several cells. These results do not establish stable pretrained cross-modal geometry beyond conventional and random controls.

## D2 — Temporal observability diagnostics

The table compares fixed-ridge participant-held-out retrieval for the centered 30-second CBraMod view and uniform averaging of two CBraMod views over a 42-second union. Values are participant-macro bidirectional MRR with the range across the two held-out roles.

| Timing | fMRI target | EEG view | Macro bidirectional MRR (role range) |
|---|---|---|---:|
| C0 | ROI-450 | Centered 30 s | 0.263 (0.213–0.313) |
| C0 | ROI-450 | Uniform two-context 42 s | 0.299 (0.251–0.346) |
| C0 | SwiFT | Centered 30 s | 0.315 (0.239–0.390) |
| C0 | SwiFT | Uniform two-context 42 s | 0.315 (0.240–0.390) |
| C5 | ROI-450 | Centered 30 s | 0.268 (0.217–0.319) |
| C5 | ROI-450 | Uniform two-context 42 s | 0.252 (0.209–0.296) |
| C5 | SwiFT | Centered 30 s | 0.293 (0.238–0.348) |
| C5 | SwiFT | Uniform two-context 42 s | 0.314 (0.236–0.392) |

The direction and magnitude vary with target and C0/C5 mapping. A 74-second support for the fixed HRF-inspired history leaves only K=6 and K=4, below the frozen K≥8 retrieval floor, so HRF-weighted and matched-smoothing retrieval were not run. No temporal condition is selected. Autocorrelation, upstream full-run processing, and common stimulus timing prevent interpreting these small-gallery results as independent neural samples or participant-specific correspondence.

## D3 — Conventional paired-supervision alignment

The fitting fold uses the other eligible participant; all standardization, covariance, regression, and CCA transforms are fit only on that participant. Methods are fixed alpha-1 ridge, alpha-1 ridge truncated to rank 4, and four-dimensional regularized CCA. Table values are the mean of the two held-out-role bidirectional MRRs; ranges give the two fold results. The macro random-ranking reference is 0.292 (the exact gallery-specific expectations are 0.2446 for K=13 and 0.3397 for K=8). No hyperparameter or timing convention is selected from these values.

| Timing | EEG feature | fMRI feature | Method | Macro MRR (fold range) | EEG→fMRI / fMRI→EEG MRR | Macro chance |
|---|---|---|---|---:|---:|---:|
| C0 | Band power | ROI-450 | Ridge | 0.250 (0.183–0.317) | 0.281 / 0.219 | 0.292 |
| C0 | Band power | ROI-450 | RRR rank 4 | 0.249 (0.182–0.317) | 0.282 / 0.217 | 0.292 |
| C0 | Band power | ROI-450 | CCA-4 | 0.213 (0.161–0.265) | 0.259 / 0.167 | 0.292 |
| C0 | Band power | SwiFT | Ridge | 0.263 (0.250–0.277) | 0.296 / 0.231 | 0.292 |
| C0 | Band power | SwiFT | RRR rank 4 | 0.266 (0.245–0.286) | 0.291 / 0.240 | 0.292 |
| C0 | Band power | SwiFT | CCA-4 | 0.256 (0.210–0.303) | 0.301 / 0.212 | 0.292 |
| C0 | Band power + covariance | ROI-450 | Ridge | 0.261 (0.212–0.311) | 0.271 / 0.252 | 0.292 |
| C0 | Band power + covariance | ROI-450 | RRR rank 4 | 0.266 (0.225–0.308) | 0.264 / 0.269 | 0.292 |
| C0 | Band power + covariance | ROI-450 | CCA-4 | 0.241 (0.191–0.292) | 0.276 / 0.206 | 0.292 |
| C0 | Band power + covariance | SwiFT | Ridge | 0.309 (0.265–0.354) | 0.280 / 0.339 | 0.292 |
| C0 | Band power + covariance | SwiFT | RRR rank 4 | 0.291 (0.263–0.319) | 0.268 / 0.314 | 0.292 |
| C0 | Band power + covariance | SwiFT | CCA-4 | 0.332 (0.273–0.391) | 0.300 / 0.364 | 0.292 |
| C0 | CBraMod two-context | ROI-450 | Ridge | 0.299 (0.251–0.346) | 0.329 / 0.269 | 0.292 |
| C0 | CBraMod two-context | ROI-450 | RRR rank 4 | 0.278 (0.235–0.322) | 0.279 / 0.278 | 0.292 |
| C0 | CBraMod two-context | ROI-450 | CCA-4 | 0.268 (0.220–0.316) | 0.294 / 0.242 | 0.292 |
| C0 | CBraMod two-context | SwiFT | Ridge | 0.315 (0.239–0.390) | 0.291 / 0.338 | 0.292 |
| C0 | CBraMod two-context | SwiFT | RRR rank 4 | 0.316 (0.241–0.391) | 0.295 / 0.337 | 0.292 |
| C0 | CBraMod two-context | SwiFT | CCA-4 | 0.287 (0.241–0.333) | 0.292 / 0.283 | 0.292 |
| C5 | Band power | ROI-450 | Ridge | 0.259 (0.212–0.306) | 0.322 / 0.197 | 0.292 |
| C5 | Band power | ROI-450 | RRR rank 4 | 0.261 (0.197–0.325) | 0.298 / 0.224 | 0.292 |
| C5 | Band power | ROI-450 | CCA-4 | 0.261 (0.214–0.309) | 0.277 / 0.246 | 0.292 |
| C5 | Band power | SwiFT | Ridge | 0.321 (0.290–0.352) | 0.303 / 0.340 | 0.292 |
| C5 | Band power | SwiFT | RRR rank 4 | 0.305 (0.281–0.329) | 0.290 / 0.320 | 0.292 |
| C5 | Band power | SwiFT | CCA-4 | 0.254 (0.186–0.322) | 0.266 / 0.241 | 0.292 |
| C5 | Band power + covariance | ROI-450 | Ridge | 0.294 (0.238–0.350) | 0.305 / 0.283 | 0.292 |
| C5 | Band power + covariance | ROI-450 | RRR rank 4 | 0.278 (0.221–0.335) | 0.272 / 0.283 | 0.292 |
| C5 | Band power + covariance | ROI-450 | CCA-4 | 0.288 (0.263–0.312) | 0.298 / 0.278 | 0.292 |
| C5 | Band power + covariance | SwiFT | Ridge | 0.314 (0.297–0.331) | 0.277 / 0.352 | 0.292 |
| C5 | Band power + covariance | SwiFT | RRR rank 4 | 0.300 (0.285–0.315) | 0.259 / 0.341 | 0.292 |
| C5 | Band power + covariance | SwiFT | CCA-4 | 0.292 (0.263–0.320) | 0.288 / 0.295 | 0.292 |
| C5 | CBraMod two-context | ROI-450 | Ridge | 0.252 (0.209–0.296) | 0.303 / 0.202 | 0.292 |
| C5 | CBraMod two-context | ROI-450 | RRR rank 4 | 0.242 (0.197–0.287) | 0.277 / 0.206 | 0.292 |
| C5 | CBraMod two-context | ROI-450 | CCA-4 | 0.272 (0.258–0.287) | 0.292 / 0.253 | 0.292 |
| C5 | CBraMod two-context | SwiFT | Ridge | 0.314 (0.236–0.392) | 0.271 / 0.357 | 0.292 |
| C5 | CBraMod two-context | SwiFT | RRR rank 4 | 0.288 (0.239–0.336) | 0.255 / 0.321 | 0.292 |
| C5 | CBraMod two-context | SwiFT | CCA-4 | 0.307 (0.263–0.351) | 0.315 / 0.299 | 0.292 |

Most macro results are near or below the two-fold macro chance reference; a few exceed it modestly and their fold ranges are broad. Retrieval directions are often asymmetric. The two-role mean is not a population estimate, and the two folds are not independent confirmation. D3 does not demonstrate robust generalization or a clear limitation that uniquely motivates predictive temporal-view learning.

## RQ decisions and stopping point

- **RQ1 — Independent geometry:** *inconclusive; no stable positive evidence.* The CBraMod–SwiFT CKA advantage over cyclic shifts is driven mainly by one development role, while conventional features and random-backbone controls show comparable or larger similarities in several cells. Gallery size and feature dimension make the geometry descriptive.
- **RQ2 — Temporal observability:** *inconclusive.* The centered-versus-two-context effect changes sign or nearly vanishes across target and C0/C5 conditions. The scanner-origin uncertainty is separate from physiology; C0/C5 cannot resolve it. The required HRF-history retrieval had insufficient gallery size and was not run.
- **Preliminary RQ3 — Pair efficiency:** *not established.* Fixed ridge, rank-4 reduced-rank ridge and regularized CCA produce mixed, mostly chance-adjacent two-fold retrieval. This does not show that the proposed predictive-view method is needed or effective.
- **RQ4:** not evaluated. No independent confirmation, new cohort, stimulus-specific control, multimedia task or functional-transfer experiment was run.

No reserved participant was opened because the prespecified progression gate was not met: development findings are weak/inconsistent, timing remains ambiguous, and no frozen confirmation question would resolve a supported claim. No NeuroPlatonic method was implemented or trained. Do not advance to method development on these results alone. Return to scientific review; any larger cohort or timing clarification requires its own exact authorization and a specific claim-based rationale.

## Verification and resource accounting

The initial extraction used one batch-one A6000 job and produced a 302,469-byte pooled-feature artifact. Four GPU jobs failed closed before model extraction; the final duplicate launch encountered the existing output and did not alter the cache. All five GPU allocations are included in accounting. Total Slurm A6000 use is 58 seconds (0.0161 GPU-hours), including failed attempts. Total MM-3A allocated CPU use is 1,376 core-seconds (0.382 core-hours) and 422 elapsed job-seconds (0.117 hours), including prior per-run jobs and all failures. Total transfer remains 382,041,187 bytes; no new transfer/checkpoint occurred. Measured working storage was approximately 1.92 GB, below the 5 GB cap. GPU peaks were 686,583,808 allocated bytes and 1,063,258,624 reserved bytes. No scheduler allocation exceeded the approved 0.5 GPU-hour, 32 CPU-core-hour or 4 elapsed CPU-job-hour limits.

The six-person plan was not fully represented in paired results: only two development roles passed the frozen criteria, and the two reserved roles remain sealed and unacquired. Treat all values here as exploratory cache-derived development results. Do not call them held-out population estimates, verified synchronized alignment, or publication-grade confirmation.

## Final audit note

The preserved post-score suite log records `Ran 97 tests ... OK`. A final interactive rerun was attempted from the current login shell and the existing MM-2F `venv-nifti`, but both interpreters lack the `pytest` module and stopped before test collection; no package was installed and no source changed. The existing recorded 97-test pass remains the verification evidence. Documentation checks (`git diff --check`, report/source identity review, and public-safe scope review) were rerun for this checkpoint.
