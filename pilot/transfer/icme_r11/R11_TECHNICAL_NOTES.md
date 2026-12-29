# ICME-R11 Technical Notes, Pre-Diagnostic Repairs and Disclosed Protocol/Config Limitations

**Stage:** ICME-R11 (retrospective exploratory allocation validity and readout mechanism audit). **Starting HEAD:** `2dc07b088c270f14a543bfa918c0cc53ed22fe08`. All diagnostics in R11 were executed only after the pre-diagnostic freeze commit/ manifest (`R11_PROTOCOL_FREEZE_MANIFEST.json`). Frozen R10 public/private artifacts were used read-only and remain byte-unchanged.

## 1. Pre-diagnostic implementation repairs (before freeze; no diagnostic outcomes existed)

Before freezing R11, the synthetic pre-diagnostic test suite exposed implementation/metadata key errors in the draft R11 scripts (for example metadata key `eval` vs actual `eval_pids`, test fixture key `alias` vs `alias_by_pid`, and a missing `json` import in the synthetic test script). These were repaired before any real R11 sweep/control diagnostic was run, synthetic tests were rerun, and the passing receipt was written before the freeze.

The synthetic tests also checked Fourier phase-surrogate behavior. Multivariate Fourier phase randomization with a shared phase per frequency preserves the real mean, circular per-ROI power spectrum/autocovariance and lag-0 cross-ROI covariance exactly, but finite-sample **linear** edge autocorrelation is not exact; the protocol wording was narrowed before freeze to state circular preservation and to require quantification/disclosure of linear-edge deviation. The final synthetic test receipt reports 22/22 checks passed.

No frozen R11 script, protocol, config or manifest was modified after the freeze commit; `r11_analyze.py`, `r11_controls_analyze.py`, `r11_decide.py`, figures/verifier scripts are additive post-freeze analysis/verification code and do not alter any frozen diagnostic.

## 2. Disclosed discrepancy inside the frozen protocol/config pair: known-signal scale

`R11_PROTOCOL.md` Control E prose says the planted signal is scaled to RMS **equal** to the phase-randomized noise (nominal signal variance fraction ~0.5). The contemporaneously frozen `R11_FROZEN_CONFIG.json` and frozen `r11_engine.py` implement **signal RMS = 2 × noise RMS** (nominal planted signal variance fraction = 4/(4+1)=0.8). The diagnostic execution followed the frozen config/engine (`2×`) and was not changed after seeing outcomes. The known-signal controls are positive-detection sanity controls only and are not used for tuning, selection or primary classification. This protocol/config wording inconsistency is preserved openly as a versioned technical limitation rather than silently edited in the frozen files.

Relatedly, Control E protocol prose calls the four planted feature columns "predeclared"; the frozen config/engine define them deterministically from the frozen generator seed (`np.random.default_rng(seed).choice(dim,4,replace=False)`) before outcomes. The frozen config/engine behavior was executed and is disclosed here.

## 3. Disclosed non-substantive bootstrap RNG dtype heterogeneity in Task 1

The frozen Task 1 audit script (`r11_task1_audit.py`) used a standalone NumPy bootstrap with `default_rng(20261222).integers(0, 13, size=(10000, 13))` (default integer dtype). The main R11 sweep/control inference imports the corrected frozen R10 `r10_stats_v2.bootstrap_indices`, which uses the same seed, size and corrected `x[boot_idx].mean` indexing with `dtype=np.int16`. Both are valid participant resamples with 10,000 replicates; the fixed-seed percentile CI for the Task 1 paired Arm A–minus–C difference differs by at most `3.9e-5` (`main int16 [0.005956, 0.010956]` vs Task 1 default-dtype `[0.005995, 0.010950]`). The paired t mean/CI/p and exact sign-flip p are unchanged, and no classification depends on this difference. The verifier checks Task 1 with its own exact method and discloses this heterogeneity; frozen Task 1 files are not rewritten.

## 4. Disclosed finite Monte Carlo resolution for synthetic-null classification

R11 uses 10 synthetic-null draws (`SYNTH_NULL_DRAWS=10`). Following the protocol, the analysis reports the protocol-specified **add-one** empirical two-sided p (`(1 + # extreme)/(10+1)`), whose minimum possible value is `1/11≈0.0909`, alongside the raw tail frequency (`# extreme / 10`) and 2.5–97.5 percentile intervals. The frozen protocol classification text requires an empirical two-sided p≤0.05 for temporal specificity `SUPPORTED`; with 10 draws this threshold cannot be reached by the add-one p even when the observed value lies outside all 10 null draws. This resolution limitation is disclosed openly; the final decision reports both the literal predeclared add-one criterion and the exact null-range/raw-tail evidence, and does not tune the number of draws after observing results.

## 5. Post-freeze additive analysis/verifier debugging (no frozen changes)

The frozen diagnostic scripts (`r11_sweep.py`, `r11_controls.py`, frozen engine/constants) completed without post-freeze modification. Additive public analysis/verifier scripts were debugged after diagnostics finished: `r11_analyze.py` (2 script errors), `r11_controls_analyze.py` (3 script errors: nested dictionary initialization, helper refactor name, integer vs `R1_seed` name), and `r11_independent_verify.py` (7 setup/check errors, including scale-aware aggregation tolerance, Task 1 bootstrap dtype disclosure, sweep-condition indexing, CSV row-count configuration and Holm mapping). No frozen artifact was edited, no diagnostic metric/prediction was changed, and all repaired scripts produced the verified PASS outputs. A private append-style record of these attempts is retained under R11 private `attempts/`; pre-freeze synthetic-test repairs are noted in Section 1.

## 6. Resource and preservation posture

- No new datasets, participant payload, downloads, architectures, checkpoints, model training or GPU jobs were introduced.
- R10 private predictions/features and public artifacts were read-only inputs; R11 outputs are additional private arrays/shards outside Git plus aggregate public-safe tables, figures and receipts.
- Failed/debug attempts and this technical note are preserved; no outcome-dependent readout/rho/representation/hyperparameter selection was performed.
- **STOP after ICME-R11.**
