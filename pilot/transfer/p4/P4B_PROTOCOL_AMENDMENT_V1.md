# P4-B0 — Versioned Protocol Amendment V1 and B360 Bridge Freeze

Status: **FROZEN BEFORE external scientific outcome access** (2026-12-17).
Base commit: `a0a75f5324d248969b4035fc61114f4e27d34047`. P4-A documents under
`pilot/transfer/p4/P4_*` are preserved unchanged; this amendment is additive.
No acquisition, feature extraction, model execution or scientific fitting had
occurred before this freeze. No P5, ACM MM changes, NeuroBOLT
development/locked-test access or other datasets are authorized.

## A. Resolution of P4-A issues (authoritative amendments)

1. **Feature/target contract audit completed** (`P4B_SOURCE_AUDIT.md`).
   P0/P3 release-direct features are exact Stage D upstream-mode artifacts:
   MNE `read_run` 250→200 Hz, 26 channels, R149 triggers, µV; full-scan 0.5-Hz
   high-pass; centered 3200-sample epoch using the inclusive 3201-sample
   extended-window mean; band power `[time_block, channel, band]` ordering
   (520-d: 5 bands × 26 channels × 4 ordered 4-s Welch blocks), and pooled
   CBraMod/LaBraM `[channel mean, 4×4 time-bin mean, 200]` (800-d). D1
   waveform preprocessing is algebraically identical for the input window
   formula but D1 token caches are **not** P0/P3 pooled features
   (autocast disabled, float16 unpooled tokens); P4 re-extracts P0/P3 pooled
   features with official pinned encoders/checkpoints and never reuses D1
   token caches. Historical CBraMod revision-constant caveat is documented;
   P4 uses only official `b9e9610…` + checkpoint SHA above and records state
   hashes.
2. **Target normalization reconciled.** The release-direct target itself was
   produced by official `making_difumo.py` with
   `NiftiMapsMasker(detrend=True, standardize=True, standardize_confounds=True)`
   and motion confounds (per-run retrospective target construction), then
   global-signal columns dropped; P0/P3 added no target filter or additional
   normalization. NATVIEW target extraction must reproduce that exact
   official masker definition for every run before role splitting. Three
   layers remain distinct: (a) target definition (per-run detrend/standardize
   + motion confounds), (b) model-fitting normalization (train-only feature
   standardization; Ridge on raw targets; inner-fit metric reference), and
   (c) evaluation metric normalization (training-only common ROI variance).
   No evaluation target informs fitting, scaling or selection.
3. **Signal-access ledger** (also detailed in `P4B_SOURCE_AUDIT.md`):
   offline EEG 16-s history/full-scan 0.5-Hz filter; full-run target black-box
   masker processing; bridge common reference uses all scans of the nine
   outer-fit participants on the fixed 120-frame support (11/12 scans; frames
   outside allocated training spans) solely for evaluation metric
   normalization; held-out 120-frame support targets used only for scoring.
   A counterfactual invariance check will verify common-reference variance
   has zero influence on fits/selected alpha/complexity.
4. **26-channel mapping, endpoint convention, units, resampling, filtering,
   band-power and encoder pooling** are frozen to the exact P0/P3 contract in
   `P4B_SOURCE_AUDIT.md`; unavoidable external-cohort deviations are
   documented (NATVIEW author-preprocessed 250-Hz derivative/0.3–50-Hz
   pipeline vs original release; no raw MATLAB re-preprocessing; same
   P0/P3 200-Hz resampling/0.5-Hz high-pass/centered epoch/feature formulas;
   frozen checkpoints/revisions; official `get_datasets.py` optional
   0.15-Hz/absmax target branch not used). No silent target/preprocessing
   change.
5. **Statistical interpretation corrected** (`P4B_STATISTICAL_AMENDMENT.md`
   and source audit §5): reported power is nominal nonzero-effect detection
   power, **not joint confirmation-gate power**; conditional evaluation
   bootstrap captures only held-participant variability with fits fixed, not
   population-level training uncertainty; 10 overlapping leave-one-core-out
   universe resampling/range is descriptive sensitivity only, not a
   population confidence interval. Absence cannot be inferred solely from a
   CI including zero; failure categories distinguish directional/
   underpowered, absent practical effect and contradictory evidence.

## B. Minimal B360 discovery-cohort bridge (prespecified before external outcomes)

Purpose: test budget transport on the original verified discovery cohort
with existing training-role caches, before NATVIEW outcome access. It is a
control, not a new exploratory sweep or replacement for P3; regardless of
outcome, the NATVIEW primary budget/endpoint/criterion remain frozen.

- **Cohort/data:** existing verified NeuroBOLT training-role caches only
  (`p3_common.load_training_scans`); no external/development/locked data.
- **Budget/allocation:** `B=360`; N=3 `L=120` frames (252 s), N=9 `L=40`
  frames (84 s); ratio 3:1; four existing P3 outer folds (seed 42).
- **Scan choice:** lexicographically first outer-fit scan per selected
  participant (same as P3 metadata rule).
- **Fixed support:** 120 centered frames inside the historical 501-frame
  support (frames 33–533 inclusive): `offset = floor((501-120)/2) = 190`,
  `BRIDGE_SUPPORT = [223..342]` inclusive (120 frames; Python
  `SUPPORT[190:310]`). Every scan/training/evaluation uses this fixed support.
- **P3 pair-balanced BIBD:** exact P3 `bibd_blocks` on 9 outer-fit participants
  (seed payload `p3-fold-order|20261219|fold`); 12 blocks, each participant
  4×, each unordered pair 1×; 12 draws per fold; draw d uses block d for N=3;
  N=9 includes all nine outer-fit participants every draw.
- **Full-support placement:** P3 common quantile
  `p3-start|20261219|fold|draw|participant` mapped within the 120-frame
  support: `start = floor(q*(120 - L + 1))`; L=120 → start 0; L=40 →
  start 0..80; N9 window nested inside N3 support.
- **Families:** band power and pretrained pooled CBraMod only.
- **Readout arms:** A matched three-fold participant-grouped selected alpha
  on existing 11-point normalized-alpha grid; C-fixed rho=0.01 fixed
  effective-DF target (`0.01*360=3.6` outer; `0.01*240=2.4` inner) by
  training-partition SVD bisection. Inner partitions reuse exact P3
  `p3-inner3|20261219|sorted_participants` contract and matched frame budgets
  (N3 fit240/val120; N9 fit240/val120). Both arms share outer segments/SVD.
- **Normalization/evaluation:** common-reference ROI mean/variance computed
  from all scans of the nine outer-fold-fit participants on the fixed
  120-frame support (evaluation-only; no fitting/alpha/complexity role);
  predictions scored on held scans' fixed 120-frame support with historical
  `t1_core.scan_metrics` and `participant_macro` (scans within participant
  averaged, then participants equally) across the historical 12 held
  participants. Evaluation metric aggregation follows P3: per participant
  average over 12 draws/scans then condition difference.
- **Matrix:** expected 192 fit units before dedup (`4 folds ×2 N ×12 draws ×
  2 families`); canonical dedup exact; arms A/C-fixed share unit. Public
  results anonymized; private unit results/predictions under
  `.work/runs/p4-external-validation/bridge/`.
- **Frozen seeds/constants:** in `P4B_CONFIG.json`; code/config/readiness
  receipt must PASS before bridge fitting; independent postverify refits final
  predictions, selections, DF mapping, allocations, metrics, and
  common-variance invariance. If material implementation defect found,
  preserve failure, invalidate receipt, rerun only required scope.
- **Endpoint:** `I_bridge = [NMSE_BP(9)-NMSE_PT(9)] - [NMSE_BP(3)-NMSE_PT(3)]`
  arm A primary; C-fixed robustness; report absolute NMSE/MSE/r/Pearson
  variance/bias, absolute N benefit, selected alpha/effective df, per
  participant/fold/draw summaries, historical P3 anchors. Interpret as
  budget-transport control only; do not change external protocol based on
  result.

## C. Bounded authorization and sequential gates

Authorized NATVIEW only within: ≤6.5 GB decimal transfer, ≤25 GB decimal peak
storage, ≤24 allocated CPU core-hours total (including bridge), ≤0.5 A6000
GPU-hour total, zero new checkpoints, existing verified encoders only,
isolated private root `.work/runs/p4-external-validation/`. P4-B0 bridge must
complete and verify before P4-B1 acquisition; P4-B1 qualification/readiness
must pass before P4-B2 external fitting; P4-B3 independent verification
before interpretation. If timing provenance or CPU/GPU/resource profiling
cannot fit caps, stop before fitting/execution. No P5/another cohort/ACM MM
modification/NeuroBOLT dev or locked access/additional exploratory sweeps.
