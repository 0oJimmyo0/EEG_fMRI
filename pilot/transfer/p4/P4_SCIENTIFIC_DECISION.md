# P4-A — Scientific Decision and Recommended P4-B Scope

Status: **P4-A preparation complete; no external acquisition or execution
performed.** Recommendation: approve a bounded **P4-B** validation of the
single primary test on **NATVIEW resting-state EEG–fMRI** using the frozen
duration-scaled `B_ext=360` protocol. Do not begin P4-B automatically.

## 1. Recommendation: one independent cohort

**Select NATVIEW only** (original NITRC/FCP-INDI provider release, task-rest,
author-preprocessed derivatives). Rationale:
- Independent NKI cohort of 22 adults with simultaneous resting EEG–fMRI;
  acquisition site/task/participants independent of the 12-participant
  NeuroBOLT discovery cohort; no documented overlap with TUEG/TUAB/TUEV-lineage
  pretraining (exact pretraining manifest confirmation remains a P4-B item).
- Official 10-min eyes-open rest scans with TR=2.1 s match the discovery TR
  and provide paired EEG/BOLD with usable boundary/timing provenance in the
  inspected provider example.
- Processed EEG/BOLD and trigger/motion sidecars are individually selectable
  from provider manifests; bounded acquisition is small (~128 MB core/run).
- Alternative OpenNeuro **ds003768** is rejected (raw-only 32-ch, no processed
  fMRI/ROI derivatives, 10-min rest/15-min sleep insufficient for 480 frames);
  **ds006040** is a fallback only if NATVIEW fails pre-outcome qualification
  (190 volumes at TR 2.0 s is also insufficient for 480 frames, and version/
  preprocessing/timing qualification would restart).

## 2. Exact replication infeasibility and changed estimand

- **B1440/N3 requires 480 contiguous target frames per participant = 1008 s
  at TR 2.1 s.** NATVIEW rest is 10 min (≈286 TR slots maximum) and the
  inspected NATVIEW recording has EEG boundaries with longest continuous span
  358.168 s; even B720/N3 (240 frames = 504 s) is not safe to assume. Both
  alternatives also fail 480 frames/run at their TRs. Concatenation across
  gaps/runs is forbidden. Exact P3 B1440/N3 replication is therefore
  **infeasible** without changing the budget.
- **Proposed external estimand:** `I_ext` at `B_ext=360` target frames
  (quarter-scale total supervision; N3=120 frames/252 s, N9=40 frames/84 s;
  ratio 3:1 preserved), full-support temporal placement within a frozen
  120-frame participant support, pair-balanced AG(2,3) BIBD triples (12
  draws), matched 3-fold participant-grouped alpha selection (arm A) and
  fixed effective-complexity `rho=0.01` robustness control (`C-fixed`).
  Decision rules are pre-registered before external outcome access. This tests
  external transport of the sign/representation ordering at a shorter
  contiguous horizon, not exact supervision-duration replication; absolute
  NMSE levels and effect magnitude are not directly comparable to P3.
- Design: 22 participants → 10 training-core + 12 untouched evaluation
  (minimum 20 eligible/10 evaluation); 10 leave-one-core-out nine-participant
  training universes; 12 draws × 4 families × 2 N = 960 unique units. No P3
  32-cell sweep. Secondary controls: random CBraMod and pretrained LaBraM at
  the same two arms; primary test is BP vs pretrained pooled CBraMod, arm A.
- Precision: using P3 median participant-level interaction SD 0.03752 as
  same-cohort proxy, nominal 80% power MDD is 0.0303 (n=12) / 0.0332 (n=10),
  with only ~15% power at the unchanged 0.01 practical threshold. Therefore
  the primary criterion retains `|I_ext|≥0.01` but also requires a 95%
  participant-level conditional bootstrap CI upper bound <0; a point estimate
  above 0.01 with overlapping CI is directional/underpowered, not confirmed.
  Training-pool uncertainty is separately reported via the 10 leave-one-core
  universes and hierarchical sensitivity bootstrap; draws/windows/ROIs are
  never treated as independent subjects.

## 3. P3 closeout reporting corrections (outcomes preserved)

P3 requires no rerun; no material implementation defect was found. Five
documentation statements in the original P3 Markdown reports are corrected
separately in `P4_P3_CLOSEOUT_AUDIT.md`: (C1) placement-effect per-arm
endpoints, (C2) B1440 allocation bound ≤0.00045 not ≤0.0001, (C3/C4) final
C-selected B1440/B720 ranges, (C5) fixed-alpha direction depends on placement
and B720 selected-vs-fixed max is 0.02562, and (C6) wording that implied P2-C
attenuation was causally tied to repeated triples alone. Clarifications:
P3 does not isolate repeated triples causally; arm C is a matched selection
grid (not necessarily identical achieved complexity), whereas C-fixed directly
matches effective-DF target; P3 concerns BP vs pretrained pooled CBraMod only
(no pretraining-specific causal claim); 32 cells/folds/draws/ROIs reuse the
same 12 participants and are not independent replications.

## 4. Remaining blockers before P4-B

1. Separate researcher authorization of the bounded P4-B acquisition/
   qualification/feature/primary-test request and caps (≤6.5 GB transfer,
   ≤25 GB peak storage, ≤24 CPU-core-hours, ≤0.5 A6000 GPU-hour, 0 new
   checkpoints).
2. Fresh scoped G0–G5 audit/readiness receipt binding exact provider release/
   allowlist, code/config, atlas/resampling assets, checkpoints, roles/seeds.
3. Confirm active NITRC/FCP-INDI registration, noncommercial institutional
   research-use basis, quota and host; pin provider manifest/version and exact
   rest-run files (22 target participants; up to 44 rest runs).
4. Resolve per-run NATVIEW `R128` trigger/boundary/dummy-volume (`ndvols`)
   provenance and verify ≥120 contiguous valid aligned frames for every
   included participant; stop/review if <20 eligible or <10 evaluation.
5. Verify 26-channel mapping (NATVIEW 60/61-ch processed montage), V→µV unit
   audit, 200 Hz windowing and band-power/CBraMod/LaBraM feature parity;
   resolve nilearn dependency (absent in verified P3 interpreter), pin
   DiFuMo-64 atlas/label digest/affine and motion-confound extraction parity;
   confirm no pretraining sample overlap or document residual uncertainty.
6. Freeze role manifest/seed and unique-unit design receipt before external
   outcome access; run independent post-verification before reporting.

## 5. Proposed bounded P4-B execution authorization

Authorize only: (a) NATVIEW task-rest processed-object acquisition within the
allowlist and caps; (b) pre-outcome qualification and frozen target/feature
cache construction (no model training, no new checkpoints, no ACM MM changes,
no locked NeuroBOLT access); (c) the single frozen `B_ext=360` external test
with arm A primary/arm C-fixed control, secondary random-CBraMod/LaBraM
controls and independent replay; (d) public-safe reporting and stop. Excluded:
additional cohorts, protocol changes after outcome visibility, alternative
budgets/conditions, new exploratory sweeps, or any independent-cohort
acquisition beyond this approved NATVIEW bounded set. The proposed manuscript
direction remains representation-dependent paired-supervision allocation for
EEG-to-fMRI prediction; an external result may confirm transport, be
directional/underpowered, support only absolute allocation benefit without a
confirmed interaction, or fail to replicate, and will be reported accordingly.
