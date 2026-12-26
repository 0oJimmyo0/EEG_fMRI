# P4 — Resource and Bounded Acquisition Plan (Proposal Only)

Status: **PROPOSED; NO ACQUISITION OR EXECUTION PERFORMED**. All caps and
paths below are proposals for a separately authorized **P4-B** stage. P4-A
made zero network data transfers, zero GPU/CPU scientific jobs and zero
checkpoint changes.

## 1. Bounded acquisition allowlist (NATVIEW rest only)

Target: original NITRC/FCP-INDI NATVIEW processed product for the `task-rest`
runs needed for up to 22 participants (one deterministic rest run per
eligible participant; if both sessions are required for pre-outcome
eligibility, at most 44 rest runs). No naturalistic-task, checkerboard,
eye-tracking, anatomical, raw-EEG/BOLD-volume, stimulus-video, or
reserved/extra dataset objects unless separately approved.

Per eligible rest run, the provider allowlist is restricted to:
1. Author-preprocessed continuous EEG `.set` (example provider size
   ≈41.5 MB) and matching EEG JSON / channels TSV / events TSV sidecars;
2. Author-preprocessed MNI152 3-mm BOLD `.nii.gz` (example ≈86.6 MB) and
   corresponding BOLD JSON;
3. Scanner/physiology trigger sidecars needed for `R128`/dummy-volume
   provenance (raw `recording-trigger_physio.json`/`.tsv.gz` or processed
   events/scans metadata, small);
4. Optional nuisance/QC files required for target extraction: motion
   confound `func_mcdt.1D` (or provider equivalent) and scans TSV; no
   Schaefer summary is used as the 64-ROI target;
5. Frozen DiFuMo-64 atlas maps and any spatial reference needed for
   extraction (public official nilearn/NeuroBOLT asset, bounded separately).

**Estimated bytes:** provider example core allowlist =
`128,150,648` bytes/run (10 objects); optional QC 7 objects adds ~`0.97` MB
per run. For 22 runs ≈`2.82` GB decimal; for the worst-case 44 rest runs
≈`5.64` GB decimal (+~43 MB optional). **Proposed transfer cap:
≤6,500,000,000 decimal bytes** including atlas/metadata reserve; exact
manifest byte total must be generated from the pinned provider CSV and
checked before transfer in P4-B. Provider ETags are not cryptographic
checksums; each downloaded object must pass size and SHA-256 verification
against a fresh private manifest.

**Provider/access gates (P4-B preconditions):** pin exact NITRC/FCP-INDI
release and provider manifest; confirm active NITRC/INDI registration and
noncommercial academic-use basis; confirm storage/quota on approved host;
fresh scoped receipt before any object body request. Do not use NEMAR mirror
terms (`license: null`) to override the original provider. Do not modify
ACM MM directories or read its reserved data.

## 2. Storage, compute and environment estimate

- **Private isolated root:** `.work/runs/p4-external-validation/` with
  `raw/`, `staging/`, `cache/{targets,waveforms,features}/`,
  `private_results/`, `predictions/`, `analysis/`, `logs/`, owner-only (0700)
  where supported. No writes to P1/P2/P3 private trees, ACM MM tree or
  NeuroBOLT locked data. No raw data/checkpoints in Git.
- **Peak working storage:** raw ≈5.7 GB worst case + staged same-size copy
  ≤1.5 GB + waveform/feature/target caches ≈2.5–4 GB + logs/archives <1 GB
  → expected <12 GB; **proposed peak storage cap ≤25,000,000,000 decimal
  bytes** with ≥2× headroom.
- **GPU:** no training and no new checkpoints. Frozen pooled features for
  three models (pretrained CBraMod, one prespecified random CBraMod seed,
  pretrained LaBraM) over 22–44 scans × ≈250–280 usable frames ≈16,500–37,000
  frame-model forward rows. Historical verified D1 token job processed
  3 CBraMod models × 15 scans × 501 frames (22,545 rows) in **197 s**
  on one A6000 (~0.055 GPU-hour including model load). External expected
  ≈0.05–0.12 A6000 GPU-hour; **proposed cap ≤0.5 A6000 GPU-hour** (one
  bounded job, account QOS allows at most two concurrent A6000; use one).
- **CPU:** target ROI extraction (nilearn on ≈288-volume 3-mm BOLD per run),
  EEG windowing/band power, cache/parity checks and 960 small Ridge units
  (B_ext=360; P3 profile was 1.25 s per B1440-N9 unit before parallelization,
  so B_ext units are smaller; ≤12 fork workers, `OMP/OPENBLAS/MKL=1`). Expected
  ≈6–12 CPU-core-hours; **proposed cap ≤24 allocated CPU-core-hours**
  including qualification, replay and post-verification; no prolonged GPU
  queue allocation beyond one bounded extraction job.
- **Dependencies/environment:** verified P3 interpreter has Python 3.11.5,
  numpy 2.4.2, scipy 1.17.0, scikit-learn 1.8.0, mne 1.12.1, torch 2.12.1
  but **lacks nilearn**. P4-B must either add a pinned nilearn build to a
  fresh, explicitly audited environment/Apptainer or install into a separate
  isolated environment; no environment mutation in P4-A. nilearn version,
  DiFuMo atlas file hashes and resampling settings must be pinned in the
  P4-B readiness receipt. MATLAB/EEGLAB preprocessing is not rerun; use the
  provider derivative after qualification.
- **Checkpoints:** reuse only existing verified checkpoints:
  CBraMod `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`
  (revision `b9e9610…`), LaBraM `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`
  (revision `c431221…`); random CBraMod architecture-matched init seed
  `12345` frozen before extraction with state hash recorded. **0 new
  checkpoints.**
- **P4-B private files that must stay outside Git:** raw downloads/staging,
  per-scan target/feature arrays, participant manifests/roles, private
  metrics/predictions, logs, diagnostic dumps, credentials/tokens. Public
  outputs must be anonymized aggregate JSON/Markdown only.

## 3. P4-B execution sequence (if and only if separately authorized)

1. Fresh G0/G1 scoped audit: freeze exact provider manifest/allowlist,
   access/license/quota confirmation, code/config hashes, roles/seed and
   environment/checkpoint/atlas hashes; readiness receipt must be PASS before
   any body transfer or inference.
2. Bounded transfer to isolated private raw tree; verify every object size
   and SHA-256; enforce cap and no extra files.
3. Pre-outcome qualification: per-run R128/boundary/dummy-volume map, 26-ch
   mapping/unit check, 120-contiguous-frame support availability, DiFuMo-64
   label/affine check, checkpoint/feature parity; freeze exact eligible
   participant role manifest and unique-unit design receipt. Stop/review if
   <20 eligible / <10 evaluation or any gate fails; do not substitute
   ds006040 or alter thresholds.
4. Extract frozen target/feature caches with cell hashes; run synthetic and
   integration parity tests; no outcome access until all checks pass.
5. Run the single primary external test (960 unique units; arms A + C-fixed;
   four families; 10 leave-one-core-out universes × 12 draws × N=3/9) under
   fresh readiness receipt; archive predictions privately (float32, checksum).
6. Independent post-verification replay; aggregate public-safe results and
   per-participant/universe/draw diagnostics; write scientific decision and
   stop. No additional same-cohort sweeps, new exploration, model training or
   alternate-cohort acquisition without new authorization.

## 4. Proposed P4-B authorization boundary (request to reviewer)

Authorize only: (a) bounded NATVIEW rest acquisition per allowlist above
≤6.5 GB transfer/≤25 GB peak storage; (b) qualification/preprocessing/target
extraction/feature extraction with ≤24 CPU-core-hours and ≤0.5 A6000
GPU-hour, zero new checkpoints; (c) the single frozen B_ext=360 external
primary test with secondary controls and independent post-verification;
(d) stop after P4-B decision/report. Explicitly excluded: any additional
cohorts, any raw-data/checkpoint redistribution, ACM MM changes, NeuroBOLT
locked/development signal access, model training, and any protocol change
after external outcomes are visible. P4-A ends here without executing any of
these steps.
