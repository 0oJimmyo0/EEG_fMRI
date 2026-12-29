# P4-B1 — NATVIEW Technical Qualification Report

Status: **BLOCKED AT ELIGIBILITY GATE — STOP REQUIRED**. Base commit for the
acquisition/qualification run: `83878798a331ecc1b341440f5cb80c53700420e5`
(P4-B1 environment/atlas/readiness pin on top of P4-B0 `ea47437`). Only the
authorized NATVIEW rest acquisition and pre-outcome technical qualification
were performed; no GPU job, no feature extraction, no target extraction, no
role assignment/fitting, no outcome scoring and no locked/development
NeuroBOLT access occurred.

## 1. Acquisition result

- Acquisition readiness receipt PASS (`P4B_ACQUISITION_READINESS_RECEIPT.json`,
  SHA-256 `2ad9fbefa4c4a8a3af01abdce06ca62cea8ee7f79792cbf8d92b8679c767e3c8`)
  bound the provider allowlist, environment, atlas, checkpoints and scripts.
  The bounded acquisition then fetched **436/436 approved provider objects**
  (40 rest sessions / 22 participants) totaling **4,808,204,848 decimal bytes**
  in 33.3 s wall (0 failed objects, 0 extra files, 0 missing files), with a
  private per-file SHA-256 manifest and public-safe receipt
  (`P4B_ACQUISITION_RECEIPT.json`).
- Transfer accounting: DiFuMo-64 atlas archive assets 3,980,620 bytes +
  NATVIEW objects 4,808,204,848 bytes = **4,812,185,468 bytes** projected
  transfer (cap 6.5 GB; **1,687,814,532 bytes remaining**). Provider object
  sizes matched fresh HEAD metadata; provider ETags are opaque and were not
  claimed as cryptographic checksums. Local private root usage after
  qualification is **4,868,410,807 bytes** (cap 25 GB; ≈4.87 GB), including
  the verified B0 bridge artifacts; no storage-cap pressure. No GPU job was
  launched and no checkpoints were created.

## 2. Candidate-rest-run qualification results (40 sessions / 22 participants)

| Check | Result |
|---|---|
| Frozen 26-channel mapping | **0/40 sessions complete; 0/22 participants eligible.** **FT9 and FT10 are absent in all 40 provider-preprocessed sessions** (the official NATVIEW BrainCap montage `BC-MR-64-X52.bvef` has no FT9/FT10 positions). Additional bad-channel omissions occur in 25/40 sessions: required-channel missing counts per session are 2 (15 sessions, only FT9/FT10), 3 (10), 4 (7), 5 (3), 6 (2), 9 (1), 10 (2); sessions also lack channels such as Cz/T8/Fz/O2/F4/Fp1/Fp2/P8/T7. Provider processed channel count ranges 45–61. |
| Provider EEG metadata (units/sampling) | 40/40 sessions have `channels.tsv` units=`uV` and sampling_frequency=250, `eeg.json` SamplingFrequency=250, and EEGLAB `.set` srate=250.0. EEG duration range 414.7–860.4 s. **250→200 Hz resampling, unit conversion into the feature pipeline and all feature extraction were not executed because the frozen-channel eligibility gate failed first.** |
| Trigger/BOLD volume mapping | 40/40 BOLD derivatives are `(61,73,61,288)` with zooms `(3,3,3,2.1)`, TR 2.1 s and the identical expected MNI 3-mm affine (`diag[-3,3,3]`, translation `(90,-126,-72)`); 40/40 motion `func_mcdt.1D` files have 288 rows × 6 columns with all finite values. 39/40 sessions have paired raw trigger sidecars (identical hashes where duplicated); 1 session lacks sidecars. 39/39 available sidecars have **288 scanner-trigger clusters**. One session has **550 nonstandard/duplicate R128 urevent markers** (288 unique latencies); one session has raw-trigger clock residual 0.488 s (above the pre-outcome 0.05 s engineering tolerance, >4× the normal 0.012 s residual and far below TR 2.1 s). **37/40 sessions have valid timing mapping**; 3 fail (1 missing trigger sidecars, 1 duplicate R128 markers, 1 clock residual). |
| Dummy-volume / C0–C5 ambiguity | All 40 runs have 288 BOLD volumes and 288 motion rows; 39/39 available raw trigger sidecars have 288 clusters and 39/40 EEG runs have 288 R128 urevent markers (the remaining run has 550 markers/288 unique latencies). The paper states the first five volumes are discarded in preprocessing. **C0** (processed 288-volume sequence aligned 1:1 to 288 R128/trigger ordinals) is the only count-consistent mapping without assuming unlogged marker removal; an extra **C5** drop cannot be reconciled with the retained 288-volume/288-trigger/288-marker evidence and was not applied. Residual provenance ambiguity is recorded; this choice was not selected by prediction performance. |
| 16-s history / contiguous-frame feasibility | All 40 runs were evaluated for boundary-free valid target-frame runs with strict 16-s EEG history (no boundary crossing). Max-run histogram spans 6–216 frames. Only **3/40 sessions reach ≥120 frames** (122, 124, 216); only **2/37 timing-valid sessions** reach ≥120 (122, 124 frames). The 216-frame session is the duplicate-R128 timing-invalid session. |
| Atlas / BOLD / motion checks | Pinned DiFuMo-64 2mm atlas labels/order digest matched release ROI order; synthetic `NiftiMapsMasker` smoke passed in the isolated `nilearn==0.12.1` overlay. BOLD shape/affine/zooms and motion shape/finite checks passed 40/40 runs. Target extraction was **not executed** because eligibility failed first (pre-outcome stop). Raw tree file count/sizes matched the private manifest (436/436) and receipt hashes verified. |
| Full eligibility | **0 eligible sessions / 0 eligible participants**; required minimum was 20 eligible participants (10 training-core + ≥10 untouched evaluation). |

## 3. Gate decision

`qualification_verdict = BLOCKED_ELIGIBILITY_GATE`; `stop_required = true`
(`P4B_B1_QUALIFICATION_RECEIPT.json`). Per P4-B1/P4 protocol: stop without
channel substitution, imputation, threshold lowering, temporal concatenation,
or automatic fallback-dataset substitution. No role manifest was frozen; no
target/feature caches, no alpha/complexity selection, no Ridge fitting, no
predictions and no external outcome scoring were performed.

## 4. Why this is a hard blocker, not an optimization choice

1. The frozen P0/P3/P4-B feature contract requires exact mapping to the frozen
   26-channel order including **FT9/FT10**. NATVIEW's official 64-channel cap
   has no FT9/FT10 positions, and provider preprocessing additionally drops bad
   channels per run (45–61 channels retained). These are unavoidable
   external-cohort differences under the frozen eligibility rule, which
   explicitly says any participant missing a required channel is ineligible.
2. Even if a new reduced-channel feature definition were considered, only
   2 timing-valid sessions reach the frozen 120-frame contiguous requirement
   after strict boundary-free 16-s history; most sessions fall below 120
   frames because of provider boundary removals and spacing. Changing channel
   vocabulary, frame length/support or timing tolerance would be a new protocol
   and is not authorized under P4-B1.
3. The P4-A/P4-B gate explicitly says: if fewer than 20 participants qualify,
   stop and request protocol review; do not shrink the design or substitute
   another cohort after seeing outcomes. ds006040 remains fallback only under a
   new approved protocol, not an automatic replacement.

## 5. Required reviewer decision before any further external work

Stop P4-B here. To proceed later, a separate protocol amendment would need to
choose and justify a feasible target cohort/feature definition (for example a
predeclared NATVIEW-friendly channel montage and shorter support with explicit
estimand change, or a separately authorized alternative cohort) and rerun the
fresh readiness gates. No such change was made here. Preserve this blocked
qualification as the honest external validation outcome at P4-B1.
