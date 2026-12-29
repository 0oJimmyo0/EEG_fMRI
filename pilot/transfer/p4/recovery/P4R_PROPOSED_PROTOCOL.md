# P4-R — Proposed Revised Protocol (Not Authorized / Not Executed)

Status: **PROPOSED ONLY — STOP AFTER P4-R**. No revised external experiment,
additional acquisition, target/feature extraction, role assignment, fitting or
outcome scoring was performed. P4-B1 original `BLOCKED_ELIGIBILITY_GATE` is
preserved; technical incompatibility is not scientific falsification.

## 1. Bottom line for NATVIEW

On the acquired NATVIEW rest release, **no defensible fixed common montage and
timing rule reaches the required 20 eligible / 10 untouched evaluation
participants**:

- Frozen 26-channel contract: 0/40 sessions complete (FT9/FT10 absent from the
  official 61-EEG-position cap); 0/22 participants.
- Standard 10–20 19-channel contract: 12/22 participants have a complete
  single run; 15/40 sessions; 15/22 only if pooling channel availability across
  sessions (not allowed without a new protocol/imputation).
- Independent strict timing (constant boundary-residual offset): **3/40
  sessions / 3/22 participants** vs original 37/40 under unenforced residuals.
- Standard 19 + strict timing: **1/22 participants**; + fragmented ≥120 valid
  frames: 1/22 at base/timing/preprocessing edges; + contiguous ≥120:
  **0/22**. Therefore even the smallest fragmented-support modification
  cannot preserve the required design on acquired NATVIEW.

**Do not execute a revised NATVIEW external experiment.** If a future release
of NATVIEW with more participants/complete montage or a new researcher-approved
cohort becomes available, the contract below is the minimal scientifically
defensible revision to consider; otherwise proceed to the separately
authorized alternative-cohort qualification protocol in §4.

## 2. Conditional revised NATVIEW-style contract (for future expert review only)

### 2.1 Fixed montage and feature contract

- Use the **standard 10–20 19-channel canonical order** (`FP1, FP2, F7, F3,
  FZ, F4, F8, T7, C3, CZ, C4, T8, P7, P3, PZ, P4, P8, O1, O2`) only if a
  future approved cohort supplies complete fixed mapping in every included
  run; never fabricate/rename/interpolate electrodes or progressively drop
  channels to reach 20 participants.
- Official model compatibility is established for all 19 labels: LaBraM
  `standard_1020` contains all labels with `input_chans` indices ≤128
  (max 83); CBraMod accepts variable channel counts in canonical channel order.
- **Fresh feature re-extraction is mandatory** for CBraMod and LaBraM on the
  reduced montage: pooled 26-channel features mix channels through CrissCross
  channel/time attention + channel-axis positional convolution (CBraMod) or
  channel-identity positional embeddings + token attention (LaBraM), so they
  cannot be sliced/converted to 19 channels. Band power is per-channel Welch
  and mathematically channel-separable, but must still use the exact matched
  windows/order and should be re-extracted alongside encoder features or
  sliced only under a verified channel-order/window equality receipt. No
  cached 26-channel encoder features are reused.

### 2.2 Timing, window and preprocessing-edge gate

For every candidate run:
- Actual `.set` chanlocs labels/order must equal sidecar; units uV/250 Hz;
  fixed 19-channel exact order; finite signal metadata.
- Urevent R128 288 unique regular markers; retained R128 links unique/
  monotonic; no duplicate/non-monotonic retained markers; boundary events
  strictly ordered/in-range with finite positive durations (only documented
  New Segment start marker NaN at latency~1 allowed); **enforce reconstructed
  timing residual constant up to one session-level crop offset** (range ≤0.5
  native sample); paired trigger sidecar metadata/values/order/clusters 288
  and clock residual ≤0.05 s; BOLD/motion geometry/alignment valid.
- **C0/C5 dummy-volume provenance must be explicitly established** from
  provider/author metadata/confirmation (or an approved preregistered
  sensitivity resolution). Count consistency alone (288 volumes = 288 trigger
  clusters = 288 R128 where valid) is not sufficient.
- Exact 16-s inclusive endpoint: 250→200 MNE resampling event mapping,
  3201-sample `[end-3200,end]` extended window, bounds `end≥3200`,
  `end≤n200-1`; no boundary cut inside window plus required timing/resampling
  and filter edge margin (minimum 3.3 s FIR half-length + 0.05 s timing +
  rounding guard = 3.358 s, or an explicitly re-derived validated margin).
- If fragmented supervision is proposed, each selected frame's 16-s EEG
  window must lie entirely inside one continuous block; never concatenate raw
  EEG, resample across gaps or apply temporal filters across discontinuities.
  Filters/resampling must be applied per block with edge margins; report
  block count/lengths and effective-information sensitivity.
- Gate: require ≥20 eligible participants and ≥10 untouched evaluation
  participants before any role assignment or outcome access; otherwise stop
  and request reviewer decision. Never choose timing/run/montage/preprocessing
  based on prediction performance.

### 2.3 Design A vs Design B definition

- **Design A (preferred if feasible):** contiguous centered 120-frame valid
  participant support; N=3 120 frames, N=9 40 frames nested by frozen quantile
  `floor(q*(120-L+1))` with seed `p4-start|20261220|u|d|p`; 12-block AG(2,3)
  BIBD; 10 training-core + 12 evaluation roles; 10 leave-one-core-out
  universes; expected 960 units; primary `I_ext` and confirmation criterion
  unchanged (`I<0`, `|I|≥0.01`, ≥75% negative eval participants, conditional
  eval bootstrap 95% CI upper<0); arm A selected alpha primary, C-fixed
  `rho=0.01` robustness control, random CBraMod seed12345 and pretrained
  LaBraM secondary controls.
- **Design B (only if a future approved cohort/data release passes feasibility
  with fragmentation):** redefine the external estimand explicitly as
  **fixed usable paired-supervision allocation** at N=3=120 vs N=9=40 valid
  frames (360 frames/condition), not uninterrupted recording duration. Use the
  deterministic outcome-blind rule in `P4R_TEMPORAL_SUPPORT_FEASIBILITY.md`:
  partition valid frames into maximal blocks, Hamilton-proportional 120-slot
  allocation across blocks (ties earliest), centered contiguous sub-block per
  block, ordered-support 40-frame N=9 subset with the frozen quantile seed,
  unchanged BIBD/role balance/nesting. Report blocks, adjacency, gap and
  autocorrelation/effective-information sensitivity; do not treat frames as
  independent subjects. All eligibility and role gates apply before outcomes.

### 2.4 Conditional matched NeuroBOLT discovery bridge

If any revised common-montage/fragmented external contract is ever approved,
run a minimal matched discovery-cohort bridge on the existing verified
NeuroBOLT training-role caches **before external outcome scoring**: same
19-channel montage and canonical order, same preprocessing/window/feature
formulas, same support/fragmentation rule and budgets B=360 (N3=120/N9=40),
same BIBD/inner-selection arms and common-reference invariant; report only the
minimal predeclared matched units, not a new exploratory sweep. Fresh encoder
feature extraction on the matched discovery montage is necessary for
CBraMod/LaBraM; cached 26-channel pooled features cannot be converted. The
existing P4-B0 B360 bridge results are preserved and remain descriptive only.

## 3. C-fixed complexity clarification carried into any future protocol

The P4-B0 B360 bridge selected-alpha arm A result `I=-0.03875` (10/12
negative), C-fixed `I=-0.00516` (8/12 negative), mean ranking reversal only in
arm A, and 36/192 upper-boundary alpha selections are preserved unchanged; no
new Ridge sweep is authorized. Fixed `rho=0.01` gives target effective df
`rho*B`: **14.4 at B1440** (P3) but **3.6 at B360** (bridge), so C-fixed
changes absolute readout complexity across budgets and the bridge does not
isolate a causal effect of supervision budget. Future reporting must state
absolute effective df and avoid causal budget claims; arm A remains primary.

## 4. Recommended next protocol (one): separately authorized alternative-cohort pre-outcome qualification

Status: **PROPOSED ONLY; requires separate reviewer authorization and fresh
resource/access approval; not executed and no data substituted.**

1. **Cohort candidate:** evaluate **OpenNeuro ds006040** (CC0, 28 healthy
   adults; rest EO/EC; processed fMRIPrep BOLD 190 volumes TR 2.0 s per P4-A
   metadata; raw/processed EEG 63-ch/5000 Hz/FCz family requiring actual
   qualification) under a new versioned protocol amendment; keep any other
   approved independent cohort as reviewer-selected alternative. Do not
   silently substitute ds006040 or reuse NATVIEW results as if the same cohort.
2. **Bounded stage P4-S0 (pre-outcome metadata/qualification only):** pin
   dataset snapshot/version/manifest/license/institutional terms; enumerate
   all rest sessions/participants; check actual standard-19 common-montage
   availability per run; verify units/resampling/16-s inclusive endpoint,
   trigger/boundary/dummy-volume provenance with strict residual enforcement,
   BOLD/DiFuMo atlas/motion/affine checks, ≥120 valid contiguous frames per
   participant after preprocessing-edge margins. If contiguous support fails,
   evaluate Design B only with explicit estimand redefinition and matched
   NeuroBOLT bridge plan; stop if <20 eligible or <10 evaluation participants
   or any safety/access/provenance gate fails. No targets/features/roles/fits/
   outcomes during qualification.
3. **Required fresh gates before any later external test:** new access/license
   confirmation; fresh provider allowlist/version hashes; isolated environment
   pins; fresh readiness receipt binding code/config/checkpoints/atlas;
   strict qualification receipt; frozen role/seed manifest before external
   outcome access; independent post-verification replay; predeclared failure
   categories and no post-outcome protocol change.
4. **Resource requirements (for future approval, not spent in P4-R):**
   new transfer/storage caps adequate for selected ds006040 derivatives (P4-A
   metadata indicates a large tree, likely tens of GB; existing NATVIEW-only
   ≤6.5 GB transfer/≤25 GB caps do not authorize it); new CPU/GPU allocation
   for any later fresh feature extraction and external test (existing verified
   encoders/checkpoints only; zero new checkpoints); separate independent
   audit receipts. P4-R itself consumed only CPU metadata/hash audit within its
   2 CPU-core-hour cap and no transfer/GPU. Do not start acquisition or GPU
   work under P4-R.
5. **Alternatives if ds006040 fails P4-S0:** stop and return to reviewer for a
   new protocol; do not relax min20/10, fabricate/interpolate channels or
   silently substitute another cohort. NATVIEW under current acquired files is
   not a viable fallback for the frozen protocol (joint ≤1 participant).

## 5. Stop rule

P4-R stops here. No revised external experiment, new dataset transfer, GPU
job, feature/target extraction, role assignment, fitting or outcome scoring is
authorized by this document. Reviewer must choose whether to authorize P4-S0
(alternative cohort) or another separately specified protocol.
