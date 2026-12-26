# P4-R — Independent Qualification Audit and Scientific Decision

Status: **P4-R complete; STOP after qualification audit and protocol proposal.**
Original P4-B1 `BLOCKED_ELIGIBILITY_GATE` is preserved. No external outcome was
inspected; no target/feature extraction, model fitting, role assignment, new
transfer or GPU job occurred. Technical dataset incompatibility is **not**
scientific falsification of the P1–P3 discovery result.

## 1. Audit outcome in one paragraph

Independent audit confirmed raw integrity (436/436 SHA-256 matches), exact
`.set`/TSV channel parity (40/40), BOLD/motion metadata (40/40), and the
original P4-B1 reported timing count under old logic (37/40). It found material
implementation/provenance defects: enforced boundary-restoration residual
reduces structurally timing-valid sessions from **37/40 to 3/40 (3/22
participants)**; C0 is only count-consistent (38/40 sessions have all four
count fields =288) and not independently established; required 16-s inclusive
endpoint/preprocessing edges reduce contiguous-≥120 sessions from 3 to 2;
and the acquired NATVIEW cap lacks FT9/FT10 universally. Standard 10–20
19-channel coverage is only **12/22 participants** on a single run (15/22 in
session union) and montage+strict timing yields **1/22** participant
(fragmented ≥120: 1; contiguous ≥120: 0). Therefore **no defensible revised
NATVIEW external protocol can meet the frozen minimum 20 eligible / 10
untouched evaluation participants**. The original P4-B1 stop remains valid
and is strengthened by the audit.

## 2. Scientific interpretation of the preserved B360 bridge

The verified P4-B0 bridge results are preserved without rerun:
- Arm A selected alpha: `I_bridge = -0.03875`, **10/12** negative evaluation
  participants (descriptive screen pass).
- Arm C-fixed: `I_bridge = -0.00516`, **8/12** negative (descriptive screen
  magnitude/consistency fail).
- Mean BP-vs-PT ranking reversal occurs **only** in the selected-alpha arm;
  C-fixed has BP better at both N3 and N9 (mean no reversal).
- **36/192** selected-alpha units chose the upper-boundary alpha `1000`
  (alpha counts 10:49, 100:107, 1000:36); no lower-boundary selections.
- No new Ridge sweep was run in P4-R; bridge predictions/receipts/postverify
  remain unchanged.

**C-fixed complexity and causal-budget caveat:** fixed relative complexity
`rho=0.01` targets effective df `rho * B`, so it is **14.4 at B1440** (P3)
but **3.6 at B360** (bridge). Thus the bridge changes absolute readout
complexity for C-fixed alongside support length/budget, and selected-alpha
changes readout complexity too; the bridge is a same-cohort budget-transport
descriptive control and **does not isolate the causal effect of supervision
budget**. Absolute effective df and selected-alpha differences must be
reported in any future interpretation; no causal budget claim is licensed.
Feature re-extraction: existing 26-channel pooled CBraMod/LaBraM features
cannot be converted into reduced-montage features because both models mix
channel tokens (CrissCross channel/time attention + channel-axis positional
convolution for CBraMod; learned electrode positional embeddings + token
attention for LaBraM). Any revised montage requires fresh frozen extraction
with official encoders/checkpoints and, before external outcome scoring, a
matched minimal NeuroBOLT discovery bridge on the same revised contract. Band
power is per-channel separable in formula, but matched re-extraction is
cleaner than assuming cached conversion; no feature extraction was executed.

## 3. Comparison of recovery options

Scoring is qualitative + exact eligibility evidence from
`P4R_JOINT_ELIGIBILITY.json`; no option was executed or scored on outcomes.

| Option | Scientific validity / estimand preservation | Participant eligibility (exact evidence) | Statistical precision | Resource cost | Rank / verdict |
|---|---|---|---|---|---|
| **1. NATVIEW standard-19 common montage + fragmented valid supervision** | Requires explicit estimand change from uninterrupted recording duration to **fixed usable paired-supervision allocation**; fragmentation preserves 3:1 budget/BIBD/nested support in principle but changes autocorrelation/effective information (support spans ~9 blocks median base; illustrative AR(1) n_eff ~68 at ρ=.3 vs120; cannot assume equal independence). | Standard 19 = 15/40 sessions, **12/22** participants any complete run (15/22 union-only); strict timing =3/40,3/22; both = **1/22**; fragmented ≥120 =1 at all margins. **Fails min20/10.** | Planned n=12 nominal MDD ~0.030 if feasible; with only 1 joint participant, no meaningful precision; fragmentation/effective-info loss would further affect inference. | Qualification CPU only; if ever feasible would need fresh feature extraction/GPU + matched bridge + external test CPU/GPU; currently not executable and cannot pass gate. | **Rank 2 (not feasible).** Smallest NATVIEW protocol change but fails eligibility and alters estimand/autocorrelation most. |
| **2. NATVIEW standard-19 common montage + shorter contiguous support** | Preserves contiguous recording semantics/autocorrelation better than fragmentation, but reducing below 120 frames changes B_ext/N3=120 allocation contract and still is duration-scaled rather than original B1440; no evidence shorter helps while preserving central 3:1 allocation contrast. | Standard19=12/22; strict timing=3/22; both=1/22; contiguous ≥120 after required preprocessing edges = **0/22**, and shorter support still can't reach 20. **Fails min20/10.** | Worse statistical precision from fewer frames/effective information at fixed N=3/9; only 1 joint session at best. | Same new extraction/GPU/matched-bridge burden if repaired; current data fail gate. | **Rank 3 (least feasible).** Preserves contiguity but reduces estimand/budget and fails eligibility hardest. |
| **3. Separately authorized alternative independent cohort (e.g., ds006040 rest, 28 participants, new versioned protocol)** | Only option with plausible path to ≥20/≥10 independent participants; can preserve the central representation×allocation question and prefer contiguous support if pre-outcome qualification passes (if fragmentation needed, explicit estimand change + matched bridge). | NATVIEW evidence rules out current cohort: max 12 montage,3 strict timing,1 joint of 22; alternative cohort not yet qualified (P4-A metadata only), so eligibility **not yet established** and must pass same ≥20/10 pre-outcome gate. | Planning methodology (participant-macro, B_ext=360, n=12 target, conditional bootstrap limitations) carries over; actual precision depends on qualified n and support/autocorrelation; no outcome data inspected. | Highest future cost: new access/license/version pin, likely tens-of-GB transfer/storage (large processed tree; old NATVIEW caps insufficient), new CPU/GPU budget if later approved, fresh readiness/qualification receipts; no new checkpoints; zero cost spent in P4-R beyond CPU audit. | **Rank 1 (recommended next protocol, separately authorized only).** |

**Ranking rationale:** Option 1 is the smallest protocol modification to the
NATVIEW design, but the acquired data have only 12/22 complete standard-19
participants and 3/22 strict-timing sessions (1 joint); no protocol tweak can
reach 20/10 without channel fabrication/imputation, lowering eligibility, or
unapproved cohort substitution. Option 2 is even less feasible and weakens
precision/estimand. Option 3 is the only path that can plausibly retain the
central independent representation-by-allocation question with the frozen
minimum participant gate; it requires a new authorization and cannot be
started automatically.

## 4. Recommended next protocol (one) and its requirements

**Recommendation:** do **not** run a revised NATVIEW experiment on the
acquired data. Recommend **separately authorized P4-S0** pre-outcome
qualification of an alternative independent cohort (candidate OpenNeuro
**ds006040**, 28 adults, processed fMRIPrep BOLD 190 volumes TR 2.0 s and
raw/processed 63-ch/5000-Hz/FCz EEG lineage; all facts require fresh
qualification) under a new versioned protocol amendment, with no automatic
substitution. Full proposed gates/design are in `P4R_PROPOSED_PROTOCOL.md`.

**Exact eligibility evidence for the recommendation:**
- NATVIEW acquired set: 40 rest sessions/22 participants; raw 436/436 integrity
  PASS; BOLD/motion 40/40; trigger sidecars 39 present/37 valid; original B1
  timing 37/40 but corrected strict timing **3/40 sessions (3/22)**; C0 not
  established; standard 10–20 19 complete **15/40 sessions, 12/22** any-run
  participants (15/22 union-only); standard19+strict timing **1/22**;
  fragmented ≥120 **1/22** all margins; contiguous ≥120 **0/22** across
  margins. All fail frozen **20 eligible / 10 evaluation**.
- Alternative cohort: currently **unqualified**; P4-S0 must establish actual
  montage completeness, units/resampling/16-s inclusive endpoint, strict
  timing/boundary/dummy provenance, preprocessing-edge valid support ≥120 per
  participant (or approved fragmented estimand with matched bridge), and
  ≥20 eligible/10 evaluation before roles or outcomes. If it fails, stop and
  return to reviewer; do not lower min20/10, fabricate/interpolate channels or
  substitute silently.

**Remaining blockers before any alternative-cohort external test:**
1. New reviewer authorization/versioned protocol amendment for alternative
   cohort; access/license/institutional terms confirmation; no silent
   substitution for NATVIEW.
2. New provider manifest/version pin, allowlist, transfer/storage caps
   (likely > NATVIEW's 6.5 GB/25 GB because ds006040 processed tree is large;
   old caps authorize NATVIEW only), isolated environment/dependency pins.
3. Actual common-montage feasibility ≥20 participants (fixed standard19 or
   another preregistered defensible montage; never fabrication/imputation);
   strict timing/residual enforcement, dummy-volume provenance resolution,
   trigger sidecar validation, exact endpoint/resampling/preprocessing edges,
   ≥120 valid frames per participant (contiguous preferred).
4. If fragmentation needed: explicit revised estimand + deterministic rule +
   matched NeuroBOLT discovery bridge with fresh reduced-montage CBraMod/LaBraM
   features before external outcome scoring; GPU/feature-extraction resource
   approval (existing verified weights only, zero new checkpoints).
5. Fresh readiness/qualification receipts, frozen role/seed manifest before
   outcome access, independent post-verification; no ACM MM modification or
   locked/development NeuroBOLT access.
6. P4-B1 remains a recorded technical stop; no P4-B2/P4-B3 execution.

## 5. Publication implications

- **No external validation result exists.** P4-B1/P4-R are pre-outcome
  technical qualification/audit reports; they cannot confirm or falsify the
  central representation-by-allocation effect and cannot establish absence of
  external transport.
- The discovery P1–P3 results remain intact and must be described as
  same-cohort discovery evidence with their existing caveats; the B360 bridge
  is a descriptive same-cohort budget-transport control only, not a causal
  supervision-budget experiment, with C-fixed absolute effective df changing
  from 14.4 (B1440) to 3.6 (B360).
- A manuscript may report the independent-cohort validation as **not
  available/blocked by technical qualification** for the acquired NATVIEW
  release: universal absence of FT9/FT10 from the physical cap, 45–61-channel
  bad-channel attrition yielding only 12/22 complete standard-19 participants,
  boundary/ASR timing and provenance limitations (only 3/40 strict
  timing-valid), and <20 eligible participants. This is a limitation of the
  external validation dataset/protocol fit, not evidence that the scientific
  effect is false or absent.
- If a separately authorized alternative cohort later passes pre-outcome
  qualification and executes the frozen external test, that result should be
  added as a new independent-cohort report with its own deviations,
  eligibility ledger, matched bridge if revised, and independent postverify.
  If no such cohort is authorized, avoid claiming independent external
  generalization; state the discovery-only scope transparently.
