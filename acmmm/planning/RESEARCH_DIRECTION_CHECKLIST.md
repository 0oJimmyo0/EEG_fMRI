# ACM MM 2027 — Permanent Research-Direction Checklist

**Last updated:** 2026-12-15  
**Current priority:** Root-cause attribution after MM-4A (`ds002725` `sub-01`, `sub-02`, `sub-04`), testing within-subject vs cross-subject variance and residualized EEG spectral/temporal views before any Direction A predictive-view training.  
**Standing rule:** Do not silently switch directions, mark items complete without verified evidence, or combine all three mechanisms into a large architecture without evidence and approval. An inconclusive experiment is not automatically a failed hypothesis; failed and inconclusive results remain visible here.

---

## Direction A — Observability-Aware Predictive Views

- **Status:** IN PROGRESS (PRIMARY RESEARCH DIRECTION; NOT YET VALIDATED)
- **Supporting experiment identifier:** MM-3A (NATVIEW D0–D3) + **MM-4A (`ds002725` Gates 1–5, Diagnostics A–C)**
- **Source or artifact reference:** `acmmm/audits/MM_4A_EXECUTION_REPORT.md`, `acmmm/audits/MM_4A_PRE_SCORE_PROTOCOL_FREEZE.md`, `acmmm/audits/MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`, `acmmm/planning/DECISION_LOG.md` (D-061..D-065)
- **Verification status:** MM-4A Gates 1–5 verified; Diagnostic A (conventional + nuisance/null controls), Diagnostic B (CBraMod/SwiFT factorial + random controls), and Diagnostic C (`proj_out=nn.Identity()` vs `proj_out`) executed and independently replayed (252 checks, max error `0.000e+00`). Prespecified progression threshold to NeuroPlatonic training NOT met.
- **Scientific interpretation:** Question remains open and sharpened: under verified synchronization (`n=930` direct TTL10, steady-state `dummy_offset`), complete 19-channel EEG, 100% 450-ROI coverage, and `K=44` disjoint 40-s windows per subject, leave-one-subject-out (LOSO) cross-modal MRR stays near chance (`0.088–0.121` vs `0.0994` chance; only `cca4` on residualized `lag4s` reaches `0.1084`) while unresidualized EEG–fMRI linear CKA (`0.443–0.455`, `+0.196..+0.199` over cyclic shifts) is comparable to or smaller than nuisance/stimulus confounds (`Motion->ROI` CKA `0.488–0.494`, `TrialTiming->ROI` Ridge `0.126`, `FEELTRACE->ROI` `0.119`, `EEG->ECG` `0.127`). Regressing out `AllNuisance` collapses Ridge/RRR-4 MRR to chance (`0.0978–0.1003`). Critically, setting CBraMod `proj_out=nn.Identity()` does not rescue cross-subject alignment, nor does SwiFT outperform `ROI-450` or `SwiFT_random`.
- **Known limitations:** Small LOSO cohort (3 subjects, 88 training pairs -> high variance / overfitting in 285/450/768-D); cross-subject heterogeneity vs within-subject predictability not yet separated; weak passive music listening neural SNR relative to shared motion/timing/cardiac variance; global temporal/channel pooling over 40 s may wash out localized dynamics.
- **Exact next action:** Run bounded **MM-4B** check separating **cross-subject alignment failure vs within-subject / stimulus-locked / passive vs active-task correspondence** (within-run blocked CV on `ds002725` + existing `AllNuisance` residualization) using existing cached features (zero new downloads) before expanding cohort size or training Direction A models.
- **Date of last update:** 2026-12-15
- **Reason for any status or priority change:** Remains PRIMARY direction; method development paused pending MM-3B data/diagnostic adequacy.

### Direction A Checklist

| # | Checklist item | Status | Supporting exp / artifact | Verification status | Scientific interpretation & limitations | Exact next action | Last update |
|---|---|---|---|---|---|---|---|
| A1 | Establish recoverable conventional EEG–fMRI correspondence under an adequate dataset and evaluation protocol | PARTIAL (nuisance-confounded in passive music LOSO) | MM-3A (`MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`) + MM-4A Diag A (`MM_4A_EXECUTION_REPORT.md`) | Verified numerically (252 replay checks, `0.000e+00` err) | On `ds002725` (`K=44`, 3 subjects, verified `TTL10` sync & 100% 450-ROI coverage), unresidualized `EEG->ROI-450` CKA (`0.443–0.455`) and LOSO MRR (`0.109–0.114`) are matched/exceeded by `Motion->ROI` CKA (`0.488–0.494`) and `TrialTiming->ROI` Ridge (`0.126`). `AllNuisance`-residualized Ridge/RRR-4 MRR collapses to chance (`0.0978–0.1003` vs `0.0994`); only `cca4` at `lag4s` reaches `0.1084`. | Test within-subject vs LOSO predictability on existing cached `ds002725` runs (MM-4B) to separate sample-size vs passive-task SNR bottlenecks. | 2026-12-15 |
| A2 | Identify whether pretrained EEG and fMRI representations retain the relevant shared information | PARTIAL (weak across both; readout discrepancy ruled out) | MM-3A D1 + MM-4A Diag B & C (`MM_4A_EXECUTION_REPORT.md`) | Verified numerically; GPU cache `0.0` `enc` vs `Identity` diff | Setting CBraMod `proj_out=nn.Identity()` (`CB_pretrained_enc`) yields `0.0897–0.1125` MRR vs `0.0994` chance; SwiFT pretrained (`0.0979–0.1211`) does not consistently beat `ROI-450` or `SwiFT_random` (`0.0930–0.1193`). Removing reconstruction head is necessary by contract but insufficient for LOSO retrieval. | Hold frozen encoders while testing within-subject / unpooled temporal readouts (MM-4B) before backbone replacement or NeuroPlatonic training. | 2026-12-15 |
| A3 | Establish whether meaningful differences exist among temporal or spectral views | PARTIAL (inconclusive at 40-s pooling) | MM-3A D2 + MM-4A Diag A/B (`lag0` vs `lag4s`, `centered` vs `two_context`) | Verified numerically (`K=44` matched galleries) | `lag0` vs `+4 s` (`lag4s`) and `centered` (`30 s`) vs `two_context` (`30+30 s`) yield small, inconsistent shifts near chance (`~0.098–0.121`), except residualized `cca4` rising slightly at `lag4s` (`0.1084` vs `0.1042` at `lag0`). | Compare within-subject 2-s / token-level temporal predictability on existing MM-4A derived BOLD/EEG without new downloads. | 2026-12-15 |
| A4 | Establish a strong fixed-view and nonlearned aggregation baseline | PARTIAL | MM-3A D2 + MM-4A Diag B (`centered` & `two_context` `CBraMod`; `lag0/4s/6s` ROI) | Verified numerically | Band-power+covariance (`285-D`), `centered` 30 s, and uniform `two_context` implemented cleanly on `K=44`; neither uniform pooling nor `+4 s` shift rescues LOSO retrieval after nuisance removal. | Retain as baselines; add sub-40-s nonlearned smoothing/HRF baselines only if within-subject signal is verified in MM-4B. | 2026-12-15 |
| A5 | Establish conventional paired ridge, CCA and reduced-rank alignment references | PASS for development baselines (LOSO near chance on 3 subjects) | MM-3A D3 + MM-4A Diag A/B (`acmmm/qa/mm4a_diagnostics.py`) | Verified numerically (including `gesvd` RRR-4 fallback test) | Fixed `alpha=1.0` Ridge, `RRR-4`, and `CCA-4` + `AllNuisance` train-only residualization + `43`-shift & `21` block-2 nulls pass planted control (`MRR=1.0, CKA=0.991`) cleanly, establishing that linear cross-subject alignment (`N=88` train pairs) cannot beat nuisance/timing references on passive music. | Evaluate within-subject blocked CV with the exact same linear baselines on cached MM-4A data (MM-4B). | 2026-12-15 |
| A6 | Compare generic predictive-view learning and structured view learning under matched conditions | NOT STARTED | — | — | Blocked until A1–A5 establish recoverable signal and residual limitation. | Defer until Diagnostics A–D pass. | 2026-12-15 |
| A7 | Implement one focused observability-aware predictive-view mechanism | NOT STARTED | — | — | No NeuroPlatonic method implemented or trained. | Defer until A6 prerequisite is met. | 2026-12-15 |
| A8 | Verify that its benefit is not explained solely by smoothing, dimensionality, capacity or increased paired supervision | NOT STARTED | — | — | — | Defer until A7. | 2026-12-15 |
| A9 | Demonstrate paired-data efficiency | NOT STARTED | — | — | — | Defer until A7–A8. | 2026-12-15 |
| A10 | Demonstrate participant-level generalization | NOT STARTED | — | — | — | Defer until A7–A9. | 2026-12-15 |
| A11 | Establish cross-backbone and independent-dataset confirmation where justified | NOT STARTED | — | — | — | Defer until A10. | 2026-12-15 |
| A12 | Demonstrate meaningful retrieval or functional utility | NOT STARTED | — | — | — | Defer until A10–A11. | 2026-12-15 |

---

## Direction B — Temporal-Granularity Adaptation

- **Status:** DEFERRED (CONDITIONAL ALTERNATIVE OR EXTENSION)
- **Supporting experiment identifier:** MM-3A D2 (exploratory)
- **Source or artifact reference:** `acmmm/audits/MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`, `acmmm/planning/NATIVE_FMRI_TEMPORAL_CONTRACT.md`
- **Verification status:** D2 verified numerically for centered vs two-context; full temporal diagnostics incomplete.
- **Scientific interpretation:** Becomes a priority only when controlled diagnostics establish that encoder temporal granularity / context or pooling is a dominant limitation or a necessary component of Direction A.
- **Known limitations:** SwiFT batch-one attention spans all 20 frames (42 s at NATVIEW TR=2.1 s); CBraMod uses 30 s windows; MM-3A lacked sufficient continuous duration for 74 s HRF-history comparison.
- **Exact next action:** Keep conditional; evaluate layer, token-readout, context-duration, and smoothing factors in Diagnostic C after data qualification.
- **Date of last update:** 2026-12-15
- **Reason for any status or priority change:** Conditional status unchanged; Direction A remains primary.

### Direction B Checklist

| # | Checklist item | Status | Supporting exp / artifact | Verification status | Scientific interpretation & limitations | Exact next action | Last update |
|---|---|---|---|---|---|---|---|
| B1 | Establish that encoder context or pooling is a material correspondence limitation | PARTIAL (inconclusive; masked by weak LOSO baseline) | MM-4A Diag B (`MM_4A_EXECUTION_REPORT.md`) | Verified numerically (`K=44`) | `centered` (30 s) vs `two_context` (60 s) CBraMod and `ROI-450` vs `SwiFT` (40 s) all hover around chance (`0.088–0.121`) in 3-subject LOSO; global 40-s pooling remains a candidate factor alongside low passive-task SNR. | Compare unpooled/temporal-token readouts vs 40-s global mean in MM-4B within-subject diagnostics. | 2026-12-15 |
| B2 | Verify effective temporal dependencies rather than nominal token duration alone | PARTIAL | MM-2G (`MM_2G_VERIFICATION_REPORT.md`) | Verified for SwiFT | SwiFT final-stage attention depends on full 20-frame input; CBraMod effective dependency across 30×200 tokens not yet profiled. | Profile CBraMod temporal-token dependencies in MM-4B only if unpooled readouts show within-subject gain. | 2026-12-15 |
| B3 | Compare earlier and final encoder layers | NOT STARTED | — | — | Only final pooled encoder/projection outputs used in MM-3A & MM-4A. | Conditional on MM-4B within-subject baseline. | 2026-12-15 |
| B4 | Compare temporal-token readouts against global pooling | PARTIAL (context aggregation only) | MM-3A D2 + MM-4A Diag B | Verified numerically | MM-4A compared `centered` (30 s) vs `two_context` (two 30-s windows) global pooling on `K=44`; per-2-s token alignment not yet run. | Test per-token / sub-40-s temporal alignment in MM-4B. | 2026-12-15 |
| B5 | Compare independently verified shorter and longer context configurations | NOT STARTED | — | — | Brain-JEPA 16- vs 160-frame contract audited (`BRAINJEPA_CONTEXT_COMPARISON.md`), not run. | Conditional on within-subject signal. | 2026-12-15 |
| B6 | Control temporal support, smoothing, capacity and candidate eligibility | PASS for MM-4A fixed protocol | MM-3A (`mm3a_protocol.py`) + MM-4A (`MM_4A_PRE_SCORE_PROTOCOL_FREEZE.md`) | Verified numerically (`K=44`, 43 shifts + 21 block-2 nulls) | Exact `K=44` matched galleries hold support, nuisance residualization, and cyclic/block shift nulls fixed across all representations (`lag0` vs `lag4s`). | Reuse frozen `K=44` and shift/block null framework in MM-4B. | 2026-12-15 |
| B7 | Identify a differentiated temporal adaptation mechanism | NOT STARTED | — | — | Do not claim novelty merely from observing context mismatch. | Conditional on B1–B6. | 2026-12-15 |
| B8 | Compare against existing temporal-alignment methods | NOT STARTED | — | — | — | Conditional on B7. | 2026-12-15 |
| B9 | Establish generalization and functional utility | NOT STARTED | — | — | — | Conditional on B8. | 2026-12-15 |

---

## Direction C — Shared/Private Representation Alignment

- **Status:** DEFERRED (CONDITIONAL ALTERNATIVE OR EXTENSION)
- **Supporting experiment identifier:** None yet (planning only)
- **Source or artifact reference:** `acmmm/planning/RESEARCH_POSITIONING_V2.md`, `acmmm/planning/LITERATURE_NOVELTY_MATRIX.md`
- **Verification status:** Not started.
- **Scientific interpretation:** Becomes a priority only when diagnostics establish that indiscriminate full-representation alignment is inappropriate or harmful due to partially shared or asymmetric modality-specific information.
- **Known limitations:** Generic shared/private decomposition is not sufficient novelty.
- **Exact next action:** Remain deferred until Diagnostics A–D reveal whether full-representation alignment fails due to modality-private variance.
- **Date of last update:** 2026-12-15
- **Reason for any status or priority change:** Conditional status unchanged; Direction A remains primary.

### Direction C Checklist

| # | Checklist item | Status | Supporting exp / artifact | Verification status | Scientific interpretation & limitations | Exact next action | Last update |
|---|---|---|---|---|---|---|---|
| C1 | Establish evidence of partially shared or asymmetric information | PARTIAL (nuisance-dominated linear variance) | MM-4A Diag A (`MM_4A_EXECUTION_REPORT.md`) | Verified numerically (`252` replay checks) | `EEG->ROI-450` linear CKA (`0.443–0.455`) co-occurs with `Motion->ROI` (`0.488–0.494`), `EEG->Motion` (`0.440`), and `EEG->ECG` (`0.127` Ridge MRR); `AllNuisance`-residualized Ridge/RRR-4 MRR drops to chance (`0.0978–0.1003`). | Re-assess within-subject shared vs nuisance/private variance in MM-4B before invoking Direction C. | 2026-12-15 |
| C2 | Identify a limitation of full-representation alignment | NOT STARTED | — | — | Cannot isolate full-representation vs subspace alignment failure while LOSO linear baselines remain near chance. | Re-assess after MM-4B within-subject check. | 2026-12-15 |
| C3 | Establish CCA, reduced-rank and other shared-subspace references | PASS for development references | MM-3A D3 + MM-4A Diag A/B (`mm4a_diagnostics.py`) | Verified numerically (`gesvd` fallback tested) | `CCA-4` and `RRR-4` executed across all MM-4A pairs; on `AllNuisance`-residualized `lag4s`, `CCA-4` (`0.1084`) slightly exceeds Ridge (`0.0978`) and RRR-4 (`0.1003`) vs `0.0994` chance, but remains weak. | Reuse `CCA-4`/`RRR-4` in MM-4B within-subject diagnostics. | 2026-12-15 |
| C4 | Measure modality-specific information retention | NOT STARTED | — | — | — | Conditional on C1–C2. | 2026-12-15 |
| C5 | Identify an evidence-supported shared/private mechanism | NOT STARTED | — | — | — | Conditional on C1–C4. | 2026-12-15 |
| C6 | Compare against existing shared/private alignment methods | NOT STARTED | — | — | — | Conditional on C5. | 2026-12-15 |
| C7 | Establish improvement beyond generic latent decomposition | NOT STARTED | — | — | — | Conditional on C6. | 2026-12-15 |
| C8 | Verify downstream functional utility | NOT STARTED | — | — | — | Conditional on C7. | 2026-12-15 |
