# ACM MM 2027 — Permanent Research-Direction Checklist

**Last updated:** 2026-12-15  
**Current priority:** Data and diagnostic adequacy (MM-3B root-cause investigation), followed by Direction A if diagnostics establish a defensible predictive-view opportunity.  
**Standing rule:** Do not silently switch directions, mark items complete without verified evidence, or combine all three mechanisms into a large architecture without evidence and approval. An inconclusive experiment is not automatically a failed hypothesis; failed and inconclusive results remain visible here.

---

## Direction A — Observability-Aware Predictive Views

- **Status:** IN PROGRESS (PRIMARY RESEARCH DIRECTION; NOT YET VALIDATED)
- **Supporting experiment identifier:** MM-3A (D0–D3 exploratory diagnostics)
- **Source or artifact reference:** `acmmm/audits/MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`, `acmmm/planning/RESEARCH_POSITIONING_V2.md`, `acmmm/planning/DECISION_LOG.md` (D-061, D-062)
- **Verification status:** MM-3A D0–D3 executed and independently replayed (2,700 checks, max error `7.8e-16`, 97 unit tests pass in `venv-nifti`). Scientific progression gate NOT met.
- **Scientific interpretation:** Question remains open: can predictive learning identify EEG temporal, spectral, or latent views that retain information accessible to fMRI representations under limited paired supervision? MM-3A could not validate or refute this because only 2/4 development roles passed paired eligibility (K=13, K=8), timing remained C0/C5 Decision B, and RQ1/RQ2/preliminary RQ3 were inconclusive.
- **Known limitations:** Small retrieval galleries (K=13, K=8), high feature dimension relative to sample count, unresolved scanner-time origin (C0 vs C5), 2/4 development participant exclusions, and unverified representation retention in frozen encoders.
- **Exact next action:** Complete MM-3B-N (NATVIEW missing-channel/timing root-cause audit) and MM-3B-C (CineBrain continuous-data and compatibility qualification) to establish an adequate diagnostic dataset and protocol (Diagnostics A–D) before any Direction A method work.
- **Date of last update:** 2026-12-15
- **Reason for any status or priority change:** Remains PRIMARY direction; method development paused pending MM-3B data/diagnostic adequacy.

### Direction A Checklist

| # | Checklist item | Status | Supporting exp / artifact | Verification status | Scientific interpretation & limitations | Exact next action | Last update |
|---|---|---|---|---|---|---|---|
| A1 | Establish recoverable conventional EEG–fMRI correspondence under an adequate dataset and evaluation protocol | PARTIAL (inconclusive) | MM-3A D1/D3 (`MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`) | Verified numerically (2,700 replay checks) | Conventional band power/covariance + ROI-450/SwiFT yielded mixed, near-chance MRR (0.213–0.332 vs 0.292 macro chance) with only K=13, K=8. Insufficient to confirm or reject recoverable signal. | Run Diagnostic A on an adequate qualified dataset (MM-3B-C / NATVIEW resolution). | 2026-12-15 |
| A2 | Identify whether pretrained EEG and fMRI representations retain the relevant shared information | PARTIAL (inconclusive) | MM-3A D1 (`MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`) | Verified numerically; 57 cache checks pass | Only 2/84 CKA values exceeded all cyclic shifts; CBraMod–SwiFT shift-adjusted gain concentrated in DEV-0, not DEV-1. Conventional/random controls were comparable in several cells. | Run Diagnostic B factorial comparison on an adequate dataset. | 2026-12-15 |
| A3 | Establish whether meaningful differences exist among temporal or spectral views | PARTIAL (inconclusive) | MM-3A D2 (`MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`) | Verified numerically; HRF-history not run (K<8) | Centered 30 s vs uniform two-context 42 s changed sign/magnitude across target and C0/C5; HRF-history fell below K≥8 floor. | Evaluate temporal/spectral views on a dataset with longer continuous segments (Diagnostic C). | 2026-12-15 |
| A4 | Establish a strong fixed-view and nonlearned aggregation baseline | PARTIAL | MM-3A D2 (`acmmm/qa/mm3a_readouts.py`) | Verified numerically | Centered 30 s and uniform two-context 42 s implemented for DEV-0/DEV-1; HRF-weighted and matched-smoothing baselines blocked by K<8. | Complete nonlearned aggregation baselines once gallery adequacy is met. | 2026-12-15 |
| A5 | Establish conventional paired ridge, CCA and reduced-rank alignment references | PARTIAL | MM-3A D3 (`acmmm/qa/mm3a_alignment.py`) | Verified numerically | Fixed alpha-1 Ridge, RRR rank-4, and CCA-4 executed on DEV-0/DEV-1; results near macro chance (0.292) due to 1-participant fitting folds. | Re-establish on adequate multi-participant cohort (Diagnostic D). | 2026-12-15 |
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
| B1 | Establish that encoder context or pooling is a material correspondence limitation | NOT STARTED | — | — | MM-3A D2 was inconclusive across targets and C0/C5. | Test in Diagnostic B/C on adequate dataset. | 2026-12-15 |
| B2 | Verify effective temporal dependencies rather than nominal token duration alone | PARTIAL | MM-2G (`MM_2G_VERIFICATION_REPORT.md`) | Verified for SwiFT | SwiFT final-stage attention depends on full 20-frame input; CBraMod effective dependency across 30×200 tokens not yet profiled. | Profile CBraMod temporal-token dependencies in Diagnostic C. | 2026-12-15 |
| B3 | Compare earlier and final encoder layers | NOT STARTED | — | — | Only final pooled encoder outputs used in MM-3A. | Evaluate in Diagnostic C. | 2026-12-15 |
| B4 | Compare temporal-token readouts against global pooling | NOT STARTED | — | — | MM-3A pooled CBraMod `[1,19,30,200]` to 200-D and SwiFT `[1,288,2,2,2,20]` to 288-D. | Evaluate in Diagnostic C. | 2026-12-15 |
| B5 | Compare independently verified shorter and longer context configurations | NOT STARTED | — | — | Brain-JEPA 16- vs 160-frame contract audited (`BRAINJEPA_CONTEXT_COMPARISON.md`), not run. | Evaluate in Diagnostic C if applicable. | 2026-12-15 |
| B6 | Control temporal support, smoothing, capacity and candidate eligibility | PARTIAL | MM-3A (`mm3a_protocol.py`) | Verified for K=13/8 | Common rolling/disjoint candidate eligibility implemented; matched smoothing blocked by K<8. | Extend in Diagnostic C on longer runs. | 2026-12-15 |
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
| C1 | Establish evidence of partially shared or asymmetric information | NOT STARTED | — | — | — | Assess after Diagnostics A–B. | 2026-12-15 |
| C2 | Identify a limitation of full-representation alignment | NOT STARTED | — | — | — | Assess in Diagnostic D. | 2026-12-15 |
| C3 | Establish CCA, reduced-rank and other shared-subspace references | PARTIAL | MM-3A D3 (`mm3a_alignment.py`) | Verified numerically | CCA-4 and RRR rank-4 implemented; inconclusive on K=13/8. | Re-run on adequate cohort in Diagnostic D. | 2026-12-15 |
| C4 | Measure modality-specific information retention | NOT STARTED | — | — | — | Conditional on C1–C2. | 2026-12-15 |
| C5 | Identify an evidence-supported shared/private mechanism | NOT STARTED | — | — | — | Conditional on C1–C4. | 2026-12-15 |
| C6 | Compare against existing shared/private alignment methods | NOT STARTED | — | — | — | Conditional on C5. | 2026-12-15 |
| C7 | Establish improvement beyond generic latent decomposition | NOT STARTED | — | — | — | Conditional on C6. | 2026-12-15 |
| C8 | Verify downstream functional utility | NOT STARTED | — | — | — | Conditional on C7. | 2026-12-15 |
