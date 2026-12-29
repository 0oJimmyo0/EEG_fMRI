# ICME-R23C Change Log

**Stage:** ICME-R23C — final editorial and scientific consistency pass.  
**Base HEAD:** `eb2b906d087c27f9691ae2289da022f15b059af2` (R23B).  
**Scope:** bounded text, definition, limitation, and targeted figure edits; no new experiments, data access, refitting, or change to result values.

## 1. Section 3.3 Pearson gain and D^(r)
- Explicitly defined the Pearson gain `G_{39}^{(r)}(m,a) = r(m,a,N_9) - r(m,a,N_3)` and clarified that higher correlation is better while NMSE is minimized, so positive Pearson gains favor `N_9`.
- Defined `ΔG_m^{(r)}` and `D^(r) = ΔG_CBraMod^{(r)} - ΔG_bandpower^{(r)}` as a Pearson interaction contrast, not a raw correlation.
- Aligned Supplement S2 with the same `G_{39}^{(r)}(m,a)` definition.

## 2. Temporal claims
- Replaced `collapsed`, `lost alignment`, and `alignment removed` language with qualified statements about raw correlation attenuation and reduced alignment.
- Distinguished full-shift averaging from restricted shifts and clearly retained the small restricted-shift residual correlation.
- Stated that `D^(r)` attenuation is near-cancellation, not complete removal.
- Renamed RQ2 to **“Squared-error contrasts persist under temporal misalignment.”**

## 3. Adaptive CV, matched-df, shared reference, energy
- Added intuitive definitions of the candidate training pool, shared training-only reference variance, and prediction energy before technical use.
- Explained Adaptive CV as inner-CV shrinkage selection versus matched-df as a fixed complexity target (`1%` effective degrees of freedom).
- Added an explicit transition from within-model `ΔG_m` to the cross-representation interaction `D`.

## 4. Abstract, introduction, related work
- Polished abstract prose; retained the 20 `N_6` vs 5 `N_9` high-support winner split and retrospective 95% threshold; removed “rarely disagreed” prevalence language (abstract now 125 words).
- Removed the unsupported “many groups prioritize data collection” claim from the introduction.
- Rewrote related work to cite and differentiate NeuroBOLT, UnEBOLT, NeuroSync-Bench, and NEST as model/benchmark contributions rather than allocation-guidance studies.

## 5. Scientific limitations and practitioner guidance
- Replaced implementation-heavy main-text limitations with scientific limitations while preserving substantive qualifications and negative findings.
- Moved duplicate counts, PCA restrictions, omission denominators, and secondary eligibility details to Supplement S13/Table S17 (which already contain the details; S13 now explicitly states this transfer).
- Moved the actionable practitioner guidance paragraph after Limitations so the manuscript ends with practical guidance.

## 6. Targeted visual edits
- **Fig. 1B:** redrew the schematic as original vs shifted rows on a shared time axis with identical fixed predictions and shifted targets; removed repeated annotations and “alignment removed” wording.
- **Fig. 4:** enlarged synthetic-panel labels and clarified that Panel A/B error bars are individual-gain CIs/SEs, not interaction CIs.
- Preserved Fig. 2, Fig. 3, and Supplement Fig. S1 byte-identically; all plotted values unchanged.
- Added `render_r23c_figures.py` and `pilot/transfer/icme_r23c/R23C_FIGURE_DATA.json`.

## Verification
- `pilot/transfer/icme_r23c/r23c_verify.py`: **18/18 PASS, 0 FAIL**.
- Receipt, ledger, and full report: `R23C_INDEPENDENT_VERIFICATION.json`, `R23C_CLAIM_EVIDENCE_LEDGER.csv`, `R23C_VERIFICATION_REPORT.md`.
