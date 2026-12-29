# Novelty and Citation Audit — ICME-R17B (Gate 3)

## Related-Work Comparison Matrix

| Reference / Direction | Core Focus | Relation to Our Audit | Verified Status in `references.bib` |
|---|---|---|---|
| **Ooi et al. (2025), *Nature*** | fMRI BWAS scan duration vs sample size | Shows total scan time governs prediction; does **not** audit Ridge readout disagreement or training-design sensitivity | **Cited** (`ooi2025longer`) |
| **Bomatter & Gouk (2024)** | EEG decoding participant diversity | Shows participant breadth dominates duration in EEG decoding; does **not** study EEG-to-fMRI or readout-dependent reversals | **Cited** (`bomatter2024limited`) |
| **NeuroBOLT (Li et al., 2024)** | Resting EEG-to-fMRI synthesis w/ LaBraM | Establishes cross-modal EEG-to-BOLD target; uses single protocol | **Cited** (`li2024neurobolt`) |
| **CBraMod (Wang et al., 2025)** | Criss-cross EEG foundation model | Provides frozen $F_1$ encoder; generic decoding benchmarks | **Cited** (`wang2025cbramod`) |
| **LaBraM (Jiang et al., 2024)** | Large Brain Model for EEG | Provides frozen $F_2$ encoder | **Cited** (`jiang2024labram`) |
| **Hoerl & Kennard (1970)** | Ridge regression shrinkage | Theoretical basis for penalty-dependent variance/bias | **Cited** (`hoerl1970ridge`) |
| **UnEBOLT / NeuroSync-Bench / NEST** | Unified EEG-to-BOLD / leakage-aware sync benchmarks | Adjacent multimodal benchmarks; verify exact bibliographic metadata before adding in R17C | **Pending full metadata pin** (do NOT invent BibTeX) |
| **EEG decoding scaling laws (2026)** | Cross-subject power-law scaling | Empirical scaling curves; complementary to our allocation-decision audit | **Pending full metadata pin** |

## Genuine Novelty Boundaries
- **Do NOT claim:** "First paper to study breadth vs depth in EEG/fMRI" (covered by Ooi et al., Bomatter & Gouk).
- **Do NOT claim:** "First to evaluate CBraMod/LaBraM on EEG-to-fMRI" (LaBraM used in NeuroBOLT).
- **DO claim:** First systematic audit isolating **linear-readout disagreement, evaluation-bootstrap vs faithful nested training-design sensitivity, component-level temporal-null asymmetry ($\delta D = \delta F_1 - \delta C_1$), and useful synthetic allocation regret** across four non-pooled EEG-to-fMRI cohorts.

## BibTeX Hygiene Fixes for R17C
- Wrap proper nouns/acronyms in `{...}` (`{CBraMod}`, `{LaBraM}`, `{EEG}`, `{fMRI}`, `{BCI}`, `{NeuroBOLT}`) in `references.bib` titles so `IEEEtran.bst` preserves capitalization.
