# ICME-R17A Manuscript Blueprint & Claim Matrix

**Working Title:** *When Readouts Disagree: Auditing Supervision Allocation in EEG-to-fMRI Prediction*  
**Venue:** IEEE ICME 2027 Main Track (Anonymous initial submission, 6 pages incl. references, US Letter, 10-pt main text)  
**Central Thesis:** Fixed-budget EEG-to-fMRI allocation preferences can appear stable under evaluation-participant resampling while remaining sensitive to readout regularization and training design, even under disrupted temporal correspondence.

## Research Questions
- **RQ1:** How stable are allocation preferences across readouts and experimental designs?
- **RQ2:** Do allocation preferences require temporal correspondence?
- **RQ3:** Can readout disagreement persist under useful prediction?

## Page Budget (Total = 6.00 pages)
| Section | Target Pages | Content |
|---|---|---|
| Abstract + Introduction | 0.90 | Concrete fixed-budget allocation problem (`B360`: `N3/N6/N9`), 3 RQs, summary of findings |
| Related Work | 0.40 | EEG/fMRI scaling (Ooi et al., Bomatter & Gouk), EEG-to-fMRI models (NeuroBOLT, UnEBOLT), foundation encoders (CBraMod, LaBraM), benchmarking & Ridge regularization |
| Evaluation Framework | 0.85 | `G = NMSE_N3 - NMSE_N9` (N6 for music), `DeltaG = G_A - G_C`, `D = DeltaG_F1 - DeltaG_C1`, readouts (`A`, `H`, `C_rho=0.01`, `fixed_norm100`, `CV-1SE`), 4-term & `delta_D = delta_F1 - delta_C1` decompositions |
| Experimental Design | 0.85 | 4 heterogeneous non-pooled cohorts (Table 1), AG(2,3) balanced nested R9B generator vs independent-window sensitivity, 3 master design seeds `[42, 1024, 3407]`, temporal shifts (`k=9..111`), synthetic reversal benchmark |
| Results | 1.95 | Historical competing optima & weak usefulness (`0/90`), conditional bootstrap vs faithful 3-seed sensitivity (Fig. 1, Table 2), prospective external `ds003768 B270` interaction, temporal controls & `delta_D` (Fig. 2, `6/6, 4/6, 4/6, 6/6`), synthetic useful reversals & regret (Fig. 3) |
| Discussion + Conclusion + AI Disclosure | 0.40 | Practical evaluation guidelines, limitations, negative mitigation qualification, anonymous AI-use disclosure |
| References | 0.65 | Verified primary bibliography only (zero fabricated entries) |

## Non-Negotiable Scientific Constraints
1. Four heterogeneous real cohorts are never pooled.
2. `ds003768 B270` is prospective primary external evidence; `ds007216` is conditional (`n=13`); `ds002725` is exploratory (min exact sign-flip `p=0.0625`).
3. Faithful nested three-seed design (`42, 1024, 3407`) is primary robustness; independent-window results are noted separately.
4. Separate evaluation-participant uncertainty (95% CIs) from between-seed SD and from shift-frequency variation.
5. Exact R16D temporal-shift counts: `D` increases `6/6`; signed `DeltaG_F1` increases `4/6`; `|DeltaG_F1|` increases `4/6`; `DeltaG_C1` decreases `6/6`; original expected-loss preferred labels persist `6/6`. Joint mean `delta_D = +0.001402`, `delta_F1 = +0.000154`, `delta_C1 = -0.001248` (`89.0%` descriptive signed `C1` share — not causal).
6. Weak usefulness reported prominently: historical `0/90` complete (`1/90` beats zero); faithful 3-seed `0/360` complete (`0/360` beats zero).
7. Synthetic reversals: existence proof from 6 pairs across 3 distinct settings.
8. Preserve failed original directional replication and negative mitigation qualification (`NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`).
9. Omit internal stage codes, repository paths, and private identifiers everywhere in the manuscript.
