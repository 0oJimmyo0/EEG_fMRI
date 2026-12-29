# ICME-R23C Verification Report

**Stage:** ICME-R23C — final editorial and scientific consistency pass.  
**Base HEAD:** `eb2b906d087c27f9691ae2289da022f15b059af2` (`codex/t0-transfer`).  
**Scope:** bounded text/definition/visual revisions only; no new experiments or data changes.

## Result
- `pilot/transfer/icme_r23c/r23c_verify.py` — **18/18 PASS, 0 FAIL**.
- Receipt: `R23C_INDEPENDENT_VERIFICATION.json`; ledger: `R23C_CLAIM_EVIDENCE_LEDGER.csv`.
- Verified changed claims against original evidence:
  - `+0.004487` still matches R10 F1−C1 Arm-A B360 N3−N9 primary result (`mean=+0.004486806557`, 13/13 positive).
  - R23C Fig. 1 and Fig. 4 plotted values independently match R16A/R20C/R16CR/R10 sources; real maximum regret 0.773% and synthetic maximum 5.75% unchanged.
  - Fig. 2, Fig. 3, and Supplement Fig. S1 PDFs remain byte-identical to R23B/base HEAD.
- Semantic checks passed:
  - Section 3.3 defines `G_{39}^{(r)}(m,a)=r(m,a,N_9)-r(m,a,N_3)`, clarifies NMSE minimization versus correlation maximization, and defines `D^(r)` as an interaction contrast, not raw correlation.
  - RQ2 heading and body use qualified temporal language: full-shift averaging vs restricted shifts, attenuation vs complete removal, and raw correlation vs Pearson interaction.
  - Candidate training pool, shared training-only reference variance, prediction energy, Adaptive CV vs matched-df intuition, and within-model ΔG → interaction D transition are present.
  - Abstract is 125 words; no “rarely disagreed” prevalence claim; no “many groups prioritize data collection” acquisition claim; related work cites and differentiates verified recent benchmarks.
  - Main Limitations contains scientific limitations only; duplicate/PCA/omission/secondary eligibility details are in Supplement S13/Table S17; substantive negative findings preserved; practitioner guidance follows Limitations.
  - Fig. 1B schematic contains original/shifted rows on a shared time axis with fixed predictions and no “alignment removed” wording; Fig. 4 has larger synthetic labels and explicitly labels individual-gain CIs/SEs as not interaction CIs.
- References/citations: 15/15 bibliography entries unique, cited, resolved; no `??`; supplement cross-references resolve.
- Official-template clean build: **main 6 pages, supplement 9 pages**, US Letter, embedded fonts, zero Type 3/raster, anonymous; no overfull boxes, undefined references, or hard LaTeX warnings (benign underfull-box notices remain from tight two-column typesetting).
- `overleaf_icme2027_r23c.zip` independently clean-builds to matching 6/9-page text.
- Preservation: historical evidence and old figures unchanged from R23B/base HEAD; legacy `paper/icme2027/render_r19a_figures.py` user modification remains unstaged.

## Deliverables
- `paper/icme2027/main_anonymous_icme2027.pdf` — SHA-256 `5282cf86202bf123cc84afae7650eba4a9b319404aae1a3e681986bf6553d356`
- `paper/icme2027/supplement_anonymous_icme2027.pdf` — SHA-256 `9185d72167aa324f37eff47230dd005736136d5e66f8444807d4f99687bb786b`
- `paper/icme2027/overleaf_icme2027_r23c.zip` — SHA-256 `e191398e9d82135ab31d32f8a1611980259ce96c3163756ce935fc455773256b`
- `paper/icme2027/render_r23c_figures.py`
- `paper/icme2027/figures/fig1_questions_r23c.{pdf,svg,png}`
- `paper/icme2027/figures/fig4_useful_disagreement_r23c.{pdf,svg,png}`
- Preserved referenced assets: `fig2_allocation_evidence_r23b.pdf`, `fig3_energy_alignment_r23b.pdf`, `figS1_delta_d_comparator_r23b.pdf`
- `pilot/transfer/icme_r23c/{R23C_FIGURE_DATA.json,R23C_INDEPENDENT_VERIFICATION.json,R23C_CLAIM_EVIDENCE_LEDGER.csv,R23C_CHANGELOG.md,R23C_VERIFICATION_REPORT.md,r23c_verify.py}`

**STOP after ICME-R23C. Not submitted.**
