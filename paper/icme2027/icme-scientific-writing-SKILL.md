---
name: icme-scientific-writing
description: Project-specific scientific writing, evidence provenance, and ICME 2027 Main Track formatting rules for the EEG-to-fMRI supervision-allocation audit. Grounded in ICME-R16D verified evidence.
---

# ICME Scientific Writing Skill

## Authoritative Evidence Rules
- Ground every numerical claim in the frozen R16D claim-to-evidence ledger (`pilot/transfer/icme_r16d/R16D_CLAIM_TO_EVIDENCE_LEDGER.json`) and verified upstream receipts.
- Never pool the four heterogeneous real cohorts (VU Resting/NeuroBOLT, ds007216, ds003768, ds002725).
- Distinguish `G = NMSE_N3 - NMSE_N9` (use `N6` for ds002725), `DeltaG = G_A - G_C`, and `D = DeltaG_F1 - DeltaG_C1`.
- Separate: evaluation-participant uncertainty (95% CIs, `n=13` ds007216, `n=12` ds003768) vs training-design seed variation (`42, 1024, 3407`).
- Separate: expected shifted loss vs randomized-shift preference frequencies.
- Report exact R16D counts: `D` increases `6/6`, signed `DeltaG_F1` increases `4/6`, `|DeltaG_F1|` increases `4/6`, `DeltaG_C1` decreases `6/6`, original expected-loss preferred labels persist `6/6`.
- State `delta_D = +0.001402`, `delta_F1 = +0.000154`, `delta_C1 = -0.001248` (~89% descriptive signed `C1` contribution — NOT causal).
- Prominently state weak real-data usefulness (`0/90` complete historical, `1/90` beats zero point estimate; `0/360` complete and `0/360` beats zero seeded).
- Classify synthetic reversals strictly as existence evidence from 6 pairs across 3 distinct settings.
- Preserve failed original directional replication and negative mitigation qualification (`NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`).
- Omit internal stage codes, repository paths, and private identifiers from all manuscript prose, figures, tables, and captions.

## IEEE ICME 2027 Compliance
- **CRITICAL TEMPLATE RULE:** Must use the authentic official IEEE SPS `ieeeconf.cls` (`\documentclass[10pt,doubleanonymous]{ieeeconf}`) from `https://bit.ly/SPSpapertemplate` (Overleaf `xdqvgfmfghwj`). NEVER silently substitute `IEEEtran.cls` or claim SPS compliance with `IEEEtran.cls`.
- Exactly 6 pages maximum including references; US Letter; 10-pt main text; two-column conference layout.
- Anonymous submission: remove author names, affiliations, funding, and identifying self-references.
- Abstract: ~100–150 words (target 125–145).
- Do NOT use `\resizebox` to shrink table typography; use native template font sizes.
- Always report both paired-$t$ (`p_t`) and exact sign-flip (`p_sf`) $p$-values explicitly when both are computed; never conflate them.
- Include unnumbered Generative AI Use Disclosure before References (anonymized).
