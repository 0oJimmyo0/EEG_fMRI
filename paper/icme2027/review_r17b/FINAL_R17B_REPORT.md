# ICME-R17B Final Report — Independent Adversarial Scientific Review

**Date:** 2026-12-25  
**Branch:** `codex/t0-transfer` (PR #3) | **Verified HEAD (after FF):** `04d2932e763f316b631d29b94c509c77849a5220`  
**External Immutable Reference:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`  
**Official SPS Template Archive:** verified at `paper/icme2027/template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip` (`SHA-256: 76058c012280575ec2f655a4d515b491bfee15e016664bff7f8e8d33b28ccdac`). Previous template acquisition blocker is now **RESOLVED** for `R17C`.

## Scope Compliance
- **Review only:** zero modifications to `main.tex`, `references.bib`, figures, or experimental artifacts; zero new experiments; zero private-cache reads.

## Deliverables (`paper/icme2027/review_r17b/`)
1. `REVIEWER_1_MULTIMODAL.md` — Weak Reject / Borderline (Confidence 4/5)
2. `REVIEWER_2_STATISTICS.md` — Borderline Accept (Confidence 5/5)
3. `REVIEWER_3_EEG_FMRI.md` — Weak Accept (Confidence 4/5)
4. `AREA_CHAIR_ASSESSMENT.md` — Borderline / strong candidate after P0/P1 clarifications + SPS migration
5. `CLAIM_DISCREPANCY_LEDGER.md` — all 10 Gate 2 audit checkpoints verified against immutable sources
6. `NOVELTY_AND_CITATION_AUDIT.md` — related-work matrix, novelty boundaries, BibTeX casing fixes
7. `PRIORITIZED_REVISION_PLAN.md` — P0 (2 items), P1 (5 items), P2 (4 items), all doable with existing evidence

## Top Verified Findings
- **P0-1 (`CLAIM_DISCREPANCY_LEDGER` #4):** Section III-A defines $V_{u,r}$ over "nine" participants, which does not accommodate `ds002725` (`6` training participants).
- **P0-2:** Authentic SPS `ieeeconf.cls` archive is now verified on branch at `04d2932` and ready for `R17C` migration.
- **Confirmed exact support (`#3`):** `0/120` rows across ALL 4 representations (`C1, C2, F1, F2`) × ALL 5 readouts × 2 conds × 3 faithful seeds prefer `N9` (`0/30` for `F1`).
- **Confirmed `cv_only` `CV-1SE`:** `N6` on `3/3` seeds (`G=-0.00172` exact).
- **P1-1 (`#2`):** Replace compressed `N3 / N3 / N3--N6 (2/3)` in Table 2 with explicit per-seed strings.

## Resources
- CPU `< 0.05 / 10` core-h, GPU `0`, RAM `< 1 / 12` GB, new storage `< 1 MB / 1 GB`.

**Explicit STOP after `ICME-R17B`.** Do not implement `R17C` revisions.
