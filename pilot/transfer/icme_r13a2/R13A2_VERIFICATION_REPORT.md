# ICME-R13A2 Verification Report — Outcome-Blind Analysis Contract Refinement

**Status:** **`COMPLETE_INDEPENDENTLY_VERIFIED`** (`22/22 PASS`, `R13A2_AUDIT_AND_SYNTHETIC_RECEIPT.json`).
**Boundary honored:** Strictly outcome-blind. **ZERO** real fMRI target access, **ZERO** scientific fitting/prediction/scoring, **ZERO** R12G edits/dependencies, **ZERO** downloads, and **ZERO** R13B execution. Original R13A, R11G, and all prior artifacts preserved byte-identically.

## Key Refinements & Findings
1. **Task 1 — Cyclic temporal-shift identity bug resolved:**
   - Confirmed `k = 60` on `60`-frame `B180` support is the exact **identity** (`60 mod 60 = 0`), and `k = 60` on `90`-frame `ds003768 B270` is `-30 mod 90` (exact inverse of `k = 30`).
   - Froze support-compatible nonzero shifts (bijection, non-identity, non-inverse-duplicated, marginal energy preserved):
     - `ds003768 B270` (`S=90, 189 s`): `30` (`63.0 s`) & `45` (`94.5 s`, self-inverse).
     - `ds003768 B180` (`S=60, 126 s`): `15` (`31.5 s`) & `30` (`63.0 s`, self-inverse).
     - `ds002725 B360` (`S=120, 240 s`): `30` (`60.0 s`) & `60` (`120.0 s`, self-inverse).
     - `ds002725 B180` (`S=60, 120 s`): `15` (`30.0 s`) & `30` (`60.0 s`, self-inverse).
   - Explicitly distinguished evaluation-only shifts from full train+eval refits; noted preserved marginal energy is **not** independent evidence of temporal specificity.
2. **Task 2 — `ds002725` shared-stimulus timestamp audit (metadata + paper XML only):**
   - Provider paper confirms **pseudo-randomized trial order** across participants; BIDS `events.tsv` gives generic `code 768` (`Trial start`) without piece IDs; measured `code 768` timestamps differ by up to **`67.573 s`** across the 11 locked participants (same duration multiset: 3×`132–136 s`, 3×`155–159 s`, 6×`163–168 s`).
   - **`ALL 11 B360-support` global scan-time intersection = `0` frames** (and `B180 = 0`). Full `valid_mask` global intersection: `ALL 11` `n=365` (longest contig `68`, `[97..164]`), `TRAIN-6` longest `134`, `EVAL-5` longest `72`.
   - Classified **cross-participant stimulus-aligned control** as **`INFEASIBLE_WITHOUT_UNRELEASED_STIMULUS_ORDER_LABELS`**, and **leave-one-complete-trial inside `120`-frame support** as **`INFEASIBLE_INSIDE_120_FRAME_WINDOW`**. Feasible controls: nonzero cyclic shifts, **leave-one-segment** (`4×30` in `B360`, `2×30` in `B180`), preserved 55-col/rank-53 task nuisance, and identity-mismatch derangement.
3. **Task 3 — Additive proposed R13B contract V2 ([R13A2_PROPOSED_R13B_CONTRACT_V2.md](R13A2_PROPOSED_R13B_CONTRACT_V2.md)):**
   - Primary contrast on `ds003768 B270` (`n=12`, two-sided): **`D = I_A(F1 vs C1) - I_C(F1 vs C1)`** where `I = G_F1 - G_C1`, `G = NMSE_N3 - NMSE_N9`.
   - Secondary family clearly organized (Holm-Bonferroni over 6; plus `R100`, `Arm H`, nulls, energy/alignment decomposition, shifts, `ds002725` exploratory `N3/N6` with deduplicated canonical `N6` and `p_min=0.0625`).
   - **Nested support vs nested allocations quantified:** Supports strictly nested (`1.000`) everywhere; `ds002725 B360/B180` allocations strictly nested (`1.000`); `ds003768 B270/B180` `N3` strictly nested (`360/360, 1.000`), **`N6` mean overlap `0.780` (`276/720` strictly nested, range `0–1`)**, **`N9` mean overlap `0.493` (`226/1080` strictly nested, range `0–1`)**.
   - `R12GDiagnosticInterface` preserved unbound pending separate qualification/authorization.
4. **Task 4 — Independent synthetic replay (`22/22 PASS`):**
   - Verified planted positive-, negative-, and zero-`D` fixtures, full synthetic Ridge `D` pipeline with energy closure `<=1e-10`, canonical `N6` deduplication invariance (`1×` vs `20×`), `p_min=0.0625` at `n=5`, eval-only vs full-refit shift separation, derangement, R11G manifest preservation, zero-target static scan, and public-safety scan.

**Remaining blockers before R13B:** (1) separate explicit researcher authorization for R13B outcome access; (2) optional future R12G diagnostic requires independent finalization/verification; (3) `ds002725` cross-participant stimulus-aligned control remains infeasible without unreleased stimulus-order labels. **Explicit STOP after ICME-R13A2.**
