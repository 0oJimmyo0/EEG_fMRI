# ICME-R19C Verification Ledger and Requested-Change Checklist

- **Branch / base:** `codex/t0-transfer`, baseline `0512afe5ae0890fe474a38ab2723ddbb6504fa6c`.
- **Scope:** scientific consistency corrections, prose/related-work rewrite, results fluency, bibliography update, clean build/ZIP, independent verification. **Zero** new experiments, predictions, data access, GPU, downloads, or installs; figures byte-identical.
- **Independent receipt:** `pilot/transfer/icme_r19c/R19C_INDEPENDENT_VERIFICATION.json` (**102/102 PASS**; script `verify_r19c.py`).

## 1. Scientific consistency corrections

| Item | Actual change | Evidence / status |
|---|---|---|
| S9 duplicated joint-only boundary counts in allocation-only rows | Replaced allocation-only `A@10^5` entries in Table S9 with `---`; renamed column to `Joint A@10^5 (F_1 / C_1)`; added caption and text note that boundary counts are joint-run only. Joint rows retain `167/170`, `165/197`, `165/188` for seeds `42/1024/3407`. | Provenance: `R19B0_EVIDENCE_AUDIT.json` `grouped_cv_audit.arm_A_upper_boundary_1e5_counts`; R19B0 report states counts come from joint runs. **PASS** |
| Separate possible vs evaluated CV partitions | Main and Supplement S10 now distinguish combinatorial possible balanced three-fold partitions (`1/15/280` for fixed participant sets) from evaluated partitions: per-run distinct participant-labeled partitions `74–79 / 117–120 / 10` and slot-level distinct partitions `1 / 15 / 9–10`; main notes only `10` N9 participant partitions across 10 universes per run and that exhaustive N9 replay was not run (`35,520` estimated inner-CV evaluations per rep×seed, `98.7×`). | `R16CR_TASK1_DISCREPANCY_AUDIT.json` `cv_partition_collisions`; exact `N3` invariance `0.00e+00`; **PASS** |
| Verify R², CV loss/1SE, aggregation definitions | Added explicit definitions in main and supplement: allocation NMSE averages over evaluation participants and allocations; R² uses participant-ROI evaluation temporal mean and can be negative; Pearson R²/r average over ROIs, allocations, participants; CV loss is mean over 3 folds and 64 ROIs of validation MSE divided by inner training-fold target variance (`ddof=0`); CV-1SE uses fold-level sample SD (`ddof=1`)/√3 and largest grid point ≤ min + SE. | Matches `r10_readout_lib.py` (`r2 = 1 - ...`), `r16c_hardened.py` (`scores[fi,gi] = ...`, `se_best = ... ddof=1/ sqrt(len)`, `idx_1se = ...max()`), `r16cr_production_and_temporal.py` aggregation; **PASS** |
| Correct temporal Table 4 reference to S3/S9 | Temporal shift result now cites Tables S3 and S9; Table 4 is referenced only in the metric-sensitivity sentence that reports the NMSE/Pearson r/eval R² preference counts (`79/41/0`, `120/0/0`, `38/82/0`, disagreements `41/41/82` of 120). | Automated reference check; **PASS** |
| Distinguish Pearson individual-shift attenuation from signed averaging cancellation; respect percentile ties | Results and Supplement S10 report the three magnitudes separately: original mean `|D_0^(r)|=0.004668`; individual-shift mean magnitude `0.000943` (~80% lower, attenuation); signed shift-averaged magnitude `0.000050` (~19× below 0.000943, 98.9% below original, signed cancellation). Original `|D_0^(r)|` is stated as at or above `99.0–100.0%` of individual shifted values (`102/103` in one run, `103/103` in five, ties counted with `≤`). | `R19B1_GATE1_REPLAY.json` (607/618; 583/618=94.3%; magnitudes/percentiles); `R19B0_EVIDENCE_AUDIT.json` SD `0.00110–0.00131`; `R18XV_REAL_DATA_AUDIT.json`; **PASS** |

## 2. Abstract, introduction, discussion rewrite

| Item | Actual change | Evidence / status |
|---|---|---|
| Open with concrete 360-observation allocation decision | Abstract opens with the `360` paired-observation choice `9×40` vs `3×120`; introduction opens with the fixed `360` choice `3×120`, `6×60`, `9×40`. | Main text; abstract 145 words; **PASS** |
| Explain 91.3% conditional support vs nine alternative designs without equivalent-probability framing | Abstract, intro, results, and discussion explicitly label `0/9` as a count of design realizations (`three seeds × CV-only, allocation-only nested, joint nested`) and state it is not a probability comparable to the `91.3%` fixed-design bootstrap support. | Main text; `R16CR_SUMMARY.json`; **PASS** |
| Remove unsupported frozen-Ridge adoption claim | Removed the broad "increasingly compares ... using frozen Ridge linear probes" claim; introduction now describes our study's use of Ridge probes on frozen pretrained encoders, random encoders, and band-power features. | Main text; **PASS** |
| Prefer three-part audit; usefulness gate only | Replaced "three-gate" everywhere with "three-part reliability audit"; explicitly states only the predictive-usefulness criterion is a pass/fail gate, while training-design sensitivity and temporal specificity diagnose fragility. Figure 1 caption updated accordingly. | Main text counts: `three-gate=0`, `three-part=3`; **PASS** |
| Emphasize justified abstention and practical implications | Abstract and introduction foreground abstention; discussion adds a four-step reporting/abstention workflow, justified abstention when usefulness fails or preferences reverse, and pilot budgeting across designs. | Main text; **PASS** |

## 3. Related work and bibliography

| Item | Actual change | Evidence / status |
|---|---|---|
| Bouthillier benchmark variance | Added `bouthillier2021accounting` and related-work discussion of variance from data sampling, initialization, and hyperparameters, plus dependence on resampled variation sources. | MLSys 2021 page/proceedings PDF/arXiv:2103.03098 verified; **PASS** |
| Hewitt/Liang probing controls | Added `hewitt2019designing` and discussion of control tasks/selectivity and regularization affecting probe interpretation. | ACL Anthology D19-1275 and arXiv:1909.03368 verified; **PASS** |
| Gauran et al. exhaustive nested CV | Added `gauran2024exhaustive` and discussion of K-fold partition dependence and exhaustive nested CV. | arXiv:2408.03138 (v1 2024/v2 2025) verified; **PASS** |
| Explain distinct allocation-decision contribution | Related work states our audit targets fixed-budget participant-versus-depth allocation decisions, design sensitivity, and abstention, not a new CV estimator or probe-selectivity metric. | Main text; **PASS** |
| Update bibliography / citation ledger | Added 3 BibTeX entries; updated `CITATION_VERIFICATION_LEDGER.md`; clean build has 16 references, 0 undefined citations. | `references.bib`, ledger; **PASS** |

## 4. Results rewrite and consolidation

| Item | Actual change | Evidence / status |
|---|---|---|
| Short finding-oriented headings and natural transitions | Replaced RQ-numbered headings with `Design sensitivity overrides conditional bootstrap support`, `External interaction replicates without reversal`, `NMSE energy drives shift persistence as Pearson magnitude attenuates and cancels`, and `Useful predictors can reverse allocation optima`. | Main text; **PASS** |
| Promote 607/618 NMSE and 94.3% Adaptive persistence | Highlighted in abstract, intro, and RQ2 result (`607/618 (98.2%)`; winner persistence `583/618 (94.3%)` Adaptive, `464/618` Cdf, `618/618` CV-1SE). | Replay JSON; **PASS** |
| Explain Pearson magnitudes and original percentiles separately | Results state original `0.004668`, individual-shift mean `0.000943`, signed average `0.000050`, with tie-respecting `99.0–100.0%` percentile statement kept separate; supplement carries full detail. | Replay/audit receipts; **PASS** |
| Preserve external unanimous N3, negative R², controls, synthetic dependence, descriptive 89% qualification | Retained `ds003768 B270` `D=+0.001711`, `p_t=0.02196`, `p_sf=0.01465`, unanimous N3, negative R² (`-0.0176/-0.0121`), controls table, ds002725; synthetic dependence on teacher/selected settings; descriptive 89.0% C1 share explicitly "not causal". | Main text; tables; **PASS** |
| Compress diagnostic extensions; move numerical inventories to supplement | Replaced detailed diagnostic-extension inventory with one pointer sentence to Supplement S7–S9/Tables S5–S8; numerical details remain in supplement; removed "Diagnostic extensions" label and internal research-stage wording (`RQ1–3`, `intervention variant`, `diagnostic extensions`). | Main/supplement; **PASS** |

## 5. Preservation, build, and deliverables

| Item | Actual change / verification | Status |
|---|---|---|
| Preserve evidence, anonymity, template, limitations | Official unmodified SPS `ieeeconf.cls` V1.1 from tracked template archive; `doubleanonymous`; author metadata withheld; limitations preserved with clarified Pearson attenuation/cancellation wording. | **PASS** |
| No new experiments, private-data access, GPU, installs | Read-only public-safe aggregates and source code; zero fitting/GPU/installs; figures byte-identical to baseline under `git diff 0512afe -- figures`. | **PASS** |
| Render and check all pages; <=6 main pages | Main PDF: **6 pages**, US Letter, 0 overfull/undefined/actual warnings, 0 Type3, all fonts embedded, 0 raster images, 16 references. Supplement PDF: **5 pages**, same font/raster checks. Rendered all 11 pages at 110 dpi and visually checked contact sheets for clipping/overlap/blank pages. | **PASS** |
| Clean PDFs and Overleaf ZIP | Rebuilt `main_anonymous_icme2027.pdf`, `supplement_anonymous_icme2027.pdf`; created `overleaf_icme2027_r19c.zip` with clean source/class/bst/figures only (no aux/log); extracted ZIP to a fresh directory and clean-compiled both PDFs (6 and 5 pages). | **PASS** |
| Independent verification | `pilot/transfer/icme_r19c/verify_r19c.py` → **102/102 PASS**, writing `R19C_INDEPENDENT_VERIFICATION.json`. | **PASS** |
| Update records, commit/push, verify remote HEAD | Updated `CURRENT_STAGE.md`, `MEMORY.md`, citation ledger, R19C report/ledger; commit and push on `codex/t0-transfer`; verify `git rev-parse HEAD == git ls-remote origin refs/heads/codex/t0-transfer` at closeout. **No Overleaf sync.** | **CLOSEOUT** |
