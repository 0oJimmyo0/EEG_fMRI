# A0 — TIL-1P Implementation Audit Against the Frozen Protocol

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Audited Freeze:** `acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md` at base commit `bcc0ae0ac1db98952f973b640fbc15230576ea3e`  
**Audit Mode:** Read-only source/artifact inspection; no rescor­ing, refitting, downloads, training, or private writes.

## 1. Scope and Inputs Inspected

- Freeze document: `acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md` (`c7324bba...`, 97 lines).
- Implementation: `acmmm/til/baselines/models_v3p.py`; `acmmm/til/diagnostics/til1p_hac_assessment.py`; `acmmm/til/verification/til1p_hac_replay.py`; `acmmm/til/tests/test_til1p_hac_replay.py`; related reports (`TIL_1P_*` and `TIL_1H_*`).
- Public-safe aggregate P3 artifact and replay receipt (read-only): private/public assessment JSON and prediction manifest under `acmmm-data/til1p-results/assessment_v1/` (`public JSON SHA 2b93c827...`; replay receipt SHA `5ff8cfa9...`). No individual predictions or private sample identities are reproduced here.
- No historical or base worktree files were modified by this audit.

## 2. Conformance Matrix

| Frozen requirement | Implementation check | Evidence from P3/P4 artifacts | Audit status |
|---|---|---|---|
| Eight approved families only; no MRO | `models_v3p.py` defines/instantiates only `unimodal_a/b`, `add_indep/add_joint/add_cap`, `int_erm`, `lowrank_bilinear`, `frozen_selected_add_plus_res`; no MRO symbols. | P0 tests confirm exact approved set and no MRO symbols; P3 `implementation_errors=[]`; replay verifies approved family predictions. | **PASS** |
| Residual extends actual source-selected additive and freezes it | `FrozenSelectedAdditivePlusResidual` deep-copies selected base, disables gradients/eval, zero-inits residual head, asserts state invariance and base SHA equality; `frozen_base_name == selected_add` checked. | All 60 folds have `base_ok=True`; replay verifies base/residual states; P0 test covers all three base types. | **PASS** |
| Capacity matching `<=5%` for `add_cap` and `lowrank_bilinear` | `match_additive_hidden_dim` searches `h=4..512`; `match_lowrank_bilinear_config` searches `h,rank` deterministic; raises if relative difference `>capacity_tol=0.05`; runner appends implementation error if exceeded. | See Section 3; all 60 folds pass `<=5%`; P4 verified no implementation errors. | **PASS (with residual caveat below)** |
| Source_train-only normalization and source_select-only selection/calibration | `fit_and_predict_arrays_v3p` computes `ma/sa/mb/sb` only from `a_tr/b_tr`; checkpoint selected by source_select micro unclipped NLL; comparator selection by source_select group-macro unclipped NLL; temperature fit on source_select only; assessment roles prediction-only. | P0 tests mutate assessment features/labels and show unchanged states/normalization/selection; provenance independently recomputes normalization source_train-only for 12 seed-0 folds. | **PASS** |
| Primary metric and identities | `_metrics` uses float64 unclipped NLL, group-macro sum over groups, identity `M=U+I` checked to `1e-12`, clipped/Brier/bAcc/F1 persisted. | Replay recomputes all 10 metrics, decompositions and identities (`96,239` core checks, max `0.0`). | **PASS** |
| Four interfaces and same sample support | Feature manifest/catalog loaded; interface arrays selected from same row catalog; config roles fixed in frozen manifest. | All P3 roles/interfaces share same role counts/groups; replay asserts metadata identity/leakage/support against frozen manifest. | **PASS** |
| Factorial contrasts | All six contrasts (three screening + three descriptive) implemented for primary and both alternatives, both roles, raw and temp-scaled. | Replay verifies every contrast, positive-seed count, and screening criterion (`61` gate checks). | **PASS** |
| EMAP required diagnostic | Deterministic group-stratified subset `max_n=300`, official `emap.py`, persisted subset/projected/original logits, metrics and gap. | Replay verifies subset selection identity, original-subset identity with stored `int_erm` logits, and recomputes all metrics/gap from persisted projections; see verification gap below. | **PASS WITH RESIDUAL VERIFICATION GAP** |
| Class-conditional donor interventions | Separate source/target role donors, verification receipt `all_verified`, donor hashes, shift per selected model; descriptive only. | P3 all folds `all_verified=True`; replay checks permutation, role closure, label/environment invariance, empirical marginal preservation, donor hash/count; provenance recomputes seed-0 CC role predictions from donor features. | **PASS** |
| Calibration sensitivity | Source_select-only scalar `T=exp(logT)`, `logT∈[-3,3]` minimizing micro unclipped NLL; raw and temp-scaled metrics; flags for near-boundary/near-flat. | `480` folds/model entries (3 configs ×4 interfaces ×5 seeds ×8 models): all finite/positive; `T` range `0.955246..2.558969`, `logT` range `-0.045786..0.939604`, `0` boundary/near-flat flags. Replay independently refits temperatures and scaled metrics. | **PASS** |
| Screening/decision equations | Representation screen on source_assess three contrasts (`mean ΔI>=0.02` & new I>=0.02, positive >=4/5, mean temp ΔI>0, total M/ΔU criterion); readout screen under R00; threshold pass `>=2/3`; exact decision precedence. | Both screens `false` (all contrasts/alts `0/3` configs); 14 partial-signal rows; decision `MIXED OR INCONCLUSIVE EVIDENCE` matches replay. No threshold weakened. | **PASS** |
| Independent replay/fail-closed checks | Replay imports no production baseline/metric/runner; float64 recomputation; rejects nonfinite before tolerance; hashes/roles/metadata/donors/provenance; P4 negative tests. | Receipt `VERIFIED`: core `96,239` checks max `0.0`; provenance `528` checks max `7.629e-06` (12 seed-0 state files/480 forwards, tol `1e-4`); `61` gate checks; P4 tests `23/23`; historical full suites `99/99` and `164/164`. | **PASS (scope caveats below)** |

## 3. Model Capacity Across Interfaces

Measured from P3 stored capacity records (identical across seeds within interface dimension):

| Interface group | `int_erm` params | `add_cap` params | `add_cap` relative diff | `lowrank_bilinear` params (hidden, rank) | `lowrank` relative diff | Residual trainable / total params |
|---|---:|---:|---:|---|---:|---|
| `R00/R01` (global, `2304+256=2560-D`) | `168,519` | `167,531` (h=62) | `0.005863` (`0.586%`) | `168,530` (h=64, rank=27) | `6.527e-05` (`0.00653%`) | `41,175` / `208,706–214,373` depending base |
| `R10/R11` (native temporal, `24576+16128=40704-D`) | `2,609,735` | `2,614,407` (h=64) | `0.001790` (`0.179%`) | `2,609,746` (h=64, rank=27) | `4.215e-06` (`0.00042%`) | `651,479` / `3,265,886–3,265,893` depending base |

- All 60 folds satisfy the frozen `0.05` tolerance for `add_cap` and `lowrank_bilinear`; parameter differences are tiny relative to `int_erm` and stable across configs/seeds.
- **Residual caveat:** `frozen_selected_add_plus_res` is intentionally not parameter-matched: it freezes the selected additive base and adds a low-rank residual head (`41,175` trainable at R00/R01; `651,479` at R10/R11; total parameters exceed `int_erm`). Both trainable and total counts are persisted, and no claim of exact parameter parity is made. The frozen protocol explicitly documented this unavoidable difference.
- **Feature-dimension asymmetry:** native temporal interfaces increase input dimension ~16× (`2560 -> 40704`) and parameter count ~15.5× for joint MLPs; capacity matching is only within each interface, not across interfaces. R10/R11 thus combine information/representation changes with much larger model capacity; `I_lowrank` degradation under temporal inputs is descriptive evidence of optimization/scale difficulty, not a pure representation effect.

## 4. Source-Only Selection, EMAP, Donors, and Calibration — Detailed Findings

### 4.1 Source-only selection
- Normalization statistics, checkpoint selection, comparator pools (`UNI_POOL`, `ADD_POOL`), temperature calibration, and residual base identity use only `source_train`/`source_select`. Assessment labels are read only after all predictions are generated for metric/diagnostic computation.
- `test_til1p_baselines.py` behavioral isolation tests and replay normalization/provenance support this. Caveat: replay provenance recomputes normalization from features for seed 0 only (12 folds), while core replay checks all 60 folds against stored hashes/metrics; a full 60-fold normalization recomputation is not part of the P4 receipt.

### 4.2 EMAP
- The runner uses the frozen deterministic subset selector (`max_n=300`) and official `EMAP_EMNLP2020/emap.py`. `_emap_project_state_int_erm` computes the interaction MLP output grid in a vectorized fast path over the subset and passes it to official `emap`.
- P3 stored source subset sizes all `300`; target subset sizes equal full target roles `276/176/218` (`<300`), so EMAP subset sizes differ by config/role. This is per frozen selector and reported in artifacts, but comparisons of EMAP magnitude across roles/configs have unequal subset sizes.
- P4 replay verifies subset identity, original-subset identity against stored `int_erm` logits, and all EMAP metrics/gap from persisted projected/original logits. **Residual verification gap:** neither core replay nor seed-0 provenance independently re-runs `_emap_project_state_int_erm`/official `emap` from saved model states and raw features; it trusts persisted projected logits for the projection step. The P3 runner contains no explicit in-run parity check against a reference forward+EMAP recomputation. This does not alter the frozen decision (EMAP was descriptive and did not enter screening), but Paper A's reusable interface should require independent projection replay.

### 4.3 Donor interventions
- `apply_class_conditional_repairing_with_donors` is called separately for `source_assess` and `target_assess` with seed `3000+seed`; `_verify_donor_and_intervention` checks role closure, label/environment/group invariance, marginal preservation, and donor receipt; all folds pass `all_verified=True`.
- P4 replay additionally checks donor permutation shape, role closure, outside-role identity, target/environment invariance, empirical modality-B marginal preservation, donor hash/count, and recomputes CC shifts. Provenance recomputes seed-0 CC predictions from donor-permuted features. This is strong coverage for a descriptive diagnostic.

### 4.4 Calibration
- Temperature fit uses bounded scalar optimization on source_select micro unclipped NLL (a frozen choice); it is micro, while primary outcome is group-macro NLL. Report both because calibration can affect NLL-based decompositions differently across macro/micro weighting.
- Flags use boundary threshold `|logT| >= 2.99` (within frozen bounds `[-3,3]`); no model/Fold hit threshold or near-flat criterion. Temperature scaling did not change the sign pattern of main source interaction means except where explicitly reported as `I_temp`; both screens remain false.

## 5. Deviations, Verification Gaps, and Residual Risks

1. **Post-run singleton-`sd` fix (documented):** P3 output initially contained `32` non-finite `sd` values in class-conditional group-macro shift aggregates where a selected additive comparator appeared in only one seed (`ddof=1` on length 1). Pre-fix private/public JSONs were preserved under `assessment_v1/pre_sd_fix/`; `_sd` was patched to return `0.0` for `len(vals)<=1`, and only those `32` `sd` fields were replaced by `0.0`. No means/predictions/metrics/decisions changed; P4 core replay recomputes `sd` and verifies all values (`96,239` checks, max `0.0`). This is an honest post-run aggregation correction with preserved pre-fix evidence.
2. **Replay provenance scope:** Representative forward/normalization provenance covers seed 0 across all configs/interfaces/models/roles (`12` state files, `480` prediction arrays); seeds `1–4` are verified metric/hash-wise but not forward-reproven in the P4 receipt. A future interface should verify all seeds or a frozen probability-based audit sample with explicit coverage.
3. **EMAP projection replay:** As above, projected logits are metric-replayed but not independently regenerated from saved weights/features in P4. This is a verification gap, not a demonstrated numerical defect.
4. **EMAP subset size asymmetry:** source subsets capped at 300 while target roles are smaller (`276/176/218`); report sample sizes alongside gaps and avoid treating raw gap magnitudes as directly comparable across roles.
5. **Residual capacity/training asymmetry:** residual model freezes a source-selected additive base and trains fewer parameters with zero-initialized head; total parameter counts exceed `int_erm`. This is a deliberately distinct hypothesis class, not a capacity-matched comparison; interpret its failure to improve as weak evidence against this specific residualization, not against all readout expressivity.
6. **Replay/EMAP scorer refinement:** `test_til1p_hac_replay.py` test refinements (mutating `selected_uni` to exercise comparator-selection rejection; updating test-local manifest hash to exercise missing-key rejection) were documented in P4 and do not weaken production fail-closed behavior.
7. **Benchmark limitations preserved:** HAC has approximate physical group independence/duplicate/source-video clusters, mixed-label animal groups, and 24-fps vs corrected timing discrepancies; native temporal grids lack one-to-one cross-modal correspondence. Results are development evidence, not confirmatory population inference.

## 6. Audit Conclusion

Under the frozen TIL-1P protocol, the audited implementation and independent replay support the stored decision **`MIXED OR INCONCLUSIVE EVIDENCE`**: both frozen screens are false, partial-signal precedence is correctly applied, and no implementation error capable of reversing the decision was found. The residual verification gaps (EMAP projection re-forwarding, seed-0-only provenance) and capacity/EMAP subgroup caveats should be closed in the reusable Paper A interface before any future benchmark evaluation. No historical files or TIL decisions were altered.
