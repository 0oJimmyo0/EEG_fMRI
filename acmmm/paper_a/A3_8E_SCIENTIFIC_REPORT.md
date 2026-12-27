# A3-8E Scientific Report — Cross-Domain Quartet Feasibility, Ranking Overlap and Math Audit

**Date:** 2026-12-27  
**Branch/HEAD:** `codex/acmmm-audit` / starting `95ca6ba973f7822f4d3177d90455e6f48fa65b49`  
**Status:** `A3_8E_COMPLETE_VERIFIED_STOP_AFTER_A3_8E`  
**Classification:** **`EXISTING_COMM_FALLBACK_PREFERRED`**  
**Scope:** literature/reference audit, mathematical verification and cached-artifact feasibility only; no training, inference, new datasets, model weights, scores, installs, external scoring, or sealed access; no manuscript/ICME/Paper B work.

## 1. Summary

A3-8E audited Winoground, EqBen, SugarCrepe, ARO, compositionality ranking/offset diagnostics, additive score-bias decomposition and double-centering work, and 2025–2026 literature, and verified the 2×2 additive/interaction/NLL mathematics on synthetic fixtures against the existing A3-8D implementation. No new scores were downloaded or inspected. Official source pins and cached CoMM feasibility were verified by an independent verifier.

## 2. Novelty and exact overlap

- **Exact overlap:** Winoground Group score (`arXiv:2204.03162v2`, Sec. 3.2 Eqs. 1–3; implemented identically in EqBen `evaluate_eqben_locally.py`, commit `ab6c79a…`) is `min(s00,s11)>max(s01,s10)` on match-oriented scores. A3-8D strict ranking `min(s01,s10)>max(s00,s11)` on mismatch logits is **identically Winoground Group score on `-s`**. There is no new strict-ranking/Group-score metric.
- **Prior art for decomposition:** Additive row/column decomposition and double-centering to recover interaction are standard two-way ANOVA (recent applied precedent arXiv:`2608.22432v2`); Winoground Group failure vs offset is analyzed in arXiv:`2611.30538v1`. Retrieval-vs-probe geometry is analyzed in arXiv:`2610.40124v1`.
- **Bounded incremental claims:** (i) exact calibrated binary-logit NLL utility identity `NLL=ln2−C/8+M`, `U=C/8−M` for mismatch logits; (ii) exact nuisance characterization of strict ranking and counterexamples showing `C>0`/strict/U>0 are distinct; (iii) controlled matched-quartet validation. Strict ranking/Group-score and double-centering themselves are **not novel** (`A3_8E_NOVELTY_MATRIX.md`).

## 3. Mathematical audit

All 8 math checks passed (`A3_8E_MATH_VERIFIED`):
- Decomposition `S=μ+r_i+c_j+D_ij`, `D=(C/4)[[-1,1],[1,-1]]`, `C=4D01=-4D00`; double-centering removes additive row/column biases and leaves C invariant. Random 2,000-matrix errors ≤`2.66e-15`.
- Strict mismatch ranking holds iff `C>0`, `|Δr|<C/2`, and `|Δc|<C/2`; Group/ranking is *not* invariant to row/column biases while C/D are. Example `S=[[0,.1],[.4,.2]]`: `C=.3`, `U=+.03097`, strict ranking false, double-centered strict true. Row shift can destroy strict ranking with C/D unchanged.
- Walkthrough of utility: `U>0=>C>0`, but strict ranking does not imply U>0 (`S=[[0,200],[200,100]]`: C=300, U=−24.48), U>0 does not imply strict ranking, and positive scaling/temperature/intercept change U/NLL while preserving ranking; nonlinear monotone transform (`exp` on `[[-2,0],[0,1]]`) flips C sign (`+1→−.8536`) while Group/strict remain unchanged.
- Additive logits: `C=0`, `NLL>=ln2`, `U<=0`, strict/Group impossible. Matches A3-8D implementation on synthetic fixtures with max error `0.0` (`A3_8E_MATHEMATICAL_AUDIT.md`).

## 4. External feasibility and CoMM fallback

- **Winoground:** official HF dataset rev `b400e173…`, gated `auto`, contains `statistics/model_scores/*.jsonl` for 19 models + human and `statistics/compute_statistics.py`; score files ~76–85 KB each. Gated; raw access returned HTTP 401; full license in `license_agreement.txt` (13,959 B) not readable without authorized acceptance; card prompt requires research-only use; no SPDX license field; no scores downloaded/inspected, schema unverified. Even if authorized, scores are retrieval similarities, not calibrated binary logits.
- **EqBen:** Apache-2.0 repo pin `ab6c79a…`; official local scorer read and matches Winoground definitions; public annotation/image links but no multi-model per-example score release (single `prediction.npy` template only). Requires inference/dataset access.
- **SugarCrepe/ARO:** MIT code (`0047054…`, `81fdd20…`); SugarCrepe one-image/two-caption binary, GPT-4V results binary prompt choices only; ARO one-image/two-caption or retrieval, no released 2×2 scores. Require inference/reformulation. Recent 2025–2026 work reviewed; no additional official multi-model 2×2 score artifact identified.
- **CoMM cached fallback:** 10 cached seeds have 2,400 train/200 test each; globally union train **3,000** / union test **893** unique images, **0 global train/test image overlap**; seeds share images and are not independent replicates. Exact feasible disjoint quartets (same-shape nuisance, two color classes, four distinct images, diagonals match/off-diagonals mismatch): union train **750** / test **206** color quartets (texture alternative 750/210; stronger same shape+texture 500 train/**0 test**). Metadata scan/count construction `0.093` CPU-s; cached feature payload 47.9 MB; future A3-8F training estimated 0.2–0.5 CPU core-h plus one-time I/O, 0 GPU, <50 MB output. Caveat: single-modality image features paired in two input slots, not image-text.
- **Classification rationale (`EXISTING_COMM_FALLBACK_PREFERRED`):** Winoground scores are gated/unverified license and similarity-only; EqBen/SugarCrepe/ARO require inference/external data; CoMM cached features are accessible, split-isolated, mathematically sufficient and cheap. Full details in `A3_8E_EXTERNAL_FEASIBILITY_REPORT.md`; ranked A3-8F protocol in `A3_8F_PROPOSED_PROTOCOL.md`.

## 5. Verification, resources and closeout

- Independent verification: `A3_8E_VERIFY_VERIFIED` 8/8 checks, 9/9 tamper tests rejected; source pins/licenses/HF metadata/CoMM split and counts independently reconstructed; math identities/equivalences/counterexamples verified. `A3_8E_SOURCE_FALLBACK_AUDIT_VERIFIED` 10/10 checks.
- Resources: CPU `≤0.005/12` core-h conservative (timed main runs 2.44 CPU-s; retries/aborted I/O attempts included conservatively), GPU `0`, public literature/reference storage `29,739,486` B (`<50 MiB` cap; no datasets/model weights/scores downloaded; EqBen/SugarCrepe/ARO/Winoground metadata and open reference code only), private stage `29,745,921` B (`44M` du), 0 installs. Failures preserved in `A3_8E_FAILURE_LOG.md`.
- Deliverables: `A3_8E_NOVELTY_MATRIX.md`, `A3_8E_MATHEMATICAL_AUDIT.md`, `A3_8E_EXTERNAL_FEASIBILITY_REPORT.md`, `A3_8F_PROPOSED_PROTOCOL.md`, `receipts/A3_8E_MATH_VERIFICATION_RECEIPT.json`, `receipts/A3_8E_SOURCE_FALLBACK_RECEIPT.json`, `receipts/A3_8E_VERIFY_RECEIPT.json`.
- **STOP after A3-8E.** No A3-8F execution, manuscript, ICME or Paper B work.
