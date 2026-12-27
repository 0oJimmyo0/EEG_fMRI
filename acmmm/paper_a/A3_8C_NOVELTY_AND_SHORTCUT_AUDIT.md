# A3-8C Novelty and Shortcut Audit

**Status:** `A3_8C_PREFLIGHT_AUDIT_VERIFIED`  
**Date:** 2026-12-27  
**Starting HEAD:** `e9c2ef0f12b84adefba9493a4562a9fadb7a263c` (clean tracked tree, local = remote)  
**Receipt:** `receipts/A3_8C_PREFLIGHT_AUDIT_RECEIPT.json`  
**Skills activated/read:** source-driven-development `36d95022…`, verification-before-completion `2befe7fc…`, systematic-debugging `4dde5f76…`, execution-efficiency `a051a9fb…`, karpathy-guidelines `6e22cc54…` (all present).

## 1. Literature and novelty verdict

Reviewed existing counterfactual/matched multimodal benchmarks, factorial/XOR interaction tests, audio-visual correspondence shortcuts, and matched-negative constructions. Source metadata/abstracts were read from arXiv API/local cached references (22,303 + 8,006 bytes arXiv XML; no binary downloads; CVPR 2024 direct HTML/PDF returned HTTP 403, zero bytes). Local SynIB text (`paper_a-a3_6/refs/synib2606.09853.txt`), MSCR text, PID and EMAP texts were reused unchanged.

| Source | Exact claim / construction | Boundary relative to A3-8C |
|---|---|---|
| **SynIB** arXiv:`2606.09853v1` (local Appendix H text) | CREMA-D-Irony mutates audio with an official contradiction map (HAP↔{SAD,FEA,DIS,ANG}); NEU pairs with any non-matching label; same-split donors; XOR synthetic test; SynIB penalizes confidence under masking. | Provides official contradiction semantics, appendix description, and the exact source of nested shortcuts. It does not build same-speaker distinct-recording 2×2 quartets or certify 75%/ln2/additive-contrast bounds. |
| **Official SynIB clone** `kkontras/SynIB` commit `3f3d3b86b7487a51175fe362e3b911ddd4c06e16`; `dataloader.py` SHA `1f365274…` | `contradiction_map={0:[],1:[2,3,4,5],2:[1],3:[1],4:[1],5:[1]}`; NEU fallback `np.where(labels_np != src_label)[0]` samples all non-neutral rows; mutation count uses `round(alpha*mean)`. | Authoritative implementation differs from Appendix floor `⌊αN̄⌋` and clarifies NEU fallback; cached manifests follow clone. All official pairs/role assignments preserved unchanged. |
| **C3PO** arXiv:`2608.05381v1` | 3,404-sample paired information-composition vs counterfactual-conflict benchmark across video/audio/image/text, 25 templates. | Existing deliberately paired counterfactual-conflict benchmark; not same-speaker audio-visual 2×2 quartets with exact unimodal/additive ceilings. |
| **OmniHalluc-L** arXiv:`2606.03614v1` | Paired supported/counterfactual event-binding claims from the same audio-visual evidence; strict-pair evaluation; 3,600 items. | Existing matched-positive/matched-negative claim construction; not CREMA-D quartet matching or frozen-checkpoint shortcut audit. |
| **AVHBench** arXiv:`2410.18325v2` | Cross-modal hallucination/matching/reasoning benchmark for audio-visual LLMs. | Confirms cross-modal consistency benchmarks exist; not a mathematically certified balanced quartet construction. |
| **CVPR 2024 counterfactual cross-modal pairs** arXiv:`2304.05600v2` | Dubbed versions of movies/TV supply alternate audio tracks for the same visual scene; counterfactual audio pairing improves robustness. | Establishes audio-visual correspondence is many-to-many and counterfactual pairing is prior art; not same-speaker emotion-XOR quartet certification. |
| **When Vision Speaks for Sound** arXiv:`2605.16403v1` | Video-capable MLLMs can appear audio-grounded while exploiting visual-acoustic correlations; intervention probes Shift/Mute/Swap. | Prior shortcut/exploitation framing; A3-8C similarly distinguishes metadata predictability from demonstrated neural exploitation, without causal overclaim. |
| **CIViC** arXiv:`2610.15327v2` | Four evidence gates for audio-conditioned visual prediction using removal/perturbation/held-out/endpoint controls. | Related control-gate methodology; not a quartet construction/ceiling theorem. |
| **MSCR** arXiv:`2610.24395v2`; **PID** arXiv:`2302.12247v5`; **EMAP** arXiv:`2010.06572v1`; **Unified Info View** arXiv:`2609.14421v1` | Synergy objectives, PID decomposition, empirical additive projection diagnostic, unified information-theoretic survey. | Established interaction diagnostics/objectives; A3-8C does not claim new general synergy theory. |

**Novelty verdict:** **`BOUNDED_AUDIT_AND_CONSTRUCTION_NOVELTY`**. Counterfactual pairing, XOR/synergy tests, and additive diagnostics are established. The bounded addition here is (i) reconciliation of SynIB Appendix H/clone plus quantification of recording/speaker/sentence/intensity/donor-reuse shortcuts across all cached roles, (ii) the exact same-speaker distinct-recording 2×2 quartet construction with official contradiction pairs and exact unimodal/additive/seven-class/nonlinear-collapse certificates, and (iii) frozen-checkpoint distribution-shift evaluation and controls. No general theorem or first-benchmark claim is made.

## 2. Official contradiction and metadata reconciliation

- Every manifest clip ID parses as `speaker_sentence_emotion_intensity.wav`; parsed speaker/emotion match manifest fields for all 4,920 rows; donor-emotion and label rules hold on every row.
- Official contradiction pairs used by the cached data are `HAP ↔ {SAD, FEA, DIS, ANG}`; `NEU` has no opposite and is never used in happy/negative quartets. All original role manifests remain unmodified.
- Across roles, clip pools are speaker/clip disjoint. Each role's common feature pool (video `∩` audio-feature clips) is: train `2,357` of `2,753` video clips; select `536/628`; assess `562/661`; development `752/878`.
- `XX` is the dominant intensity token in cached IDs (e.g., 4,056/4,920 rows), indicating intensity metadata is largely unspecified; any claim about intensity matching is explicitly restricted to available tokens.

## 3. Shortcut quantification across all roles

| Role | Rows | Speakers | Ironic | Same-speaker rate (congruent / ironic) | Same-recording (congruent / ironic) | Same-sentence (congruent / ironic) | Same-intensity (congruent / ironic) | Donor-reused rows (rate congruent / ironic) | Donor reuse max |
|---|---:|---:|---:|---|---|---|---|---|---:|
| source_train | 2,753 | 43 | 459 | 1.000 / 0.015 | 1.000 / 0.000 | 1.000 / 0.111 | 1.000 / 0.630 | 719 (0.137 / 0.882) | 6 |
| source_select | 628 | 10 | 105 | 1.000 / 0.067 | 1.000 / 0.000 | 1.000 / 0.105 | 1.000 / 0.629 | 167 (0.141 / 0.886) | 3 |
| source_assess | 661 | 10 | 110 | 1.000 / 0.145 | 1.000 / 0.000 | 1.000 / 0.109 | 1.000 / 0.673 | 180 (0.138 / 0.945) | 4 |
| development_assess | 878 | 14 | 146 | 1.000 / 0.041 | 1.000 / 0.000 | 1.000 / 0.068 | 1.000 / 0.678 | 233 (0.142 / 0.884) | 4 |

Because every non-ironic row has `video_clip_id == audio_source_clip_id`, exact recording identity is a perfect label rule on original data; same-speaker, sentence and intensity rates are additionally heavily asymmetric. Donor clips are reused up to 6 times in train and 3–4 times in other roles; reused donor rows are overwhelmingly ironic.

### Source-train Laplace metadata lookup predictors (predictability, not neural exploitation)

Same split-fit probability lookup (Laplace +1) applied to each held-out/other role:

| Cue | Train acc / AUROC | Select acc / AUROC | Assess acc / AUROC | Dev acc / AUROC |
|---|---:|---:|---:|---:|
| Same recording | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Same speaker | 0.997 / 0.992 | 0.989 / 0.967 | 0.976 / 0.927 | 0.993 / 0.979 |
| Same sentence | 0.981 / 0.944 | 0.982 / 0.948 | 0.982 / 0.945 | 0.989 / 0.966 |
| Same intensity | 0.895 / 0.685 | 0.895 / 0.686 | 0.888 / 0.664 | 0.887 / 0.661 |
| Donor reused | 0.866 / 0.873 | 0.863 / 0.872 | 0.876 / 0.904 | 0.862 / 0.871 |
| Equal-weight combined | 0.997 / 1.000 | 0.997 / 1.000 | 0.995 / 1.000 | 0.999 / 1.000 |

**Target-leakage warning:** parsed clip emotion-token match predicts irony with 1.000 accuracy/AUROC on every role. This is direct target leakage if filenames/tokens are exposed, not a legitimate model control; it is flagged and excluded from legitimate baselines.

**Metadata predictability vs neural exploitation:** these tables establish that the **original dataset composition** carries near-deterministic metadata shortcuts independent of any model. They do not establish that a neural checkpoint causally uses any cue. Exploitation must be assessed separately on matched quartets and interventions; A3-8C therefore treats frozen-checkpoint shifts as distribution-shift sensitivity, not causal proof.

## 4. Feasibility verdict

Disjoint-quartet upper bounds under the common-pool pairing construction are exactly feasible without relaxation: primary `256/56/59/79` quartets (`1,024/224/236/316` pair rows) for train/select/assess/development, with zero clip reuse, all speakers covered, and negative-emotion counts balanced within one in every role. Stronger sentence- and intensity-token-matched variants are feasible with the documented coverage/limitations in `A3_8C_CONSTRUCTION_CERTIFICATION.md`; no non-XX same-intensity quartet exists (`0` in every role), so no adaptive relaxation is applied.

**Feasibility verdict:** **`MATCHED_QUARTET_FEASIBILITY_CERTIFIED`** (subject to the declared stronger-variant limitations and no non-XX intensity claim).
