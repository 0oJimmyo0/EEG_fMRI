# A3-9B Competing Audiovisual Interaction Feasibility Report
**Date:** 2026-12-27  
**Branch / starting HEAD:** `codex/acmmm-audit` / `1c258e480bd253899223cfd0ffa1c042ffc04719`  
**Status:** `A3_9B_FEASIBILITY_VERIFIED` (independent verifier: `receipts/A3_9B_VERIFY_RECEIPT.json`)  
**Spec SHA-256:** `b84e792aed69935397912f385fa6e4132f32cd08ec261b291227abfbf0da6391`  
**Scope:** CPU-only metadata/analytical feasibility on frozen CREMA-D manifest/feature caches; no training, model forward, outcome scoring, downloads, installs, sealed access, ICME, or Paper B. Historical artifacts unchanged.
## 1. Pins, roles, seeds and preprocessing
- Preserved A3-8B role split: `source_train=fit`, `source_select=selection`, `source_assess=calibration`, `development_assess=evaluation`; SynIB pin `3f3d3b86b7487a51175fe362e3b911ddd4c06e16`; seeds `[42,1027,3407,67,666]`; protocol-R role manifest SHA-256 `27e12281...adb55`.
- Feature qualification/replay receipts verified: `FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED`, feature replay `VERIFIED`, backbone verification all checks true, full-role media verified, A3-8B preflight `A3_8B_PREFLIGHT_VERIFIED`.
- Cached 512-D audio/video arrays verified read-only: every array hash matches `A1E1A` provenance, row-order hashes match protocol-R clip order, shapes `(n_rows,512)`, `float32`, all finite; repeated audio-source clips have max abs feature difference `0.0`. Preprocessing source pin (SynIB `Irony_Cremad/dataloader.py` SHA `1f365274...e3d16`) verified: official deterministic validation video transform (`ToTensor`, `Resize(224,224,antialias=True)`, ImageNet normalization, 3 frames at 1 fps), spectrogram path (`22050 Hz`, 3-s tile/clip, `stft(n_fft=512,hop_length=353)`, `log(abs+1e-7)`), `features['combined']` with classifier-input hook equality and repeat extraction equality. No new feature normalization/standardization was fit or applied in A3-9B.
- No missing required skills; the five required skills were found and all policies were applied.
## 2. Eligible recording inventory by frozen role
| Role | Rows | Unique video | Unique audio-source | Eligible both | Speakers (both) | Emotion counts (NEU/HAP/SAD/FEA/DIS/ANG) | Intensity counts (XX/HI/LO/MD) | Provenance kinds |
|---|---:|---:|---:|---:|---:|---|---|---|
| source_train | 2753 | 2753 | 2357 | 2357 | 43 | 407/531/337/357/347/378 | 1945/140/123/149 | parquet_recovered_original_audio=2026; provider_selective_missing_audio=331 |
| source_select | 628 | 628 | 536 | 536 | 10 | 87/114/75/84/84/92 | 435/37/29/35 | parquet_recovered_original_audio=457; provider_selective_missing_audio=79 |
| source_assess | 661 | 661 | 562 | 562 | 10 | 98/123/79/84/81/97 | 467/30/31/34 | parquet_recovered_original_audio=476; provider_selective_missing_audio=86 |
| development_assess | 878 | 878 | 752 | 752 | 14 | 127/165/98/122/119/121 | 624/48/36/44 | parquet_recovered_original_audio=752 |
Metadata consistency errors: `0`; original-audio hash mismatches between video and audio-source provenance: `0`. Clip speaker/emotion tokens agree with manifest fields; sentence/intensity tokens are parsed from the frozen CREMA-D clip identifiers. `eligible` means a role-local recording appears as both a cached video source and a cached audio source; video-only clips without cached audio features are excluded rather than imputed.
## 3. Candidate blocks and maximal disjoint packings
A candidate block is two distinct speakers × two distinct emotions × two distinct eligible recordings per speaker-emotion cell (one video-source, one audio-source): eight distinct role-local recordings. Its 4×4 cross-modal pairs contain four pairs in each ES state `00`, `01`, `10`, `11`, and zero same-recording pairs. Blocks in a disjoint packing share no recording.
| Role / pool | Max disjoint blocks | LP bound (floor) | MILP optimal | Speakers covered | Distinct speaker pairs | Max blocks per speaker pair | Blocks/speaker range | Speaker-pair-disjoint max |
|---|---:|---:|---|---:|---:|---:|---|---:|
| source_train / all 6 emotions | 273 | 278 | True (gap 0.000000) | 43/43 | 190 | 4 | 8–16 | 273 |
| source_train / non-NEU 5 emotions | 224 | 230 | True (gap 0.000000) | 43/43 | 166 | 4 | 6–14 | 273 |
| source_select / all 6 emotions | 60 | 62 | True (gap 0.000000) | 10/10 | 30 | 8 | 10–16 | 45 |
| source_select / non-NEU 5 emotions | 51 | 52 | True (gap 0.000000) | 10/10 | 24 | 5 | 8–14 | 45 |
| source_assess / all 6 emotions | 65 | 66 | True (gap 0.000000) | 10/10 | 29 | 5 | 11–16 | 45 |
| source_assess / non-NEU 5 emotions | 53 | 54 | True (gap 0.000000) | 10/10 | 30 | 5 | 9–13 | 45 |
| development_assess / all 6 emotions | 87 | 89 | True (gap 0.000000) | 14/14 | 45 | 6 | 9–15 | 83 |
| development_assess / non-NEU 5 emotions | 72 | 74 | True (gap 0.000000) | 14/14 | 43 | 5 | 6–13 | 83 |
Speaker-pair-disjoint maximum is the maximum when each speaker pair can appear in at most one block (it equals the unconstrained maximum for source_train all6 and non-NEU development; other roles require speaker-pair reuse despite zero recording reuse). Blocks are recording-disjoint but speakers are necessarily reused; pairwise block dependence through shared speakers is quantified in the tables file.
### Sentence / intensity matching (assessed separately; no silent relaxation)
| Role | Strict sentence feasible tokens / blocks | Strict intensity feasible tokens / blocks |
|---|---|---|
| source_train | IEO / 31 | XX / 221 |
| source_select | IEO / 8 | XX / 49 |
| source_assess | IEO / 7 | XX / 54 |
| development_assess | IEO / 9 | XX / 72 |
Strict matching means all eight source recordings in a block share the token. For sentences, only `IEO` is feasible (31/8/7/9 blocks per role); all other 11 sentence tokens have **0** feasible blocks. For intensity, only `XX` is feasible (221/49/54/72 blocks); `HI`, `LO`, `MD` each have **0** feasible blocks. These constraints are reported as infeasible, not relaxed.
## 4. Matched supports for q = P(E != S)
The exact unweighted construction uses the same 20 selected recording-disjoint blocks (20 distinct speaker pairs; 160 distinct recordings) in every q condition within each role. Each block contributes one full state pairing: type A = full `00` and `11` matchings (8 pairs), type B = full `01` and `10` matchings (8 pairs). Counts of type B blocks are `round(q*20)` = 0, 2, 5, 10, 20 for q = 0, 0.10, 0.25, 0.50, 1. Every recording appears exactly twice per condition, each clip is balanced across E and S, weights are all `1/160`, and ESS is `160` for every q.
| q | State counts 00 / 01 / 10 / 11 (per role) | Fixed speaker-rule acc `1-q` | Speaker-only optimal acc `max(q,1-q)` | Speaker-only Bayes NLL `H_b(q)` | Additive min NLL bound | Exact ESS | Weighted full-support ESS (B=20) | Resampled expected ESS (N=160) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 80 / 0 / 0 / 80 | 1.0000 | 1.0000 | 0.000000 | ln2 = 0.693147 | 160.00 | 160.00 | 80.50 |
| 0.1 | 72 / 8 / 8 / 72 | 0.9000 | 0.9000 | 0.325083 | ln2 = 0.693147 | 160.00 | 195.12 | 88.52 |
| 0.25 | 60 / 20 / 20 / 60 | 0.7500 | 0.7500 | 0.562335 | ln2 = 0.693147 | 160.00 | 256.00 | 99.22 |
| 0.5 | 40 / 40 / 40 / 40 | 0.5000 | 0.5000 | 0.693147 | ln2 = 0.693147 | 160.00 | 320.00 | 107.56 |
| 1.0 | 0 / 80 / 80 / 0 | 0.0000 | 1.0000 | 0.000000 | ln2 = 0.693147 | 160.00 | 160.00 | 80.50 |
State counts are identical in all four roles; per-role checks are in the certificates file/receipt. All four ES states appear in exact supports for each q; at q=0/1 only the two correlated/anti-correlated state pairs have positive weight.
- **Exact subsampling:** achievable all roles with B=20, N=160 per condition; recording reuse exactly 2 per condition (once in each selected state matching), zero duplicated video-audio pairs, identical 160 recordings across q conditions, identical slot metadata marginals, clip E/S balance, unimodal chance. Maximum scalable exact equal-budget supports using the maximal packing padded to a multiple of 20 blocks: source_train B=260/N=2,080; source_select B=60/N=480; source_assess B=60/N=480; development_assess B=80/N=640.
- **Weighted full-support:** same 20 blocks, all 16 cross pairs/block (320 rows), state row weight `p_state/(4B)`; total weight 1 for every q, all recordings retain equal positive clip marginal weight, but ESS varies (160 at q=0/1; 195.12 at .10; 256 at .25; 320 at .50) and positive pair rows are 160 at q=0/1 vs 320 otherwise. Thus equal total weight is not equal effective sample size.
- **Resampled:** state-stratified sampling with replacement of N=160 draws from the B=20 full pool (80 pairs per state) gives analytic expected ESS 80.5/88.52/99.22/107.56/80.5 for q=.0/.1/.25/.5/1; simple resampling does not guarantee exact clip marginals. An illustrative seed-42 draw used only 128–136 of 160 recordings and had clip counts 1–7, confirming imbalance; controlled balanced resampling with no duplicates reduces to exact subsampling.
- **Matched strict variants:** strict intensity-XX q supports are feasible in all roles (20 selected XX blocks with 20 distinct speaker pairs; all q). Strict sentence-IEO exact equal-N q supports are feasible only in source_train (31 available blocks; 20 used); source_select (8), source_assess (7), development_assess (9) are infeasible without relaxing exact subsampling/equal-N or sentence matching.
- **Common balanced evaluation:** all 87 maximal all-6-emotion development_assess blocks, full 4×4 cross products = 1,392 rows, 348 rows in each ES state, equal weights, identical slot marginals, clip E/S balance, zero same-recording pairs, additive NLL minimum `ln2`. Source_train q supports are role/clip-disjoint from this evaluation. The development role-local q feasibility subset overlaps this maximal evaluation if combined; treat it as separate role-local feasibility only.
## 5. Metadata predictability audit (violations identified)
Metadata-only cues were audited on every support with in-sample MLE and leave-one-block-out Laplace-smoothed Bayes metrics. **5 material violations** met the predeclared non-speaker-rule threshold (LOBO acc > max(q,1-q)+0.03 and LOBO NLL < H_b(q)-0.02, or fixed match-cue accuracy > max(q,1-q)+0.05):
- `primary` role `source_train` q=`0.5` cue `sentence_pair`: LOBO accuracy `0.625`, LOBO NLL `0.6670` (thresholds acc>0.53, NLL<0.6731).
- `primary` role `source_select` q=`0.5` cue `sentence_pair`: LOBO accuracy `0.594`, LOBO NLL `0.6582` (thresholds acc>0.53, NLL<0.6731).
- `intensity_XX` role `source_select` q=`0.5` cue `same_sentence`: LOBO accuracy `0.537`, LOBO NLL `0.6702` (thresholds acc>0.53, NLL<0.6731).
- `intensity_XX` role `source_select` q=`0.5` cue `same_sentence_and_intensity`: LOBO accuracy `0.537`, LOBO NLL `0.6702` (thresholds acc>0.53, NLL<0.6731).
- `primary` role `development_assess` q=`0.5` cue `intensity_pair`: LOBO accuracy `0.606`, LOBO NLL `0.6296` (thresholds acc>0.53, NLL<0.6731).
The expected competing speaker rule is not counted as a violation: its fixed accuracy is exactly `1-q` and its Bayes-optimal NLL is exactly `H_b(q)` by construction; at q>0.5 the fixed rule is anti-correlated and the speaker-only optimal predictor flips it. Single-clip lookups (`video_clip`, `audio_clip`) have exactly chance metrics; no same-recording cue exists. However, the sentence/intensity-pair and same-sentence violations above show that the chosen deterministic block realization leaves some metadata-only predictability at q=0.50 (and one XX realization), so any future neural experiment must adjust block selection/control these cues; no neural probe is claimed here.
## 6. Limitations and blockers
- No neural probes, model forward passes, training, or outcome scoring were run. These are support-construction feasibility results only; they do not establish model learnability or causal shortcut exploitation.
- Cached CREMA-D features were historically exposed/evaluated in earlier stages; feasibility is not a pristine unseen-dataset claim.
- Recording-disjoint blocks necessarily share speakers within a role; speaker-pair dependence is high (e.g., source_train 273 blocks over 43 speakers, 190 distinct speaker pairs, max 4 blocks/pair; speaker-pair-disjoint max 273) and reported rather than hidden. Selected 20-block q supports use 20 distinct speaker pairs but still cover only 40/43, 10/10, 10/10, 14/14 speakers.
- Strict sentence matching is severely infeasible (only IEO, 31/8/7/9 blocks); strict intensity matching only XX works (221/49/54/72). Non-XX same-intensity blocks are zero.
- Exact subsampling gives equal N=160 and equal ESS=160; weighted full-support has equal total weight but varying ESS; resampling has lower expected ESS and clip imbalance. These three constructions are not interchangeable.
- Selected 20-block primary supports have identified metadata-only violations listed above; strict intensity-XX supports still show one same-sentence violation in source_select at q=0.50.
- Primary all6 includes NEU (all NEU intensity XX); non-NEU packings are also reported (224/51/53/72 blocks) but q supports were constructed on all6.
- Common maximal evaluation is development_assess; development role-local q subset should not be combined with maximal eval. No unresolvable data blocker for constructing controlled supports exists, but metadata-leakage and strict-matching caveats are real blockers for a clean decisive experiment.
## 7. Private reusable manifests and public artifacts
Private manifests (not committed; no absolute host paths in public receipt):
- `private:paper_a-a3_9b/blocks_all6_private_v1.json` — 455346 B, SHA-256 `b0aa27079c56500b39b900b7725164eb646b8a929fc50c5990426062e9fc0220`
- `private:paper_a-a3_9b/blocks_non_neu_private_v1.json` — 377765 B, SHA-256 `37a05c672731d14f49b4a8a9b9c85fda926f92122051de27c454278884f4dff1`
- `private:paper_a-a3_9b/blocks_strict_intensity_private_v1.json` — 397447 B, SHA-256 `833e90c00f362b84d1e1eccccc9a5f1570e46eb260df8d0d839462dc9e8dd58c`
- `private:paper_a-a3_9b/blocks_strict_sentence_private_v1.json` — 96891 B, SHA-256 `2b0616efdff904b4393590b9f816286c0c2e9d4280eb402ee0384fa30a5d74d0`
- `private:paper_a-a3_9b/common_balanced_eval_private_v1.json` — 774848 B, SHA-256 `7f41e1a837bb92e061c2dfc1db61f370eb8c03f7214a37246e7d8c9daae19422`
- `private:paper_a-a3_9b/inventory_private_v1.json` — 1909680 B, SHA-256 `859095583a63b882958b6b9c56a933c3aacd9dfc21ce226285ba108e02faed6c`
- `private:paper_a-a3_9b/matched_q_supports_intensity_xx_private_v1.json` — 80959 B, SHA-256 `dd2d834f370a19495fbc5c6c42b1005c7a44363f37451ee5f837050b5c544ed4`
- `private:paper_a-a3_9b/matched_q_supports_primary_private_v1.json` — 2217060 B, SHA-256 `d6b73bc47ec057ef48dde0013581c4c7a0e33a5cbb72f9570f0ec7863fb17138`
Public artifacts: `acmmm/paper_a/A3_9B_FEASIBILITY_SPEC.json`, `A3_9B_FEASIBILITY_REPORT.md`, `A3_9B_FEASIBILITY_TABLES.md`, `A3_9B_CONSTRUCTION_CERTIFICATES.md`, `A3_9B_LIMITATIONS_AND_BLOCKERS.md`, `A3_9B_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9B_FAILURE_LOG.md`, `a3_9b_feasibility.py`, `a3_9b_reports.py`, `a3_9b_verify.py`, `receipts/A3_9B_*.json`.
**STOP after A3-9B.**
