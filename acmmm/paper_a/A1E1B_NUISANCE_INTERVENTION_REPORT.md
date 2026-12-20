# A1-E1B Nuisance, Shortcut, Oracle, Residualization, and Donor-Intervention Report

**Date:** 2026-12-20  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Public receipt:** `acmmm/paper_a/receipts/A1E1B_NUISANCE_INTERVENTION_RECEIPT.json` SHA-256 `1939018c472356764c2f0bd1d5a7fb50edcd218570c7b421c319f43d7d8aed9f`  
**Pre-score freeze:** `A1E1B_PRE_SCORE_FREEZE_RECEIPT.json` SHA `7d5f8e1a…c3b39`  
**Status:** **NUISANCE / ORACLE / INTERVENTION DIAGNOSTICS COMPLETED PENDING INDEPENDENT REPLAY; REPLAY SUBSEQUENTLY VERIFIED** (`A1E1B_INDEPENDENT_REPLAY_RECEIPT.json`). All controls are separate diagnostics; no privileged metadata was used as an ordinary predictive feature. All donor interventions were verified and effective with nonzero actual changed features; no ineffective real-data intervention was encountered and none was fabricated. Negative/variable predictive interaction results remain preserved in `A1E1B_PREDICTIVE_DIAGNOSTIC_REPORT.md`.

## 1. Observable Nuisance / Metadata-Only Shortcut Controls

Separate approved `UnimodalMLP` readouts (source_train-only standardization, same hidden64/80-epoch/Adam lr1e-3/wd1e-3/source_select micro-NLL protocol, seeds 0–4) trained only on observable recomputed metadata columns or within-role speaker/donor frequency counts. No labels, irony flags, speaker IDs, donor identity indicators, or emotion metadata were ordinary features.

| Control feature set | Features | Mean source_assess raw group-macro NLL (range across seeds) | Mean source_assess accuracy (range) |
|---|---:|---|---|
| `metadata_only_nuisance_9` | 9 observable media/header columns | **`1.74654`** (`1.7386–1.7570`) | `0.32698` (`0.3147–0.3434`) |
| `audio_construction_shortcut_7` | 7 audio header/duration/RMS/ZCR/bytes columns | `1.75751` (`1.7535–1.7607`) | `0.33104` (`0.3238–0.3404`) |
| `video_construction_shortcut_2` | frame count / total frame bytes | `1.89122` (`1.8883–1.8972`) | `0.22240` (`0.2224–0.2284`) |
| `speaker_donor_frequency_2` | within-role video-speaker and audio-source frequencies | `2.84442` (`2.6073–2.9816`) | `0.16644` (`0.1195–0.2451`) |

**Shortcut comparison:** best shortcut (`metadata_only_nuisance_9`) mean source_assess group-macro NLL `1.74654` vs mean `selected_add` `1.15854`; `selected_add` is lower (better) by `0.58800` nats, so `shortcut_advantage = selected_add − best_shortcut = -0.58800 < 0.02`; Gate I C5(a) passes (no shortcut beats the selected additive model by `>=0.02` nats). Full per-seed raw/micro/group-macro metrics and temperature objectives are in the receipt; predicted logits/states are private external.

**Source_train-only nuisance residualization sensitivity:** OLS with intercept on all 9 observable nuisance predictors fit per 512-D video/audio feature dimension on source_train only; all eight approved families refit under identical frozen protocol. Raw source_assess `I` per seed: `[+0.02184, +0.01113, +0.02567, +0.03457, -0.01696]`; mean `+0.015250`, positives `4/5`. This meets the positive-seed portion of C5(b) but **not** the frozen mean `>=0.02` nats requirement, so C5(b) fails regardless of C5(a). Calibrated residualized `I` (micro/group-macro) is `+0.01126/+0.01086` (seed0), `-0.02801/-0.02355` (seed1), `+0.01481/+0.01553` (seed2), `+0.01191/+0.01163` (seed3), `-0.02439/-0.02463` (seed4). This sensitivity preserves the negative seed4 estimate; no feature-selection or threshold change was made.

## 2. Privileged Oracle Controls (Explicitly Separate; Never Ordinary Features)

Source_train-only Laplace-smoothed empirical conditional-label log-probability lookups over privileged construction metadata (and a true-label identity upper bound). Reported on `source_assess` raw; per-seed/role/calibrated metrics in receipt. These are oracle diagnostics, not predictive features.

| Privileged oracle | Raw group-macro NLL | Accuracy | Balanced acc | Macro-F1 | SAR precision / recall / F1 |
|---|---:|---:|---:|---:|---|
| `oracle_original_emotion` | `0.4466` | `0.8336` | `0.8571` | `0.7790` | `0.000 / 0.000 / 0.000` |
| `oracle_donor_original_emotion` | `0.3726` | `0.8336` | `0.8571` | `0.7931` | `0.000 / 0.000 / 0.000` |
| `oracle_is_ironic` | `1.4877` | `0.3419` | `0.2857` | `0.1925` | `1.000 / 1.000 / 1.000` |
| `oracle_metadata_joint` | near `0` (Laplace-smoothed) | `1.0000` | `1.0000` | `1.0000` | `1.000 / 1.000 / 1.000` |
| `oracle_true_label_identity` (upper-bound label leak) | near `0` | `1.0000` | `1.0000` | `1.0000` | `1.000 / 1.000 / 1.000` |

The emotion oracles show that ironing metadata alone maps strongly to six base classes but not SAR; `is_ironic` identifies SAR but not the six base classes. This confirms why privileged metadata is separated and why ordinary-feature leakage checks are material; Gate I C4 separation/provenance checks pass and no privileged columns enter ordinary 512-D features or observable nuisance matrices.

## 3. Duration / Frame Stratified and Leave-One-Group Sensitivities (Descriptive)

- **Strata:** source_train quartile bins of `wav_duration_seconds` and `frame_count`; each role/seed reports per-bin support, group count, micro-I and group-macro I (`selected_add − int_erm`), and suppression flag (`support <20` or `groups <5`). Example seed0 source_assess duration bins supports `117/162/203/179` (10 groups each; group-macro I `-0.1521/-0.1304/+0.0615/+0.0388`); frame bins supports `8/158/292/203` (first bin suppressed `<20` rows, group-macro I `-0.6409`, others `-0.1366/+0.0155/+0.0146`). All seeds/roles/bin summaries are in the receipt with suppression flags; small bins are reported descriptively only and not used for comparative claims.
- **Leave-one-speaker and leave-one-donor-source:** for each seed/role, recompute group-macro `I` omitting one video-speaker group or one donor audio-source at a time (descriptive ranges only; no bootstrap/significance). Source_assess seed means/ranges of leave-one-speaker I: seed0 mean `-0.00979` (`[-0.07932,+0.02337]`, 10 held-out); seed1 `+0.01359` (`[-0.01144,+0.04108]`); seed2 `-0.02096` (`[-0.05249,+0.01879]`); seed3 `+0.04925` (`[+0.02673,+0.06578]`); seed4 `+0.01766` (`[-0.02576,+0.05233]`). Leave-one-donor-source ranges are narrower around each seed mean (e.g., seed0 `[-0.04345,-0.00353]`; seed3 `[+0.04029,+0.05292]`, 562 held-out sources). Development_assess results are in receipt. Single donor-connected component per role means these are descriptive conditional stability summaries, not independent-speaker uncertainty.

## 4. Frozen CC/GC Donor Interventions (Audio `modality_b` Re-paired)

Verified CC (`environment × class`) and GC (`environment × group × class`) donors on both outcome roles, seeds `3000+seed`/`4000+seed`. Every intervention passed global-permutation, role-closure, identity-outside-role, class/environment/group invariance, empirical marginal multiset, repaired-assignment, and donor-receipt checks in production and independent replay. All seeds were `status="effective"` with nonzero changed pairs **and** nonzero actual changed audio-feature rows; no all-singleton/ineffective control occurred on real roles (the ineffective-control definition remains covered by fail-closed tests). Actual changed-feature fraction can be slightly below changed-pair fraction when two swapped rows share identical donor audio features.

| Role / mode | Seed range changed pairs / total (fraction) | Seed range actual changed feature rows (fraction) | Strata / singleton / eligible (seed0..4) | `unimodal_a` shift | Selected/int shift range (NLL repaired−original) |
|---|---|---|---|---|---|
| `source_assess__cc` | `651–655 / 661` (`0.9849–0.9909`) | `650–654` (`0.9834–0.9894`) | `7` strata; `0` singleton; `661` eligible; `7` effective | exactly `0.0` all seeds | `selected_add` shifts depending seed: `+0.021…+0.118` across model/seed; `int_erm` mean `+0.11260` (`+0.09694…+0.12488`), `add_cap` `+0.06117`, `add_indep` `+0.07122`, `add_joint` `+0.06100`, `lowrank` `+0.06153`, residual `+0.07842`; `unimodal_b` mean `-0.00301` |
| `source_assess__gc` | `578–599 / 661` (`0.8744–0.9062`) | `578–599` (`0.8744–0.9062`) | `70` strata; `0` singleton; `661` eligible; `70` effective | exactly `0.0` all seeds | `int_erm` mean `+0.03296` (`+0.0053…+0.0708`); `add_cap` `+0.01519`, `add_indep` `+0.01509`, `add_joint` `+0.00946`, `lowrank` `+0.01485`, residual `+0.01800`; `unimodal_b` exactly `0.0` |
| `development_assess__cc` | `868–876 / 878` (`0.9875–0.9977`) | `867–876` (`0.9875–0.9977`) | `7` strata; `0` singleton; `878` eligible; `7` effective | exactly `0.0` all seeds | `int_erm` mean `+0.02060` (`-0.01251…+0.06354`); `add_cap` `+0.00098`, `add_indep` `+0.01367`, `add_joint` `-0.00158`, `lowrank` `-0.00113`, residual `+0.01567`; `unimodal_b` mean `-0.00513` |
| `development_assess__gc` | `775–788 / 878` (`0.8827–0.8975`) | `775–787` (`0.8827–0.8964`) | `98` strata; `0` singleton; `878` eligible; `98` effective | exactly `0.0` all seeds | `int_erm` mean `+0.01233` (`+0.00086…+0.02806`); `add_cap` `+0.00392`, `add_indep` `+0.00287`, `add_joint` `+0.00396`, `lowrank` `+0.00661`, residual `+0.00708`; `unimodal_b` exactly `0.0` |

Interpretation: CC/GC interventions re-pair audio features within label and (for GC) within speaker-label strata; all verified changes are genuine, donor-role-closed re-pairings. Repaired-prediction NLL shifts were positive on average for interaction models (especially `int_erm`, where re-pairing increases NLL, consistent with models using paired audiovisual information); `unimodal_a` (video-only) was exactly invariant as required (`max abs logit diff 0.0`). These are evaluation-time interventions, not causal claims or PID synergy. Per-model/per-seed shifts, donor hashes, and stratum counts are in the public nuisance/intervention receipt; donor arrays and repaired logits remain private external and were independently replayed.
