# ACM MM 2027 Paper B — PB-N6A through PB-N6E Consolidated Final Report

**Campaign status:** `COMPLETE — VERIFIED` (executor-only; development-only `sbj_1..sbj_17`; descriptive only; no research decision, recommendation, or confirmatory significance claim)

**Repository/branch/worktree:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`, authorized worktree `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion`
**Base HEAD:** `28fb1648c7f922efda5babf15e5830081b824727` (PB-N5A–F closeout preserved)
**Frozen pre-score protocol:** `acmmm/paper_b/pbn6a/CMJ_PBN6A_E_PROTOCOL_FROZEN.json`, SHA-256 `3930c968b4d741157ea0c5924ac979e2c8f353f47c38b95b75d516f93fc656ad`, committed before PB-N6 outcome scoring in `da43568`.
**Verified stage HEAD before final closeout:** `c56175f4532a9459caf61f6bd6d2ab3accd34c5a` (final closeout commit contains this report and final governance files; exact final HEAD/remote equality/worktree status verified after commit/push).
**Private storage root:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6/`

## Shared settings executed

- WEAR development `sbj_1..sbj_17` only; frozen rotations G0–G3, seeds `2027/2028/2029`, K={5,10} (K=10 primary, K=5 secondary), complete non-overlapping K-row blocks from row 0, incomplete final blocks dropped consistently.
- Frozen PB-N3C checkpoints, standardized caches, PB-N3D optimized-periodic reference offsets/thresholds/random offsets, PB-N4 histories/targets, PB-N5B sparse authorization semantics reused unchanged.
- Exactly one visual acquisition per block; one sparse authorized visual row fetch per block; no resets between consecutive blocks within participant; reset at participant boundary.
- Development-only, nominal window-end availability; no physical sensing/energy-saving claim, no strict end-to-end causality claim, no new data/checkpoint acquisition, no backbone training/tuning, no hyperparameter search, no TTA, no multiple-read extensions, no `sbj_0`/test access.
- Official pinned references inspected and recorded in `acmmm/paper_b/pbn6/CMJ_PBN6_SOURCE_CORRESPONDENCE.md`: WEAR `65cb6c4f...`, OptStopRandNN `06132190...`, CAPE `cd983aec...`, AdaMML `be50c021...`; no competitor reproduction or exact-equivalence claim.

## Stage outcomes and technical verification

- **PB-N6A — Candidate and prefix reconstruction (`VERIFIED`)**
  - `pbn6a/pbn6_core.py`: separate diagnostic candidate/prefix generation and legal deployable path; K candidate rollouts, utilities, pre-read prefixes, legal feature bundle, sparse visual store, authorized projection only.
  - `test_pbn6a.py`: **6/6 PASSED**; exhaustive K=2..6, ties/zero utility/forced-final, episode boundaries, terminal retention, prefix bulk/sequential parity, corruption invariance, PB-N5B parity, diagnostic-array unreachable.
  - `verify_pbn6a.py`: **VERIFIED**, zero tolerance violations; candidate CE max abs `2.84e-06` within float32 `atol=1e-6, rtol=1e-5`; utility diff `0.0`; block/full sparse recurrent parity `0.0`; unacquired-visual corruption `0.0`.
- **PB-N6B — Information availability diagnostics (`VERIFIED`)**
  - E0–E5 separate ridge models per K/rotation/seed/pair/evidence (alpha=1, intercept, fit-only standardization, constant scales→1); E3/E4 cached Gram dual ridge; E2-delay; shuffled whole-block supervision key `[6201,seed,rotation,K,participant_num]`; exact keys/hashes private.
  - `test_pbn6b.py`: **4/4 PASSED**; dual vs sklearn primal max `1.16e-14`; feature nesting/a0 null control/E2-delay/E3/E4/E5/metrics keys/isolations verified.
  - `verify_pbn6b.py`: **VERIFIED**, 0 failures; all metrics/aggregates recomputed max diff `0.0`; 96 sampled blocks candidate loss max diff `0.0`; feature support/invariance, folds, shuffle keys, E5 predictions verified.
  - Descriptive primary E2−E1 held-out realized CE gain was negative: K10 mean `-0.001130` (6/17 positive, CI `[-0.002328,-0.000016]`); K5 mean `-0.000676` (5/17 positive, CI `[-0.001915,0.000530]`). E5 exact-D diagnostic sign accuracy `0.994` K10 / `0.996` K5, utility-weighted sign accuracy `1.000`. Ties/undefined denominators and strata reported in `pbn6b/CMJ_PBN6B_RESULTS.json`.
- **PB-N6C — Sequential acquisition C1/C2/C3 (`VERIFIED`)**
  - Time-specific models per rotation/seed/K/t; C1 rolling utility ridge; C2 sequential advantage ridge with participant-isolated OOF auxiliary backward induction; C3 same OOF with PB-N4 MLP recipe and deterministic keys `[6304,...]`/`[6303,...epoch]`.
  - `test_pbn6c.py`: **5/5 PASSED**; synthetic enumerated optimal actions, future-evidence strict-improvement case, tie/zero/forced-final, OOF target identity max diff `0.0`, held-out isolation exact `0.0`, MLP determinism, legality.
  - `verify_pbn6c.py`: **VERIFIED**, 0 failures; metrics reconstructed from private logits max diff `1.11e-16`; actions/offsets/forced-final/sparse/bundles/fold isolation/OOF shapes verified.
  - Closed-loop overall17 Macro-F1: K5 C1 `.6568`, C2 `.6573`, C3 `.6573`; K10 C1 `.6397`, C2 `.6416`, C3 `.6386`. Fixed-reference diagnostics reported separately in `pbn6c/CMJ_PBN6C_RESULTS.json`.
- **PB-N6D — Controls and ablations (`VERIFIED`)**
  - Added C2_E1_only, C2_no_GRU, C2_delayed, C2_shuffled, myopic_ridge with full auxiliary/final refits; historical optimized periodic, uniform random 10 historical replicates, frozen entropy/signal heuristics, frozen PB-N4 B/C; diagnostic-only label-informed min-block-CE oracle.
  - `test_pbn6d.py`: **1/1 PASSED** (oracle candidate CE vs frozen candidate path max `1.54e-07`).
  - `verify_pbn6d.py`: **VERIFIED**, 0 failures; metrics reconstruction max diff `2.22e-16`; historical controls reran frozen rules and matched stored PB-N3D/PB-N4 metrics exactly (`0.0` across all combos/participants); support/config/seeds equivalent.
  - Preserved correction: periodic/uniform authorization flag bug (overly strict `proj_calls==B`; chunked sparse forward legitimately calls projection per chunk). Flag-only correction after sparse forward rerun of all 204 participant-budget entries; metrics/actions/logits unchanged; recorded in `CMJ_PBN6D_PERIODIC_FLAG_CORRECTION.json` and `CMJ_PBN6D_FAILURE_RECORD.json`.
  - Overall17 closed-loop Macro-F1 K10: periodic `.6386`, uniform random `.6399`, entropy `.6428`, signal `.6387`, PB-N4 B `.6425`, PB-N4 C `.6371`, C1 `.6397`, C2 `.6416`, C3 `.6386`, C2_E1_only `.6383`, C2_no_GRU `.6403`, C2_delayed `.6392`, C2_shuffled `.6405`, myopic `.6370`, oracle `.7386`. K5 table in `pbn6d/CMJ_PBN6D_RESULTS.json`.
  - Delayed-evidence sensitivity overall17: K5 action agreement `.6052`, offset L1 `.0946`, forced-final diff `-0.0256`; K10 agreement `.4479`, L1 `.2696`, forced-final diff `-0.0002`. Offsets, calibration, forced-final, transition/nontransition, sparse runtime/accounting in `CMJ_PBN6D_RESULTS.json`.
- **PB-N6E — Independent verification and closeout (`VERIFIED`)**
  - Separate checker `pbn6e/independent_verify_pbn6e.py` + `indep_core.py` with **no production policy/target/metric imports**; reimplements model forward, reference histories, candidate losses, features, OOF target regeneration, policy prediction, historical controls, metrics, transition metrics.
  - `CMJ_PBN6E_INDEPENDENT_VERIFICATION_RECEIPT.json`: **VERIFIED**, failure count `0`; max errors all `0.0`:
    - All closed-loop metrics independently reconstructed (including all 10 uniform-random replicates from raw inputs): `0.0`; float64 tolerance `1e-10`.
    - Full trajectories for all deployable/action-selecting arms per K/rotation/seed (verification participant = lowest participant_num in evaluation group): trajectory logits max diff vs private `0.0`, actions exact; 14 arms × 24 combos.
    - Deterministic sampled candidate blocks (`PCG64(SeedSequence([62027,6100,rotation,seed,K]))`, 32 per K/rotation/seed; 768 blocks total) and OOF target regeneration for 6 OOF arms (4,608 arm-block target checks) max abs error `0.0`; fold isolation/OOF shapes/aux parameters verified.
    - Future-inertial feature invariance max diff `0.0`; unacquired-visual corruption invariance max diff `0.0`; exact sparse authorized fetch indices/budget/masking verified; runtime sanitized bundles contained only final deployment fields and reproduced trajectories; static AST checks verified `LegalDecisionFeatures` legal fields, `DeployableBlockDecider` attributes, and `PolicyPredictor` only reads/stores allowed deployment keys.
  - Historical checker failure preserved in `CMJ_PBN6E_FAILURE_RECORD.json` (first independent entropy checker mutated hidden state during candidate probe; fixed and rerun, debug job confirmed `0.0` logit diff / 0 action mismatches; no tolerance relaxation).
  - Final public results/screens: `acmmm/paper_b/PB_N6A_PB_N6E_RESULTS.json`.

## Prespecified primary method C2 at K10 — descriptive paired contrasts (overall17, independent metrics)

Paired participant deltas (participant means across seeds first; 10,000 paired bootstrap draws, PCG64 seed 62027 fresh per comparison; descriptive only; shared-training dependence across rotations acknowledged):

| Contrast (Macro-F1) | Mean delta | 95% percentile CI | Positive participants | Median delta |
|---|---|---|---|---|
| C2 − optimized_periodic | +0.00300 | [-0.0014, +0.0079] | 9/17 | +0.0003 |
| C2 − entropy_heuristic | -0.00120 | [-0.0069, +0.0047] | 8/17 | -0.0009 |
| C2 − signal_change_heuristic | +0.00284 | [-0.0029, +0.0078] | 11/17 | +0.0050 |
| C2 − PB_N4_B_ridge | -0.00099 | [-0.0058, +0.0038] | 8/17 | -0.0010 |
| C2 − PB_N4_C_mlp | +0.00453 | [+0.0006, +0.0085] | 12/17 | +0.0033 |
| C2 − C1 | +0.00194 | [-0.0022, +0.0056] | 11/17 | +0.0047 |
| C2 − C2_E1_only | +0.00322 | [+0.0001, +0.0064] | 10/17 | +0.0024 |
| C2 − C2_shuffled | +0.00109 | [-0.0032, +0.0060] | 7/17 | -0.0016 |
| C2 − myopic_ridge | +0.00461 | [+0.0003, +0.0088] | 12/17 | +0.0033 |

Mean CE deltas (C2 − comparator, K10 overall17): periodic `-0.0166`, entropy `-0.0162`, signal `-0.0021`, PB-N4 B `-0.0091`, PB-N4 C `-0.0107`, C1 `-0.0156`, C2_E1_only `-0.0056`, C2_shuffled `-0.0101`, myopic `-0.0123`. All rotation-level and K5 secondary contrasts, all arms, diagnostics and anonymous sorted deltas in `PB_N6A_PB_N6E_RESULTS.json`.

## Descriptive researcher screens (tabulated only; no research decision)

| Screen | Observed value | Criterion | Passed |
|---|---|---|---|
| K10 C2−periodic ≥0.010 absolute Macro-F1 | +0.00300 | ≥0.010 | False |
| C2 greater than both entropy and signal change (K10) | entropy −0.00120; signal +0.00284 | >0 both | False |
| K10 C2−C2_E1_only ≥0.005 | +0.00322 | ≥0.005 | False |
| K10 C2 greater than C2_shuffled | +0.00109 | >0 | True |
| K10 ≥12/17 participants positive C2 vs periodic | 9/17 | ≥12 | False |
| K5 C2−periodic ≥ −0.005 | −0.005075 | ≥−0.005 | False |
| Positive primary E2−E1 held-out realized CE gain (K10) | −0.001130 (K5 −0.000676) | >0 | False |

These are descriptive screens only; the campaign makes no research decision, recommendation, or confirmatory significance claim.

## Resource accounting (all attempts incl. failed/cancelled/retried)

- GPU A6000: **1.3753 GPU-hours** allocated (cap 16.0); max concurrent A6000 GPUs **2** (cap 2).
- CPU: **5.5241 core-hours** Slurm allocated + local estimated (cap 100.0).
- New private storage: **1,958,456,650 bytes (~1.96 GB)** (cap 15 GB).
- Temporary reference source: **46,200 bytes** transient HTTPS inspection (cap 50 MB; no stored reference files).
- Dataset/checkpoint acquisition: **0 bytes**.
- Public additions: **< 3 MB** (cap 30 MB; finalized in `CMJ_PBN6_RESOURCE_ACCOUNTING.json`).
- Slurm job attempts total 50, including 7 failed/retried attempts; all counted. Full ledger/manifest under `acmmm/paper_b/pbn6/`.

## Provenance limits and prohibited claims

- Preserve upstream flags: I3D internal receptive field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability used.
- No physical sensing, energy-saving, strict end-to-end causality, independent-test, confirmatory significance, competitor-equivalence or publication-success claims.
- Development-only shared-training dependence across rotations acknowledged.
- All private payloads/labels/logits/actions/weights/OOF targets/receipts stored only under authorized private root `/panfs/.../acmmm-data/paper-b/pbn6/`; public repo contains aggregates/code/receipts without participant IDs, private records, embeddings, weights or logits.
- PB-N1–PB-N5F frozen artifacts/results/failure evidence preserved unchanged.
- **STOP after PB-N6E** per authorization; no PB-N7, multiple-read extensions, external data or subsequent tasks.

## Final deliverables

- Consolidated report: `acmmm/paper_b/PB_N6A_PB_N6E_CONSOLIDATED_FINAL_REPORT.md`
- Machine-readable results: `acmmm/paper_b/PB_N6A_PB_N6E_RESULTS.json`
- Final verification receipt: `acmmm/paper_b/CMJ_PBN6_FINAL_VERIFICATION_RECEIPT.json`
- Final resource accounting: `acmmm/paper_b/CMJ_PBN6_RESOURCE_ACCOUNTING.json`
- Final checklist: `acmmm/paper_b/pbn6/CMJ_PBN6_CHECKLIST.json`
- Stage reports, results, receipts and code under `acmmm/paper_b/pbn6a/` through `pbn6e/`; startup/source-correspondence/job-manifest/resource-ledger/execution-state under `acmmm/paper_b/pbn6/`.
