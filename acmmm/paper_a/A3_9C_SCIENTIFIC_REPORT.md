# A3-9C Controlled Interaction Learning Report
**Date:** 2026-12-27  
**Branch / starting HEAD:** `codex/acmmm-audit` / `f2085795174eaa73f0d0c1689a4476170a3fef9e`  
**Frozen protocol SHA-256:** `b22506d64cdf36509d8100c26e42c9cb7f40480736669ba7f1409436d1b9f364` (committed before training at `b274f787...`)  
**Status:** `A3_9C_ANALYSIS_VERIFIED` + `A3_9C_VERIFY_VERIFIED` (13/13 checks; 5/5 exact training replays 0.0; 12/12 tamper rejects)

## 1. Setup and frozen protocol
- Primary design `unrestricted_intensity_slot_sentence`; sensitivity `xx_slot_sentence`; exact A3-9B-R manifests, q grid `[0,.10,.25,.50,.75,.90,1]`, nested seed assignments and fixed fully crossed nontraining roles verified before training (preflight `A3_9C_PREFLIGHT_VERIFIED`).
- 150 CPU-only runs: 140 main (2 designs × 2 arms ADD2/FUSE2 × 7 q × 5 seeds; E target, 100 epochs with epoch-20 fixed state and secondary historical selection/calibration) + 10 speaker positive control (FUSE2 predicting S at q=.5, both designs ×5 seeds, 20 epochs). A3-8B ArmModel reused; source_train-only standardization; paired initialization/minibatches across q within design; AdamW lr=.001, batch256, wd1e-4; no GPU/ downloads/installs/sealed.

## 2. Fixed-budget q-response summary (full tables in `A3_9C_Q_RESPONSE_TABLES.md`)
- ADD2 is additive/null everywhere: primary UE ~ -0.001, AUROC ~.50, DE=DS=DES≈0 (max 8.5e-9), secondary near chance; additive ceiling passed.
- FUSE2 at epoch 20 is severely overfit/overconfident: primary UE from -0.975 (q0) to -0.863 (q1), AUROC_E ~.644–.650, accuracy ~.602–.609; sensitivity UE -0.619 to -0.653; FUSE2 fixed-budget raw utility is **negative**, not positive. Agreement/conflict and state tables show large positive DE_raw (~2.22 primary,1.84 sensitivity) and negative DS_raw (~-0.19..-0.36) with huge magnitude penalty; raw state-mean identity is exact at /4 convention (see controls/discrepancies).
- Secondary (historical selection/calibration, clearly separate) selects epoch 2 for FUSE2 across all q/designs (primary raw UE .0226–.0246, calibrated UE .0267–.0283, AUROC_E ~.648); ADD2 selects late epochs with tiny logits and saturated temperature T≈20.0855. Selection/calibration do not rescue fixed-budget results; secondary only descriptive.

## 3. Primary fixed-budget FUSE2 contrasts (primary design; Holm-3)
| H | Full effect | Jackknife SE | t(df13) | raw one-sided p | Holm p | Reject 0.05 | LOO range | Seed range |
|---|---:|---:|---:|---:|---:|---|---:|---|
| H1 | 0.00357 | 0.13001 | 0.027 | 0.4893 | 0.9785 | False | [-0.0578,0.0665] | [-0.1085,0.0547] |
| H2 | 0.00758 | 0.01309 | 0.579 | 0.2862 | 0.8587 | False | [0.0007,0.0152] | [-0.0269,0.0447] |
| H3 | -0.91121 | 0.10359 | -8.797 | 1.0000 | 1.0000 | False | [-0.9514,-0.8431] | [-0.9635,-0.8355] |

All three primary hypotheses are **not supported** after Holm-3; H3 is strongly negative (opposite direction). Per-seed and per-block effects are in `A3_9C_PRIMARY_CONTRASTS_TABLE.md`/CSV and receipt; sensitivity descriptive contrasts likewise non-significant.

## 4. Controls and discrepancies
- ADD2 additive checks pass (UE≤0; DE=DS=DES=0 within 1e-4; actual max |contrast| 8.5e-9).
- **Speaker positive control fails:** FUSE2 predicting S has negative dev U_S (-0.0917 primary / -0.0836 sensitivity), near-chance AUROC_S (.5125/.5183) and accuracy (.512) — no positive-control evidence of speaker-mismatch learnability under the fixed budget.
- **Identity specification discrepancy:** with raw-logit state means, exact identity is `UE-US=(DE_raw-DS_raw)/4` (max residual 5.6e-16); the requested `/2` fails by factor 2 (max residual .665), while half-scaled state means satisfy `/2` (residual 5.6e-16). Both documented pre-outcome and verified.
- Parallel receipt race observed in one process log (149 vs final150) resolved in final verified receipt; no artifact lost. Small G=14 and dyadic block dependence; no iid row/block/seed inference; no post-hoc tuning; cached features historically exposed.

## 5. Verification and resources
- Independent verifier `a3_9c_verify.py` (zero imports from training/analysis/report modules) passed **13/13 checks**, reconstructed all primary/secondary metrics and contrasts from saved logits, verified identities/ADD2/controls/Holm decisions, replayed **5 representative runs exactly (state/logit/history max abs diff 0.0)**, verified all saved artifact hashes/role isolation, and rejected **12/12 tamper mutations**. See `A3_9C_INDEPENDENT_VERIFICATION_REPORT.md` and `receipts/A3_9C_VERIFY_RECEIPT.json`.
- CPU-only; GPU 0; no downloads/installs/sealed access. Private logits/checkpoints/histories/manifests under `private:paper_a-a3_9c/*`; public artifacts `A3_9C_FROZEN_PROTOCOL.json`, `A3_9C_PREFLIGHT_REPORT.md`, `A3_9C_SCIENTIFIC_REPORT.md`, `A3_9C_Q_RESPONSE_TABLES.md/.csv`, `A3_9C_PRIMARY_CONTRASTS_TABLE.md`, `A3_9C_PRIMARY_BLOCK_CONTRASTS.csv`, `A3_9C_CONTROLS_AND_DISCREPANCIES.md`, `A3_9C_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9C_FAILURE_LOG.md`, `a3_9c_*.py`, `receipts/A3_9C_*.json`. Resources: see `receipts/A3_9C_RESOURCE_ACCOUNTING_RECEIPT.json` (CPU ≤0.4/12 core-h conservative; GPU 0).

**STOP after A3-9C.**
