# Proposed Frozen Scientific Analysis Contract for ICME-R13B (REQUIRES SEPARATE AUTHORIZATION)

**Status:** `PROPOSED_NOT_AUTHORIZED` — Do **NOT** execute without explicit separate researcher authorization.

## 1. Four-Dataset Study Scope (Reported Separately; No Pooling)
1. **NeuroBOLT** (historical discovery, completed; reference context only).
2. **`ds007216`** (R10 ExperienceSampling external replication, completed; reference context only).
3. **`ds003768` Resting Run-2 (`SSP2+ICA`):** Primary `B270` (`train=10, eval=12`, `10` LOO universes, `N3/N6/N9`); sensitivity `B180` (same `10/12` roles); optional secondary coverage check `B360` (`train=7, eval=10` inside locked primary roles).
4. **`ds002725` ClassicalMusic (exploratory shared-stimulus):** Primary `B360` (`train=6, eval=5`, all `20` `N3` subsets + `2` deduplicated disjoint `N6` canonical blocks; `N9` infeasible; `p_min=0.0625`); sensitivity `B180` (same `6/5` roles).

## 2. Predeclared Primary & Secondary Contrasts
- **Independent unit:** Evaluation participant (`ds003768`: `n=12`; `ds002725`: `n=5`, exploratory only). Universes, draws, subsets, temporal blocks, frames, ROIs, and random seeds never inflate `n`.
- **Primary (`ds003768` `B270`, Arm A):** `I_F1_vs_C1` = `(NMSE(N3) - NMSE(N9))_F1 - (NMSE(N3) - NMSE(N9))_C1` on common-reference variance (`ddof=0` over universe training-core participants).
- **Key secondary (Holm-Bonferroni across 6):** `C2_vs_C1`, `F2_vs_C1`, `F1_vs_C2`, `F2_vs_C2`, `J_F1_G` (`F1 - mean(R1)`), `J_F2_G` (`F2 - mean(R2)`).
- **Mandatory readout/null comparisons:** Arms `A`, `H`, `C` (`rho=0.01`), fixed normalized Ridge `100.0`, zero null, training-mean null, and exact prediction-energy/alignment decomposition (`bias² + scale + corr = MSE`).
- **Mandatory controls:** Cyclic within-support temporal shifts (`30, 60` frames), participant-mismatch derangements; plus for `ds002725`, stimulus-locked vs shifted, cross-participant alignment, and leave-one-segment/trial sensitivity.
- **R12G diagnostic:** Bind `R12GDiagnosticInterface` **only** if/when R12G is independently finalized, verified, and explicitly authorized.

## 3. Pre-Outcome Gate
Any authorized R13B run must commit and push its exact frozen script/config/manifest hashes **before** reading any evaluation `difumo64_targets_resid_private.npy` array.
