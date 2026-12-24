# A2-S7C-R Versioned D4 Correction Erratum (D4 v2)

**Status:** `A2S7CR_D4_CORRECTED_V2`  
**Supersedes for D4-dependent scientific reporting:** historical A2-S6B/A2-S7C D4 selections, D4 refits, D4 case logits, and A2-S7A D4 references. Historical files and receipts are preserved unchanged.  
**Starting HEAD:** `8ffbab8f3a33915e1b3c80608d1529d0f79ec818`  
**Freeze commit:** `42e644cbfd0d1b9f7134f92a35830a767e0dedf2`  
**Correction version:** `a2s7cr_d4_v2`

## 1. Definitive defects corrected

1. **D4 inner-fold teacher coordinate mismatch (IMPLEMENTATION_DEFECT, verified 480/480 A2-S6B and 840/840 A2-S7C cases):** historical D4 inner selection/training evaluated frozen outer teachers on independently refitted inner-fold PCA coordinates instead of the outer teacher coordinate system. Historical replay reproduced stored D4 selection metadata exactly (0.0 MSE difference) under the inner-frame rule; corrected targets use outer-fold preprocessing applied to the same raw inner observations/pairs.
2. **CoMM inner validation modality-2 basis (IMPLEMENTATION_DEFECT, verified):** historical A2-S7C `load_comm_seed_data` used the modality-1 PCA transform for modality-2 inner-validation features. Corrected CoMM D4 student validation uses the inner-fold modality-2 PCA basis. Historical supervised CoMM teacher selection/outputs cannot be corrected without new supervised training (prohibited by scope) and remain flagged as affected in the scientific report.

## 2. What was recomputed and preserved

- Recomputed D4 inner selection and outer refits for all 480 A2-S6B cases (4 tasks × 2 dims × 5 folds × 4 architectures × 3 init seeds) and all 840 A2-S7C cases (40 instances × 7 architectures × 3 init seeds).
- Unchanged: frozen teachers (weights/logits), historical grids, splits, budgets, initialization seeds, early stopping rules, label-free MSE objective, estimands, multiplicity families. All corrected D4 refits ran deterministically on CPU.
- `FULL`, `D1`, `D2`, `D3` arrays and supervised teacher outputs are **bitwise identical** in all 480/480 A2-S6B and 840/840 A2-S7C corrected cases; `coef_D3` unchanged. Historical public and private artifacts SHA-256 verified preserved.

## 3. Quantitative historical-versus-corrected changes

| Part | Cases | Any lr/wd/epochs change | Epochs changed | Mean inner-val MSE hist → corr | Max abs D4 logit change | Cases with D4 logit change | FULL/D1/D2/D3 unchanged |
|---|---:|---:|---:|---|---:|---:|---:|
| A2-S6B | 480 | 436 | 378 | 1.2720 → 0.8531 | 9.581 | 475/480 | 480/480 |
| A2-S7C | 840 | 555 | 538 | 0.7664 → 0.8354 | 16.448 | 812/840 | 840/840 |

- A2-S6B D4 gap-contrast decisions:
  - d=32: historical D1 reductions 7, D3 reductions 1, D3 increases 1 → corrected D1 reductions 8, D3 reductions 3, D3 increases 0.
  - d=8: historical D1 reductions 5, D3 reductions 3 → corrected D1 reductions 4, D3 reductions 3 (no increases).
  - Primary D4 L/U support and practical-both classifications unchanged (0 support changes); all 24 D4 contrast row numeric means changed per dim.
- A2-S7C primary global counts were **numerically unchanged** after correction: 12/96 strict simultaneous reliance–utility disagreement, 12/96 practical-both, 0 opposite-direction, 47/96 practical positive G, 0 negative; D4 contrasts 7 gap reductions / 3 increases / 62 inconclusive. All 24 D4 primary cells changed numerically; 0 classification changes; 0 D4-contrast classification changes; all 72 D4 contrast delta means changed; D4 metrics/KL terms changed as listed in `A2S7CR_HISTORICAL_VS_CORRECTED_RECEIPT.json` and `A2S7CR_HISTORICAL_VS_CORRECTED_TABLES.md`.
- A2-S7A mechanism recomputed with corrected A2-S6B D4 cases: **24/24 checks passed**; 152 D4-related rows changed numerically; non-D4 rows and A2-S6A outputs unchanged with maximum numeric difference 0.0. Corrected A2-S7A receipt: `A2S7CR_CORRECTED_A2S7A_MECHANISM_RESULTS_RECEIPT.json` SHA-256 `37c282a833302f635ce1ab78ca0d169e154c592dcada31e52701bab85d1b6232`.

## 4. Interpretive erratum

- Historical statements about D4 nonlinear ADD projection values, selected D4 hyperparameters/epochs, D4 reconstruction metrics, D4 KL terms and A2-S7A D4 contrasts should cite corrected v2 values; historical values remain archived as the pre-audit record.
- The principal A2-S7C qualitative conclusions and aggregate primary-cell/D4-contrast classifications are unchanged by the verified D4 coordinate correction, but the A2-S6B D4 nonlinear-gap contrast counts are revised as above.
- The CoMM supervised selection defect (D2) is **not** corrected by this D4 erratum; all CoMM supervised teacher and teacher-quality-strata results retain that unresolved implementation defect caveat.
