# A3-8E Mathematical Audit — 2×2 Additive/Interaction Scores, Calibration, and Utility

**Status:** `A3_8E_MATH_VERIFIED`  
**Receipt:** `receipts/A3_8E_MATH_VERIFICATION_RECEIPT.json`  
**Independent verify:** `A3_8E_VERIFY_VERIFIED` (see `A3_8E_VERIFY_RECEIPT.json`).

## 1. Setup and decomposition

Let `S=[[s00,s01],[s10,s11]]` with rows modalities/items 1 (`i=0,1`) and columns items 2 (`j=0,1`). For the A3-8D CREMA-D mismatch-logit orientation:

- `s00=(V1,A1)` congruent `y=0`, `s01=(V1,A2)` ironic `y=1`, `s10=(V2,A1)` ironic `y=1`, `s11=(V2,A2)` congruent `y=0`.
- Interaction contrast `C = s01 + s10 - s00 - s11 = sum(off-diagonal) - sum(diagonal)` (positive favors mismatches/irony).

Every 2×2 matrix has the exact sum-to-zero decomposition

`s_ij = μ + r_i + c_j + D_ij`, with `r_i = rowmean_i - μ`, `c_j = colmean_j - μ`, `μ = grand mean`.

Because there is one degree of freedom beyond additive row+column effects, the interaction residual is forced to be rank-pattern

`D = (C/4) * [[-1, +1], [+1, -1]]`, so `D00=D11=-C/4`, `D01=D10=+C/4`, and `C = 4 D01 = -4 D00`.

This is the standard two-way ANOVA interaction-recovery operation (sum-to-zero contrasts); recent LLM-judge calibration work (arXiv:`2608.22432v2`) explicitly uses double-centering to recover the interaction term. Double centering removes any additive row/column bias (`D(S + r_i + c_j) = D(S)`), leaves `C` invariant, and has zero row/column means.

## 2. Strict ranking and Winoground Group score

**Strict mismatch-top ranking (A3-8D):** `min(s01,s10) > max(s00,s11)`.

- It implies `C = (s01-s00)+(s10-s11) > 0`. Conversely `C>0` is not sufficient because row/column nuisance biases can overturn one or more comparisons.
- Exact nuisance characterization: strict mismatch-top ranking holds **iff**
  `C > 0` and `|r1-r0| < C/2` and `|c1-c0| < C/2`.
  Derivation: the four required inequalities are `s01-s00 = (c1-c0)+C/2 > 0`, `s10-s11 = (c0-c1)+C/2 > 0`, `s10-s00 = (r1-r0)+C/2 > 0`, `s01-s11 = (r0-r1)+C/2 > 0`.
- **Winoground group score** (paper Sec. 3.2 Eqs. 1–3): for scores where larger means a correct image–caption match, group = `1` iff both text and image scores pass, i.e. `min(s00,s11) > max(s01,s10)` (strict diagonal top). Substituting `-s` gives `min(s01,s10)>max(s00,s11)`: **A3-8D strict ranking equals Winoground group score on negated scores exactly**, with the same four strict inequalities. For match-oriented scores, group score = strict diagonal ranking; for mismatch logits, strict ranking is the group event with reversed orientation.
- **Additive row/column biases:** `C` and `D` are invariant, but strict ranking/group score can flip when nuisance differences exceed `C/2`. Example `S=[[0,0.1],[0.4,0.2]]` has `C=.3>0`, `r1-r0=.25>.15`, so strict mismatch ranking is `false`, whereas `D=[[-.075,.075],[.075,-.075]]` has strict ranking `true`; double-centering restores the pure interaction sign. Conversely row shift `[[0,1],[1,0]] → [[0,1],[-.5,-1.5]]` destroys strict ranking while `C=2` and `D` are unchanged. **Winoground group score is not invariant to additive row/column biases**; double centering is the diagnostic that isolates interaction from them.

## 3. Binary NLL utility identity

For mismatch labels `y=[0,1,1,0]` and logits `s`, binary NLL is `NLL = mean(log(1+e^s) - y s)`. Using `log(1+e^s)=s/2+ln2+logcosh(s/2)` and `log(1+e^-s)=-s/2+ln2+logcosh(s/2)`:

> **NLL = ln2 − C/8 + M**, with interaction benefit `B=C/8` and magnitude penalty `M = mean(logcosh(s/2))`.  
> **U = ln2 − NLL = B − M = C/8 − mean(logcosh(s/2)).**

Verified over 2,000 random 2×2 matrices and fixtures: max identity error `4.44e-16`; `C/4` double-centering pattern error `8.88e-16`; comparison against the existing A3-8D implementation (`a3_8d_analyze.metrics_per_speaker`) on synthetic fixtures had max error `0.0`.

### Implications and bounds (all proved and tested)

1. **Additive logits `s_ij=u_i+v_j`:** `C=0`, `D=0`, `M>=0`, hence `NLL>=ln2`, `U=-M<=0`; neither strict ranking nor Winoground group can hold (`C=0` contradicts both strict orientations). Numerically 2,000 random additive cases: `max|C|≤1.8e-15`, min NLL `0.696468>ln2`, max U `-0.00332`, strict/group always false.
2. **U>0 implies C>0**, because `C/8 > M >= 0`. But **C>0 does not imply U>0** or strict ranking.
3. **Strict ranking does not imply U>0:** `S=[[0,200],[200,100]]` has strict mismatch ranking, `C=300`, but `M=61.98`, `B=37.5`, `U=-24.48` (large absolute logits/intercept make calibration penalty dominate).
4. **U>0 does not imply strict ranking:** `S=[[0,0.1],[0.4,0.2]]` has `C=.3`, `M=.00653`, `U=+.03097`, but nuisance `r1-r0=.25>.15` breaks strict ranking. Double centering gives `D=[[-.075,.075],[.075,-.075]]` with strict ranking true and `U(D)≈+.0368`, showing nuisance vs interaction separation.
5. **Intercept `s+b`:** preserves `C`, `D`, and all rankings/strict/group events, but changes `M` and `NLL`/`U` (e.g., `S=[[0,200],[200,0]]` has `U=.3466`, adding `+100` gives `U=-49.31` while strict ranking remains true). Thus a retrieval similarity threshold/offset cannot be treated as a calibrated probability.
6. **Positive scaling/temperature `s→λs` (`λ=1/T`):** preserves rankings/strict/group and C sign, scales C linearly, but changes `M` nonlinearly and generally changes U/NLL (e.g., `S=[[0,1],[1,0]]`: `U=.18994`; λ=.5 gives `U=.10954`). Temperature changes NLL utility without changing ranking; ranking invariance under positive monotone transforms does not imply utility invariance.
7. **Nonlinear monotone transform:** preserves all pairwise rankings/Group score but can change C sign; e.g., `S=[[-2,0],[0,1]]` has `C=+1` and `exp(S)` has `C=-.8536`, while group/strict outcomes remain unchanged (both group false). Thus C is meaningful only under an assumed linear/logit score scale, not arbitrary monotone score rescaling.
8. **Retrieval similarities vs calibrated binary logits:** Winoground/EqBen model score files are retrieval similarities/energies, not binary logistic logits. Group score/strict ranking is ordinal and scale-free (except row/column bias sensitivity); `C` is a linear contrast that requires a linear score scale; `NLL` and `U` require logits/probabilities calibrated on data disjoint from evaluation. No calibration can be fitted on the same 400 Winoground examples without leakage; external score validation must either restrict to ordinal/group/additive claims or use an explicitly separated, predeclared calibration protocol with leakage controls.

## 4. Synthetic counterexample table (exact values)

| Fixture `S` | `C` | `B` | `M` | `U` | Strict mismatch | Strict diagonal/Group | Note |
|---|---:|---:|---:|---:|---|---|---|
| `[[0,0.1],[0.4,0.2]]` | .300 | .0375 | .00653 | +.03097 | false | false | `C>0,U>0`, nuisance flips strict; double-centered D strict=true |
| `[[0,100],[100,0]]` | 200 | 25.0 | 24.653 | +.34657 | true | false | strict mismatch + C>0 + U>0 |
| `[[0,200],[200,100]]` | 300 | 37.5 | 61.980 | −24.480 | true | false | strict mismatch but U<0 |
| `[[0,1],[1,0]]` | 2 | .25 | .06006 | +.18994 | true | false | scale λ=.5: C=1,U=.10954, strict unchanged |
| `[[-2,0],[0,1]]` vs `exp(S)` | +1 vs −.8536 | — | — | −.0135 vs −.3498 | false / false | false / false | monotone transform flips C, not ranking |

All checks passed in `A3_8E_MATH_VERIFIED` (8/8) and independent `A3_8E_VERIFY_VERIFIED` (8/8, 9 tampers rejected).
