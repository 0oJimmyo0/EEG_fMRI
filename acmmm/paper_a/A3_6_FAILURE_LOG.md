# A3-6 Failure / Correction Log (Preserved)

**Status:** all failures below were detected, root-caused, corrected, and re-verified before final reporting. No failed intermediate numerical result is used in any final claim; historical frozen artifacts are preserved unmodified.

1. **Additive excess NLL loss/gradient scale mismatch (Gate 3 enumeration).**
   - *Symptom:* first orbit-table run reported historical Task B `A_add = 2.7725887` nats instead of `0.3080654` (and `2.7725887 = 9 × 0.3080654`).
   - *Root cause:* active-support cross-entropy summed 9 cell losses without dividing by 9 while gradient used `1/9` per cell; optimizer converged against an inconsistent objective.
   - *Fix:* objective normalized by `/9`; Task B revalidated to `0.308065413582` matching A3-1/BROJA and max-entropy cross-check. Final additive NLL max independent reconstruction error `4.41e-12`.
   - *Preservation:* first run's receipt/table were superseded (not committed); this log and final Gate 4 receipt preserve the failure.

2. **BROJA Frank-Wolfe residual gap above frozen tolerance (Gate 3 enumeration).**
   - *Symptom:* Frank-Wolfe + HiGHS reached duality gap up to `6.61e-4` on several 3-label/binary-support orbits after 1,200 iterations (worst orbit 55 S error `~3.3e-4` vs refined solve).
   - *Root cause:* boundary/tie degeneracy and `1e-12` gradient clipping slowed Frank-Wolfe; gap criterion was not an objective-accuracy guarantee.
   - *Fix:* replaced production BROJA solver with reduced-support SLSQP on the exact BROJA coupling polytope; Task B matched A3-1 `S=0.520236803014`; all 84 orbits satisfied marginal equality residual `<=3.55e-15`, PID sum error `<=2.22e-16`; Gate 4 independently reconstructed all 84 synergies with max error `0.0`.
   - *Preservation:* Frank-Wolfe attempt recorded here; superseded results not committed.

3. **Balanced-layer protocol wording inconsistency (Gate 3 vs historical A3-1).**
   - *Symptom:* frozen protocol text defined balanced layer with `multimodal_dependent` (giving `9` orbits/`1668`) while naming A3-1's `10` orbits/`1680`.
   - *Fix:* versioned erratum [A3_6_PROTOCOL_ERRATUM.md](A3_6_PROTOCOL_ERRATUM.md); both layers reported; primary universe unchanged. Gate 4 verified both counts.

4. **Weighted-summary bug caught by Gate 4 (`qsummary`).**
   - *Symptom:* Gate 4 additive-gap distribution check failed: production weighted mean `0.2133106` vs recomputed `0.2122528`.
   - *Root cause:* `qsummary` sorted weights and values for quantiles but multiplied sorted weights by unsorted values for mean/variance/histograms.
   - *Fix:* mean/variance/histograms use unsorted aligned `(weights, vals)`; Gate 3 enumeration re-run; Gate 4 then reconstructed mean/quantiles exactly (distribution check passed). Quantiles had always been correct.

5. **Gate 4 verifier implementation bugs (during independent verification development).**
   - Tuple-vs-JSON-list match-key comparison false mismatch (fixed to JSON-normalize).
   - A/B fixture lookup used orbit ID where representative code was required (fixed to independent canonical code lookup).
   - Verifier additive solver repeated the `/n_cells` loss scaling bug (fixed; max reconstruction error then `4.41e-12`).
   - `all(...)` applied to a boolean distribution check (fixed).
   - All final checks pass; these development failures are preserved in this log and were not hidden by weakening checks.

6. **Gate 3 message-scale / BLAS threading note.**
   - SLSQP/max-entropy runs used multi-threaded BLAS (`~3.9x` CPU/wall); actual CPU accounting remains far under cap. No methodological change.
