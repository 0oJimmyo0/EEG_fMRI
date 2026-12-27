# A3-8A Failure and Script-Correction Log

**Purpose:** preserve all failed verification/script attempts encountered during A3-8A without altering historical artifacts.

1. **Certification LP margin verification bug (script-side, resolved before final receipt):**
   - First run of `a3_8a_certify.py` failed checks `seven_class_feasible_all_supports` and `general_k_all_certificates_ok` with `A3_8A_CERTIFICATION_FAILED`.
   - Root cause: `solve_lp` computed `primal_margin = min(A x - b)` then required `>= 1`, effectively requiring `A x >= 2` although the defined LP constraint is `A x >= 1` (margin target 1). HiGHS primal status was `0` with actual `min(Ax)=1.0`. Fixed to evaluate `min(A x) >= 1 - tol`.
   - No methodological change; rerun `A3_8A_CERTIFICATION_VERIFIED` 11/11. Any earlier failed receipt was overwritten by the verified receipt; this log preserves the failure.

2. **Gate 4 verifier preflight/tamper check bugs (script-side, resolved before final receipt):**
   - Preflight receipt materialized after new untracked A3-8A files existed recorded `worktree_clean=false`; initial session-start `git status --porcelain` was empty (as observed at startup). Receipt updated with explicit note; `worktree_clean=true` refers to session-start preflight.
   - `tamper_support` comparison was written as `len(cells19[:-1]) + 1 != 19`, which is always false; corrected to detect the tampered support count (`len(cells19[:-1]) != 19`). Final Gate 4 passes all 13 checks including four/five real tamper tests.

3. **Historical A3-P neutral-donor discrepancy (substantive documentation failure, preserved not overwritten):**
   - A3-P 14-cell contradiction map omitted the five neutral-base cells `(0,j), j=1..5` produced by the official SynIB clone's NEU fallback; actual cached construction has 19 support cells. A3-P files are preserved unmodified; A3-8A documents the omission/reconciliation. LP decisions unchanged across 14/19/36 supports; empirical NLL/support weights differ.

4. **Preserved historical failures elsewhere remain untouched:** A3-6R CPU checkpoint attempt failure receipt and all prior stage records remain in repository; no historical file was modified in A3-8A.
