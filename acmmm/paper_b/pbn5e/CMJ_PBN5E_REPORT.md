# PB-N5E — Variable-Density Allocation Opportunity Diagnostics

**Status:** `VERIFIED`

**Scope:** K={5,10}; superblock variable-density diagnostic targets; restricted 4-pair and flexible 6-pair families with reference pair `(r,K+r)` and `q=(r+floor(K/2)) mod K`; reference-history and closed-loop diagnostic oracles; transition/allocation direction statistics; 10% PCG64(2041) all-pair sensitivity across 4 rotations × 17 participants × seeds 2027–2029.

## Verification

- Oracle production completed for all 12 rotation/seed jobs and both K (`oracle_rotation{k}_seed{s}.json` private receipts).
- Independent no-production-import replay (`verify_pbn5e.py`) recomputed all 70 arm-summary rows, 30 paired comparisons with shared PCG64(2041) 10,000-draw participant bootstrap, pair enumeration, 10% sensitivity spans and public privacy: **5/5 checks VERIFIED**. Unit tests inherited from PB-N5D passed `3/3`.
- An initial verifier version rejected the allowed field `raw_participant_deltas_anonymous_sorted` via an overly broad substring check; the privacy predicate was corrected to allow only bounded aggregate fields plus anonymous sorted numeric deltas and reject participant IDs. Results were unchanged. Also fixed a TypeError when the verifier passed with zero failed checks. The final verifier is VERIFIED.

## Key factual results (descriptive; no confirmatory significance claim)

- Overall-17 flexible-minus-restricted diagnostic oracle CE-gain uplift: K=5 `+0.0322` (`[0.0250,0.0399]`, 17/17 positive), K=10 `+0.0279` (`[0.0225,0.0342]`, 17/17 positive). Closed-loop diagnostic Macro-F1 differences were positive in 16/17 participants for K=5 (`+0.0112`) and K=10 (`+0.0075`), with CE lower in all 17 for both (`-0.0461`, `-0.0351`).
- Flexible oracle selected unequal-density pairs in `0.378–0.406` of superblocks (K=5) and `0.379–0.402` (K=10) across rotations. Transition-region residual CE was higher than stable-region residual CE for both families; flexible slightly exceeded restricted in both strata (all rotations/K descriptive).
- 10% all-pair sensitivity used `n_sampled = ceil(0.1 * n_superblocks_total)` with pair-universe sizes 45 (K=5) and 190 (K=10); sampled flexible gain coverage exceeded restricted in every reported rotation/K block.

## Artifacts

`run_pbn5e.py`, `aggregate_pbn5e.py`, `verify_pbn5e.py`, `CMJ_PBN5E_RESULTS.json`, `CMJ_PBN5E_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN5E_VERIFICATION_RECEIPT.json`, this report. Private receipts/logs at authorized `paper-b/pbn5e/`.
