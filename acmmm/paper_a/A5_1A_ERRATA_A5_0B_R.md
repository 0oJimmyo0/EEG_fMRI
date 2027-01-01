# Additive Errata — A5-0B-R (Preserving Historical Outputs Unchanged)

This addendum records scope and precision clarifications for A5-0B-R (`8976f9dcdd8b2faa469f1b5b5d128d707949efc3`) without modifying any historical A5-0B-R file:

1. **Grid counts:** `15 / 16` fitting cells (`PB=0`) were `CONSTRUCTIVE_LB_FEASIBLE` (`R=32, N=1024` was `UNRESOLVED_SEARCH_FAILED`). For simultaneous `PB=128` probes, `11 / 12` **attempted** cells (`N in [256, 512, 1024]`) were feasible (`N=128` probes were **not tested** in A5-0B-R).
2. **`UI` probe definition:** Historical A5-0B-R `unseen_image` (`UI`) probes enforced seen **predicate** (`p_key`) and unseen images, **not** seen **composition** (`c_key`). A5-1A enforces seen compositions common to every fit arm (`K2`) for `UI`.
3. **Marginal vs joint grids:** Historical A5-0B-R `varying_comps_fixed_r8` and `varying_insts_fixed_c16` tables reported **marginal** per-predicate/per-composition availability counts rather than globally image-disjoint joint witnesses. A5-1A constructs actual globally image-disjoint joint witnesses for the full `(R, K, N)` factorial and common `(UI, UC, WP)` probes.
