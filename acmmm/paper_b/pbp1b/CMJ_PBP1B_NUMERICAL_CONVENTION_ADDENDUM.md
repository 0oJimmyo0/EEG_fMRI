# PB-P1B Pre-Scoring Numerical Convention Addendum

Generated before full-grid scoring; this addendum does not modify the frozen protocol (`CMJ_PBP1B_PROTOCOL_FROZEN.json`, SHA-256 `dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf`). It fixes deterministic conventions for aggregation, paired bootstrap intervals, JSON/CSV serialization, and replay comparison of iterative controls, as allowed by the frozen protocol's "numerical conventions" and "documented iterative nonuniqueness" clauses.

## System ordering and aggregation

- Frozen seeds in order: `[42, 1027, 3407, 67, 666]`; draws `0..19`. A system's canonical index is `seed_index * 20 + draw` in `0..99` (n=100 per condition).
- For each condition, `m`, arm and metric, values are read from the 100 private per-system JSON files. `None`/missing values are excluded from numeric summaries and counted in `n_missing`; `n_systems` is the number of non-missing values. Summaries: `mean`, `std` (ddof=1), `sem = std/sqrt(n)`, `median`, `min`, `max`, and `per_seed_means` over the 20 draws for each seed (empty if all missing).
- The private per-system JSON files are the sole source for public aggregation. Public results retain no private arrays or filesystem paths.

## Paired system-level differences and bootstrap CIs

- Paired differences are computed on matched system indices (same condition, seed, draw) for primary comparisons `G-E`, `G-D`, `G-F`, `G-B`, `G-K`, `G-L` for every metric and every condition/m, and especially `recall_at_1` at condition 2, m=4. Difference is `metric(first) - metric(second)`. Pairs with either side missing are excluded; `n_pairs` recorded.
- Summary fields: `mean_diff`, `std_diff` (ddof=1), `sem_diff = std_diff/sqrt(n_pairs)`, `median_diff`, `positive_count`, `negative_count`, `zero_count`, `ci95_low`, `ci95_high`.
- Bootstrap: `B = 10000` resamples with replacement of `n_pairs` paired differences; percentile 95% CI uses `np.percentile(boot_means, [2.5, 97.5], method="linear")`. For each condition/m/comparison/metric, the generator is `numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence([20261227, condition_cid, int(m), metric_index, comparison_index])))`, where `condition_cid` is the frozen numeric condition id 1..10, `metric_index` is the index of the metric in the fixed metric order (below), and `comparison_index` is the index in `[G-E, G-D, G-F, G-B, G-K, G-L]` (0..5). Industry-standard deterministic PCG64; no outcome-dependent seed choice.

Fixed metric order for aggregation/CSV/checker:
`recall_at_1, recall_at_5, mrr, shared_reconstruction_error, anchor_residual_mse, operator_commutator_residual_arm, operator_commutator_residual_population, identification_rank, identification_nullity, smallest_singular_value, condition_number, is_singular, metrics_time_seconds, wall_time_seconds, method_peak_working_bytes, spectral_min_gap, spectral_tie, sobi_assignment_cost, sobi_jacobi_sweeps, sobi_orthogonality_error`, followed by optional diagnostic extras (`sobi_matched_assignment`) not in the primary metric table.

## Iterative-control replay conventions (fixed before scoring)

- Deterministic methods A-L and all operator/standardization computations: replay compared at `atol=1e-8, rtol=1e-6` unless the metric is an integer/boolean/None (exact).
- Deterministic SOBI-style Jacobi adaptation (method L): identical deterministic algorithm and convergence criterion as the frozen protocol. Replay compares assignment cost, sweeps, orthogonality error and method metrics; if a boundary iteration differs by floating-point roundoff, sweeps may differ by at most 1 while cost must agree at `atol=1e-8` and metrics at `atol=1e-8, rtol=1e-6`.
- Anchor-constrained orthogonal DSA-style controls (powered/direct/lag-2 delay block): iterative (Adam, lr=0.01, up to 1000 steps, 6 restarts covering both determinant branches) and therefore not expected to be bitwise identical across independent implementations. Independent replay must verify: all 3 restarts per determinant branch x 2 branches are recorded; selected determinant sign is exact and matches a recorded restart; orthogonality error `<=1e-10`; selected final training objective agrees with the independent optimum at `atol=1e-6`; selected objective equals the minimum recorded restart final objective (ties resolved det+1 then init0..2); and metrics computed from the independent replay agree with saved metrics at `atol=1e-5, rtol=1e-5` for retrieval/scaled errors, `atol=1e-6` for anchor/operator residuals, and integer identification diagnostics exact where deterministic from the same operators. These tolerances are fixed here before full scoring and are not relaxed later.
- For all other required checks: `atol=1e-8, rtol=1e-6` (and population identities `<=1e-9`; solver `atol=1e-8, rtol=1e-6`; gradient relative error `<=1e-5`).

## Serialization

- Public results JSON keeps full float64 precision via Python `json.dump`; CSV uses Python `csv` writer with `repr(float)`/`str` full precision so independent reconstruction can compare at `atol=1e-8, rtol=1e-6`. Empty CSV cells correspond to `None`.

## Resource accounting

- Slurm jobs: all submitted/attempted jobs count, including failures/cancellations; `cpu_core_hours = AllocCPUS * ElapsedRaw * array_tasks / 3600` (charged per task as reported by sacct). Local smoke checks are also listed and counted. Public resource accounting includes profile, full grid, independent verification, and any retries.
