# PB-L1B — Predictability and Practical Retention

**Status:** COMPLETE — scored and independently verified; descriptive only, no research decision.

- Fit only on original policy-fit participants; evaluate on disjoint original evaluation groups. Participant metrics average backbone seeds and stochastic fits/permutation seeds within participant first; paired differences and 95% descriptive participant-bootstrap CIs use 10,000 draws, PCG64 SeedSequence([42]).
- **Primary K10 C ridge vs always P+ Macro-F1:** mean C ridge `0.637704`, paired difference `-0.000853`, 95% CI `[-0.001466, -0.000120]`, positive participants `3/17`. The primary contrast is negative.
- K10 C ridge CE `1.330392` vs always P+ `1.356662` (realized CE gain `0.026270`, oracle recovery `0.239190`), but Macro-F1 does not improve; harmful-detection AUROC is below 0.5 (`0.409480`).
- K10 label-informed pointwise CE oracle (diagnostic only): Macro-F1 `0.654939`, CE gain `0.087386`.
- Fixed expiration selected tau=K (always P+) on policy-fit in all 12 rotation/seed/K configurations, degenerating to the periodic baseline. Always P- after acquisition and lower-entropy branch are worse than always P+.
- Full 12-arm comparison tables for K=10 and K=5, including CE, accuracy, transition F1, harmful AUROC, realized CE gain, oracle recovery, switch frequency, actual A6000 latency, FLOPs and memory overhead, are in `acmmm/paper_b/CMJ_PBL1_COMPARISON_TABLE.csv` and `PB_L1_RESULTS.json`.
