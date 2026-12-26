# PB-L1C — Independent Verification

**Final status:** `VERIFIED` — 369/369 checks passed, failure_count 0.

- Checker `acmmm/paper_b/pbl1c/independent_verify_pbl1.py` + `indep_core.py` has no imports from production PB-L1 policy/replay/metrics modules or frozen PB-N3B/C/D modules; independently reimplements backbone, data/labels, schedules, prefixes, P+/P- branches, Delta, features, policies, metrics, AUROC, FLOPs and bootstrap.
- Coverage: all 24 rotation/seed/K configurations; 24 representative full trajectories; 768 deterministic sampled episodes (32 per configuration); all exact actions/counts; all P+ historical parity, Delta signs, split isolation, fit-only standardization, shuffled target recomputation, authorized visual counts, unacquired-visual/future-inertial corruption invariance.
- All independent logits/periodic/P+/P-/Delta/feature/action/metric/AUROC reconstruction max errors `0.0`; historical PB-N3D periodic metric max abs `5.8316e-7` within frozen tolerance; public L1A/L1B aggregate reconstruction exact to ~4.2e-17/0.0.
- Preserved failure record `CMJ_PBL1C_CHECKER_FAILURE_RECORD.json`: first local checker attempt (296/369, 73 failures) arose from cross-node CPU floating-point backend mismatch; same-node rerun resolved all failures with no tolerance relaxation. Final receipt `CMJ_PBL1C_INDEPENDENT_VERIFICATION_RECEIPT.json`.
