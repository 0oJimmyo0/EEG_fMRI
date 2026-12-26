# PB-L1A — Matched Counterfactual Replay

**Status:** COMPLETE — verified under frozen protocol `CMJ_PBL1_PROTOCOL_FROZEN.json` SHA `1d18eea1c7894af9e91994349147269b69055a116010211dc9dca104ac3eb901`.

- Scope: WEAR `sbj_1..17`, 4 original rotations, 12 frozen PB-N3C checkpoints (seeds 2027/2028/2029), PB-N3D optimized periodic schedules K=10 primary / K=5 secondary; 24 rotation/seed/K configurations, 17 evaluation participants per K/seed.
- P+ reproduces historical optimized periodic predictions exactly within tolerance: production parity max_abs 0.0, violations 0; independent checker max_abs 0.0, violations 0.
- Delta = CE_nats(P-) - CE_nats(P+) is total observation intervention including mask/age; **no isolation-of-visual-content claim**.
- K10 all rows participant-averaged: mean Delta `0.112705`, harmful frequency `0.335516`, harmful magnitude `0.320587`; acquisition mean `0.199189`, subsequent mean `0.103089`.
- K5 all rows participant-averaged: mean Delta `0.102170`, harmful frequency `0.344678`, harmful magnitude `0.357917`.
- Full by-age, P- age channel, participant distributions, harmful/helpful frequencies, sign changes, transition/nontransition and source-block strata are in `acmmm/paper_b/PB_L1_RESULTS.json` / `pbl1a/CMJ_PBL1A_RESULTS.json`.
