# ICME-R6 Repair Record

Pre-production attempts preserved privately and counted; no allocation, threshold, tolerance, scaling, inner-validation or model-selection/methodology change was made.

| Attempt | Failure | Repair | Method change |
|---|---|---|---|
| 1 (R6.6 production attempt 1) | Worker expected scan_metrics keys common_reference_nmse/pearson_r/r2_eval but historical p6b1_fitting.scan_metrics returns *_roi_macro keys -> KeyError after partial private records; no public results written | Mapped historical scan_metrics output to standard E4 metric names in aggregation only; preserved failed log/config/partial records privately; re-froze config implementation hashes; reran synthetic+qualification+clean production | None (fitting/scoring math unchanged) |
| 2 (R6.6 production attempt 2) | All 1440 fits completed and valid private records written; parent CSV aggregation passed duplicate n_participants keyword (summary already returned it) -> TypeError; no public outputs written | Removed duplicate explicit n_participants kwargs in aggregation; preserved failed log/config/qualification receipt privately; re-froze config hash; reran synthetic+qualification; reran production with all 1440 valid records verified/resumed for aggregation | None (fitting/scoring math unchanged) |
| 3 (R6.6 replay v1) | Replay loaded E4 private binding from ICME_R6_PRIVATE_ROOT instead of ICME_INTERNAL_PRIVATE_ROOT | Preserved original frozen replay/config; added versioned additive `r6_e4_random_replay_v2.py` with separate roots; production public outputs unchanged | None (replay input path only) |
| 4 (R6.6 replay v2 attempt 1) | Missing numpy import in v2 before target conversion | Added `import numpy as np`; preserved failed log privately/counted | None |

Frozen R6 extension allocation manifest SHA-256 remained `8603ad184e53a3a747e06636e4b83daf4c2d48d97a03a6138cb629ee707a82d5` (1440 states); frozen E4 allocation manifest SHA-256 `17184cc752cac0f672ed276eb2448e1511d8db7371a5ad29a942199331ec8264` remained unchanged.
