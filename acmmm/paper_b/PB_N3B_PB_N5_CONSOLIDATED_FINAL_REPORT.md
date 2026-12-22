# ACM MM 2027 Paper B — Consolidated Campaign Report: PB-N3B through PB-N5

**Generated (UTC):** 2026-12-22T04:47:16Z  
**Scope:** WEAR development-only offline-precomputed feature allocation campaign; executor-only; development participants `sbj_1..sbj_17`; no test partitions, `sbj_0` feature access, raw video, combined-feature substitution, external checkpoints, hyperparameter search or TTA.  
**Overall campaign status:** `VERIFIED` for PB-N3B, PB-N3C, PB-N3D, PB-N4 and PB-N5; unresolved upstream I3D provenance remains explicitly flagged (`UNVERIFIED`).  
**Stop state:** campaign stops after PB-N5; no scientific recommendations or subsequent-stage planning.

## 1. Stage closeout and verification

| Stage | Status | Verification and receipts | Commit / artifacts |
|---|---|---|---|
| PB-N3B | VERIFIED | Data verification VERIFIED; unit tests 7/7; independent replay 7/7 VERIFIED | commit `9e83e2c`; `acmmm/paper_b/pbn3b/` |
| PB-N3C | VERIFIED | Unit tests 8/8; independent replay 7/7 VERIFIED; 12 final checkpoints; GPU 0.143 h | commit `111acc5`; `acmmm/paper_b/pbn3c/` |
| PB-N3D | VERIFIED | Unit tests 5/5; independent replay 7/7 VERIFIED; frozen reference policy params | commits `607376d`,`20d7ddb`; `acmmm/paper_b/pbn3d/` |
| PB-N4 | VERIFIED after aggregate schema repair (no retraining) | Unit tests 5/5; schema regression tests 3/3; independent replay 10/10 VERIFIED | commit `ca44ccf`; `acmmm/paper_b/pbn4/`; failed aggregate preserved |
| PB-N5 | VERIFIED | Unit tests 3/3; independent replay checks recorded in PB-N5 receipt | `acmmm/paper_b/pbn5/`; verification receipt `CMJ_PBN5_VERIFICATION_RECEIPT.json` |

- **Provenance limitations preserved:** I3D internal receptive field, optical-flow support and upstream normalization fit remain unverified. Adapter uses nominal window-end availability and separately evaluates delayed visual delivery by 1 and 2 rows. No strict physical sensing, end-to-end physical causality or energy-saving claim is made.

- **Split isolation:** G0={1,5,9,13,17}, G1={2,6,10,14}, G2={3,7,11,15}, G3={4,8,12,16}; rotation k uses Gk evaluation, G(k+1 mod 4) policy fitting, remaining two groups backbone training. Shared-training dependence across rotations is explicitly flagged; no confirmatory significance claim.

## 2. Methods and budgets

### PB-N3B data wrappers

Reused PB-N3A `sbj_1`/`sbj_2` read-only and acquired `sbj_3..sbj_17` individual inertial (600-d) and I3D (2048-d) files (60-frame/30-stride, 60fps nominal 1.0 s window / 0.5 s step). New wrappers enforce current-row-only visual authorization, no retrospective acquisition, midpoint `0.5*t+0.5` activity labels on half-open annotation intervals, implicit null class 0 (19 classes), and conflicting-overlap rejection; labels are isolated from policy/model inputs.

### PB-N3C temporal backbone

PyTorch float32: separate Linear(in,128)+ReLU+LayerNorm inertial/visual projections; unobserved visual embedding exactly zero without reading masked payload; GRU input `[inertial_emb(128), visual_emb(128), mask, age/10]` (258); single-layer unidirectional GRU hidden 128; Linear(128,19) classifier. Standardization fitted on backbone-training participants only (coordinate mean/std, std floor 1e-6). Chronological non-overlapping 128-row chunks, zero state at participant start, detached state carried between chunks, AdamW lr=1e-3 wd=1e-4, clip norm 1.0, CE, 20 epochs, final checkpoint. One of 6 masking regimes per participant/epoch (inertial-only, full visual, random-offset block K=2,3,5,10). Seeds 2027/2028/2029.

### PB-N3D baselines

K={2,3,5,10}; complete K-row blocks from row 0; incomplete final blocks dropped for all arms per budget. Fixed periodic offsets 0..K-1; optimized periodic offset minimizing policy-fit participant-mean CE; uniform random offset 10 deterministic replicates (PCG64 SeedSequence([2042,rotation,seed,K])); sequential signal-change heuristic (policy-fit 75th percentile standardized inertial difference norm); sequential entropy heuristic (policy-fit 75th percentile entropy from separate inertial-only rollout). Thresholds/offsets fitted on policy-fit only; evaluations on Gk.

### PB-N4 exchange-value learning

Policy-fit-only examples at complete block starts under reference optimized periodic histories. Inputs: frozen preceding GRU state (128), current standardized inertial (600), previous-to-current standardized inertial difference norm (1), pre-acquisition age (1), candidate normalized offset j/(K-1) (1), plus candidate one-hot where applicable; no current/future visual payload, future inertial row, label, future state or episode ID. Targets `Delta_j = CE_ref_block - CE_cand_block`. Policies: A timing-only OLS (`age/10` + one-hot); B Ridge utility regression (policy-fit standardized 731 continuous + one-hot + feature-by-offset interactions, alpha=1, fit_intercept=True); C MLP utility (128/64 ReLU, scalar, MSE, AdamW lr1e-3 wd1e-4, batch256, 20 epochs); D MLP oracle-action imitation (128/64 ReLU, K-way CE; block-level 730 features); E label-informed block oracle diagnostic only (own realized history). Closed-loop rollout is primary; optimistic reference-history evaluation reported separately. Deployment tie rule: utility max with reference offset then lowest index; imitation max class probability.

### PB-N5 ablations

A1 Ridge without current inertial features/change norm (130 continuous); A2 Ridge without GRU history (603 continuous); A3 within-participant permuted utility vectors preserving K-vector structure (PCG64 SeedSequence([2043,rotation,seed,K,participant])); A4 MLP utility vs imitation; A5 visual delivery delay 1/2 rows for optimized periodic and Ridge B (current-row acquisition, charge at acquisition, delivery later if before retained end-of-stream, otherwise discarded but charged); A6 Ridge refit pooling reference-history and first-pass deployed-policy-history examples on policy-fit only, evaluation without evaluation fitting.

### Metrics/statistics

Primary: participant-mean 19-class Macro-F1 (fixed labels 0..18, zero_division=0). Secondary: foreground Macro-F1 (classes 1..18), natural-log CE, accuracy, per-class recall, visual read counts/rates, throughput/evaluation rows/sec, controller overhead. Seeds averaged within participant first; 10 random replicates averaged within participant first. Paired participant bootstrap 10,000 draws, PCG64 seed 2041, percentile 2.5/97.5; raw anonymous sorted deltas, positive/negative/zero counts, Cohen dz. No empirical gate; all comparisons completed.

## 3. Full-visual and inertial-only PB-N3C baselines

| Rot | Eval group | Schedule | Macro-F1-19 | FG-Macro-F1-18 | CE | Accuracy | Visual reads/1000 |
|---|---|---|---|---|---|---|---|
| 0 | G0 | inertial_only | 0.5079 | 0.5000 | 2.3319 | 0.5950 | 0.00 |
| 0 | G0 | full_visual | 0.6409 | 0.6347 | 1.3588 | 0.7156 | 1000.00 |
| 1 | G1 | inertial_only | 0.5443 | 0.5374 | 1.6497 | 0.6270 | 0.00 |
| 1 | G1 | full_visual | 0.6672 | 0.6610 | 1.3055 | 0.7385 | 1000.00 |
| 2 | G2 | inertial_only | 0.6131 | 0.6083 | 1.2195 | 0.7051 | 0.00 |
| 2 | G2 | full_visual | 0.6921 | 0.6875 | 1.1193 | 0.7772 | 1000.00 |
| 3 | G3 | inertial_only | 0.6310 | 0.6244 | 1.1867 | 0.7089 | 0.00 |
| 3 | G3 | full_visual | 0.6978 | 0.6916 | 0.9935 | 0.7797 | 1000.00 |

## 4. PB-N3D baseline summary (selected prespecified arms)

| Rot | K | Arm | Macro-F1-19 | FG-Macro-F1-18 | CE | Accuracy | Visual count | Controller steps |
|---|---|---|---|---|---|---|---|---|
| 0 | 2 | optimized_periodic_offset | 0.6294 | 0.6232 | 1.4984 | 0.7062 | 2831.6 | 2831.6 |
| 0 | 2 | uniform_random_offset | 0.6284 | 0.6222 | 1.4900 | 0.7049 | 2831.6 | 2831.6 |
| 0 | 2 | entropy_heuristic | 0.6298 | 0.6237 | 1.4922 | 0.7049 | 2831.6 | 2831.6 |
| 0 | 2 | signal_change_heuristic | 0.6278 | 0.6217 | 1.4959 | 0.7033 | 2831.6 | 2831.6 |
| 0 | 3 | optimized_periodic_offset | 0.6178 | 0.6115 | 1.5860 | 0.6954 | 1887.6 | 1887.6 |
| 0 | 3 | uniform_random_offset | 0.6153 | 0.6088 | 1.5975 | 0.6946 | 1887.6 | 1887.6 |
| 0 | 3 | entropy_heuristic | 0.6177 | 0.6112 | 1.5968 | 0.6971 | 1887.6 | 1887.6 |
| 0 | 3 | signal_change_heuristic | 0.6174 | 0.6110 | 1.5835 | 0.6959 | 1887.6 | 1887.6 |
| 0 | 5 | optimized_periodic_offset | 0.6005 | 0.5939 | 1.7049 | 0.6804 | 1132.2 | 1132.2 |
| 0 | 5 | uniform_random_offset | 0.6011 | 0.5945 | 1.7268 | 0.6807 | 1132.2 | 1132.2 |
| 0 | 5 | entropy_heuristic | 0.6029 | 0.5962 | 1.7380 | 0.6830 | 1132.2 | 1132.2 |
| 0 | 5 | signal_change_heuristic | 0.6000 | 0.5935 | 1.7124 | 0.6783 | 1132.2 | 1132.2 |
| 0 | 10 | optimized_periodic_offset | 0.5786 | 0.5718 | 1.8805 | 0.6596 | 566.0 | 566.0 |
| 0 | 10 | uniform_random_offset | 0.5735 | 0.5665 | 1.8967 | 0.6570 | 566.0 | 566.0 |
| 0 | 10 | entropy_heuristic | 0.5806 | 0.5738 | 1.8871 | 0.6619 | 566.0 | 566.0 |
| 0 | 10 | signal_change_heuristic | 0.5727 | 0.5659 | 1.8876 | 0.6530 | 566.0 | 566.0 |
| 1 | 2 | optimized_periodic_offset | 0.6744 | 0.6683 | 1.2697 | 0.7454 | 3312.2 | 3312.2 |
| 1 | 2 | uniform_random_offset | 0.6724 | 0.6663 | 1.2695 | 0.7439 | 3312.2 | 3312.2 |
| 1 | 2 | entropy_heuristic | 0.6763 | 0.6702 | 1.2703 | 0.7470 | 3312.2 | 3312.2 |
| 1 | 2 | signal_change_heuristic | 0.6698 | 0.6636 | 1.2809 | 0.7419 | 3312.2 | 3312.2 |
| 1 | 3 | optimized_periodic_offset | 0.6659 | 0.6598 | 1.2936 | 0.7378 | 2208.0 | 2208.0 |
| 1 | 3 | uniform_random_offset | 0.6653 | 0.6592 | 1.2776 | 0.7375 | 2208.0 | 2208.0 |
| 1 | 3 | entropy_heuristic | 0.6700 | 0.6640 | 1.2781 | 0.7409 | 2208.0 | 2208.0 |
| 1 | 3 | signal_change_heuristic | 0.6667 | 0.6607 | 1.2730 | 0.7368 | 2208.0 | 2208.0 |
| 1 | 5 | optimized_periodic_offset | 0.6534 | 0.6472 | 1.3177 | 0.7245 | 1324.8 | 1324.8 |
| 1 | 5 | uniform_random_offset | 0.6521 | 0.6460 | 1.3173 | 0.7237 | 1324.8 | 1324.8 |
| 1 | 5 | entropy_heuristic | 0.6578 | 0.6519 | 1.3177 | 0.7267 | 1324.8 | 1324.8 |
| 1 | 5 | signal_change_heuristic | 0.6479 | 0.6418 | 1.3250 | 0.7198 | 1324.8 | 1324.8 |
| 1 | 10 | optimized_periodic_offset | 0.6270 | 0.6211 | 1.4114 | 0.6966 | 662.0 | 662.0 |
| 1 | 10 | uniform_random_offset | 0.6276 | 0.6216 | 1.3928 | 0.6991 | 662.0 | 662.0 |
| 1 | 10 | entropy_heuristic | 0.6307 | 0.6246 | 1.4007 | 0.7027 | 662.0 | 662.0 |
| 1 | 10 | signal_change_heuristic | 0.6255 | 0.6196 | 1.3957 | 0.6960 | 662.0 | 662.0 |
| 2 | 2 | optimized_periodic_offset | 0.7058 | 0.7018 | 0.9992 | 0.7844 | 2961.2 | 2961.2 |
| 2 | 2 | uniform_random_offset | 0.7094 | 0.7056 | 1.0036 | 0.7855 | 2961.2 | 2961.2 |
| 2 | 2 | entropy_heuristic | 0.7077 | 0.7038 | 1.0094 | 0.7843 | 2961.2 | 2961.2 |
| 2 | 2 | signal_change_heuristic | 0.7083 | 0.7046 | 0.9984 | 0.7842 | 2961.2 | 2961.2 |
| 2 | 3 | optimized_periodic_offset | 0.7031 | 0.6991 | 0.9859 | 0.7811 | 1973.8 | 1973.8 |
| 2 | 3 | uniform_random_offset | 0.7044 | 0.7006 | 0.9803 | 0.7816 | 1973.8 | 1973.8 |
| 2 | 3 | entropy_heuristic | 0.7016 | 0.6977 | 0.9959 | 0.7795 | 1973.8 | 1973.8 |
| 2 | 3 | signal_change_heuristic | 0.6931 | 0.6889 | 1.0047 | 0.7747 | 1973.8 | 1973.8 |
| 2 | 5 | optimized_periodic_offset | 0.7006 | 0.6969 | 0.9623 | 0.7765 | 1184.0 | 1184.0 |
| 2 | 5 | uniform_random_offset | 0.6964 | 0.6925 | 0.9706 | 0.7735 | 1184.0 | 1184.0 |
| 2 | 5 | entropy_heuristic | 0.6937 | 0.6896 | 0.9859 | 0.7738 | 1184.0 | 1184.0 |
| 2 | 5 | signal_change_heuristic | 0.6959 | 0.6920 | 0.9647 | 0.7726 | 1184.0 | 1184.0 |
| 2 | 10 | optimized_periodic_offset | 0.6727 | 0.6683 | 1.0166 | 0.7568 | 592.0 | 592.0 |
| 2 | 10 | uniform_random_offset | 0.6797 | 0.6757 | 0.9927 | 0.7596 | 592.0 | 592.0 |
| 2 | 10 | entropy_heuristic | 0.6750 | 0.6704 | 1.0156 | 0.7607 | 592.0 | 592.0 |
| 2 | 10 | signal_change_heuristic | 0.6773 | 0.6730 | 0.9839 | 0.7590 | 592.0 | 592.0 |
| 3 | 2 | optimized_periodic_offset | 0.7137 | 0.7082 | 0.9004 | 0.7872 | 3115.5 | 3115.5 |
| 3 | 2 | uniform_random_offset | 0.7138 | 0.7083 | 0.9035 | 0.7869 | 3115.5 | 3115.5 |
| 3 | 2 | entropy_heuristic | 0.7142 | 0.7088 | 0.9049 | 0.7871 | 3115.5 | 3115.5 |
| 3 | 2 | signal_change_heuristic | 0.7140 | 0.7085 | 0.8907 | 0.7877 | 3115.5 | 3115.5 |
| 3 | 3 | optimized_periodic_offset | 0.7121 | 0.7068 | 0.8916 | 0.7832 | 2076.8 | 2076.8 |
| 3 | 3 | uniform_random_offset | 0.7116 | 0.7062 | 0.8980 | 0.7829 | 2076.8 | 2076.8 |
| 3 | 3 | entropy_heuristic | 0.7095 | 0.7039 | 0.8963 | 0.7834 | 2076.8 | 2076.8 |
| 3 | 3 | signal_change_heuristic | 0.7142 | 0.7089 | 0.8939 | 0.7854 | 2076.8 | 2076.8 |
| 3 | 5 | optimized_periodic_offset | 0.7104 | 0.7052 | 0.9178 | 0.7787 | 1245.8 | 1245.8 |
| 3 | 5 | uniform_random_offset | 0.7083 | 0.7031 | 0.9203 | 0.7769 | 1245.8 | 1245.8 |
| 3 | 5 | entropy_heuristic | 0.7117 | 0.7066 | 0.9405 | 0.7791 | 1245.8 | 1245.8 |
| 3 | 5 | signal_change_heuristic | 0.7093 | 0.7042 | 0.9213 | 0.7787 | 1245.8 | 1245.8 |
| 3 | 10 | optimized_periodic_offset | 0.6910 | 0.6857 | 0.9872 | 0.7601 | 622.5 | 622.5 |
| 3 | 10 | uniform_random_offset | 0.6953 | 0.6902 | 0.9733 | 0.7629 | 622.5 | 622.5 |
| 3 | 10 | entropy_heuristic | 0.7003 | 0.6953 | 0.9888 | 0.7660 | 622.5 | 622.5 |
| 3 | 10 | signal_change_heuristic | 0.6959 | 0.6905 | 0.9649 | 0.7659 | 622.5 | 622.5 |

Full fixed-offset and replicate-level baseline results are in `acmmm/paper_b/pbn3d/CMJ_PBN3D_RESULTS.json` and `CMJ_PBN3D_RESULTS_TABLE.csv`.

## 5. PB-N4 learned policy summary (closed-loop and optimistic reference history)

| K | Policy | Mode | Macro-F1-19 | FG-Macro-F1-18 | CE | Accuracy | Visual count |
|---|---|---|---|---|---|---|---|
| 2 | A_timing | closed_loop | 0.6802 | 0.6747 | 1.1731 | 0.7552 | 3055.2 |
| 2 | A_timing | optimistic_reference_history | 0.6809 | 0.6755 | 1.1660 | 0.7554 | 3055.2 |
| 2 | B_ridge | closed_loop | 0.6802 | 0.6747 | 1.1674 | 0.7544 | 3055.2 |
| 2 | B_ridge | optimistic_reference_history | 0.6800 | 0.6746 | 1.1700 | 0.7546 | 3055.2 |
| 2 | C_mlp_utility | closed_loop | 0.6800 | 0.6746 | 1.1643 | 0.7547 | 3055.2 |
| 2 | C_mlp_utility | optimistic_reference_history | 0.6804 | 0.6750 | 1.1704 | 0.7548 | 3055.2 |
| 2 | D_oracle_imitation | closed_loop | 0.6818 | 0.6764 | 1.1673 | 0.7553 | 3055.2 |
| 2 | D_oracle_imitation | optimistic_reference_history | 0.6802 | 0.6747 | 1.1696 | 0.7548 | 3055.2 |
| 2 | E_label_oracle_diagnostic_only | closed_loop | 0.7337 | 0.7294 | 0.9469 | 0.7951 | 3055.2 |
| 2 | E_label_oracle_diagnostic_only | optimistic_reference_history | 0.7039 | 0.6988 | 1.0558 | 0.7746 | 3055.2 |
| 3 | A_timing | closed_loop | 0.6744 | 0.6690 | 1.1898 | 0.7493 | 2036.5 |
| 3 | A_timing | optimistic_reference_history | 0.6753 | 0.6699 | 1.1830 | 0.7499 | 2036.5 |
| 3 | B_ridge | closed_loop | 0.6733 | 0.6678 | 1.1908 | 0.7482 | 2036.5 |
| 3 | B_ridge | optimistic_reference_history | 0.6740 | 0.6685 | 1.1904 | 0.7489 | 2036.5 |
| 3 | C_mlp_utility | closed_loop | 0.6735 | 0.6680 | 1.1928 | 0.7479 | 2036.5 |
| 3 | C_mlp_utility | optimistic_reference_history | 0.6739 | 0.6684 | 1.1925 | 0.7485 | 2036.5 |
| 3 | D_oracle_imitation | closed_loop | 0.6750 | 0.6696 | 1.1820 | 0.7494 | 2036.5 |
| 3 | D_oracle_imitation | optimistic_reference_history | 0.6747 | 0.6692 | 1.1874 | 0.7495 | 2036.5 |
| 3 | E_label_oracle_diagnostic_only | closed_loop | 0.7468 | 0.7427 | 0.8916 | 0.8047 | 2036.5 |
| 3 | E_label_oracle_diagnostic_only | optimistic_reference_history | 0.7084 | 0.7034 | 1.0322 | 0.7774 | 2036.5 |
| 5 | A_timing | closed_loop | 0.6628 | 0.6573 | 1.2286 | 0.7370 | 1221.7 |
| 5 | A_timing | optimistic_reference_history | 0.6681 | 0.6626 | 1.2158 | 0.7420 | 1221.7 |
| 5 | B_ridge | closed_loop | 0.6620 | 0.6565 | 1.2463 | 0.7364 | 1221.7 |
| 5 | B_ridge | optimistic_reference_history | 0.6664 | 0.6610 | 1.2244 | 0.7399 | 1221.7 |
| 5 | C_mlp_utility | closed_loop | 0.6636 | 0.6582 | 1.2356 | 0.7374 | 1221.7 |
| 5 | C_mlp_utility | optimistic_reference_history | 0.6659 | 0.6604 | 1.2269 | 0.7395 | 1221.7 |
| 5 | D_oracle_imitation | closed_loop | 0.6636 | 0.6582 | 1.2353 | 0.7379 | 1221.7 |
| 5 | D_oracle_imitation | optimistic_reference_history | 0.6676 | 0.6622 | 1.2231 | 0.7412 | 1221.7 |
| 5 | E_label_oracle_diagnostic_only | closed_loop | 0.7518 | 0.7477 | 0.8707 | 0.8078 | 1221.7 |
| 5 | E_label_oracle_diagnostic_only | optimistic_reference_history | 0.7099 | 0.7049 | 1.0242 | 0.7770 | 1221.7 |
| 10 | A_timing | closed_loop | 0.6419 | 0.6362 | 1.3161 | 0.7186 | 610.6 |
| 10 | A_timing | optimistic_reference_history | 0.6443 | 0.6387 | 1.3128 | 0.7206 | 610.6 |
| 10 | B_ridge | closed_loop | 0.6468 | 0.6414 | 1.3141 | 0.7210 | 610.6 |
| 10 | B_ridge | optimistic_reference_history | 0.6441 | 0.6386 | 1.3150 | 0.7195 | 610.6 |
| 10 | C_mlp_utility | closed_loop | 0.6410 | 0.6354 | 1.3172 | 0.7168 | 610.6 |
| 10 | C_mlp_utility | optimistic_reference_history | 0.6439 | 0.6384 | 1.3174 | 0.7191 | 610.6 |
| 10 | D_oracle_imitation | closed_loop | 0.6435 | 0.6379 | 1.3120 | 0.7191 | 610.6 |
| 10 | D_oracle_imitation | optimistic_reference_history | 0.6454 | 0.6398 | 1.3121 | 0.7213 | 610.6 |
| 10 | E_label_oracle_diagnostic_only | closed_loop | 0.7436 | 0.7393 | 0.9003 | 0.8015 | 610.6 |
| 10 | E_label_oracle_diagnostic_only | optimistic_reference_history | 0.6972 | 0.6921 | 1.0697 | 0.7663 | 610.6 |

Per-rotation and per-seed PB-N4 results are in `acmmm/paper_b/pbn4/CMJ_PBN4_RESULTS.json` and `CMJ_PBN4_RESULTS_TABLE.csv`.

## 6. PB-N5 ablations and delayed availability summary

| K | Arm | Mode | Macro-F1-19 | FG-Macro-F1-18 | CE | Accuracy | Visual count | Deliveries | Discarded |
|---|---|---|---|---|---|---|---|---|---|
| 2 | A1_ridge_no_inertial_change | closed_loop | 0.6815 | 0.6761 | 1.1674 | 0.7553 | 3055.2 | 0.0 | 0.0 |
| 2 | A1_ridge_no_inertial_change | optimistic_reference_history | 0.6802 | 0.6747 | 1.1688 | 0.7550 | 3055.2 | 0.0 | 0.0 |
| 2 | A2_ridge_no_gru_history | closed_loop | 0.6802 | 0.6748 | 1.1663 | 0.7545 | 3055.2 | 0.0 | 0.0 |
| 2 | A2_ridge_no_gru_history | optimistic_reference_history | 0.6801 | 0.6746 | 1.1700 | 0.7548 | 3055.2 | 0.0 | 0.0 |
| 2 | A3_ridge_permuted_targets | closed_loop | 0.6798 | 0.6744 | 1.1678 | 0.7538 | 3055.2 | 0.0 | 0.0 |
| 2 | A3_ridge_permuted_targets | optimistic_reference_history | 0.6802 | 0.6748 | 1.1691 | 0.7547 | 3055.2 | 0.0 | 0.0 |
| 2 | A6_ridge_history_sensitivity | closed_loop | 0.6787 | 0.6732 | 1.1691 | 0.7538 | 3055.2 | 0.0 | 0.0 |
| 2 | A6_ridge_history_sensitivity | optimistic_reference_history | 0.6798 | 0.6744 | 1.1704 | 0.7546 | 3055.2 | 0.0 | 0.0 |
| 2 | A_timing | closed_loop | 0.6802 | 0.6747 | 1.1731 | 0.7552 | 3055.2 | 0.0 | 0.0 |
| 2 | A_timing | optimistic_reference_history | 0.6809 | 0.6755 | 1.1660 | 0.7554 | 3055.2 | 0.0 | 0.0 |
| 2 | B_ridge | closed_loop | 0.6802 | 0.6747 | 1.1674 | 0.7544 | 3055.2 | 0.0 | 0.0 |
| 2 | B_ridge | optimistic_reference_history | 0.6800 | 0.6746 | 1.1700 | 0.7546 | 3055.2 | 0.0 | 0.0 |
| 2 | B_ridge_delay1 | closed_loop | 0.6784 | 0.6730 | 1.1853 | 0.7523 | 3055.2 | 3054.4 | 0.7 |
| 2 | B_ridge_delay2 | closed_loop | 0.6736 | 0.6683 | 1.2126 | 0.7469 | 3055.2 | 3054.2 | 1.0 |
| 2 | C_mlp_utility | closed_loop | 0.6800 | 0.6746 | 1.1643 | 0.7547 | 3055.2 | 0.0 | 0.0 |
| 2 | C_mlp_utility | optimistic_reference_history | 0.6804 | 0.6750 | 1.1704 | 0.7548 | 3055.2 | 0.0 | 0.0 |
| 2 | D_oracle_imitation | closed_loop | 0.6818 | 0.6764 | 1.1673 | 0.7553 | 3055.2 | 0.0 | 0.0 |
| 2 | D_oracle_imitation | optimistic_reference_history | 0.6802 | 0.6747 | 1.1696 | 0.7548 | 3055.2 | 0.0 | 0.0 |
| 2 | optimized_periodic_delay1 | closed_loop | 0.6804 | 0.6752 | 1.1803 | 0.7533 | 3055.2 | 3054.7 | 0.4 |
| 2 | optimized_periodic_delay2 | closed_loop | 0.6733 | 0.6679 | 1.2076 | 0.7476 | 3055.2 | 3054.2 | 1.0 |
| 3 | A1_ridge_no_inertial_change | closed_loop | 0.6717 | 0.6662 | 1.1994 | 0.7470 | 2036.5 | 0.0 | 0.0 |
| 3 | A1_ridge_no_inertial_change | optimistic_reference_history | 0.6740 | 0.6685 | 1.1894 | 0.7488 | 2036.5 | 0.0 | 0.0 |
| 3 | A2_ridge_no_gru_history | closed_loop | 0.6753 | 0.6699 | 1.1906 | 0.7488 | 2036.5 | 0.0 | 0.0 |
| 3 | A2_ridge_no_gru_history | optimistic_reference_history | 0.6743 | 0.6689 | 1.1910 | 0.7489 | 2036.5 | 0.0 | 0.0 |
| 3 | A3_ridge_permuted_targets | closed_loop | 0.6751 | 0.6697 | 1.1908 | 0.7494 | 2036.5 | 0.0 | 0.0 |
| 3 | A3_ridge_permuted_targets | optimistic_reference_history | 0.6743 | 0.6688 | 1.1910 | 0.7489 | 2036.5 | 0.0 | 0.0 |
| 3 | A6_ridge_history_sensitivity | closed_loop | 0.6728 | 0.6673 | 1.1906 | 0.7474 | 2036.5 | 0.0 | 0.0 |
| 3 | A6_ridge_history_sensitivity | optimistic_reference_history | 0.6741 | 0.6687 | 1.1907 | 0.7490 | 2036.5 | 0.0 | 0.0 |
| 3 | A_timing | closed_loop | 0.6744 | 0.6690 | 1.1898 | 0.7493 | 2036.5 | 0.0 | 0.0 |
| 3 | A_timing | optimistic_reference_history | 0.6753 | 0.6699 | 1.1830 | 0.7499 | 2036.5 | 0.0 | 0.0 |
| 3 | B_ridge | closed_loop | 0.6733 | 0.6678 | 1.1908 | 0.7482 | 2036.5 | 0.0 | 0.0 |
| 3 | B_ridge | optimistic_reference_history | 0.6740 | 0.6685 | 1.1904 | 0.7489 | 2036.5 | 0.0 | 0.0 |
| 3 | B_ridge_delay1 | closed_loop | 0.6727 | 0.6674 | 1.2017 | 0.7462 | 2036.5 | 2036.2 | 0.4 |
| 3 | B_ridge_delay2 | closed_loop | 0.6680 | 0.6627 | 1.2314 | 0.7410 | 2036.5 | 2036.0 | 0.6 |
| 3 | C_mlp_utility | closed_loop | 0.6735 | 0.6680 | 1.1928 | 0.7479 | 2036.5 | 0.0 | 0.0 |
| 3 | C_mlp_utility | optimistic_reference_history | 0.6739 | 0.6684 | 1.1925 | 0.7485 | 2036.5 | 0.0 | 0.0 |
| 3 | D_oracle_imitation | closed_loop | 0.6750 | 0.6696 | 1.1820 | 0.7494 | 2036.5 | 0.0 | 0.0 |
| 3 | D_oracle_imitation | optimistic_reference_history | 0.6747 | 0.6692 | 1.1874 | 0.7495 | 2036.5 | 0.0 | 0.0 |
| 3 | optimized_periodic_delay1 | closed_loop | 0.6723 | 0.6669 | 1.2004 | 0.7467 | 2036.5 | 2036.3 | 0.2 |
| 3 | optimized_periodic_delay2 | closed_loop | 0.6672 | 0.6618 | 1.2246 | 0.7420 | 2036.5 | 2035.7 | 0.8 |
| 5 | A1_ridge_no_inertial_change | closed_loop | 0.6599 | 0.6543 | 1.2444 | 0.7355 | 1221.7 | 0.0 | 0.0 |
| 5 | A1_ridge_no_inertial_change | optimistic_reference_history | 0.6656 | 0.6601 | 1.2241 | 0.7397 | 1221.7 | 0.0 | 0.0 |
| 5 | A2_ridge_no_gru_history | closed_loop | 0.6597 | 0.6542 | 1.2460 | 0.7350 | 1221.7 | 0.0 | 0.0 |
| 5 | A2_ridge_no_gru_history | optimistic_reference_history | 0.6661 | 0.6607 | 1.2247 | 0.7400 | 1221.7 | 0.0 | 0.0 |
| 5 | A3_ridge_permuted_targets | closed_loop | 0.6595 | 0.6540 | 1.2408 | 0.7350 | 1221.7 | 0.0 | 0.0 |
| 5 | A3_ridge_permuted_targets | optimistic_reference_history | 0.6658 | 0.6604 | 1.2297 | 0.7396 | 1221.7 | 0.0 | 0.0 |
| 5 | A6_ridge_history_sensitivity | closed_loop | 0.6629 | 0.6575 | 1.2443 | 0.7369 | 1221.7 | 0.0 | 0.0 |
| 5 | A6_ridge_history_sensitivity | optimistic_reference_history | 0.6664 | 0.6610 | 1.2235 | 0.7398 | 1221.7 | 0.0 | 0.0 |
| 5 | A_timing | closed_loop | 0.6628 | 0.6573 | 1.2286 | 0.7370 | 1221.7 | 0.0 | 0.0 |
| 5 | A_timing | optimistic_reference_history | 0.6681 | 0.6626 | 1.2158 | 0.7420 | 1221.7 | 0.0 | 0.0 |
| 5 | B_ridge | closed_loop | 0.6620 | 0.6565 | 1.2463 | 0.7364 | 1221.7 | 0.0 | 0.0 |
| 5 | B_ridge | optimistic_reference_history | 0.6664 | 0.6610 | 1.2244 | 0.7399 | 1221.7 | 0.0 | 0.0 |
| 5 | B_ridge_delay1 | closed_loop | 0.6588 | 0.6534 | 1.2545 | 0.7329 | 1221.7 | 1221.4 | 0.2 |
| 5 | B_ridge_delay2 | closed_loop | 0.6560 | 0.6506 | 1.2657 | 0.7310 | 1221.7 | 1221.3 | 0.4 |
| 5 | C_mlp_utility | closed_loop | 0.6636 | 0.6582 | 1.2356 | 0.7374 | 1221.7 | 0.0 | 0.0 |
| 5 | C_mlp_utility | optimistic_reference_history | 0.6659 | 0.6604 | 1.2269 | 0.7395 | 1221.7 | 0.0 | 0.0 |
| 5 | D_oracle_imitation | closed_loop | 0.6636 | 0.6582 | 1.2353 | 0.7379 | 1221.7 | 0.0 | 0.0 |
| 5 | D_oracle_imitation | optimistic_reference_history | 0.6676 | 0.6622 | 1.2231 | 0.7412 | 1221.7 | 0.0 | 0.0 |
| 5 | optimized_periodic_delay1 | closed_loop | 0.6638 | 0.6584 | 1.2374 | 0.7375 | 1221.7 | 1221.4 | 0.2 |
| 5 | optimized_periodic_delay2 | closed_loop | 0.6592 | 0.6538 | 1.2579 | 0.7337 | 1221.7 | 1221.3 | 0.3 |
| 10 | A1_ridge_no_inertial_change | closed_loop | 0.6441 | 0.6386 | 1.3130 | 0.7187 | 610.6 | 0.0 | 0.0 |
| 10 | A1_ridge_no_inertial_change | optimistic_reference_history | 0.6442 | 0.6387 | 1.3170 | 0.7203 | 610.6 | 0.0 | 0.0 |
| 10 | A2_ridge_no_gru_history | closed_loop | 0.6455 | 0.6401 | 1.3192 | 0.7193 | 610.6 | 0.0 | 0.0 |
| 10 | A2_ridge_no_gru_history | optimistic_reference_history | 0.6440 | 0.6385 | 1.3180 | 0.7195 | 610.6 | 0.0 | 0.0 |
| 10 | A3_ridge_permuted_targets | closed_loop | 0.6429 | 0.6374 | 1.3180 | 0.7182 | 610.6 | 0.0 | 0.0 |
| 10 | A3_ridge_permuted_targets | optimistic_reference_history | 0.6426 | 0.6370 | 1.3220 | 0.7188 | 610.6 | 0.0 | 0.0 |
| 10 | A6_ridge_history_sensitivity | closed_loop | 0.6458 | 0.6403 | 1.3045 | 0.7206 | 610.6 | 0.0 | 0.0 |
| 10 | A6_ridge_history_sensitivity | optimistic_reference_history | 0.6433 | 0.6378 | 1.3166 | 0.7192 | 610.6 | 0.0 | 0.0 |
| 10 | A_timing | closed_loop | 0.6419 | 0.6362 | 1.3161 | 0.7186 | 610.6 | 0.0 | 0.0 |
| 10 | A_timing | optimistic_reference_history | 0.6443 | 0.6387 | 1.3128 | 0.7206 | 610.6 | 0.0 | 0.0 |
| 10 | B_ridge | closed_loop | 0.6468 | 0.6414 | 1.3141 | 0.7210 | 610.6 | 0.0 | 0.0 |
| 10 | B_ridge | optimistic_reference_history | 0.6441 | 0.6386 | 1.3150 | 0.7195 | 610.6 | 0.0 | 0.0 |
| 10 | B_ridge_delay1 | closed_loop | 0.6428 | 0.6372 | 1.3202 | 0.7179 | 610.6 | 610.6 | 0.0 |
| 10 | B_ridge_delay2 | closed_loop | 0.6432 | 0.6378 | 1.3348 | 0.7174 | 610.6 | 610.5 | 0.1 |
| 10 | C_mlp_utility | closed_loop | 0.6410 | 0.6354 | 1.3172 | 0.7168 | 610.6 | 0.0 | 0.0 |
| 10 | C_mlp_utility | optimistic_reference_history | 0.6439 | 0.6384 | 1.3174 | 0.7191 | 610.6 | 0.0 | 0.0 |
| 10 | D_oracle_imitation | closed_loop | 0.6435 | 0.6379 | 1.3120 | 0.7191 | 610.6 | 0.0 | 0.0 |
| 10 | D_oracle_imitation | optimistic_reference_history | 0.6454 | 0.6398 | 1.3121 | 0.7213 | 610.6 | 0.0 | 0.0 |
| 10 | optimized_periodic_delay1 | closed_loop | 0.6416 | 0.6360 | 1.3311 | 0.7173 | 610.6 | 610.5 | 0.1 |
| 10 | optimized_periodic_delay2 | closed_loop | 0.6380 | 0.6324 | 1.3424 | 0.7145 | 610.6 | 610.5 | 0.1 |

## 7. PB-N5 paired comparisons (frozen bootstrap)

All paired comparisons (rotation/K-specific; raw participant-level deltas anonymous and sorted in public JSON/CSV; participant IDs only private):

| Rot | K | Comparison | Learned | Baseline | Mode | Mean delta | 95% bootstrap CI | Pos/Neg/Zero | Cohen dz |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.001024 | [-0.002598, 0.000320] | 1/4/0 | -0.553 |
| 0 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.001421 | [-0.004007, 0.001473] | 2/3/0 | -0.407 |
| 0 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | 0.000587 | [-0.004122, 0.005690] | 2/3/0 | 0.094 |
| 0 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.000056 | [-0.001890, 0.001616] | 2/3/0 | -0.025 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | fixed_periodic_offset_1 | closed_loop | -0.001766 | [-0.004642, 0.001111] | 2/3/0 | -0.473 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | -0.000533 | [-0.003083, 0.001645] | 3/2/0 | -0.181 |
| 0 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.000754 | [-0.003498, 0.001593] | 3/2/0 | -0.220 |
| 0 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.001151 | [-0.004041, 0.002212] | 2/3/0 | -0.290 |
| 0 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.000857 | [-0.002028, 0.004002] | 2/3/0 | 0.223 |
| 0 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | 0.000214 | [-0.001714, 0.001879] | 3/2/0 | 0.093 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | fixed_periodic_offset_1 | closed_loop | -0.001496 | [-0.003288, 0.000524] | 1/4/0 | -0.625 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | -0.001201 | [-0.005600, 0.002788] | 2/3/0 | -0.232 |
| 0 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.004722 | [-0.009580, -0.000932] | 1/4/0 | -0.814 |
| 0 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.005119 | [-0.009501, -0.000532] | 1/4/0 | -0.952 |
| 0 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.003111 | [-0.005943, 0.000595] | 1/4/0 | -0.737 |
| 0 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.003754 | [-0.007581, -0.000568] | 1/4/0 | -0.791 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | fixed_periodic_offset_1 | closed_loop | -0.005464 | [-0.008501, -0.002353] | 1/4/0 | -1.390 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.002056 | [-0.002179, 0.006495] | 3/2/0 | 0.351 |
| 0 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.001309 | [-0.003840, 0.000760] | 1/4/0 | -0.427 |
| 0 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.001706 | [-0.005684, 0.002273] | 2/3/0 | -0.334 |
| 0 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.000303 | [-0.004836, 0.006531] | 2/3/0 | 0.041 |
| 0 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.000341 | [-0.002924, 0.002383] | 3/2/0 | -0.101 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | fixed_periodic_offset_1 | closed_loop | -0.002050 | [-0.005591, 0.002075] | 1/4/0 | -0.410 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.000336 | [-0.002754, 0.002038] | 2/3/0 | -0.114 |
| 0 | 2 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | -0.002121 | [-0.003216, -0.001025] | 0/5/0 | -1.473 |
| 0 | 2 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | -0.002517 | [-0.005891, 0.000399] | 2/3/0 | -0.631 |
| 0 | 2 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.000509 | [-0.004910, 0.004566] | 2/3/0 | -0.082 |
| 0 | 2 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.001152 | [-0.002964, 0.000658] | 1/4/0 | -0.535 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | fixed_periodic_offset_1 | closed_loop | -0.002862 | [-0.006222, 0.000374] | 1/4/0 | -0.711 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.001174 | [-0.000414, 0.002734] | 4/1/0 | 0.588 |
| 0 | 2 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.002870 | [-0.005247, -0.000377] | 1/4/0 | -0.933 |
| 0 | 2 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | -0.003267 | [-0.007338, 0.000665] | 1/4/0 | -0.622 |
| 0 | 2 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.001258 | [-0.006350, 0.004117] | 2/3/0 | -0.187 |
| 0 | 2 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.001902 | [-0.004185, 0.000381] | 2/3/0 | -0.650 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | fixed_periodic_offset_1 | closed_loop | -0.003611 | [-0.007105, -0.000118] | 2/3/0 | -0.798 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.001396 | [-0.002184, 0.003790] | 4/1/0 | 0.353 |
| 0 | 2 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.002877 | [-0.006252, 0.000350] | 1/4/0 | -0.691 |
| 0 | 2 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | -0.003273 | [-0.005865, -0.000192] | 1/4/0 | -0.873 |
| 0 | 2 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.001265 | [-0.003473, 0.000444] | 2/3/0 | -0.502 |
| 0 | 2 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.001908 | [-0.004487, 0.000733] | 1/4/0 | -0.559 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | fixed_periodic_offset_1 | closed_loop | -0.003618 | [-0.005679, -0.001173] | 1/4/0 | -1.279 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.000572 | [-0.002650, 0.004590] | 3/2/0 | 0.118 |
| 0 | 2 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.003702 | [-0.007515, -0.000049] | 1/4/0 | -0.735 |
| 0 | 2 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | -0.004099 | [-0.008005, 0.000346] | 1/4/0 | -0.752 |
| 0 | 2 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.002091 | [-0.005071, 0.001701] | 1/4/0 | -0.475 |
| 0 | 2 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.002734 | [-0.005801, 0.000124] | 1/4/0 | -0.709 |
| 0 | 2 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | fixed_periodic_offset_1 | closed_loop | -0.004444 | [-0.006933, -0.001342] | 1/4/0 | -1.239 |
| 0 | 2 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.001735 | [-0.001264, 0.005061] | 2/3/0 | 0.424 |
| 0 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | 0.000826 | [-0.003029, 0.003559] | 4/1/0 | 0.189 |
| 0 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.000337 | [-0.002634, 0.001950] | 3/2/0 | -0.108 |
| 0 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.003711 | [-0.006000, -0.001110] | 1/4/0 | -1.205 |
| 0 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.009447 | [-0.014739, -0.004156] | 0/5/0 | -1.367 |
| 0 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.002091 | [-0.003861, -0.000231] | 1/4/0 | -0.893 |
| 0 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.008056 | [-0.014869, -0.001238] | 1/4/0 | -0.912 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.002983 | [-0.007330, 0.002410] | 1/4/0 | -0.485 |
| 0 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.002889 | [-0.005033, 0.000125] | 1/4/0 | -0.855 |
| 0 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.002546 | [-0.004520, -0.000717] | 1/4/0 | -1.020 |
| 0 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.000458 | [-0.002930, 0.002015] | 3/2/0 | -0.141 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.002983 | [-0.007330, 0.002410] | 1/4/0 | -0.485 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.001796 | [-0.003004, 0.006000] | 3/2/0 | 0.302 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.001211 | [-0.004093, 0.001560] | 1/4/0 | -0.338 |
| 0 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.001117 | [-0.007960, 0.005364] | 2/3/0 | -0.125 |
| 0 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.000775 | [-0.004607, 0.002990] | 2/3/0 | -0.156 |
| 0 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | 0.001314 | [-0.003789, 0.006122] | 3/2/0 | 0.208 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.001211 | [-0.004093, 0.001560] | 1/4/0 | -0.338 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.000877 | [-0.002888, 0.004131] | 3/2/0 | 0.197 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.001297 | [-0.000985, 0.003296] | 3/2/0 | 0.470 |
| 0 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | 0.001391 | [-0.004099, 0.006010] | 3/2/0 | 0.210 |
| 0 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.001734 | [-0.000625, 0.003724] | 4/1/0 | 0.593 |
| 0 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.003823 | [0.000095, 0.007550] | 3/2/0 | 0.803 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.001297 | [-0.000985, 0.003296] | 3/2/0 | 0.470 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | -0.001782 | [-0.003598, 0.000160] | 1/4/0 | -0.776 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.002408 | [-0.009503, 0.004688] | 2/3/0 | -0.266 |
| 0 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.002314 | [-0.005709, 0.001448] | 2/3/0 | -0.499 |
| 0 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.001971 | [-0.007379, 0.003259] | 3/2/0 | -0.293 |
| 0 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.000117 | [-0.004585, 0.004955] | 3/2/0 | 0.018 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.002408 | [-0.009503, 0.004688] | 2/3/0 | -0.266 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.001418 | [-0.003466, 0.006301] | 2/3/0 | 0.226 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | optimized_periodic_offset | closed_loop | -0.003102 | [-0.007566, 0.000921] | 2/3/0 | -0.563 |
| 0 | 3 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | -0.003008 | [-0.008338, 0.001867] | 2/3/0 | -0.463 |
| 0 | 3 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.002666 | [-0.006600, 0.001269] | 2/3/0 | -0.521 |
| 0 | 3 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.000577 | [-0.004936, 0.004840] | 2/3/0 | -0.091 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | optimized_periodic_offset | closed_loop | -0.003102 | [-0.007566, 0.000921] | 2/3/0 | -0.563 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.003742 | [0.000457, 0.007431] | 4/1/0 | 0.814 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | optimized_periodic_offset | closed_loop | -0.002056 | [-0.006190, 0.002620] | 2/3/0 | -0.369 |
| 0 | 3 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | -0.001961 | [-0.006447, 0.000797] | 2/3/0 | -0.399 |
| 0 | 3 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.001619 | [-0.004259, 0.001594] | 1/4/0 | -0.429 |
| 0 | 3 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | 0.000470 | [-0.001852, 0.003282] | 2/3/0 | 0.139 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | optimized_periodic_offset | closed_loop | -0.002056 | [-0.006190, 0.002620] | 2/3/0 | -0.369 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.000851 | [-0.002143, 0.003353] | 3/2/0 | 0.244 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.004069 | [-0.009758, 0.000182] | 2/3/0 | -0.629 |
| 0 | 3 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | -0.003975 | [-0.008407, 0.000219] | 1/4/0 | -0.734 |
| 0 | 3 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.003632 | [-0.007985, 0.000439] | 1/4/0 | -0.696 |
| 0 | 3 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.001544 | [-0.005494, 0.004113] | 1/4/0 | -0.252 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.004069 | [-0.009758, 0.000182] | 2/3/0 | -0.629 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.003282 | [0.000322, 0.007799] | 4/1/0 | 0.671 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.000774 | [-0.004335, 0.005884] | 3/2/0 | 0.120 |
| 0 | 3 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | 0.000868 | [-0.006442, 0.007581] | 3/2/0 | 0.098 |
| 0 | 3 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.001211 | [-0.003690, 0.006111] | 2/3/0 | 0.187 |
| 0 | 3 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.003300 | [-0.001435, 0.008136] | 4/1/0 | 0.523 |
| 0 | 3 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.000774 | [-0.004335, 0.005884] | 3/2/0 | 0.120 |
| 0 | 3 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.000000 | [-0.003888, 0.003283] | 3/2/0 | -0.000 |
| 0 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.004843 | [-0.010059, 0.000525] | 2/3/0 | -0.704 |
| 0 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.001561 | [-0.004383, 0.000541] | 2/3/0 | -0.497 |
| 0 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.001586 | [-0.005213, 0.001754] | 2/3/0 | -0.353 |
| 0 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.007522 | [-0.013267, 0.000227] | 1/4/0 | -0.874 |
| 0 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.002594 | [-0.005427, -0.000310] | 1/4/0 | -0.784 |
| 0 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.009062 | [-0.014970, -0.003153] | 0/5/0 | -1.222 |
| 0 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.006178 | [-0.010826, -0.001530] | 0/5/0 | -1.052 |
| 0 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.008567 | [-0.012499, -0.003970] | 0/5/0 | -1.648 |
| 0 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.005687 | [-0.010695, -0.001931] | 0/5/0 | -0.989 |
| 0 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.006775 | [-0.009953, -0.004284] | 0/5/0 | -1.832 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | fixed_periodic_offset_3 | closed_loop | -0.010161 | [-0.015062, -0.004844] | 0/5/0 | -1.544 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.003473 | [-0.002843, 0.008973] | 4/1/0 | 0.442 |
| 0 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.001448 | [-0.008300, 0.005404] | 2/3/0 | -0.160 |
| 0 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.003836 | [-0.013292, 0.005660] | 2/3/0 | -0.297 |
| 0 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.000956 | [-0.007256, 0.004605] | 3/2/0 | -0.121 |
| 0 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.002044 | [-0.009217, 0.005141] | 2/3/0 | -0.218 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | fixed_periodic_offset_3 | closed_loop | -0.005430 | [-0.011645, 0.001519] | 1/4/0 | -0.612 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.001746 | [-0.002485, 0.005944] | 3/2/0 | 0.320 |
| 0 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.001742 | [-0.006189, 0.003332] | 2/3/0 | -0.280 |
| 0 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.004131 | [-0.006986, -0.000933] | 1/4/0 | -1.077 |
| 0 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.001251 | [-0.007143, 0.003283] | 3/2/0 | -0.191 |
| 0 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.002339 | [-0.006398, 0.002404] | 2/3/0 | -0.423 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | fixed_periodic_offset_3 | closed_loop | -0.005725 | [-0.009474, -0.001976] | 0/5/0 | -1.179 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.001625 | [-0.001770, 0.005703] | 2/3/0 | 0.322 |
| 0 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | 0.000597 | [-0.007543, 0.008736] | 2/3/0 | 0.057 |
| 0 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.001792 | [-0.008242, 0.006719] | 1/4/0 | -0.178 |
| 0 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.001089 | [-0.004234, 0.006691] | 2/3/0 | 0.153 |
| 0 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.000000 | [-0.006823, 0.007271] | 2/3/0 | 0.000 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | fixed_periodic_offset_3 | closed_loop | -0.003386 | [-0.012116, 0.004084] | 2/3/0 | -0.332 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.001602 | [-0.007179, 0.005322] | 2/3/0 | -0.199 |
| 0 | 5 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | -0.001229 | [-0.005891, 0.003977] | 2/3/0 | -0.196 |
| 0 | 5 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | -0.003618 | [-0.006110, -0.000620] | 1/4/0 | -1.037 |
| 0 | 5 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.000737 | [-0.004095, 0.002564] | 3/2/0 | -0.159 |
| 0 | 5 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.001826 | [-0.004330, 0.001662] | 1/4/0 | -0.466 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | fixed_periodic_offset_3 | closed_loop | -0.005212 | [-0.010153, -0.000673] | 1/4/0 | -0.870 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.004056 | [-0.000326, 0.008437] | 3/2/0 | 0.729 |
| 0 | 5 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.002262 | [-0.007447, 0.002223] | 2/3/0 | -0.376 |
| 0 | 5 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | -0.004651 | [-0.012800, 0.003498] | 2/3/0 | -0.432 |
| 0 | 5 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.001770 | [-0.005484, 0.002007] | 2/3/0 | -0.365 |
| 0 | 5 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.002859 | [-0.006482, 0.001372] | 2/3/0 | -0.564 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | fixed_periodic_offset_3 | closed_loop | -0.006245 | [-0.012795, -0.000142] | 1/4/0 | -0.769 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.001293 | [-0.004122, 0.006708] | 2/3/0 | 0.184 |
| 0 | 5 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.000098 | [-0.005522, 0.006196] | 2/3/0 | -0.013 |
| 0 | 5 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | -0.002486 | [-0.012361, 0.006740] | 2/3/0 | -0.212 |
| 0 | 5 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | 0.000394 | [-0.004382, 0.004856] | 2/3/0 | 0.068 |
| 0 | 5 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.000694 | [-0.005499, 0.005327] | 2/3/0 | -0.099 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | fixed_periodic_offset_3 | closed_loop | -0.004080 | [-0.011749, 0.003588] | 2/3/0 | -0.411 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | -0.001195 | [-0.006812, 0.004002] | 3/2/0 | -0.174 |
| 0 | 5 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.001882 | [-0.006224, 0.002452] | 3/2/0 | -0.327 |
| 0 | 5 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | -0.004271 | [-0.009129, 0.000644] | 1/4/0 | -0.723 |
| 0 | 5 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.001390 | [-0.003209, 0.000605] | 1/4/0 | -0.585 |
| 0 | 5 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.002479 | [-0.005636, 0.000120] | 1/4/0 | -0.650 |
| 0 | 5 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | fixed_periodic_offset_3 | closed_loop | -0.005865 | [-0.010997, -0.000205] | 1/4/0 | -0.859 |
| 0 | 5 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.003270 | [-0.000962, 0.007807] | 4/1/0 | 0.583 |
| 0 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | 0.001784 | [-0.003370, 0.006096] | 4/1/0 | 0.301 |
| 0 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.002681 | [-0.003751, -0.001564] | 0/5/0 | -1.942 |
| 0 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.000863 | [-0.004883, 0.002717] | 3/2/0 | -0.177 |
| 0 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.002862 | [-0.006366, 0.002026] | 1/4/0 | -0.498 |
| 0 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.003117 | [-0.010002, 0.003767] | 2/3/0 | -0.352 |
| 0 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.003714 | [-0.010293, 0.003254] | 2/3/0 | -0.417 |
| 0 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.007354 | [-0.013470, -0.001919] | 1/4/0 | -1.005 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.009406 | [-0.020630, 0.002068] | 2/3/0 | -0.644 |
| 0 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.001479 | [-0.010451, 0.010055] | 2/3/0 | -0.112 |
| 0 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.002323 | [-0.010374, 0.008835] | 1/4/0 | -0.182 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.009406 | [-0.020630, 0.002068] | 2/3/0 | -0.644 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.004051 | [-0.000804, 0.010498] | 3/2/0 | 0.559 |
| 0 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.000325 | [-0.009020, 0.008369] | 2/3/0 | -0.029 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.002378 | [-0.005228, 0.000910] | 1/4/0 | -0.608 |
| 0 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.005549 | [0.002956, 0.008410] | 5/0/0 | 1.624 |
| 0 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | 0.004705 | [-0.000057, 0.009466] | 4/1/0 | 0.776 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.002378 | [-0.005228, 0.000910] | 1/4/0 | -0.608 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | -0.002847 | [-0.012982, 0.007340] | 3/2/0 | -0.221 |
| 0 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.001973 | [-0.007122, 0.002537] | 1/4/0 | -0.333 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.004026 | [-0.011855, 0.003802] | 2/3/0 | -0.403 |
| 0 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.003901 | [-0.002068, 0.011353] | 2/3/0 | 0.463 |
| 0 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.003057 | [-0.002696, 0.010552] | 3/2/0 | 0.364 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.004026 | [-0.011855, 0.003802] | 2/3/0 | -0.403 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.001405 | [-0.003098, 0.005970] | 4/1/0 | 0.251 |
| 0 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.002397 | [-0.008838, 0.004311] | 2/3/0 | -0.278 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.004449 | [-0.011558, 0.002254] | 1/4/0 | -0.543 |
| 0 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.003478 | [-0.002660, 0.010536] | 3/2/0 | 0.415 |
| 0 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.002634 | [-0.005504, 0.010574] | 3/2/0 | 0.264 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.004449 | [-0.011558, 0.002254] | 1/4/0 | -0.543 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.000531 | [-0.006368, 0.005306] | 3/2/0 | -0.071 |
| 0 | 10 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | -0.004111 | [-0.009210, 0.001272] | 2/3/0 | -0.599 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.006164 | [-0.015832, 0.002413] | 1/4/0 | -0.543 |
| 0 | 10 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | 0.001763 | [-0.005067, 0.007142] | 4/1/0 | 0.223 |
| 0 | 10 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | 0.000919 | [-0.002492, 0.003510] | 3/2/0 | 0.243 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.006164 | [-0.015832, 0.002413] | 1/4/0 | -0.543 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.003229 | [-0.002865, 0.011648] | 3/2/0 | 0.342 |
| 0 | 10 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.003974 | [-0.008996, 0.000933] | 1/4/0 | -0.597 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.006027 | [-0.013844, 0.001225] | 1/4/0 | -0.599 |
| 0 | 10 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | 0.001900 | [-0.004127, 0.007928] | 3/2/0 | 0.248 |
| 0 | 10 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | 0.001056 | [-0.002894, 0.005571] | 3/2/0 | 0.198 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.006027 | [-0.013844, 0.001225] | 1/4/0 | -0.599 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.001777 | [-0.005107, 0.008661] | 2/3/0 | 0.202 |
| 0 | 10 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.003413 | [-0.005091, -0.001908] | 0/5/0 | -1.684 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.005466 | [-0.016932, 0.004492] | 3/2/0 | -0.400 |
| 0 | 10 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | 0.002462 | [-0.006332, 0.009977] | 3/2/0 | 0.240 |
| 0 | 10 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | 0.001618 | [-0.004262, 0.008177] | 2/3/0 | 0.200 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.005466 | [-0.016932, 0.004492] | 3/2/0 | -0.400 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.002103 | [-0.002087, 0.006025] | 4/1/0 | 0.406 |
| 0 | 10 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.003387 | [-0.011216, 0.003635] | 2/3/0 | -0.340 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.005440 | [-0.011854, 0.001594] | 2/3/0 | -0.631 |
| 0 | 10 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.002487 | [-0.005142, 0.009636] | 4/1/0 | 0.278 |
| 0 | 10 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.001643 | [-0.006008, 0.009690] | 3/2/0 | 0.161 |
| 0 | 10 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.005440 | [-0.011854, 0.001594] | 2/3/0 | -0.631 |
| 0 | 10 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.003217 | [-0.003957, 0.010398] | 3/2/0 | 0.342 |
| 0 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.000025 | [-0.009059, 0.009061] | 2/3/0 | -0.002 |
| 0 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.001139 | [-0.005673, 0.002482] | 3/2/0 | -0.220 |
| 0 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.000212 | [-0.004016, 0.003547] | 3/2/0 | -0.043 |
| 0 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.007858 | [-0.013845, -0.001067] | 1/4/0 | -0.914 |
| 0 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.003536 | [-0.006824, -0.000248] | 1/4/0 | -0.840 |
| 0 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.005637 | [-0.008782, -0.001167] | 1/4/0 | -1.120 |
| 1 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.000790 | [-0.001505, -0.000368] | 0/4/0 | -1.119 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.002710 | [-0.006692, 0.000813] | 1/3/0 | -0.577 |
| 1 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | 0.003808 | [0.001223, 0.006394] | 4/0/0 | 1.202 |
| 1 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | 0.001202 | [-0.001066, 0.004455] | 2/2/0 | 0.351 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.002710 | [-0.006692, 0.000813] | 1/3/0 | -0.577 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | -0.001118 | [-0.002990, 0.000869] | 1/3/0 | -0.461 |
| 1 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.002044 | [-0.006624, 0.002195] | 1/3/0 | -0.422 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.003964 | [-0.005461, -0.001664] | 0/4/0 | -1.733 |
| 1 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.002554 | [-0.001321, 0.006430] | 3/1/0 | 0.536 |
| 1 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.000052 | [-0.001762, 0.001657] | 2/2/0 | -0.025 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.003964 | [-0.005461, -0.001664] | 0/4/0 | -1.733 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.001377 | [-0.003887, 0.006642] | 2/2/0 | 0.217 |
| 1 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.003586 | [-0.005737, -0.000775] | 1/3/0 | -1.169 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.005506 | [-0.008509, -0.002503] | 0/4/0 | -1.461 |
| 1 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.001013 | [-0.002736, 0.003695] | 3/1/0 | 0.268 |
| 1 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.001594 | [-0.004841, 0.001518] | 1/3/0 | -0.411 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.005506 | [-0.008509, -0.002503] | 0/4/0 | -1.461 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.002656 | [-0.001804, 0.006305] | 3/1/0 | 0.543 |
| 1 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.000438 | [-0.003603, 0.002728] | 2/2/0 | -0.111 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.002358 | [-0.005698, 0.000332] | 1/3/0 | -0.644 |
| 1 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.004161 | [0.002250, 0.006072] | 4/0/0 | 1.864 |
| 1 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.001554 | [-0.000636, 0.003744] | 2/2/0 | 0.591 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.002358 | [-0.005698, 0.000332] | 1/3/0 | -0.644 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.001530 | [-0.005883, 0.002824] | 2/2/0 | -0.295 |
| 1 | 2 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | 0.000000 | [0.000000, 0.000000] | 0/0/4 | 0.000 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.001920 | [-0.005861, 0.001895] | 2/2/0 | -0.393 |
| 1 | 2 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | 0.004598 | [0.001720, 0.007608] | 4/0/0 | 1.235 |
| 1 | 2 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | 0.001992 | [-0.000568, 0.004823] | 2/2/0 | 0.592 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.001920 | [-0.005861, 0.001895] | 2/2/0 | -0.393 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.000000 | [0.000000, 0.000000] | 0/0/4 | 0.000 |
| 1 | 2 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | 0.000473 | [-0.001345, 0.002240] | 2/2/0 | 0.209 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.001447 | [-0.005029, 0.001469] | 1/3/0 | -0.388 |
| 1 | 2 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | 0.005072 | [0.003741, 0.006555] | 4/0/0 | 3.119 |
| 1 | 2 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | 0.002465 | [0.000452, 0.004814] | 4/0/0 | 0.904 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.001447 | [-0.005029, 0.001469] | 1/3/0 | -0.388 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | -0.001951 | [-0.004661, 0.000905] | 1/3/0 | -0.558 |
| 1 | 2 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.002767 | [-0.007017, 0.000698] | 1/3/0 | -0.628 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.004688 | [-0.009148, 0.000636] | 1/3/0 | -0.833 |
| 1 | 2 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | 0.001831 | [-0.002493, 0.008249] | 2/2/0 | 0.283 |
| 1 | 2 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.000776 | [-0.002979, 0.002681] | 1/3/0 | -0.222 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.004688 | [-0.009148, 0.000636] | 1/3/0 | -0.833 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.001647 | [-0.000598, 0.005620] | 2/2/0 | 0.414 |
| 1 | 2 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.002075 | [-0.000740, 0.004889] | 3/1/0 | 0.591 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | 0.000154 | [-0.001686, 0.001524] | 3/1/0 | 0.082 |
| 1 | 2 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.006673 | [0.004270, 0.009140] | 4/0/0 | 2.305 |
| 1 | 2 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.004066 | [0.003569, 0.004482] | 4/0/0 | 7.262 |
| 1 | 2 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | 0.000154 | [-0.001686, 0.001524] | 3/1/0 | 0.082 |
| 1 | 2 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.002822 | [-0.006515, 0.000870] | 2/2/0 | -0.633 |
| 1 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.004842 | [-0.007462, -0.000888] | 1/3/0 | -1.200 |
| 1 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.000373 | [-0.000807, -0.000006] | 1/3/0 | -0.756 |
| 1 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.000762 | [-0.003088, 0.003578] | 1/3/0 | -0.174 |
| 1 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.011640 | [-0.019275, -0.006486] | 0/4/0 | -1.438 |
| 1 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.004053 | [-0.009430, 0.003398] | 1/3/0 | -0.505 |
| 1 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.013638 | [-0.019516, -0.007761] | 0/4/0 | -1.930 |
| 1 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.003565 | [-0.005041, -0.001998] | 0/4/0 | -1.867 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.007688 | [-0.009187, -0.005877] | 0/4/0 | -3.826 |
| 1 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.004379 | [-0.006981, -0.001777] | 0/4/0 | -1.422 |
| 1 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.003033 | [-0.004441, -0.001624] | 0/4/0 | -1.697 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.007688 | [-0.009187, -0.005877] | 0/4/0 | -3.826 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.000313 | [-0.001988, 0.002584] | 2/2/0 | 0.108 |
| 1 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | 0.002321 | [-0.002144, 0.007217] | 3/1/0 | 0.406 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.001802 | [-0.008138, 0.003801] | 1/3/0 | -0.266 |
| 1 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.001506 | [-0.004348, 0.005444] | 3/1/0 | 0.254 |
| 1 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | 0.002853 | [-0.003460, 0.007492] | 3/1/0 | 0.453 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.001802 | [-0.008138, 0.003801] | 1/3/0 | -0.266 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | -0.003780 | [-0.006864, -0.000227] | 1/3/0 | -0.964 |
| 1 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.001507 | [-0.005493, 0.006745] | 3/1/0 | 0.200 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.002616 | [-0.009783, 0.003029] | 1/3/0 | -0.355 |
| 1 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.000693 | [-0.004169, 0.004398] | 3/1/0 | 0.142 |
| 1 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.002040 | [-0.004587, 0.006687] | 3/1/0 | 0.291 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.002616 | [-0.009783, 0.003029] | 1/3/0 | -0.355 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | -0.003291 | [-0.007781, 0.002448] | 1/3/0 | -0.518 |
| 1 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.001335 | [-0.004503, 0.001648] | 2/2/0 | -0.344 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.005458 | [-0.008834, -0.002861] | 0/4/0 | -1.544 |
| 1 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.002149 | [-0.004297, 0.000271] | 1/3/0 | -0.756 |
| 1 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.000802 | [-0.004004, 0.001524] | 2/2/0 | -0.236 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.005458 | [-0.008834, -0.002861] | 0/4/0 | -1.544 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.000209 | [-0.004256, 0.003851] | 2/2/0 | -0.041 |
| 1 | 3 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | 0.000000 | [0.000000, 0.000000] | 0/0/4 | 0.000 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.004123 | [-0.005992, -0.002495] | 0/4/0 | -2.142 |
| 1 | 3 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.000814 | [-0.004892, 0.003264] | 2/2/0 | -0.165 |
| 1 | 3 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | 0.000533 | [-0.001574, 0.003025] | 2/2/0 | 0.187 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.004123 | [-0.005992, -0.002495] | 0/4/0 | -2.142 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.000029 | [-0.000011, 0.000099] | 1/1/2 | 0.426 |
| 1 | 3 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.001389 | [-0.006509, 0.003260] | 2/2/0 | -0.243 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.005512 | [-0.009558, -0.000769] | 1/3/0 | -1.116 |
| 1 | 3 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.002204 | [-0.004176, -0.000147] | 1/3/0 | -0.911 |
| 1 | 3 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.000857 | [-0.003557, 0.002518] | 1/3/0 | -0.243 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.005512 | [-0.009558, -0.000769] | 1/3/0 | -1.116 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | -0.000459 | [-0.004683, 0.003832] | 2/2/0 | -0.085 |
| 1 | 3 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | 0.001173 | [-0.000388, 0.002631] | 3/1/0 | 0.620 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.002950 | [-0.006298, -0.001036] | 0/4/0 | -0.881 |
| 1 | 3 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | 0.000359 | [-0.004419, 0.005136] | 2/2/0 | 0.065 |
| 1 | 3 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | 0.001706 | [-0.001543, 0.004512] | 3/1/0 | 0.453 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.002950 | [-0.006298, -0.001036] | 0/4/0 | -0.881 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | -0.003023 | [-0.004114, -0.001644] | 0/4/0 | -1.963 |
| 1 | 3 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.002408 | [-0.005916, 0.000818] | 1/3/0 | -0.643 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.006531 | [-0.008409, -0.005176] | 0/4/0 | -3.382 |
| 1 | 3 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.003223 | [-0.006739, -0.000391] | 1/3/0 | -0.821 |
| 1 | 3 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.001876 | [-0.002898, -0.000854] | 0/4/0 | -1.469 |
| 1 | 3 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.006531 | [-0.008409, -0.005176] | 0/4/0 | -3.382 |
| 1 | 3 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.001394 | [-0.001051, 0.003403] | 3/1/0 | 0.514 |
| 1 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | 0.003581 | [-0.000989, 0.006975] | 3/1/0 | 0.754 |
| 1 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.000836 | [-0.002911, 0.000489] | 2/2/0 | -0.401 |
| 1 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.001693 | [-0.007559, 0.004174] | 2/2/0 | -0.228 |
| 1 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.012354 | [-0.020443, -0.003626] | 1/3/0 | -1.231 |
| 1 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | 0.000381 | [-0.001807, 0.002568] | 2/2/0 | 0.148 |
| 1 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.007461 | [-0.011624, -0.002654] | 1/3/0 | -1.338 |
| 1 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.004759 | [-0.010015, 0.000496] | 2/2/0 | -0.775 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.009164 | [-0.013582, -0.004345] | 0/4/0 | -1.588 |
| 1 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | 0.000665 | [-0.006808, 0.008138] | 2/2/0 | 0.075 |
| 1 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.003538 | [-0.006967, -0.000509] | 1/3/0 | -0.879 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.009164 | [-0.013582, -0.004345] | 0/4/0 | -1.588 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.004167 | [0.000754, 0.009320] | 4/0/0 | 0.774 |
| 1 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.006561 | [-0.013391, 0.000270] | 1/3/0 | -0.829 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.010965 | [-0.014710, -0.005567] | 0/4/0 | -1.926 |
| 1 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.001136 | [-0.008426, 0.006154] | 2/2/0 | -0.126 |
| 1 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.005340 | [-0.009945, -0.000735] | 0/4/0 | -0.928 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.010965 | [-0.014710, -0.005567] | 0/4/0 | -1.926 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.006909 | [0.001063, 0.012755] | 3/1/0 | 0.945 |
| 1 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.007021 | [-0.011890, -0.002361] | 0/4/0 | -1.171 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.011426 | [-0.016390, -0.006462] | 0/4/0 | -1.975 |
| 1 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.001597 | [-0.007500, 0.004306] | 2/2/0 | -0.220 |
| 1 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.005801 | [-0.008235, -0.003366] | 0/4/0 | -2.063 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.011426 | [-0.016390, -0.006462] | 0/4/0 | -1.975 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.007609 | [0.004823, 0.011694] | 4/0/0 | 1.792 |
| 1 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.003810 | [-0.008799, 0.000925] | 1/3/0 | -0.681 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.008215 | [-0.012132, -0.004298] | 0/4/0 | -1.791 |
| 1 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.001614 | [-0.003237, 0.006466] | 2/2/0 | 0.281 |
| 1 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.002589 | [-0.004209, -0.000215] | 1/3/0 | -1.029 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.008215 | [-0.012132, -0.004298] | 0/4/0 | -1.791 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.003797 | [0.000350, 0.008752] | 3/1/0 | 0.729 |
| 1 | 5 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | -0.004399 | [-0.012189, 0.003392] | 2/2/0 | -0.479 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.008803 | [-0.020337, 0.002650] | 1/3/0 | -0.603 |
| 1 | 5 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | 0.001026 | [-0.012372, 0.009637] | 3/1/0 | 0.074 |
| 1 | 5 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.003178 | [-0.009927, 0.003290] | 2/2/0 | -0.380 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.008803 | [-0.020337, 0.002650] | 1/3/0 | -0.603 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.008690 | [-0.001141, 0.018520] | 3/1/0 | 0.746 |
| 1 | 5 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.006819 | [-0.011513, -0.002281] | 0/4/0 | -1.254 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.011224 | [-0.013816, -0.008632] | 0/4/0 | -3.471 |
| 1 | 5 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.001395 | [-0.009341, 0.006551] | 2/2/0 | -0.148 |
| 1 | 5 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.005599 | [-0.010525, -0.001595] | 0/4/0 | -1.008 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.011224 | [-0.013816, -0.008632] | 0/4/0 | -3.471 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.006182 | [0.003154, 0.008709] | 4/0/0 | 1.913 |
| 1 | 5 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | 0.001026 | [-0.006772, 0.008681] | 2/2/0 | 0.104 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.003379 | [-0.010807, 0.004730] | 1/3/0 | -0.348 |
| 1 | 5 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | 0.006451 | [-0.000929, 0.016461] | 3/1/0 | 0.597 |
| 1 | 5 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | 0.002247 | [-0.003182, 0.008173] | 2/2/0 | 0.316 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.003379 | [-0.010807, 0.004730] | 1/3/0 | -0.348 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | -0.001766 | [-0.007621, 0.005065] | 1/3/0 | -0.224 |
| 1 | 5 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.002916 | [-0.003431, 0.010397] | 2/2/0 | 0.340 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.001489 | [-0.003562, 0.000584] | 1/3/0 | -0.572 |
| 1 | 5 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.008340 | [0.001441, 0.014567] | 3/1/0 | 1.014 |
| 1 | 5 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.004136 | [-0.002600, 0.010489] | 3/1/0 | 0.562 |
| 1 | 5 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.001489 | [-0.003562, 0.000584] | 1/3/0 | -0.572 |
| 1 | 5 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.000215 | [-0.006096, 0.004545] | 2/2/0 | -0.032 |
| 1 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.001889 | [-0.009182, 0.005403] | 2/2/0 | -0.218 |
| 1 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.003440 | [-0.005484, -0.001397] | 0/4/0 | -1.450 |
| 1 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | 0.000227 | [-0.002118, 0.002571] | 2/2/0 | 0.077 |
| 1 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.003897 | [-0.009313, 0.001520] | 2/2/0 | -0.586 |
| 1 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.006149 | [-0.008436, -0.003902] | 0/4/0 | -2.147 |
| 1 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.004897 | [-0.015382, 0.004715] | 2/2/0 | -0.389 |
| 1 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.001564 | [-0.002820, -0.000307] | 1/3/0 | -1.039 |
| 1 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.005313 | [-0.014277, 0.001872] | 2/2/0 | -0.529 |
| 1 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.000139 | [-0.007513, 0.005902] | 2/2/0 | -0.017 |
| 1 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.002243 | [-0.005575, 0.002480] | 1/3/0 | -0.457 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | fixed_periodic_offset_4 | closed_loop | -0.006450 | [-0.014912, 0.001986] | 2/2/0 | -0.604 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.006980 | [0.003336, 0.011281] | 4/0/0 | 1.546 |
| 1 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | 0.000777 | [-0.008162, 0.006092] | 3/1/0 | 0.086 |
| 1 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.002972 | [-0.010793, 0.004849] | 2/2/0 | -0.300 |
| 1 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.002202 | [-0.003374, 0.007777] | 2/2/0 | 0.328 |
| 1 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | 0.000098 | [-0.003610, 0.003038] | 3/1/0 | 0.025 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | fixed_periodic_offset_4 | closed_loop | -0.004109 | [-0.010885, 0.003712] | 1/3/0 | -0.488 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.006122 | [-0.001784, 0.015359] | 3/1/0 | 0.639 |
| 1 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.000775 | [-0.002422, 0.003972] | 2/2/0 | 0.193 |
| 1 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.002974 | [-0.015290, 0.006366] | 2/2/0 | -0.225 |
| 1 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.002200 | [-0.007089, 0.011489] | 2/2/0 | 0.185 |
| 1 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.000096 | [-0.005581, 0.008658] | 1/3/0 | 0.011 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | fixed_periodic_offset_4 | closed_loop | -0.004111 | [-0.015310, 0.007317] | 1/3/0 | -0.311 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.002397 | [-0.002044, 0.007275] | 2/2/0 | 0.412 |
| 1 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.000689 | [-0.004676, 0.004244] | 1/3/0 | -0.125 |
| 1 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.004438 | [-0.009792, 0.000016] | 1/3/0 | -0.729 |
| 1 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.000736 | [-0.007912, 0.005477] | 3/1/0 | 0.085 |
| 1 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.001368 | [-0.005751, 0.003014] | 2/2/0 | -0.258 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | fixed_periodic_offset_4 | closed_loop | -0.005575 | [-0.015430, 0.004043] | 2/2/0 | -0.453 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.006204 | [0.003610, 0.011000] | 4/0/0 | 1.302 |
| 1 | 10 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | 0.005579 | [-0.001785, 0.012082] | 3/1/0 | 0.647 |
| 1 | 10 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | 0.001830 | [-0.007086, 0.014162] | 1/3/0 | 0.148 |
| 1 | 10 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | 0.007004 | [0.005094, 0.008915] | 4/0/0 | 3.100 |
| 1 | 10 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | 0.004900 | [0.000878, 0.008923] | 4/0/0 | 1.013 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | fixed_periodic_offset_4 | closed_loop | 0.000694 | [-0.004073, 0.007118] | 2/2/0 | 0.100 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.001213 | [-0.007522, 0.009125] | 3/1/0 | 0.128 |
| 1 | 10 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | 0.006482 | [0.000373, 0.012592] | 3/1/0 | 0.830 |
| 1 | 10 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | 0.002733 | [-0.001903, 0.007175] | 3/1/0 | 0.474 |
| 1 | 10 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | 0.007907 | [-0.000012, 0.014349] | 3/1/0 | 0.879 |
| 1 | 10 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | 0.005803 | [0.001640, 0.010380] | 4/0/0 | 1.149 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | fixed_periodic_offset_4 | closed_loop | 0.001597 | [-0.009151, 0.011778] | 3/1/0 | 0.135 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.000560 | [-0.002758, 0.006275] | 1/3/0 | 0.097 |
| 1 | 10 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.003595 | [-0.005106, -0.001565] | 0/4/0 | -1.645 |
| 1 | 10 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | -0.007345 | [-0.015276, 0.000560] | 1/3/0 | -0.734 |
| 1 | 10 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.002171 | [-0.009118, 0.003909] | 1/3/0 | -0.299 |
| 1 | 10 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.004275 | [-0.008137, 0.000253] | 1/3/0 | -0.821 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | fixed_periodic_offset_4 | closed_loop | -0.008481 | [-0.017580, 0.000618] | 1/3/0 | -0.785 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.008988 | [0.005389, 0.012587] | 4/0/0 | 2.143 |
| 1 | 10 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.002612 | [-0.009669, 0.005885] | 1/3/0 | -0.271 |
| 1 | 10 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | -0.006361 | [-0.019930, 0.004894] | 2/2/0 | -0.410 |
| 1 | 10 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.001187 | [-0.009774, 0.009081] | 1/3/0 | -0.100 |
| 1 | 10 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.003291 | [-0.009443, 0.003935] | 1/3/0 | -0.432 |
| 1 | 10 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | fixed_periodic_offset_4 | closed_loop | -0.007498 | [-0.015131, -0.000899] | 1/3/0 | -0.887 |
| 1 | 10 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.009961 | [0.000481, 0.019441] | 3/1/0 | 0.874 |
| 1 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.000983 | [-0.010613, 0.007082] | 2/2/0 | -0.089 |
| 1 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.001956 | [-0.006054, 0.002996] | 1/3/0 | -0.349 |
| 1 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.003225 | [-0.005418, -0.000497] | 1/3/0 | -1.059 |
| 1 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.004870 | [-0.011587, 0.001847] | 1/3/0 | -0.575 |
| 1 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.008215 | [-0.012525, -0.003905] | 0/4/0 | -1.530 |
| 1 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.003792 | [-0.010789, 0.001673] | 1/3/0 | -0.495 |
| 2 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | 0.005579 | [-0.000952, 0.012110] | 3/1/0 | 0.683 |
| 2 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | 0.003675 | [-0.000483, 0.007833] | 2/2/0 | 0.701 |
| 2 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | 0.003019 | [-0.001478, 0.007175] | 3/1/0 | 0.552 |
| 2 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | 0.001934 | [-0.001364, 0.005048] | 3/1/0 | 0.521 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | fixed_periodic_offset_1 | closed_loop | 0.000043 | [-0.004217, 0.003387] | 2/2/0 | 0.009 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | -0.005221 | [-0.014570, 0.003321] | 1/3/0 | -0.522 |
| 2 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | 0.002661 | [-0.000348, 0.005670] | 3/1/0 | 0.701 |
| 2 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | 0.000757 | [-0.006257, 0.007771] | 2/2/0 | 0.091 |
| 2 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.000101 | [-0.006829, 0.010435] | 1/3/0 | 0.010 |
| 2 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.000984 | [-0.005143, 0.004533] | 1/3/0 | -0.172 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | fixed_periodic_offset_1 | closed_loop | -0.002875 | [-0.009367, 0.005181] | 1/3/0 | -0.319 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | -0.002846 | [-0.005165, -0.000728] | 1/3/0 | -1.053 |
| 2 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.003872 | [-0.001866, 0.011185] | 2/2/0 | 0.477 |
| 2 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | 0.001968 | [-0.002612, 0.005540] | 3/1/0 | 0.391 |
| 2 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.001312 | [-0.001648, 0.005006] | 2/2/0 | 0.318 |
| 2 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.000227 | [-0.003215, 0.005445] | 1/3/0 | 0.043 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | fixed_periodic_offset_1 | closed_loop | -0.001664 | [-0.004537, 0.000819] | 1/3/0 | -0.558 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | -0.003350 | [-0.009251, 0.002550] | 2/2/0 | -0.454 |
| 2 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.003659 | [-0.007746, 0.000428] | 2/2/0 | -0.755 |
| 2 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.005563 | [-0.014126, 0.003000] | 2/2/0 | -0.534 |
| 2 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.006219 | [-0.013649, 0.004002] | 1/3/0 | -0.563 |
| 2 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.007304 | [-0.014374, -0.000521] | 1/3/0 | -0.957 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | fixed_periodic_offset_1 | closed_loop | -0.009195 | [-0.017236, -0.000780] | 1/3/0 | -0.889 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.003166 | [0.001588, 0.004836] | 4/0/0 | 1.554 |
| 2 | 2 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | 0.000314 | [-0.001632, 0.002260] | 2/2/0 | 0.128 |
| 2 | 2 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | -0.001590 | [-0.007648, 0.004468] | 2/2/0 | -0.211 |
| 2 | 2 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.002246 | [-0.009642, 0.004684] | 1/3/0 | -0.285 |
| 2 | 2 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.003331 | [-0.005345, -0.001317] | 0/4/0 | -1.406 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | fixed_periodic_offset_1 | closed_loop | -0.005222 | [-0.011432, 0.000313] | 1/3/0 | -0.714 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.001126 | [-0.002689, 0.004383] | 3/1/0 | 0.253 |
| 2 | 2 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | 0.001848 | [-0.001198, 0.004894] | 2/2/0 | 0.505 |
| 2 | 2 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | -0.000056 | [-0.005014, 0.004903] | 2/2/0 | -0.009 |
| 2 | 2 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.000712 | [-0.006128, 0.005817] | 1/3/0 | -0.105 |
| 2 | 2 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.001797 | [-0.003452, -0.000179] | 1/3/0 | -0.910 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | fixed_periodic_offset_1 | closed_loop | -0.003688 | [-0.008153, 0.000798] | 1/3/0 | -0.642 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | -0.002340 | [-0.005085, 0.000078] | 1/3/0 | -0.740 |
| 2 | 2 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | 0.002504 | [-0.001214, 0.006044] | 3/1/0 | 0.626 |
| 2 | 2 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | 0.000600 | [-0.004886, 0.006964] | 2/2/0 | 0.081 |
| 2 | 2 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.000056 | [-0.004566, 0.004672] | 2/2/0 | -0.010 |
| 2 | 2 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.001141 | [-0.003804, 0.000972] | 1/3/0 | -0.405 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | fixed_periodic_offset_1 | closed_loop | -0.003032 | [-0.007996, 0.001931] | 2/2/0 | -0.519 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | -0.001438 | [-0.006077, 0.002729] | 2/2/0 | -0.275 |
| 2 | 2 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.002879 | [-0.004758, 0.015362] | 1/3/0 | 0.234 |
| 2 | 2 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | 0.000975 | [-0.009358, 0.008172] | 3/1/0 | 0.090 |
| 2 | 2 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.000319 | [-0.006743, 0.007381] | 2/2/0 | 0.036 |
| 2 | 2 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.000766 | [-0.010330, 0.009683] | 1/3/0 | -0.068 |
| 2 | 2 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | fixed_periodic_offset_1 | closed_loop | -0.002657 | [-0.010974, 0.003312] | 2/2/0 | -0.300 |
| 2 | 2 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.002146 | [-0.010779, 0.003560] | 2/2/0 | -0.242 |
| 2 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.000375 | [-0.009380, 0.006467] | 2/2/0 | -0.038 |
| 2 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | 0.000332 | [-0.001316, 0.001980] | 2/2/0 | 0.166 |
| 2 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | 0.003798 | [-0.003628, 0.012572] | 2/2/0 | 0.377 |
| 2 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.000081 | [-0.008039, 0.010415] | 1/3/0 | -0.007 |
| 2 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.001399 | [-0.004426, 0.002394] | 1/3/0 | -0.350 |
| 2 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | 0.000155 | [-0.008467, 0.012294] | 1/3/0 | 0.013 |
| 2 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.000526 | [-0.009743, 0.008691] | 2/2/0 | -0.049 |
| 2 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | 0.000911 | [-0.009534, 0.008764] | 3/1/0 | 0.081 |
| 2 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | 0.009470 | [-0.000933, 0.022214] | 3/1/0 | 0.660 |
| 2 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.001900 | [-0.007503, 0.003677] | 2/2/0 | -0.264 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | fixed_periodic_offset_1 | closed_loop | -0.004164 | [-0.009999, 0.002074] | 1/3/0 | -0.547 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.000355 | [-0.007277, 0.007987] | 2/2/0 | 0.037 |
| 2 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.000554 | [-0.009329, 0.007278] | 2/2/0 | -0.056 |
| 2 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | 0.000883 | [-0.006466, 0.010677] | 1/3/0 | 0.089 |
| 2 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.009442 | [0.001376, 0.017611] | 3/1/0 | 1.064 |
| 2 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.001927 | [-0.005342, 0.002365] | 1/3/0 | -0.412 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | fixed_periodic_offset_1 | closed_loop | -0.004192 | [-0.009682, -0.000148] | 1/3/0 | -0.746 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.000422 | [-0.007452, 0.010618] | 1/3/0 | 0.040 |
| 2 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.001460 | [-0.004603, 0.006961] | 3/1/0 | 0.202 |
| 2 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | 0.002897 | [-0.003849, 0.009773] | 3/1/0 | 0.368 |
| 2 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.011456 | [0.000802, 0.020775] | 3/1/0 | 0.999 |
| 2 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.000086 | [-0.001744, 0.001916] | 2/2/0 | 0.041 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | fixed_periodic_offset_1 | closed_loop | -0.002178 | [-0.005665, 0.000635] | 1/3/0 | -0.618 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | -0.002710 | [-0.008110, 0.004203] | 1/3/0 | -0.356 |
| 2 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.003798 | [-0.008085, 0.002030] | 1/3/0 | -0.608 |
| 2 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.002361 | [-0.010992, 0.006271] | 2/2/0 | -0.224 |
| 2 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.006198 | [-0.001702, 0.013509] | 3/1/0 | 0.647 |
| 2 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.005171 | [-0.008579, -0.001763] | 0/4/0 | -1.289 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | fixed_periodic_offset_1 | closed_loop | -0.007436 | [-0.008570, -0.005395] | 0/4/0 | -3.664 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.003215 | [-0.003515, 0.010019] | 3/1/0 | 0.422 |
| 2 | 3 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | 0.000747 | [-0.006786, 0.008124] | 2/2/0 | 0.079 |
| 2 | 3 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | 0.002184 | [0.000670, 0.003698] | 4/0/0 | 1.147 |
| 2 | 3 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | 0.010743 | [-0.005552, 0.023134] | 3/1/0 | 0.616 |
| 2 | 3 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.000626 | [-0.006183, 0.004931] | 2/2/0 | -0.096 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | fixed_periodic_offset_1 | closed_loop | -0.002891 | [-0.010771, 0.004989] | 2/2/0 | -0.317 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | -0.001095 | [-0.009832, 0.007023] | 2/2/0 | -0.110 |
| 2 | 3 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.001735 | [-0.007826, 0.008719] | 1/3/0 | -0.164 |
| 2 | 3 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | -0.000297 | [-0.013432, 0.012837] | 2/2/0 | -0.019 |
| 2 | 3 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | 0.008261 | [0.003170, 0.013812] | 4/0/0 | 1.240 |
| 2 | 3 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.003108 | [-0.011019, 0.004803] | 2/2/0 | -0.322 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | fixed_periodic_offset_1 | closed_loop | -0.005372 | [-0.010961, 0.001294] | 1/3/0 | -0.707 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.000977 | [-0.009397, 0.007880] | 3/1/0 | 0.090 |
| 2 | 3 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.001798 | [-0.005765, 0.005026] | 1/3/0 | -0.259 |
| 2 | 3 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | -0.000360 | [-0.007109, 0.005331] | 2/2/0 | -0.047 |
| 2 | 3 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | 0.008198 | [-0.008961, 0.021701] | 3/1/0 | 0.433 |
| 2 | 3 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.003171 | [-0.009088, 0.002746] | 2/2/0 | -0.434 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | fixed_periodic_offset_1 | closed_loop | -0.005435 | [-0.012635, 0.001454] | 1/3/0 | -0.690 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | -0.000463 | [-0.005992, 0.005065] | 2/2/0 | -0.071 |
| 2 | 3 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.001996 | [-0.007157, 0.008677] | 3/1/0 | 0.215 |
| 2 | 3 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | 0.003434 | [-0.001849, 0.011373] | 3/1/0 | 0.435 |
| 2 | 3 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.011993 | [0.002776, 0.020117] | 3/1/0 | 1.182 |
| 2 | 3 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.000623 | [-0.002992, 0.003585] | 3/1/0 | 0.165 |
| 2 | 3 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | fixed_periodic_offset_1 | closed_loop | -0.001641 | [-0.007398, 0.001754] | 3/1/0 | -0.286 |
| 2 | 3 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.003161 | [-0.010202, 0.005889] | 1/3/0 | -0.318 |
| 2 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.003794 | [-0.012142, 0.004554] | 2/2/0 | -0.370 |
| 2 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.001097 | [-0.003476, 0.000799] | 2/2/0 | -0.415 |
| 2 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.003868 | [-0.014146, 0.005052] | 2/2/0 | -0.324 |
| 2 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.005843 | [-0.013250, 0.004463] | 1/3/0 | -0.537 |
| 2 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | 0.001769 | [-0.007164, 0.009370] | 3/1/0 | 0.171 |
| 2 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.005388 | [-0.013350, 0.002574] | 1/3/0 | -0.565 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.005779 | [-0.015993, 0.003778] | 1/3/0 | -0.461 |
| 2 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | 0.001149 | [-0.011606, 0.015187] | 2/2/0 | 0.068 |
| 2 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.001008 | [-0.015475, 0.011766] | 2/2/0 | -0.059 |
| 2 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.001539 | [-0.008998, 0.006067] | 2/2/0 | -0.162 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.005779 | [-0.015993, 0.003778] | 1/3/0 | -0.461 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.005998 | [-0.004759, 0.015998] | 3/1/0 | 0.483 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.006317 | [-0.012097, -0.000536] | 0/4/0 | -0.946 |
| 2 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | 0.000612 | [-0.004317, 0.008614] | 1/3/0 | 0.076 |
| 2 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.001546 | [-0.009402, 0.006310] | 2/2/0 | -0.158 |
| 2 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.002077 | [-0.007103, 0.001972] | 2/2/0 | -0.369 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.006317 | [-0.012097, -0.000536] | 0/4/0 | -0.946 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.004613 | [-0.002583, 0.011808] | 3/1/0 | 0.513 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.011908 | [-0.021751, -0.004952] | 0/4/0 | -1.185 |
| 2 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.004980 | [-0.014269, 0.007806] | 1/3/0 | -0.364 |
| 2 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.007137 | [-0.013126, -0.001149] | 1/3/0 | -0.938 |
| 2 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.007668 | [-0.013946, -0.002186] | 0/4/0 | -1.130 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.011908 | [-0.021751, -0.004952] | 0/4/0 | -1.185 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.007899 | [0.000392, 0.017201] | 3/1/0 | 0.829 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | 0.001698 | [-0.004494, 0.007890] | 2/2/0 | 0.224 |
| 2 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | 0.008626 | [-0.002892, 0.018718] | 3/1/0 | 0.642 |
| 2 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.006469 | [-0.009730, 0.020613] | 3/1/0 | 0.341 |
| 2 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.005938 | [-0.001908, 0.013784] | 2/2/0 | 0.645 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | 0.001698 | [-0.004494, 0.007890] | 2/2/0 | 0.224 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.001140 | [-0.009561, 0.007282] | 2/2/0 | -0.107 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | optimized_periodic_offset | closed_loop | -0.002195 | [-0.012483, 0.003772] | 3/1/0 | -0.212 |
| 2 | 5 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | 0.004733 | [-0.005587, 0.020327] | 2/2/0 | 0.304 |
| 2 | 5 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | 0.002576 | [-0.006492, 0.011644] | 2/2/0 | 0.225 |
| 2 | 5 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | 0.002045 | [-0.004638, 0.006061] | 3/1/0 | 0.305 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | optimized_periodic_offset | closed_loop | -0.002195 | [-0.012483, 0.003772] | 3/1/0 | -0.212 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.001492 | [-0.005738, 0.012492] | 1/3/0 | 0.132 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | optimized_periodic_offset | closed_loop | 0.003604 | [-0.003993, 0.011201] | 3/1/0 | 0.382 |
| 2 | 5 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | 0.010533 | [-0.005592, 0.028753] | 3/1/0 | 0.542 |
| 2 | 5 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | 0.008375 | [-0.011444, 0.019073] | 3/1/0 | 0.422 |
| 2 | 5 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | 0.007844 | [-0.000768, 0.013350] | 3/1/0 | 0.879 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | optimized_periodic_offset | closed_loop | 0.003604 | [-0.003993, 0.011201] | 3/1/0 | 0.382 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | -0.003440 | [-0.008046, 0.001727] | 1/3/0 | -0.628 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.004477 | [-0.013215, 0.004597] | 1/3/0 | -0.437 |
| 2 | 5 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | 0.002452 | [-0.007780, 0.014449] | 2/2/0 | 0.177 |
| 2 | 5 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | 0.000294 | [-0.013763, 0.012941] | 2/2/0 | 0.019 |
| 2 | 5 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.000237 | [-0.005371, 0.006886] | 1/3/0 | -0.032 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.004477 | [-0.013215, 0.004597] | 1/3/0 | -0.437 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.004766 | [-0.004774, 0.013596] | 3/1/0 | 0.414 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.007459 | [-0.021148, 0.000764] | 1/3/0 | -0.550 |
| 2 | 5 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | -0.000530 | [-0.013789, 0.015667] | 1/3/0 | -0.032 |
| 2 | 5 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.002688 | [-0.013006, 0.007630] | 2/2/0 | -0.219 |
| 2 | 5 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.003219 | [-0.013124, 0.002874] | 2/2/0 | -0.324 |
| 2 | 5 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.007459 | [-0.021148, 0.000764] | 1/3/0 | -0.550 |
| 2 | 5 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.006867 | [-0.002028, 0.020162] | 3/1/0 | 0.510 |
| 2 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | 0.002982 | [-0.002820, 0.008784] | 2/2/0 | 0.419 |
| 2 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | 0.000881 | [-0.002700, 0.005592] | 1/3/0 | 0.185 |
| 2 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.002706 | [-0.008653, 0.002374] | 2/2/0 | -0.395 |
| 2 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.004140 | [-0.009960, 0.002278] | 1/3/0 | -0.579 |
| 2 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.006783 | [-0.015887, 0.003068] | 1/3/0 | -0.567 |
| 2 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.012598 | [-0.021795, -0.003657] | 0/4/0 | -1.096 |
| 2 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | 0.014540 | [-0.000962, 0.026418] | 3/1/0 | 0.860 |
| 2 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | 0.012256 | [-0.008808, 0.028827] | 3/1/0 | 0.578 |
| 2 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | 0.009984 | [-0.017614, 0.027602] | 3/1/0 | 0.355 |
| 2 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | 0.007496 | [-0.005253, 0.016676] | 3/1/0 | 0.546 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | fixed_periodic_offset_7 | closed_loop | -0.005349 | [-0.017073, 0.006375] | 2/2/0 | -0.363 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | -0.013512 | [-0.026012, -0.001012] | 1/3/0 | -0.882 |
| 2 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | 0.008141 | [0.000045, 0.015179] | 3/1/0 | 0.854 |
| 2 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | 0.005856 | [-0.009756, 0.025791] | 3/1/0 | 0.292 |
| 2 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | 0.003585 | [-0.016608, 0.016823] | 3/1/0 | 0.170 |
| 2 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | 0.001096 | [-0.005852, 0.007679] | 3/1/0 | 0.144 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | fixed_periodic_offset_7 | closed_loop | -0.011748 | [-0.022754, -0.000446] | 1/3/0 | -0.836 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | -0.008187 | [-0.013739, 0.000115] | 1/3/0 | -0.984 |
| 2 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.001474 | [-0.014454, 0.011505] | 2/2/0 | -0.093 |
| 2 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.003759 | [-0.021047, 0.007935] | 3/1/0 | -0.220 |
| 2 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.006030 | [-0.029956, 0.012376] | 2/2/0 | -0.231 |
| 2 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.008519 | [-0.018802, 0.001764] | 2/2/0 | -0.681 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | fixed_periodic_offset_7 | closed_loop | -0.021364 | [-0.031029, -0.011447] | 0/4/0 | -1.763 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | -0.002973 | [-0.014471, 0.011325] | 1/3/0 | -0.185 |
| 2 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | 0.012639 | [0.000881, 0.026110] | 3/1/0 | 0.906 |
| 2 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | 0.010354 | [-0.003917, 0.023995] | 3/1/0 | 0.584 |
| 2 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | 0.008083 | [-0.013907, 0.021837] | 3/1/0 | 0.359 |
| 2 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.005594 | [-0.003071, 0.014745] | 3/1/0 | 0.560 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | fixed_periodic_offset_7 | closed_loop | -0.007250 | [-0.014479, -0.000619] | 1/3/0 | -0.854 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.013763 | [-0.026434, -0.004902] | 0/4/0 | -1.054 |
| 2 | 10 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | -0.003601 | [-0.012565, 0.005364] | 2/2/0 | -0.341 |
| 2 | 10 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | -0.005885 | [-0.017627, 0.001959] | 1/3/0 | -0.494 |
| 2 | 10 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.008156 | [-0.017003, 0.006287] | 1/3/0 | -0.546 |
| 2 | 10 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.010645 | [-0.021629, 0.000338] | 1/3/0 | -0.832 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | fixed_periodic_offset_7 | closed_loop | -0.023490 | [-0.040212, -0.009749] | 0/4/0 | -1.228 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.002267 | [-0.004579, 0.009114] | 2/2/0 | 0.276 |
| 2 | 10 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | 0.017654 | [0.001105, 0.036155] | 3/1/0 | 0.846 |
| 2 | 10 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | 0.015370 | [-0.004576, 0.035316] | 3/1/0 | 0.627 |
| 2 | 10 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | 0.013099 | [-0.015128, 0.033067] | 3/1/0 | 0.462 |
| 2 | 10 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | 0.010610 | [-0.002847, 0.024791] | 3/1/0 | 0.619 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | fixed_periodic_offset_7 | closed_loop | -0.002235 | [-0.014491, 0.007868] | 2/2/0 | -0.161 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | -0.017859 | [-0.038448, -0.002562] | 1/3/0 | -0.849 |
| 2 | 10 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | 0.003417 | [0.001265, 0.005609] | 4/0/0 | 1.244 |
| 2 | 10 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | 0.001132 | [-0.009712, 0.017490] | 1/3/0 | 0.067 |
| 2 | 10 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.001139 | [-0.013686, 0.011222] | 2/2/0 | -0.072 |
| 2 | 10 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.003628 | [-0.009229, 0.000766] | 1/3/0 | -0.644 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | fixed_periodic_offset_7 | closed_loop | -0.016472 | [-0.031861, -0.005049] | 0/4/0 | -1.041 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | -0.003921 | [-0.004994, -0.002516] | 0/4/0 | -2.563 |
| 2 | 10 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.004086 | [0.002303, 0.005869] | 4/0/0 | 1.888 |
| 2 | 10 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | 0.001801 | [-0.007040, 0.016485] | 1/3/0 | 0.119 |
| 2 | 10 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.000470 | [-0.013672, 0.009889] | 2/2/0 | -0.032 |
| 2 | 10 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.002958 | [-0.005521, -0.000632] | 1/3/0 | -1.004 |
| 2 | 10 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | fixed_periodic_offset_7 | closed_loop | -0.015803 | [-0.028533, -0.006066] | 0/4/0 | -1.217 |
| 2 | 10 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.004768 | [-0.008288, -0.001248] | 0/4/0 | -1.158 |
| 2 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.000669 | [-0.003328, 0.001333] | 2/2/0 | -0.230 |
| 2 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | 0.000177 | [-0.004930, 0.004628] | 2/2/0 | 0.030 |
| 2 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | 0.000899 | [-0.000266, 0.002925] | 2/2/0 | 0.437 |
| 2 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.000382 | [-0.004554, 0.003790] | 2/2/0 | -0.076 |
| 2 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.005893 | [-0.014377, 0.002702] | 1/3/0 | -0.548 |
| 2 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.003968 | [-0.016453, 0.008518] | 2/2/0 | -0.273 |
| 3 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.000950 | [-0.004497, 0.002717] | 1/3/0 | -0.221 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.001431 | [-0.003284, 0.000371] | 1/3/0 | -0.662 |
| 3 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.001266 | [-0.004599, 0.001456] | 2/2/0 | -0.334 |
| 3 | 2 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.001020 | [-0.002537, 0.000663] | 1/3/0 | -0.555 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.001431 | [-0.003284, 0.000371] | 1/3/0 | -0.662 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.001355 | [-0.001941, 0.004651] | 2/2/0 | 0.327 |
| 3 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.002356 | [-0.005412, 0.001904] | 1/3/0 | -0.537 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.002837 | [-0.006431, -0.000160] | 1/3/0 | -0.738 |
| 3 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.002672 | [-0.006261, 0.000917] | 2/2/0 | -0.637 |
| 3 | 2 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.002425 | [-0.005684, 0.000132] | 1/3/0 | -0.702 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.002837 | [-0.006431, -0.000160] | 1/3/0 | -0.738 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.002088 | [-0.002137, 0.005674] | 3/1/0 | 0.430 |
| 3 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.000374 | [-0.010935, 0.011512] | 2/2/0 | 0.030 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.000107 | [-0.007637, 0.008246] | 1/3/0 | -0.012 |
| 3 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.000058 | [-0.008481, 0.008697] | 2/2/0 | 0.005 |
| 3 | 2 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.000305 | [-0.007556, 0.009063] | 2/2/0 | 0.033 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.000107 | [-0.007637, 0.008246] | 1/3/0 | -0.012 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.000165 | [-0.006762, 0.008495] | 2/2/0 | 0.019 |
| 3 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.003137 | [-0.008549, 0.001053] | 1/3/0 | -0.531 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.003618 | [-0.006775, -0.000460] | 0/4/0 | -0.981 |
| 3 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.003452 | [-0.007273, 0.001200] | 1/3/0 | -0.713 |
| 3 | 2 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.003206 | [-0.006288, -0.000124] | 1/3/0 | -0.898 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.003618 | [-0.006775, -0.000460] | 0/4/0 | -0.981 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.003163 | [-0.001105, 0.007152] | 3/1/0 | 0.620 |
| 3 | 2 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | -0.000698 | [-0.009307, 0.006384] | 2/2/0 | -0.074 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.001179 | [-0.006282, 0.003390] | 1/3/0 | -0.219 |
| 3 | 2 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.001014 | [-0.007030, 0.005003] | 2/2/0 | -0.139 |
| 3 | 2 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.000767 | [-0.006244, 0.004252] | 1/3/0 | -0.133 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.001179 | [-0.006282, 0.003390] | 1/3/0 | -0.219 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.000486 | [-0.002740, 0.005007] | 1/3/0 | 0.100 |
| 3 | 2 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.002167 | [-0.008063, 0.003803] | 1/3/0 | -0.319 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.002648 | [-0.005274, 0.000895] | 1/3/0 | -0.683 |
| 3 | 2 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.002483 | [-0.004236, -0.000429] | 1/3/0 | -1.154 |
| 3 | 2 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.002236 | [-0.004787, 0.001313] | 1/3/0 | -0.591 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.002648 | [-0.005274, 0.000895] | 1/3/0 | -0.683 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.002241 | [-0.003999, 0.006724] | 3/1/0 | 0.358 |
| 3 | 2 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.000097 | [-0.009705, 0.006337] | 3/1/0 | -0.010 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.000578 | [-0.005808, 0.003899] | 2/2/0 | -0.095 |
| 3 | 2 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.000413 | [-0.005043, 0.004331] | 2/2/0 | -0.070 |
| 3 | 2 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.000167 | [-0.005727, 0.004235] | 2/2/0 | -0.027 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.000578 | [-0.005808, 0.003899] | 2/2/0 | -0.095 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.000666 | [-0.005550, 0.006997] | 2/2/0 | 0.084 |
| 3 | 2 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.002559 | [-0.005184, 0.010495] | 2/2/0 | 0.257 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | 0.002078 | [-0.002497, 0.008150] | 2/2/0 | 0.315 |
| 3 | 2 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.002244 | [0.000232, 0.004147] | 3/1/0 | 0.914 |
| 3 | 2 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.002490 | [-0.002301, 0.008442] | 2/2/0 | 0.374 |
| 3 | 2 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | 0.002078 | [-0.002497, 0.008150] | 2/2/0 | 0.315 |
| 3 | 2 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.003148 | [-0.010227, 0.002389] | 2/2/0 | -0.403 |
| 3 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.002657 | [-0.006446, 0.002552] | 1/3/0 | -0.476 |
| 3 | 2 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | 0.001157 | [-0.000377, 0.002490] | 3/1/0 | 0.674 |
| 3 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.000921 | [-0.008255, 0.004461] | 2/2/0 | -0.116 |
| 3 | 2 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.009048 | [-0.014192, -0.003905] | 0/4/0 | -1.476 |
| 3 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | 0.000559 | [-0.006015, 0.007405] | 2/2/0 | 0.066 |
| 3 | 2 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.004492 | [-0.016270, 0.009999] | 1/3/0 | -0.278 |
| 3 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.005070 | [-0.007462, -0.002677] | 0/4/0 | -1.727 |
| 3 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.002415 | [-0.005387, 0.001291] | 1/3/0 | -0.585 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.007127 | [-0.014055, 0.000797] | 1/3/0 | -0.770 |
| 3 | 3 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.004545 | [-0.005782, -0.003307] | 0/4/0 | -2.985 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.007127 | [-0.014055, 0.000797] | 1/3/0 | -0.770 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.006716 | [0.004052, 0.009380] | 4/0/0 | 2.044 |
| 3 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | 0.001623 | [-0.008492, 0.010922] | 3/1/0 | 0.144 |
| 3 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | 0.004278 | [-0.005516, 0.011048] | 3/1/0 | 0.414 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.000434 | [-0.015060, 0.014874] | 2/2/0 | -0.025 |
| 3 | 3 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | 0.002148 | [-0.006200, 0.009648] | 3/1/0 | 0.228 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.000434 | [-0.015060, 0.014874] | 2/2/0 | -0.025 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | -0.001371 | [-0.009373, 0.009226] | 1/3/0 | -0.126 |
| 3 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.002778 | [-0.005520, -0.000582] | 0/4/0 | -0.899 |
| 3 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.000124 | [-0.004463, 0.004330] | 2/2/0 | -0.022 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.004836 | [-0.008856, 0.002571] | 1/3/0 | -0.651 |
| 3 | 3 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.002253 | [-0.005470, 0.001142] | 1/3/0 | -0.619 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.004836 | [-0.008856, 0.002571] | 1/3/0 | -0.651 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.004431 | [0.002684, 0.006130] | 4/0/0 | 2.014 |
| 3 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.000344 | [-0.006837, 0.006834] | 2/2/0 | -0.040 |
| 3 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | 0.002311 | [-0.003437, 0.007133] | 3/1/0 | 0.381 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.002401 | [-0.013430, 0.010786] | 1/3/0 | -0.160 |
| 3 | 3 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.000181 | [-0.005157, 0.005560] | 2/2/0 | 0.027 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.002401 | [-0.013430, 0.010786] | 1/3/0 | -0.160 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.001068 | [-0.004327, 0.006611] | 2/2/0 | 0.167 |
| 3 | 3 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | 0.001172 | [-0.003223, 0.005567] | 2/2/0 | 0.222 |
| 3 | 3 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | 0.003826 | [-0.000944, 0.007948] | 3/1/0 | 0.687 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | signal_change_heuristic | closed_loop | -0.000886 | [-0.006779, 0.007769] | 1/3/0 | -0.097 |
| 3 | 3 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | 0.001697 | [-0.002666, 0.006097] | 2/2/0 | 0.304 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | signal_change_heuristic | closed_loop | -0.000886 | [-0.006779, 0.007769] | 1/3/0 | -0.097 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.000735 | [-0.003064, 0.003582] | 3/1/0 | 0.182 |
| 3 | 3 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.000694 | [-0.007247, 0.005858] | 2/2/0 | -0.086 |
| 3 | 3 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | 0.001960 | [-0.001383, 0.005304] | 2/2/0 | 0.500 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | signal_change_heuristic | closed_loop | -0.002752 | [-0.013839, 0.008336] | 2/2/0 | -0.201 |
| 3 | 3 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.000169 | [-0.006067, 0.005228] | 2/2/0 | -0.024 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | signal_change_heuristic | closed_loop | -0.002752 | [-0.013839, 0.008336] | 2/2/0 | -0.201 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.001442 | [-0.003175, 0.006058] | 2/2/0 | 0.270 |
| 3 | 3 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.000339 | [-0.004410, 0.003731] | 2/2/0 | -0.066 |
| 3 | 3 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | 0.002315 | [-0.005407, 0.010778] | 2/2/0 | 0.234 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | signal_change_heuristic | closed_loop | -0.002397 | [-0.005149, 0.000355] | 2/2/0 | -0.742 |
| 3 | 3 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | 0.000186 | [-0.005040, 0.005411] | 2/2/0 | 0.028 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | signal_change_heuristic | closed_loop | -0.002397 | [-0.005149, 0.000355] | 2/2/0 | -0.742 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.001787 | [-0.002962, 0.008258] | 2/2/0 | 0.257 |
| 3 | 3 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.000817 | [-0.006094, 0.007727] | 2/2/0 | 0.102 |
| 3 | 3 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | 0.003471 | [-0.002982, 0.008846] | 3/1/0 | 0.522 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.001241 | [-0.009650, 0.008420] | 2/2/0 | -0.110 |
| 3 | 3 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.001342 | [-0.005536, 0.008220] | 2/2/0 | 0.162 |
| 3 | 3 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.001241 | [-0.009650, 0.008420] | 2/2/0 | -0.110 |
| 3 | 3 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.000337 | [-0.004205, 0.004957] | 2/2/0 | 0.058 |
| 3 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.001156 | [-0.009772, 0.007460] | 2/2/0 | -0.108 |
| 3 | 3 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | 0.000294 | [-0.001880, 0.002897] | 2/2/0 | 0.099 |
| 3 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.002502 | [-0.005573, 0.000569] | 1/3/0 | -0.670 |
| 3 | 3 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.004493 | [-0.009815, -0.000853] | 0/4/0 | -0.796 |
| 3 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | -0.001733 | [-0.007819, 0.005848] | 1/3/0 | -0.208 |
| 3 | 3 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | 0.001019 | [-0.005582, 0.008745] | 2/2/0 | 0.125 |
| 3 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | -0.008652 | [-0.021035, -0.001000] | 1/3/0 | -0.685 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.009944 | [-0.022765, -0.000179] | 1/3/0 | -0.776 |
| 3 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.007629 | [-0.026616, 0.003875] | 2/2/0 | -0.400 |
| 3 | 5 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.006541 | [-0.013264, -0.001432] | 0/4/0 | -0.888 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.009944 | [-0.022765, -0.000179] | 1/3/0 | -0.776 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.009107 | [0.001707, 0.019821] | 4/0/0 | 0.807 |
| 3 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | -0.011720 | [-0.034243, 0.007088] | 2/2/0 | -0.453 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.013013 | [-0.036138, 0.001200] | 2/2/0 | -0.545 |
| 3 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.010698 | [-0.040521, 0.007943] | 2/2/0 | -0.347 |
| 3 | 5 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.009610 | [-0.027710, 0.004511] | 2/2/0 | -0.482 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.013013 | [-0.036138, 0.001200] | 2/2/0 | -0.545 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | 0.012400 | [-0.006426, 0.031543] | 2/2/0 | 0.514 |
| 3 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | -0.006174 | [-0.017261, 0.000536] | 1/3/0 | -0.554 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.007466 | [-0.019424, 0.004710] | 1/3/0 | -0.564 |
| 3 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | -0.005151 | [-0.023457, 0.008945] | 2/2/0 | -0.277 |
| 3 | 5 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | -0.004063 | [-0.009953, 0.001828] | 1/3/0 | -0.540 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.007466 | [-0.019424, 0.004710] | 1/3/0 | -0.564 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | 0.007939 | [0.002190, 0.017956] | 4/0/0 | 0.777 |
| 3 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | -0.011761 | [-0.033661, 0.003702] | 2/2/0 | -0.502 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.013053 | [-0.035424, 0.004079] | 1/3/0 | -0.538 |
| 3 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.010738 | [-0.039274, 0.009702] | 2/2/0 | -0.353 |
| 3 | 5 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | -0.009650 | [-0.026995, 0.002548] | 1/3/0 | -0.535 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.013053 | [-0.035424, 0.004079] | 1/3/0 | -0.538 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | 0.012935 | [0.000542, 0.031929] | 3/1/0 | 0.671 |
| 3 | 5 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | -0.005996 | [-0.020470, 0.003745] | 1/3/0 | -0.419 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.007289 | [-0.022316, 0.007602] | 1/3/0 | -0.440 |
| 3 | 5 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.004973 | [-0.026666, 0.012154] | 1/3/0 | -0.227 |
| 3 | 5 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.003886 | [-0.012503, 0.004687] | 1/3/0 | -0.359 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | entropy_heuristic | closed_loop | -0.007289 | [-0.022316, 0.007602] | 1/3/0 | -0.440 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.006996 | [-0.000305, 0.017636] | 3/1/0 | 0.661 |
| 3 | 5 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.011439 | [-0.036673, 0.003724] | 2/2/0 | -0.442 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.012732 | [-0.038746, 0.005927] | 1/3/0 | -0.480 |
| 3 | 5 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.010416 | [-0.042596, 0.009981] | 2/2/0 | -0.317 |
| 3 | 5 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.009329 | [-0.030231, 0.004311] | 1/3/0 | -0.452 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | entropy_heuristic | closed_loop | -0.012732 | [-0.038746, 0.005927] | 1/3/0 | -0.480 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.013670 | [0.000490, 0.035942] | 3/1/0 | 0.613 |
| 3 | 5 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.006807 | [-0.023168, 0.004613] | 2/2/0 | -0.393 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.008100 | [-0.024779, 0.005585] | 1/3/0 | -0.443 |
| 3 | 5 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.005785 | [-0.028630, 0.010613] | 2/2/0 | -0.238 |
| 3 | 5 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.004697 | [-0.016351, 0.004055] | 1/3/0 | -0.391 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | entropy_heuristic | closed_loop | -0.008100 | [-0.024779, 0.005585] | 1/3/0 | -0.443 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.007156 | [-0.003608, 0.022691] | 2/2/0 | 0.439 |
| 3 | 5 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | -0.003882 | [-0.013157, 0.005394] | 2/2/0 | -0.332 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.005174 | [-0.014149, 0.001856] | 1/3/0 | -0.536 |
| 3 | 5 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | -0.002859 | [-0.018981, 0.007801] | 3/1/0 | -0.179 |
| 3 | 5 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | -0.001771 | [-0.006702, 0.006381] | 1/3/0 | -0.218 |
| 3 | 5 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | entropy_heuristic | closed_loop | -0.005174 | [-0.014149, 0.001856] | 1/3/0 | -0.536 |
| 3 | 5 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | 0.006027 | [-0.003524, 0.015578] | 2/2/0 | 0.502 |
| 3 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.002926 | [-0.013860, 0.008008] | 2/2/0 | -0.225 |
| 3 | 5 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.001797 | [-0.003615, -0.000205] | 1/3/0 | -0.903 |
| 3 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.006235 | [-0.012948, 0.000477] | 1/3/0 | -0.748 |
| 3 | 5 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.017029 | [-0.025896, -0.002849] | 1/3/0 | -1.211 |
| 3 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | 0.003473 | [-0.010249, 0.020063] | 2/2/0 | 0.184 |
| 3 | 5 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.002567 | [-0.017877, 0.012743] | 2/2/0 | -0.133 |
| 3 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | optimized_periodic_offset | closed_loop | 0.001563 | [-0.010216, 0.012709] | 2/2/0 | 0.114 |
| 3 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | entropy_heuristic | closed_loop | -0.007685 | [-0.019224, 0.003020] | 2/2/0 | -0.552 |
| 3 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | signal_change_heuristic | closed_loop | -0.003346 | [-0.022229, 0.008794] | 3/1/0 | -0.179 |
| 3 | 10 | learned_vs_baseline | A1_ridge_no_inertial_change | uniform_random_offset | closed_loop | -0.002735 | [-0.012490, 0.003636] | 2/2/0 | -0.269 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A1_ridge_no_inertial_change | fixed_periodic_offset_0 | closed_loop | -0.011306 | [-0.030940, 0.002433] | 2/2/0 | -0.543 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | A1_ridge_no_inertial_change | same_policy_closed_loop | optimistic_minus_closed | 0.003057 | [-0.002901, 0.009893] | 2/2/0 | 0.385 |
| 3 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | optimized_periodic_offset | closed_loop | 0.004086 | [-0.001704, 0.011955] | 2/2/0 | 0.479 |
| 3 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | entropy_heuristic | closed_loop | -0.005162 | [-0.010346, 0.001453] | 1/3/0 | -0.770 |
| 3 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | signal_change_heuristic | closed_loop | -0.000823 | [-0.011721, 0.006421] | 3/1/0 | -0.076 |
| 3 | 10 | learned_vs_baseline | A2_ridge_no_gru_history | uniform_random_offset | closed_loop | -0.000211 | [-0.004051, 0.005728] | 1/3/0 | -0.034 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A2_ridge_no_gru_history | fixed_periodic_offset_0 | closed_loop | -0.008783 | [-0.021296, 0.001481] | 1/3/0 | -0.641 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | A2_ridge_no_gru_history | same_policy_closed_loop | optimistic_minus_closed | -0.000922 | [-0.004755, 0.002445] | 1/3/0 | -0.225 |
| 3 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | optimized_periodic_offset | closed_loop | 0.005236 | [-0.009131, 0.017250] | 3/1/0 | 0.320 |
| 3 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | entropy_heuristic | closed_loop | -0.004012 | [-0.019055, 0.006572] | 2/2/0 | -0.259 |
| 3 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | signal_change_heuristic | closed_loop | 0.000327 | [-0.007306, 0.007960] | 2/2/0 | 0.034 |
| 3 | 10 | learned_vs_baseline | A3_ridge_permuted_targets | uniform_random_offset | closed_loop | 0.000938 | [-0.007467, 0.008252] | 3/1/0 | 0.102 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A3_ridge_permuted_targets | fixed_periodic_offset_0 | closed_loop | -0.007634 | [-0.013861, -0.001406] | 1/3/0 | -0.997 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | A3_ridge_permuted_targets | same_policy_closed_loop | optimistic_minus_closed | -0.002269 | [-0.013892, 0.009849] | 2/2/0 | -0.151 |
| 3 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | optimized_periodic_offset | closed_loop | 0.004460 | [-0.007071, 0.015990] | 2/2/0 | 0.304 |
| 3 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | entropy_heuristic | closed_loop | -0.004788 | [-0.017173, 0.007596] | 2/2/0 | -0.322 |
| 3 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | signal_change_heuristic | closed_loop | -0.000450 | [-0.012638, 0.011739] | 2/2/0 | -0.030 |
| 3 | 10 | learned_vs_baseline | A6_ridge_history_sensitivity | uniform_random_offset | closed_loop | 0.000162 | [-0.005485, 0.005808] | 2/2/0 | 0.024 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A6_ridge_history_sensitivity | fixed_periodic_offset_0 | closed_loop | -0.008410 | [-0.022101, 0.004172] | 1/3/0 | -0.547 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | A6_ridge_history_sensitivity | same_policy_closed_loop | optimistic_minus_closed | -0.001828 | [-0.007863, 0.006469] | 1/3/0 | -0.206 |
| 3 | 10 | learned_vs_baseline | A_timing | optimized_periodic_offset | closed_loop | 0.000460 | [-0.008236, 0.009585] | 2/2/0 | 0.041 |
| 3 | 10 | learned_vs_baseline | A_timing | entropy_heuristic | closed_loop | -0.008788 | [-0.018518, 0.000577] | 1/3/0 | -0.835 |
| 3 | 10 | learned_vs_baseline | A_timing | signal_change_heuristic | closed_loop | -0.004449 | [-0.008775, -0.000123] | 1/3/0 | -0.870 |
| 3 | 10 | learned_vs_baseline | A_timing | uniform_random_offset | closed_loop | -0.003838 | [-0.011972, 0.007256] | 1/3/0 | -0.348 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | A_timing | fixed_periodic_offset_0 | closed_loop | -0.012409 | [-0.018982, -0.007073] | 0/4/0 | -1.816 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | A_timing | same_policy_closed_loop | optimistic_minus_closed | 0.002977 | [-0.010737, 0.012650] | 3/1/0 | 0.219 |
| 3 | 10 | learned_vs_baseline | B_ridge | optimized_periodic_offset | closed_loop | -0.002234 | [-0.012294, 0.009348] | 1/3/0 | -0.165 |
| 3 | 10 | learned_vs_baseline | B_ridge | entropy_heuristic | closed_loop | -0.011482 | [-0.022395, -0.000569] | 1/3/0 | -0.869 |
| 3 | 10 | learned_vs_baseline | B_ridge | signal_change_heuristic | closed_loop | -0.007143 | [-0.020584, 0.003574] | 2/2/0 | -0.474 |
| 3 | 10 | learned_vs_baseline | B_ridge | uniform_random_offset | closed_loop | -0.006532 | [-0.012153, -0.002356] | 0/4/0 | -1.077 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | B_ridge | fixed_periodic_offset_0 | closed_loop | -0.015104 | [-0.031612, -0.003962] | 0/4/0 | -0.926 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | B_ridge | same_policy_closed_loop | optimistic_minus_closed | 0.004838 | [-0.001162, 0.009893] | 3/1/0 | 0.706 |
| 3 | 10 | learned_vs_baseline | C_mlp_utility | optimized_periodic_offset | closed_loop | -0.001811 | [-0.012613, 0.008991] | 2/2/0 | -0.135 |
| 3 | 10 | learned_vs_baseline | C_mlp_utility | entropy_heuristic | closed_loop | -0.011059 | [-0.022715, 0.000597] | 1/3/0 | -0.775 |
| 3 | 10 | learned_vs_baseline | C_mlp_utility | signal_change_heuristic | closed_loop | -0.006720 | [-0.018181, 0.005720] | 1/3/0 | -0.449 |
| 3 | 10 | learned_vs_baseline | C_mlp_utility | uniform_random_offset | closed_loop | -0.006109 | [-0.011597, 0.001290] | 1/3/0 | -0.800 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | C_mlp_utility | fixed_periodic_offset_0 | closed_loop | -0.014681 | [-0.028362, 0.000252] | 1/3/0 | -0.925 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | C_mlp_utility | same_policy_closed_loop | optimistic_minus_closed | 0.004493 | [-0.002603, 0.011590] | 3/1/0 | 0.506 |
| 3 | 10 | learned_vs_baseline | D_oracle_imitation | optimized_periodic_offset | closed_loop | 0.006696 | [0.000247, 0.014052] | 3/1/0 | 0.777 |
| 3 | 10 | learned_vs_baseline | D_oracle_imitation | entropy_heuristic | closed_loop | -0.002552 | [-0.009483, 0.003770] | 1/3/0 | -0.352 |
| 3 | 10 | learned_vs_baseline | D_oracle_imitation | signal_change_heuristic | closed_loop | 0.001786 | [-0.004157, 0.006441] | 3/1/0 | 0.283 |
| 3 | 10 | learned_vs_baseline | D_oracle_imitation | uniform_random_offset | closed_loop | 0.002398 | [0.000105, 0.004769] | 3/1/0 | 0.813 |
| 3 | 10 | learned_vs_posthoc_best_comparator_diagnostic | D_oracle_imitation | fixed_periodic_offset_0 | closed_loop | -0.006174 | [-0.013278, 0.000483] | 1/3/0 | -0.715 |
| 3 | 10 | optimistic_reference_history_minus_closed_loop | D_oracle_imitation | same_policy_closed_loop | optimistic_minus_closed | -0.000869 | [-0.004831, 0.002846] | 2/2/0 | -0.180 |
| 3 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | closed_loop | -0.008507 | [-0.015718, -0.000475] | 1/3/0 | -0.890 |
| 3 | 10 | A4_mlp_utility_minus_oracle_imitation | C_mlp_utility | D_oracle_imitation | optimistic_reference_history | -0.003144 | [-0.004875, -0.001011] | 1/3/0 | -1.310 |
| 3 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay1 | optimized_periodic_offset | closed_loop_delayed | -0.000422 | [-0.003464, 0.001862] | 3/1/0 | -0.136 |
| 3 | 10 | delayed_visual_availability_minus_no_delay | optimized_periodic_delay2 | optimized_periodic_offset | closed_loop_delayed | -0.003928 | [-0.010377, 0.001903] | 1/3/0 | -0.510 |
| 3 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay1 | B_ridge | closed_loop_delayed | 0.001557 | [-0.000197, 0.004506] | 3/1/0 | 0.529 |
| 3 | 10 | delayed_visual_availability_minus_no_delay | B_ridge_delay2 | B_ridge | closed_loop_delayed | -0.000868 | [-0.006114, 0.004903] | 2/2/0 | -0.125 |

Post-hoc best baseline per rotation/K is diagnostic only and recorded in `CMJ_PBN5_RESULTS.json`; A4 MLP-vs-imitation and delayed-vs-no-delay comparisons are included in the table above. Complete arm summary with aggregate confusion matrices, per-class recall and controller overhead is in `CMJ_PBN5_RESULTS.json` / `CMJ_PBN5_RESULTS_TABLE.csv` and `CMJ_PBN5_PAIRED_COMPARISONS.csv`.

## 8. Resource accounting and limitations

- Cumulative resource accounting is in `acmmm/paper_b/pbn5/CMJ_CAMPAIGN_RESOURCE_ACCOUNTING.json`.

**Limitations:** development-only WEAR participants; I3D internal receptive field/optical-flow support and upstream normalization fit unverified (flagged); nominal window-end availability and delayed availability are software feature-access semantics, not physical sensor/camera capture; no energy-saving claim; groups rotate roles across rotations and are not independent; shared-training dependence flagged; diagnostic oracle uses labels and is not deployable; no confirmatory significance claim; no scientific recommendations.

## 9. Artifact index

- `acmmm/paper_b/pbn3b/`: acquisition manifest, campaign frozen spec, data wrappers, data verification, tests/replay receipts.
- `acmmm/paper_b/pbn3c/`: backbone code, checkpoint metadata/normalization cache receipts, results/tests/replay/profile/resource/verification receipts.
- `acmmm/paper_b/pbn3d/`: baseline code, frozen reference policy params, results/tests/replay/resource/verification receipts.
- `acmmm/paper_b/pbn4/`: policy core/runner, aggregate/results, failed aggregate preserved, repair record, tests/schema tests/replay/resource/verification receipts.
- `acmmm/paper_b/pbn5/`: ablation/delay code, tests/replay/aggregate, results/CSVs, verification/resource receipts, this consolidated report.
- Private artifacts only under authorized `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/` subdirectories (features, checkpoints, weights, logits, per-participant records); not committed.

