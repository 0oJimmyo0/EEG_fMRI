# PB-L1 Progress Record

- **Final status:** `PB-L1 COMPLETE_VERIFIED`; protocol SHA `1d18eea1c7894af9e91994349147269b69055a116010211dc9dca104ac3eb901`; base HEAD `d286488207781ac8354f17acdaf7fadfcdccd27e`.
- **Protocol freeze:** committed/pushed `1c903632f6b733f18e6c3f54317614dc6828884c` before scoring; remote matched.
- **Implementation:** production `pbl1/pbl1_common.py`, `pbl1/pbl1_policy.py`, `pbl1b/run_pbl1b.py`, `pbl1b/benchmark_pbl1b_gpu.py`; aggregation `pbl1b/aggregate_pbl1b.py`; independent checker `pbl1c/indep_core.py`, `pbl1c/independent_verify_pbl1.py`.
- **Profile:** A6000 Slurm profile job 15532665 completed 67s, parity max_abs 0.0; receipt `CMJ_PBL1_PROFILE_RECEIPT.json`.
- **Production/benchmark:** A6000 same-node job 15532845 completed 306s, all 24 rotation/seed/K configs, P+ parity exact 0 violations, A6000 latency/memory pass; earlier CPU array 15532745 and GPU benchmark attempt 15532776 preserved in manifest/accounting as attempts.
- **L1A/L1B results:** public `PB_L1_RESULTS.json`, stage results `pbl1a/CMJ_PBL1A_RESULTS.json`, `pbl1b/CMJ_PBL1B_RESULTS.json`, comparison table `CMJ_PBL1_COMPARISON_TABLE.csv`; primary K10 C ridge minus always P+ Macro-F1 -0.000853 CI [-0.001466,-0.000120], positive 3/17; negative/notable findings preserved.
- **Independent verification:** final checker `VERIFIED` 369/369, failure_count 0, max logits/Delta/features/actions/metrics errors 0.0; first cross-node failure preserved in `CMJ_PBL1C_CHECKER_FAILURE_RECORD.json` and private failure log; no tolerance relaxation.
- **Resources:** GPU 0.1097 A6000 h / 4.0; CPU 4.0716 core-h / 40.0 (3.8211 Slurm allocated + 0.2505 local conservative); max concurrent campaign A6000 1/2; new private storage 589,352,063 B / 8 GB; downloads 0; public additions < 15 MB verified before closeout.
- **Stop:** STOP after PB-L1C; no PB-L2, recommendations, research decisions, literature review, test/sbj_0 access, external datasets, backbone retraining/tuning, or subsequent experiments.
