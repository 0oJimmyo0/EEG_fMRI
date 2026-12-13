# F0.1 LaBraM GPU replay evidence

This record exposes the bounded GPU diagnostic supporting the LaBraM parity finding in the [F0 audit report](../../BASELINE_FIDELITY_AUDIT_REPORT.md). The test cohort stayed locked. The diagnostic read 16 EEG windows from one permitted calibration scan; it did not load BOLD targets or access development data.

## Sources and settings

| Item | Value |
|---|---|
| Official LaBraM | `935963004/LaBraM`, revision `c431221e6cfd23dbfa9950e0180682fb322b0548` |
| Historical project fork | `0oJimmyo0/labram_rep`, revision `72023b7cad5e864442441855e3e3a1195d7e532c` |
| Generic checkpoint | SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` |
| Runtime | NVIDIA RTX A6000; PyTorch 2.12.1; CUDA 13.2 |
| Input | 16 contiguous 16-second windows, 26 fixed channels, 200 Hz, microvolts; tensor shape `(16, 26, 3200)` |
| Output | 16 pooled windows, 16 time bins, 200 features; shape `(16, 16, 200)` |
| Cache path | Project `pilot.extract.embed_context`, CUDA autocast, FP16 storage, original 16-window extraction batch |
| Comparison tolerance | `atol=1e-3`, `rtol=1e-3`, recorded before comparing cache features |

The checkpoint file configured for replay predates the cache generation job and has the expected hash. The old job log did not record a checkpoint or source-tree hash, so this does not prove which exact bytes the old job loaded.

## Results

| Replay | Source parity, official vs fork | Replay vs historical cache | Classification |
|---|---|---|---|
| Direct model path, A6000 autocast/FP16, job 15335332 | max absolute difference 0; RMSE 0; 221 matched tensors and equal loaded-state fingerprints | max absolute difference 0.0302734; RMSE 0.00590273; relative L2 0.00251484; outside tolerance | Source `PASS`; cache `MISMATCH`; overall `PARTIAL` |
| Exact project extractor, A6000 autocast/FP16, job 15335705 | max absolute difference 0; RMSE 0; 221 matched tensors and equal loaded-state fingerprints | max absolute difference 0.0302734; RMSE 0.00590273; relative L2 0.00251484; outside tolerance | Source `PASS`; cache `MISMATCH`; overall `PARTIAL` |
| Exact project extractor, CPU FP32, eight windows | max absolute difference 0; RMSE 0; 221 matched tensors and equal loaded-state fingerprints | max absolute difference 0.0742188; RMSE 0.0153105; relative L2 0.00645734 | Source `PASS`; cache `INCOMPARABLE` because precision differs; overall `PARTIAL` |

The A6000 jobs used one GPU sequentially for 80 seconds total, approximately 0.022 A6000 GPU-hours. No feature family, checkpoint, or P0 result was regenerated. The mismatch remains unexplained because the historical `ctx16` cache lacks checkpoint/source provenance. This is separate from the Stage D upstream pooled temporal features used by the P0 LaBraM ridge; this replay alone does not show whether those P0 inputs match. The public machine-readable outputs retain the metrics and status fields in this directory.

## Evidence files

- [`labram-parity-a6000-direct.json`](labram-parity-a6000-direct.json)
- [`labram-parity-a6000-project-extractor.json`](labram-parity-a6000-project-extractor.json)
- [`labram-parity-cpu-project-extractor.json`](labram-parity-cpu-project-extractor.json)
- [`f0-static-results.json`](f0-static-results.json): static coverage and P0/audit test execution summary.
- [`script-inventory-summary.json`](script-inventory-summary.json): compact inventory counts, revisions, static coverage and exclusions.
- [`script-inventory-f0-1.json.gz`](script-inventory-f0-1.json.gz): complete path/hash/import inventory for project code and explicitly allowlisted upstream sources. It excludes signal data, checkpoints, feature caches, run outputs, and the locked cohort.

To inspect the full inventory, run `gzip -dc pilot/audit/evidence/script-inventory-f0-1.json.gz > script-inventory-f0-1.json` from the repository root.

The original Slurm stdout files contain the earlier unqualified `status: PASS`, which referred to source parity and did not include cache parity in the overall status. Their SHA-256 values are recorded for traceability; the public JSON files retain all metrics and use the corrected source/cache status classification:

- Direct replay, job 15335332: `3d97f8c9ea1b38e202627e63892380265796ecfdbdf434e90009636547ad7631`.
- Exact extractor, job 15335705: `9881bb2d334e8b8381cd7ab0187da2a59f79fcf61ec318e75b89b15b688bf5b0`.
