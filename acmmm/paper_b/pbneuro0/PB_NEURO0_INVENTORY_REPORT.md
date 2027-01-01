# PB-NEURO-0 Inventory and Compatibility Audit

**Scope:** read-only recovery audit of the existing CMJ-0A/0B HMC artifacts, before PB-NEURO-1A. No extraction, training, scoring, sealed access, acquisition, installs, or external data.

- **Base HEAD:** `158403c232f2a5fea99786056851745667e5b462` (`codex/acmmm-robust-fusion`)
- **Audit result:** **PASSED**, 21/21 checks, 0 failures (`PB_NEURO0_INVENTORY.json`; private full receipt `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbneuro0/pbneuro0_audit_receipt.json`).
- **Audit script:** `acmmm/paper_b/pbneuro0/pbneuro0_audit.py`.

## Verified raw, partition and cache state

- **Raw receipts:** CMJ-0A acquisition receipt `VERIFIED`, 390/390 authorized files (130 subjects × `.edf`, `_sleepscoring.edf`, `_sleepscoring.txt`), all file sizes and SHA-256 matched the receipt during this audit; `14,425,265,765` raw bytes; sealed subjects/files accessed `0`. QA private receipt: 130 records, all 8 channels native 256 Hz, 30 s stage grid, uniform sampling and finite signals.
- **Frozen partition:** manifest SHA-256 `d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07`, canonical payload verified, 151 unique subjects split **90 source_train / 20 validation / 20 dev_test / 21 sealed_final_test**. Cache contains only the 130 authorized subjects; sealed overlap `0`.
- **Cache:** 130 signal HDF5 + 130 label `.npy` + source stats only, no extra files. All signals `(N, 8, 3000)` float32, total **117,227 epochs** (`80,698 / 18,242 / 18,287`), all attributes `normalized=True`, exact channel order `EEG F4-M1, EEG C4-M1, EEG O2-M1, EEG C3-M2, EOG E1-M2, EOG E2-M2, EMG chin, ECG`, modality slices EEG(0:4), EOG(4:6), EMG(6:7), ECG(7:8), source-stats SHA `768e7395f078d718a4c1a2467240154ef7284bf7a5ee710d9dc64add3b27e2d3`.
- **Normalization:** source channel statistics fit on `source_train` only (90 subjects, 80,698 epochs, median/IQR exact canonical hash checked); sample raw→filter/resample→source-normalize recomputation from actual EDF matched cache signals for 12 sampled subjects/36 epochs (`max_abs_diff=0.0` for float32 recomputation in audit run). All cache files carry source-only stats SHA and normalized marker.
- **Chronology / indices / timestamps:** every subject has contiguous 30 s stage onsets (`diff=30.0` exactly), `epoch_original_index == 0..N-1`, all onset timestamps within recording duration; **0 label/onset gaps**.
- **Discontinuities:** using raw EDF physical ranges and cache `raw_max_adjacent_jump > 0.5*(physmax-physmin)` per channel/epoch: `3,337` source_train, `590` validation, `466` dev_test epochs have any-modality discontinuity. High clipping (`raw_clipped_fraction>=0.05`) is stored as a diagnostic only (4,660 epochs any channel) and is not a discontinuity reset.
- **Checkpoints:** three historical seeds `[2027, 2028, 2029]`, SHA-256 and byte sizes match frozen CMJ-0B eval config; all load strict into `CMJ0BModel`, exact parameter count `727,173`, finite weights.

## Available assets and compatibility gaps

- **CMJ-0C1:** validation-only normalization/entropy mechanism diagnostics (17 files, ~60 MB private); no dev_test or new checkpoints.
- **CMJ-0C2:** source_train+validation clean 128-D embeddings per checkpoint, validation corrupted-target embeddings, quality features, predictors/detectors/models (~1.30 GB private); **does not include dev_test**.
- **CMJ-0C3-H:** validation action logits/headroom metadata (~493 MB private), failed parity v1 preserved.
- **WEAR R2/R3 (`pbs2d0r2`, `pbs2d0r3`):** separate WEAR cohort `sbj_1..17` temporal/utility audits (~74 MB and ~81 MB private); no HMC-compatible embeddings reused.
- **ICME ds003768:** planning-registry metadata only; no local acquisition found (`local_private_found=false`); optional future external reuse, not needed for 1A.
- **Gaps:** (1) CMJ-0B cache includes only labeled stage epochs; HMC has zero unlabeled gaps, so no unlabeled context is available or required; (2) discontinuity resets must be derived from cached raw jump plus raw EDF physical ranges (implemented in 1A from raw headers/cache); (3) CMJ-0C2 embeddings omit dev_test and include corruption arrays, so 1A requires fresh all-130 clean extraction per checkpoint; (4) no ds003768/WEAR HMC embedding reuse exists. None blocks 1A.

Historical artifacts were preserved read-only; no sealed subject was accessed.
