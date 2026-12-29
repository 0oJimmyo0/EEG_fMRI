# P1 Source Map

Status: frozen before scientific execution (2026-12-17).

## 1. Pinned external sources and dataset

| Component | Pin / reference | Use in P1 |
|---|---|---|
| NeuroBOLT dataset | Revision `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; release-direct DiFuMo-64 targets; training role only | Existing verified training-role feature/target arrays loaded through T1 loader |
| P0 role manifest | SHA-256 `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120` | Role/access verification enforced by verified T1 loader |
| Official NeuroBOLT | Repository/revision from D1 source map / `DIAGNOSIS_SOURCE_MANIFEST.json` (pinned upstream code preserved) | Historical convention and dataset context only; not re-run in P1 |
| CBraMod checkpoint/revision | Checkpoint SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; revision `b9e961003214326972c567eff390e75b0287e32a` | Source of existing verified frozen pooled pretrained_cbramod and random_cbramod feature caches; no new encoder inference in P1 |
| LaBraM checkpoint | SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` | Source of existing verified frozen pooled pretrained_labram feature cache; no new encoder inference in P1 |
| UnEBOLT | Official revision `09a382897b85820854ddd4e47a1f851fa43d32d9` | Historical D1 reference only; not used for fitting in P1 |
| Closest literature | Ooi et al. *Nature* 2025 DOI 10.1038/s41586-025-09250-1; Bomatter & Gouk NeurIPS 2025 DOI 10.52202/085713-3916; UniEFS ICML 2026; MEL arXiv:2608.29304; Brain-OF 2026; Aperture Neuro 2026 reflection; STEEGFormer ICLR 2026; EEG-FM-Compass NSR 2026; BrainPEC | Novelty/threat audit only, documented in `P1_NOVELTY_AND_HISTORICAL_AUDIT.md` |

## 2. Local verified code reused without modification

| Local path | Role in P1 | Modification |
|---|---|---|
| `pilot/transfer/t1/data.py` | Verified training-role loader `load_training_scans`; role/provenance/path/hash preflight before array decoding | Unchanged; P1 calls it with a temporary manifest file and deletes the temporary file |
| `pilot/transfer/t1/core.py` | `Scan`, `validate_scan_contract`, `outer_folds`, `inner_leave_one_participant_out`, `training_scale`, `scan_metrics`, `participant_macro`, `fit_single_ridge`, `ridge_grid_predictions_reused_svd` | Unchanged; imported read-only |
| `pilot/transfer/d1/*` | Historical conventions and audit evidence only (especially `classical.py`, `common.py`, `d1_config.py`, `replay.py`, `D1_FROZEN_PROTOCOL.md`) | Unchanged; no D1 code/private data modified |
| Existing verified caches | `.work/runs/neurobolt-round2/...`, stage-d-v1/upstream caches and the role-verified feature arrays expected by `t1/data.py` | Read-only; no feature regeneration or manifest overwrite |

The P1 package itself lives under `pilot/transfer/p1/`:

| P1 file | Responsibility |
|---|---|
| `p1_config.py` | Frozen constants: seeds, family list/dims, budgets/N/length table, alpha grid, support, endpoints/screen |
| `p1_common.py` | Public/private paths, atomic JSON writes, hashing, T1 import wrapper |
| `sampling.py` | Metadata-only nested participant subsets, lexicographic scan choice, deterministic anchor/frame segments, stride/role validation |
| `fitting.py` | Allocated-segment preparation, participant-grouped inner LOO alpha selection, outer Ridge fit/predict, common/budget-local metric evaluation |
| `matrix_runner.py` | Mandatory readiness receipt enforcement, full matrix execution, immutable private archives, execution receipt, resource tracking |
| `verify_gates.py` | Pre-execution verification gate runner, synthetic profile, fresh readiness receipt writer |
| `test_p1.py` | Unittest regression suite for sampling, role access, parity, known mapping, normalization, nesting and invalid inputs |
| `replay.py` | Independent numpy implementation of allocation/alpha/metric replay plus pre-run self-test and post-run full matrix replay |
| `aggregate.py` | Builds public-safe aggregate `P1_RESULTS.json` and private participant-level/aggregate analysis from private archives/results |
| `P1_CONFIG.json` | Machine-readable frozen configuration |
| `P1_FROZEN_PROTOCOL.md` | Frozen scientific protocol |
| `P1_NOVELTY_AND_HISTORICAL_AUDIT.md` | Novelty check and D1 historical audit |
| `P1_SOURCE_MAP.md` | This source/implementation map |

## 3. Checked deviations and limitations

1. **No new target filter/feature extraction.** P1 uses release-direct DiFuMo-64
   BOLD and existing verified pooled feature caches. No encoder is run and no
   EEG/BOLD preprocessing is added.
2. **No second pooled random-CBraMod seed control.** Only
   `random12345`/verified pooled random_cbramod is available; a pooled
   `random23456` feature cache is not verified/available (native token cache
   `random23456` is not pooled features and is not used). Feature regeneration
   is forbidden, so P1 uses one verified pooled random seed and documents this
   limitation.
3. **Participant-grouped LOO inner selection.** P1 uses leave-one-participant-out
   within allocated N participants as specified, rather than D1's 3-fold inner
   split; N=3 inner training has only 2 participants and instability is reported.
4. **Pooled fixed readout.** All families use the same Ridge readout convention
   (train-only StandardScaler, normalized-alpha grid, solver svd). This avoids
   D1's native-token scale asymmetry and high-capacity flattened head confounds.
5. **Common outer-training reference variance.** Primary evaluation NMSE uses
   outer-training fold variance (evaluator-only); allocated-segment variance is
   used only for budget-local secondary NMSE; held-out participant's own
   variance is never used for normalization.
