# TIL-1P P0 — Existing Artifact and Implementation Audit

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Starting Commit verified:** `2ec82d094ef5ae63c6116189831d97370a3bdbbf` (clean worktree; `HEAD == origin/codex/acmmm-mm11`)
**Scope:** TIL-1P P0 only. Historical TIL-1H implementations, predictions, model states, manifests, and `HAC INTERACTION NOT ESTABLISHED` decision are preserved untouched. TIL-2 remains blocked.

## 1. Inspected Sources and Existing Artifacts

- Implementation: `acmmm/til/baselines/models.py`, `acmmm/til/baselines/models_v2.py`, `acmmm/til/diagnostics/til1h_hac_runner.py`, `acmmm/til/adapters/hac_adapter.py`, `acmmm/til/verification/til1h_hac_replay.py`.
- Reports: `TIL_1H_FINAL_REPORT.md`, `TIL_1H_INTERACTION_RESULTS.md`, `TIL_1H_FEATURE_FIDELITY_REPORT.md`, `TIL_1H_BASELINE_QUALIFICATION_REPORT.md`, and pre-score freeze.
- Existing private artifacts reused read-only: TIL-1H frozen manifests, feature catalog/arrays, `h3h4_results_private_v1.json`, `h3h4_predictions_private_v1.npz`, 15 per-fold model-state files, and official preflight/extraction receipts.
- New P0 read-only diagnosis receipt: `acmmm-data/til1p-results/p0_historical_diagnosis_v1.json` (aggregate, no sample identities). Forward reconstruction from saved states matched saved `source_select`/`source_assess`/`target_assess` logits with maximum absolute difference `7.63e-06` (float32 serialization tolerance), confirming the historical state-to-prediction lineage.

## 2. Diagnosis of Existing Implementation and Protocol

### 2.1 Existing residual-model utility against the selected additive comparator (confirmed defect)

The historical `frozen_add_plus_res` model in `models_v2.py` unconditionally freezes `m_add_c` (`add_cap`), not the strongest source-selected additive comparator. Source code inspection confirms `FrozenAdditivePlusResidual(m_add_c, ...)`; the saved residual model states contain only an `add_cap`-width frozen base (`frozen_add.g_*.0.weight` width `62`). This is a **confirmed implementation/protocol defect** relative to the requested TIL-1P residual definition; it is fixed only in the new versioned implementation.

Read-only recomputation from saved states (unclipped group-macro NLL; positive value means residual has lower NLL than comparator):

| Config | Selected additive by seed (`add_indep/add_joint/add_cap`) | Mean source residual gain vs `selected_add` | Mean source residual gain vs historical `add_cap` | Mean target residual gain vs `selected_add` | Stored source `I_src` (int_erm - baseline) |
|---|---|---:|---:|---:|---:|
| `AC_TO_HUMAN` | `4 / 0 / 1` | **`-0.010178`** | `+0.000622` | `+0.054610` | `-0.005877` |
| `HC_TO_ANIMAL` | `4 / 0 / 1` | **`-0.007327`** | `+0.000252` | `-0.035436` | `-0.007659` |
| `HA_TO_CARTOON` | `1 / 3 / 1` | **`+0.001949`** | `+0.000456` | `+0.015133` | `+0.014599` |

The selected additive comparator is `add_indep` in 9/15 folds, `add_joint` in 3/15, and `add_cap` in 3/15; on source assessment the historical residual underperforms the selected additive in mean by `-0.010178`, `-0.007327`, and `+0.001949` NLL. Its apparent gain against `add_cap` is negligible and is partly an artifact of extending a different model. **This bug matters for interpreting historical residual results and is corrected in `models_v3p.py`.**

### 2.2 Available training versus selection loss evidence

- The historical `_train_model` trained `80` full-batch Adam epochs on `source_train`, selected the epoch with best **source_select micro unclipped NLL**, and returned only `best_nll`; `fit_and_predict_arrays_v2` ignored it and neither per-epoch train/selection curves nor selected epoch were persisted. Reviewer-readonly forward recomputation from saved states confirms large train→selection gaps:

| Config | Mean source_train NLL micro (`int_erm`) | Mean source_select NLL micro (`int_erm`) | Selection-minus-train gap | Mean train→selection gap range across approved old models |
|---|---:|---:|---:|---:|
| `AC_TO_HUMAN` | `0.1950` | `0.5924` | `+0.3974` | `+0.3974 .. +0.4677` |
| `HC_TO_ANIMAL` | `0.1895` | `0.5704` | `+0.3809` | `+0.3809 .. +0.4923` |
| `HA_TO_CARTOON` | `0.0716` | `0.3014` | `+0.2298` | `+0.2298 .. +0.2851` |

- This indicates substantial optimization/fit-to-train relative to held-out source_select performance (expected with 80 full-batch epochs on finite training data), and highlights the utility of logging complete per-epoch train/selection curves in the new versioned implementation. Historical training curves are **unavailable evidence** and are not reconstructed or claimed. Old `fit_seconds` (`~12–13 s` per config-seed fold on 4 CPUs, excluding EMAP) remains available as runtime evidence.
- Historical selection used source_select group-macro NLL for choosing the unimodal/additive comparators, while per-epoch checkpoint selection used source_select micro NLL; new versioned code preserves this distinction explicitly and records both train/selection micro and group-macro summaries at the selected state.

### 2.3 Model capacity, optimization, and seed variability

- Historical approved-family trainable parameter counts (`d_a=2304`, `d_b=256`, 7 classes, hidden `64`): `unimodal_a 152,135`; `unimodal_b 21,063`; `add_indep 173,198`; `int_erm 168,519`; `add_joint 173,191`; `add_cap 167,531` (`hidden_dim=62`, relative difference from `int_erm` `0.00586 <= 0.05`); `frozen_add_plus_res` `41,175` trainable residual parameters (total architecture base + residual). Historical `fit_and_predict_arrays_v2` also instantiated and trained an **unapproved `mro_adapted` model** (`338,633` parameters) even though it was excluded from approved comparisons. This is a **confirmed protocol deviation** for TIL-1P and is eliminated in the new versioned implementation; `models_v3p.py` never imports, instantiates, or trains MRO.
- Optimization is deterministic full-batch Adam (`lr=1e-3`, `weight_decay=1e-3`, 80 epochs, CE) with seeded model initialization; checkpoint selection uses source_select only. No scheduler, dropout, augmentation, or early-stopping patience was used. The low-rank bilinear predictor (`LowRankBilinearMLP`) is new in TIL-1P and is capacity-matched deterministically to `int_erm` (within 5%).
- Historical source `I_src` seed variability was substantial: SD `0.029739` (`AC`), `0.024084` (`HC`), `0.031077` (`HA`); positive-seed counts `1/5`, `2/5`, `4/5`; selected comparators vary across seeds. This motivates reporting seed-level and group-level effects separately rather than overinterpreting means.

### 2.4 Native encoder tensor shapes, temporal pooling, and input interfaces

From pinned HAC H0/H1 smoke receipts and encoder code (official SlowFast R101 RGB + `AVENet` VGGSound checkpoint; strict checkpoint hashes preserved):

| Encoder | Input tensor shape | Native tensor after encoder | Historical R00 pooling | Historical feature dimension |
|---|---|---|---|---:|
| SlowFast RGB (slow path) | `[1, 3, 32, 224, 224]` (official `SampleFrames` clip_len 32, interval 2) | `x_slow [1, 2048, 8, 7, 7]` (time × height × width) | `cls_head.avg_pool` = adaptive mean over all `(T,H,W)` to `[1,1,1]` | `2048` |
| SlowFast RGB (fast path) | same input | `x_fast [1, 256, 32, 7, 7]` | same global average | `256` |
| Audio `AVENet` layer3 | spectrogram `[257, 1004]` (float32, 16 kHz, `nperseg=512`, `noverlap=353`, `training=False`) | `feature_map [1, 256, 17, 63]` (channel × frequency health × time) | `feature_map.mean(dim=(2,3))` | `256` |
| Concatenated historical R00 | — | — | concatenated global pools | `2304 + 256 = 2560` |

- SlowFast slow output retains `8` temporal bins from input `32` frames (resample ratio 4); fast output retains `32` temporal bins (speed ratio 4). Audio layer3 retains `63` time bins over the spectrogram window; `17` is the frequency axis.
- **Temporal correspondence limitation (design/benchmark limitation, not silently repaired):** the audio feature map's `63` bins are not a direct one-to-one time base with SlowFast's `8`/`32` bins. Official `get_spectrogram_piece` slices audio at `frame_inds[0]/24.0` to `frame_inds[-1]/24.0` (nominal 24 fps), then always resamples/tiles the slice to `160,000` samples (10 s) before computing a `257×1004` spectrogram and `63`-bin layer3 map; the video clip contains 32 sampled frames spanning an official 64-frame window. Therefore R10/R11 must preserve native temporal tensors without claiming fine-grained cross-modal bin alignment or synthesizing interpolation.

### 2.5 Official 24-fps assumptions and actual clip timing

- Official `HACDOMAIN.__getitem__` computes `start_time = frame_inds[0]/24.0`, `end_time = frame_inds[-1]/24.0`; official adapter preserves this exactly for historical R00.
- Existing H1 catalog/receipt: `3,357` clips; only `297/3,357` (`8.85%`) have exact `24.0` fps; distinct rounded rates `217`; top rates `30.0` (`1,035`), `25.0` (`726`), `29.97` (`637`), `24.0` (`297`), `23.976` (`246`), `15.0` (`69`), etc.; `95` clips have official `end_time > audio duration`; audio samplerate `16,000 Hz` for all clips; durations `0.34–30.38 s`; video frames `25–912`.
- Bounded isolated-env inspection of real decoded frames confirms decoded PTS can differ from `frame_indices/24`: e.g., a 29.97 fps clip with `frame_inds` `[118,180]` gives official times `4.9167–7.5000 s` versus decoded PTS times `3.9373–6.0060 s`; a 25 fps clip gives official `0.4167–3.0000 s` versus decoded PTS `0.4000–2.8800 s`; a 24 fps clip matches official (`7.9583–10.5417 s`). Corrected physical timing must use actual decoded frame timestamps and audio metadata, not nominal FPS; exact corrected-timing definition and verification are deferred to P2 and will be frozen before extraction.
- `frame_inds` follows official `SampleFrames` test-mode centering/window logic over `total_frames = n_frames - 1`; P2 must preserve exact frame identities and compare R00 parity with the historical feature arrays before claiming corrected timing.

### 2.6 Physical group independence limitations (preserved)

- HAC is a development-qualification dataset with rotating LODO domains, not independent dataset families. Frozen manifests have `source_assess` group counts `376` (`AC`), `494` (`HC`), `434` (`HA`); `target_assess` group counts `276`, `158`, `218`. H1 audit: `24` human duplicate clip IDs, `3` animal source-video overlapping groups and `1` exact video duplicate, `3` mixed-label animal groups, cartoon exact video duplicate merged; physical recording independence is unresolved.
- Historical Gate 4 remains `UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE` (`passed=null`). TIL-1P will retain group-level paired reporting and this limitation; no population-level or causal claims will be made.

## 3. Classification of Findings

| Category | Finding | Location | Impact on TIL-1P |
|---|---|---|---|
| **Confirmed defect** | Residual model always extends `add_cap`, not source-selected strongest additive comparator | `models_v2.py`; saved residual states | Fixed in new `models_v3p.py`; historical results preserved and flagged |
| **Confirmed defect / protocol deviation** | Historical fitter trains unapproved `mro_adapted` model (`338,633` params) | `models_v2.py` | New versioned fitter excludes all MRO construction/training |
| **Protocol deviation documented** | Historical target protocol (official ERM) combined target test+train; full ERM uses 512-D partially initialized AudioAttGenModule | H2.3 report | TIL-1P continues frozen-feature TIL protocol, not official ERM reproduction |
| **Protocol deviation documented** | `num_workers=16` H2.3 runtime setting; official ERM single seed | H2.3 report | Historical evidence only; not used for TIL-1P readout scoring |
| **Design limitation** | Official 24 fps timing assumption vs actual video PTS/timing (only 8.85% exact 24 fps; 95 end>duration) | `hac_adapter.py`, H1 feature report | Addressed explicitly by P2 R00/R10/R01/R11 factorial interfaces with decoded PTS + audio metadata; never silently patched |
| **Design limitation** | Historical global pooling discards native temporal axes; SlowFast (8/32 temporal bins) and AVENet (63 time bins over tiled 10 s audio) have different temporal supports; no documented cross-modal bin correspondence | `hac_adapter.py`, H0 smoke | P2 inspects native support and preserves native temporal tensors without interpolated alignment; evaluate feasibility/honesty |
| **Design limitation** | Large train→selection gap and no saved per-epoch loss curves; residual overfits relative to selected additive comparator | P0 diagnosis | New versioned trainer records histories and exact train/selection evidence |
| **Design limitation** | Approximate physical group independence / duplicate clusters / mixed-label animal groups; HAC development qualification | H1 partition audit | Preserve limitation and group/seed reporting; no causal/population claims |
| **Unavailable evidence** | Historical per-epoch train/validation trajectories and selected epoch IDs were not persisted; only final states and `fit_seconds` recoverable | saved TIL-1H result JSON | Do not infer or fabricate; documented as unavailable; new runs log them |
| **Unavailable/historical** | Historical results remain valid for the frozen TIL-1H protocol because they are preserved and independently replayed; not overwritten or reinterpreted | TIL-1H reports/receipts | New versioned outputs isolated under `til1p-results` |

## 4. Versioned Implementation and P0 Verification

New code (historical files untouched):
- `acmmm/til/baselines/models_v3p.py`:
  - Implements approved readout families only: `unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap`, `int_erm`, `lowrank_bilinear`, `frozen_selected_add_plus_res`; no MRO import/instantiation/training.
  - `FrozenSelectedAdditivePlusResidual` freezes the **actual source_select-selected additive module** (supports `add_indep`, `add_joint`, or `add_cap`), initializes residual head at zero so initial output equals selected base, and asserts frozen base state unchanged after training.
  - `LowRankBilinearMLP` with deterministic hidden/rank search to match `int_erm` parameter count within frozen `capacity_tol <= 0.05`; reports exact counts/differences.
  - Source-train-only normalization; source_select-only comparator selection using stable unclipped group-macro NLL; records train/selection history and selected epoch/state summaries; returns per-model states and normalization statistics for independent replay.
- `acmmm/til/tests/test_til1p_baselines.py`: 5 behavioral tests passing in `20.074s`:
  1. `test_source_only_normalization_and_training_isolation`: mutates both assessment features and labels; verifies fitted model states, normalization statistics, selected unimodal/additive comparators, and source_select predictions unchanged, while target predictions respond to target feature changes.
  2. `test_residual_extends_selected_additive_and_freezes_base`: verifies all three additive base types and base invariance; result-level base equals `selected_add`.
  3. `test_no_unapproved_mro_models_are_trained`: approved model set exact and AST confirms no MRO symbols.
  4. `test_capacity_matching_and_selection_contract`: `add_cap` and `lowrank_bilinear` within 5% of `int_erm`; residual total/trainable counts consistent.
  5. `test_source_select_selection_ignores_target_assessment_labels`: flipping target assessment labels leaves all fitted states, selection, and predictions unchanged.
- Read-only diagnosis script `acmmm/til/diagnostics/til1p_p0_audit.py` (no writes to historical roots; output only `acmmm-data/til1p-results/p0_historical_diagnosis_v1.json`).
- Verification commands executed: `python -m unittest acmmm.til.tests.test_til1p_baselines -v` (exit 0, 5/5), `python -m py_compile` on new modules, and `python -m acmmm.til.diagnostics.til1p_p0_audit` (exit 0; read-only historical parity max diff `7.63e-06`). Historical paths untouched (`git status` only new TIL-1P files).

## 5. Executable Diagnostic Plan and Gate P0

1. **P1 (synthetic representation qualification):** Freeze analytic finite-state oracle risks (unimodal/additive/Bayes) and synthetic regimes covering full information, unimodal-sufficient interaction-destroying compression, interaction-preserving compression, matched-dimensionality random compression, temporal full-resolution vs temporal averaging, additive-only control, stable interaction positive control, and readout-underfit control. Run 5 seeds through the same approved readout suite, independent replay, and fail-closed negative tests. Stop on frozen gate failure.
2. **P2 (HAC representation interfaces):** Inspect actual decoded video PTS/audio metadata, define corrected-physical-timing audio slice using actual frame PTS (preserving official frame indices and audio resampling semantics), inspect native temporal tensor axes and whether correspondence is physically meaningful, verify historical R00 parity, run bounded source-train-only smoke, profile GPU/CPU/storage, then extract R10/R01/R11 (with R00 verification) treating native temporal features as preserved temporal axes after spatial/frequency averaging without undocumented alignment/interpolation. Persist private feature/catalog/timestamp/checkpoint/source receipts under `acmmm-data/til1p-results/`. Gate P2 requires provenance/timing/sample-identity/deterministic-forward checks.
3. **P3 (HAC factorial assessment):** Before any scoring, commit and freeze `TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md` defining R00/R10/R01/R11, 3 LODO configs, seeds `0..4`, source roles, normalization, comparator/interaction model selection, parameter/training budgets, primary unclipped group-macro NLL and sensitivities, factorial contrasts, EMAP/CC re-pairing diagnostics, exact screening criteria, decision logic, and resource ceilings. Use only frozen artifacts/source-only selection; report all domains and paired group/seed effects; preserve limitations.
4. **P4 (independent verification/final decision):** Replay metrics/factorial contrasts/selection/gates in float64 with no production imports, verify representative forward predictions, add negative tests (identity/timing/leakage/comparator/missing config/non-finite/corrupted receipt), run complete TIL and ACM MM test suites, produce required reports, and return exactly one allowed recommendation with actual resource/failure accounting.

**Gate P0: PASS.** Implementation issues are understood and classified, historical results are preserved with verified state/prediction lineage, the two required implementation issues are corrected in new versioned code with behavioral tests passing, and the executable diagnostic plan is established under the authorized TIL-1P ceilings (`4` A6000 GPU-hours, `16` CPU-core-hours, `10 GiB` additional persistent storage, max 2 concurrent A6000 GPUs, zero new dataset/checkpoint downloads). Proceed to P1.
