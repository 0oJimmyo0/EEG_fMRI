# CMJ-0B-C Focused Fidelity Audit Report

**Audit scope:** CMJ-0B-C final closeout and focused fidelity audit of conventional TTA chronology evaluation and implementation, including actual production code inspection and artifact-only/synthetic checks. No new preprocessing, training, validation tuning, dev_test scoring, methodology changes or sealed access was performed. No scientific results were modified.

**Overall audit finding:** **No material implementation-fidelity issue found.** The unusually large chronology interactions are reproducible from the frozen production predictions and are consistent with the frozen protocol's block-online semantics; a specific causal mechanism (e.g., BN batch-statistic shift and entropy-update dynamics under small nonstationary chronological blocks) was **not** established by a new ablation and is explicitly distinguished from empirical findings below.

## 1. Code audit: files and verified properties

| File | Audited behavior | Finding |
|---|---|---|
| `stream_engine.py` | Deterministic per-subject PCG64 shuffle from SHA-256 seed law; chronological indices; `make_blocks` partitions every permutation into consecutive blocks of 16 with final partial block retained; `predict_static` scatters block logits back to original epoch identity; `predict_tent_pu` scores first pre-update logits per block, updates K times, carries model/optimizer within subject-stream; `apply_corruption` applies persistent modality dropout/noise with exact protocol seed law. | **Fidelity verified.** No missing/duplicate epoch, no ordering or label-alignment defect. Fresh model/optimizer per subject/stream/seed/method call; no cross-method or cross-seed mutation. |
| `evaluate_dev.py` | Reads frozen config/checkpoint hashes; explicit dev-label guard; loads subject signals and labels in same sorted `dev_sids`/offsets order; computes corruption input once per subject-stream and reuses it across seeds/methods; evaluates each stream/seed/method with identical block list per regime; saves probabilities at `[stream, seed, method, epoch, class]`; records metadata and per-subject metrics. | **Fidelity verified.** Corruption pairing and state isolation are guaranteed by code structure. Source-Only clean shuffled vs chronological persisted probabilities have `argmax mismatch = 0` and max abs probability difference `2.98e-7` (floating-point batch-order noise only). |
| `tta.py` | `configure_source_only` eval mode with source BN running statistics; `configure_bn_adapt` train mode, frozen parameters, all BN1d `track_running_stats=False`, running buffers removed (current-block batch stats only, no carryover); `configure_tent_bn1d` train mode, only BN1d affine weight/bias trainable, forced batch stats, no running buffers; `collect_bn1d_params` only BN1d affine; `tent_pu_block` returns detached first-forward scores and performs K entropy-minimization steps. | **Fidelity verified.** BN1d manual batch mean/variance over axes `(0,2)` with `unbiased=False`, eps `1e-5`, matched production configured layer to `3.6e-7`. No stochastic/dropout layers or non-BN1d BatchNorm modules exist in the model. |
| `model.py` | Four-branch 1D residual CNN + gated fusion; 40 `BatchNorm1d` layers; no dropout/stochastic layers; parameter count `727,173`. | **Fidelity verified.** No train/eval stochasticity difference; branch/modality slice order matches cache layout `(EEG4, EOG2, EMG1, ECG1)`. |
| `metrics.py` | Per-subject eligible-class macro F1 (recall of absent classes excluded; per-class F1 zero when denominator zero), fixed-five macro, balanced accuracy over ground-truth-present classes, accuracy, N1-F1 only when N1 present; base-2 JS divergence/entropy. | **Fidelity verified.** Independent recomputation matched all 1,800 saved subject-method-stream-seed records with max abs difference `0.0`. |
| `analyze_dev.py` | Seed-averaged paired gains/interactions within participant; shared `PCG64(2030)` bootstrap index matrix `10000 x 20`; percentile linear two-sided quantiles; Bonferroni M=6 primary and M=12 secondary; gate clauses; natural-saturation diagnostic slice. | **Fidelity verified.** Contrast point estimates max diff `0.0`; adjusted CI max diff `5.6e-17`. Gate logic matches frozen protocol: gate 1 `>=0.70`; gate 3 is OR of both-method chronology interaction clause and both-method same primary EEG-corruption condition clause. |

## 2. Focused audit checks (artifact-only + synthetic fixtures)

Private final receipt: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/evaluation/cmj0b_c_fidelity_audit_v2.json`.

### 2.1 Artifact checks: 12/12 PASS

- **Shape/metadata order:** `probs=(10,3,3,18287,5)` float32; labels `(18287,)` int8; streams `['clean_shuffled','clean_chronological','EEG_dropout','EOG_dropout','EMG_dropout','ECG_dropout','EEG_noise','EOG_noise','EMG_noise','ECG_noise']`; seeds `[2027,2028,2029]`; methods `['source_only','bn_adapt','tent_pu']`.
- **Probability integrity:** all finite in `[0,1]`; max abs softmax row-sum minus 1 = `1.99e-7`.
- **Subject/offset alignment:** 20 sorted dev subjects; offsets `0..18287` strictly increasing; per-subject saved labels match cache labels **20/20**; cache HDF5 signal lengths match offsets **20/20**.
- **Identical epoch/block accounting:** total epochs `18,287`; all 20 subjects have final partial blocks (min `1`, max `15` epochs); block count `ceil(n/16)` identical between shuffled and chronological regimes.
- **Static regime invariance:** Source-Only clean shuffled vs clean chronological: max abs prob diff `2.98e-7`, argmax mismatch `0` across all 3 seeds.
- **Metrics/contrasts/bootstrap/gates:** independent metric recomputation matches 1,800 saved subject records with max diff `0.0`; chronology point estimates `BN-Adapt -0.4251935669747219`, `Tent-PU -0.4292727993853892` and all corruption-gain points match public summary with max diff `0.0`; bootstrap adjusted chronology CIs match with max diff `5.6e-17`.

### 2.2 Synthetic fixture checks: 6/6 PASS

- **Block coverage/identity mapping:** `n=19` synthetic epochs; shuffle block sizes `[16,3]` equal chronological sizes `[16,3]`; permutation exhaustive and deterministic; engine outputs vs per-epoch reference max diff `1.1e-8`; original epoch identities preserved.
- **BN1d reduction axes/source statistics:** BN-Adapt layer in train mode with batch stats (running stats disabled) matches manual per-channel mean/variance over batch+length axes `(0,2)`, `unbiased=False`, eps `1e-5`, affine transform, max diff `3.6e-7`; Source-Only uses eval mode and source running buffers loaded strictly.
- **BN-Adapt stateless/isolation:** block B after block A vs fresh model max diff `0.0`; perturbing one epoch within a block changes other epochs' logits (`0.171`), confirming current-block batch-statistic coupling, not cross-block carryover; all params frozen; no running buffers; singleton-block B=1 output finite.
- **Tent-PU ownership/reset/timing:** exactly 80 BN1d affine parameter tensors trainable; optimizer parameter IDs exactly equal BN affine parameters; all BN running stats disabled; K=1 scored first forward equals pre-update forward (`0.0` max diff); fresh model/optimizer reset reproduces score `0.0`; optimizer state empty at creation; all 80 affine tensors changed after K=1; source state tensors unmodified; K=3 produces 3 losses and scores first-forward detached logits (K=3 vs post-update final forward differs `0.00194` on fixture, consistent with documented official K=3 final-forward semantics difference).
- **Method state isolation/repeatability:** source state unchanged after all method calls; BN-Adapt repeated calls bit-equal; Tent-PU repeated calls max diff `0.0`; deterministic outputs; tentative displacement positive for Tent-PU and `0.0` for BN-Adapt.
- **Corruption pairing:** all 8 conditions deterministic and exact to protocol seed law; dropout zeros only selected modality; noise adds exact seeded N(0,3) realization only to selected modality and clips `[-20,20]`; untouched modalities bit-equal.

### 2.3 Chronology interaction audit and empirical vs causal interpretation

**Empirical findings from persisted frozen predictions (no new scoring):**

- Chronology interaction is negative for **20/20** subjects under both BN-Adapt (range `-0.4994` to `-0.2934`, median `-0.4321`, mean `-0.4252`) and Tent-PU (range `-0.5002` to `-0.3004`, median `-0.4343`, mean `-0.4293`).
- Clean chronological predictions collapse toward class N2:
  - BN-Adapt predicted proportions `(W,N1,N2,N3,R) = (0.047,0.124,0.745,0.041,0.042)` vs true `(0.175,0.115,0.379,0.178,0.152)`; primary F1 drops from `0.7319` shuffled to `0.3067`.
  - Tent-PU predicted proportions `(0.047,0.119,0.755,0.039,0.039)`; primary F1 drops from `0.7336` shuffled to `0.3043`.
  - Source-Only is unchanged (`0.7465` both regimes; identical argmax).
- Validation-only tuning (before dev evaluation) already showed large Tent-PU clean chronological degradation (`~0.28–0.29`) relative to clean shuffled (`~0.70–0.72`), reducing concern that dev results arise from a dev-only artifact.
- Code inspection and synthetic checks show no label/order misalignment, no data leakage, no cross-subject/seed/method state bleed, and no discrepancy in BN1d/Tent-PU definitions against frozen protocol and official reference parity fixtures.

**Unverified causal hypothesis (not claimed as established):** Because BN-Adapt is stateless per block and chronological 16-epoch blocks are temporally contiguous/nonstationary while shuffled blocks average over the recording, current-block BN1d batch statistics can shift substantially relative to source running statistics; this provides a plausible explanation for the collapse. Tent-PU shares forced batch-statistic BN1d plus blockwise entropy minimization, and similarly degrades. However, no new controlled ablation (such as alternate block sizes, source-statistic-only normalization, or feature-statistic diagnostics) was authorized in closeout, so the precise causal pathway and relative contributions of batch-statistic shift vs entropy-update dynamics remain **unverified**. The audited classification is an empirical statement under the frozen block-online protocol and does not rely on a causal mechanism claim.

## 3. Independent replay shared-assumption review

- `independent_replay.py` imports **no** production CMJ-0B modules and independently recomputes metrics, bootstrap intervals, gates, parameter count, preprocessing fixtures/parity, official Tent/BN1d parity fixture checks, and split-isolation checks from persisted artifacts and pinned official Tent.
- Residual shared assumptions identified (Low/Informational severity):
  1. Independent replay does not re-run full GPU dev inference; it trusts that persisted `probs` arrays are correctly aligned with labels/subject offsets and stream order. **Mitigation in this audit:** cache-label match `20/20`, cache-signal-length/offset match `20/20`, Source-Only shuffled/chron identity argmax mismatch `0`, 1,800 saved subject metrics independently reproduced with `0.0` diff, and code inspection of the single write path in `evaluate_dev.py`.
  2. `eval_config_derived_hash_placeholder` is recorded by replay rather than compared to a separate expected constant; however replay separately verifies that current config hash matches dev metadata/public summary (`7bca74e8...`).
  3. Frozen eval config `code_hashes` covers methodology modules (`model.py`, `tta.py`, `stream_engine.py`, `train_source.py`, `tune_validation.py`, `preprocess.py`, `metrics.py`), not `evaluate_dev.py`/`analyze_dev.py`; `analyze_dev.py` had a post-analysis reporting-only classification-field addition before the final summary/results, with no metric/gate-value changes. Final independent replay v3 was run on the final analyzer/verifier/evaluated artifacts.
- These assumptions do not conceal the audited discrepancy above: they are residual provenance/trust boundaries, documented transparently, and no evidence indicates they altered scientific results.

## 4. Preserved failure/debugging records

- **Audit harness first run (`cmj0b_c_fidelity_audit_failed_harness_v1.json`, private):** failed only the synthetic Tent-PU ownership/reset check due to two bugs in the *audit script* — swapped unpacking order of `collect_bn1d_params` (`params, names`) and checking optimizer-state emptiness after an optimizer step instead of at creation. Corrected and rerun; final audit v2 passed all checks. No production code, data, results or methodology changed.
- **Independent replay failed v1:** preserved privately (`independent_replay_failed_v1.{json,log}`); root causes were verifier-only (post-normalization quantile impossibility, BN buffer count included as parameters, hardcoded stream index order, float32/float64 entropy precision). Corrected verifier passed v2 and v3 `26/26` without production changes.
- **Historical CMJ-0B production failures:** preserved private receipts/logs (protocol verifier case-sensitivity test fix; preprocessing temp suffix/NFS/raw-order fixes; tuning `NameError` at config write before accepted results/fix; TTA fixture helper fixes; verifier raw-order test fix). All accepted results used the corrected frozen implementations.

## 5. Final verification state

- Production tests: **18/18 OK** fresh rerun.
- Protocol verifier: **19/19 VERIFIED**, failure_count 0 fresh rerun.
- Independent replay v3 (Slurm job `15459495`, 1 CPU, 40 s): **26/26 VERIFIED**, failure_count 0.
- Report JSON parse: **8/8 OK**; `git diff --check`: clean.
- Resource accounting (full details in `CMJ_0B_RESOURCE_CONSUMPTION_RECEIPT.json`): cumulatively **35 Slurm jobs**, CPU **2.1944 core-hours** (`7,900 s`; cap 24.0), GPU **0.99 h** (cap 6.0), private derived storage **11,289,529,625 B** apparent (cap 15,000,000,000), new dataset **0 B**. CMJ-0B-C added job `15459495` (`42 s` Slurm CPU) plus conservative local CPU accounting (~`40 s`); total including conservative local estimate **2.2056 core-hours**. Additional storage `< 0.05 MB` (cap 100 MB); GPU 0; zero downloads.

**Final closeout classification:** **`CMJ-0B COMPLETE — PROBLEM QUALIFIED AND IMPLEMENTATION VERIFIED`**. Stop for researcher review; do not initiate CMJ-0C, CMJ-0M, CMJ-1 or implement CM-JEPA-TTA.
