# PB-N3A — WEAR Data and Temporal Acquisition Qualification

**Executor-only status:** **`VERIFIED`** (with explicitly flagged unresolved visual extraction-internal support; see below).  
**Branch:** `codex/acmmm-robust-fusion`  
**Start/expected base HEAD:** `eb4a953301eec78e5f784af4cef72eded5625f99`  
**Official reference:** `https://github.com/mariusbock/wear` pinned commit `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`; docs `https://mariusbock.github.io/wear/`.  
**Dataset endpoint:** `https://ubi29.informatik.uni-siegen.de/wear_dataset/`.  
**License/access:** CC BY-NC-SA 4.0 (noncommercial); public Apache HTTPS directory and selective per-file GET/HEAD resolved without credentials, login or click-through agreement. No raw dataset/features were committed to Git.

## Final statuses per requirement

| Requirement | Status | Basis |
|---|---|---|
| Task 1 — Official WEAR source/metadata record | **VERIFIED** | Endpoints, license/access, archive and selected file sizes, official splits/partitions, chronological order, annotation schema/18 classes/implicit `null` background, feature variants/dimensions, 60-frame/30-stride timing semantics, pretraining/leakage provenance, and independent modal accessibility recorded in frozen spec, manifest, and provenance matrix. Visual extraction-internal caveat below is explicitly flagged. |
| Task 1 sub-item — I3D internal receptive field / normalization fit scope | **UNVERIFIED** | Official repository does not publish the I3D feature-extraction script or checkpoint; exact internal receptive-field/optical-flow boundary and preprocessing fit scope cannot be independently reconstructed from published code without raw video (raw video excluded by scope). Window boundary is supported by official config/loader and `unknown_or_noncausal_support=True` is carried by the adapter. |
| Task 2 — Acquired file verification | **VERIFIED** | All 5 selected files (annotation split + 2 inertial + 2 I3D, participants `sbj_1`, `sbj_2`) present in authorized private storage; sizes match expected; SHA-256 recorded; NumPy load with `allow_pickle=False`; exact shapes/dtypes; all finite; row counts match annotation durations and official window-start formula; participant identity bound to filenames/stores. |
| Task 3 — Deterministic temporal acquisition adapter | **VERIFIED** | Independent inertial/visual stores; explicit per-row half-open support and earliest availability arrays; separate annotation/scoring store; inertial-only default; explicit authorizations; exact visual count/cost accounting; participant-boundary reset; label-free strict policy view; unauthorized/current/future visual payloads rejected before inspection; no unacquired visual payload materialized by policy view; window-end availability only under verified timing flag with unknown/noncausal visual support flagged. |
| Task 4 — Synthetic tests and independent replay | **VERIFIED** | Unit tests **12/12 PASSED**; independent replay with **no production imports** **12/12 checks, failure_count 0**, 254 numeric array/scalar comparisons over 2,269 elements, max abs/relative/normalized tolerance error `0.0`, tolerance violations `0` vs `atol=1e-10, rtol=1e-10`; covers parity, isolation, invariance, rejection, periodic strides 2/3/5/10, counts/cost, boundary reset, determinism, malformed inputs, PB-N1 single-exchange invariants. |
| Scope/resource controls | **VERIFIED** | No training, scoring, policy fitting, oracle analysis, HMC/external benchmark, raw video, combined-feature substitution, full archive, checkpoint, or PB-N3B execution. CPU conservative ≤0.005 core-h (cap 4), GPU 0 h, transfer 268,835,228 B (cap 5 GiB decimal 5,368,709,120 B), private storage 268,840,956 B (cap 8 GiB), temp public-reference material 14,033,597 B (cap 150 MiB), public additions <5 MB. |

## Task 1 — Official source/provenance record

- Dataset archive summary from official README/directory listing: annotations ~14 MB (JSON per split under `12fps/`, `30fps/`, `60fps/`); processed ~44 GB (inertial `50hz/`, I3D `60fps/`, combined `60fps/`, each with `30_frames_15_stride`, `60_frames_30_stride`, `120_frames_60_stride`, participant files `sbj_0.npy`..`sbj_23.npy`); raw ~164 GB (`raw/camera/`, `raw/inertial/`), not downloaded.
- Main official splits: `annotations/60fps/wear_split_k.json`, `k=1..18`; validation `sbj_(k-1)`, training the other 17 `sbj_0..sbj_17`. First split `wear_split_1.json` validation `sbj_0`; training ascending is `sbj_1, sbj_2, ..., sbj_17`. Selected bounded participants: **`sbj_1` and `sbj_2`**. Test splits `wear_test_split_1..6.json` validate `sbj_18..sbj_23`; special test split files inspected for metadata only and not acquired.
- Annotation format: THUMOS14-style JSON with `version`, `database`, `label_dict`. Participant entry: `subset`, `duration` (seconds), `fps` (60), `annotations`; each annotation: `label`, `segment` `[start_s,end_s]`, `segment (frames)` `[start*fps,end*fps]`, `label_id`. 18 activity classes in `label_dict` `jogging` id 0 through `bench-dips` id 17; background is implicit `null`/absence (official writer omits `null` intervals). Chronological order within participant is generated from the sequential raw label stream and sorted by start time.
- Feature variants: inertial `(N,600)` 12 sensor axes × 50 samples flattened channel-major; I3D visual `(N,2048)` concatenated two-stream RGB+flow features; combined `(N,2648)` = inertial 600 + I3D 2048; combined not acquired. Independent HTTPS accessibility of inertial and I3D per-participant files confirmed.
- Official preprocessing/loader temporal alignment: 60fps, 60-frame window, 30-frame stride -> 1.0 s window / 0.5 s step; inertial 50 Hz, 50-sample window, 50% overlap -> 25-sample = 0.5 s step, 1.0 s window. ActionFormer loader uses `feat_offset = 0.5*num_frames/feat_stride = 1.0` grid at 0.5 s step, consistent with row `t` covering half-open support `[0.5*t, 0.5*t+1.0)` s and centered at `0.5*t+0.5` s. Earliest availability under full-window availability is `0.5*t+1.0` s.
- Extraction/training provenance and leakage notes: paper states two-stream I3D features pretrained on Kinetics-400; no WEAR fine-tuning documented in inspected repo. I3D features are offline precomputed; exact extraction code/checkpoint and normalization fit scope absent from pinned repository. Inertial preprocessing is explicit in published script (`4_create_features_and_annotations.py`) and matches acquired row counts exactly. Visual internal receptive-field/flow support beyond the declared clip is flagged unknown/noncausal; window-end earliest availability uses official config/loader provenance.

## Task 2 — Acquired files and verification

All files were acquired only after freezing `CMJ_PBN3A_SPEC_FROZEN.json` and `CMJ_PBN3A_ACQUISITION_MANIFEST.json`. Private verification receipt: `receipts/data_verification_receipt.json` under the authorized private root; public-safe summary: `CMJ_PBN3A_DATA_VERIFICATION_SUMMARY.json`.

| File / participant | Bytes | SHA-256 | Shape / dtype / finite | Verification |
|---|---:|---|---|---|
| `annotations/60fps/wear_split_1.json` | 221,596 | `83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793` | Valid JSON; 18 participants | Size/SHA match; `sbj_1` Training duration 2778.0 s, 37 annotations, 18 distinct labels; `sbj_2` Training duration 3564.0 s, 48 annotations, 17 distinct labels |
| inertial `sbj_1` | 26,659,328 | `1a5e1e29d08a8f098d485cc64af78d39a753fd8bf9529a2bb34ea0ae2b8e1a8c` | `[5554,600]`, float64, all finite | Size/shape/dtype/finite/row-count/participant verified; range `[-7.993144619047618, 7.991851696428571]` |
| inertial `sbj_2` | 34,204,928 | `3f6382c3c3e536d5950b9cb776790c35ed0aaf1772e3f0c7c5998eed7435c0fd` | `[7126,600]`, float64, all finite | Size/shape/dtype/finite/row-count/participant verified; range `[-7.981314857142857, 7.992365952380952]` |
| I3D `sbj_1` | 90,996,864 | `8186aa35852181d65f8be13ce7a1233b1841e5fab455d3975c1dd0004b1e50a4` | `[5554,2048]`, float64, all finite | Size/shape/dtype/finite/row-count/participant verified; range `[0.0, 3.461610794067383]` |
| I3D `sbj_2` | 116,752,512 | `694f7f79f5c03b795702953a22487f123c1681a27fd703e1ab470e0017ba219c` | `[7126,2048]`, float64, all finite | Size/shape/dtype/finite/row-count/participant verified; range `[0.0, 3.2502474784851074]` |

- Row counts match official strict window formula from annotation durations (`while curr < len - window_len`, 50/50 inertial and 60/30 visual): 5554 and 7126 rows respectively. Uniform support arrays match official starts/ends within `atol=1e-10, rtol=1e-10` (exact binary grid).
- Real adapter smoke: visual authorization stride 10 over real lengths gives exact counts `556` (`sbj_1`, cost `1390.0` at cost 2.5) and `713` (`sbj_2`, cost `1782.5`); early policy views have no labels; inertial provenance verified; visual unknown/noncausal flag true; unacquired visual rows not read.
- Acquisition note: the first local acquisition/verification attempt downloaded the annotation JSON then failed only because the local script branch called `np.load` on JSON; corrected before any feature payload was downloaded. Actual total network transfer includes annotation 221,596 B + features 268,613,632 B = **268,835,228 B**. No acquired payload was corrupted or substituted.

## Task 3 — Adapter design and semantics

Public implementation modules: `pbn3a_wear_data.py` and `pbn3a_wear_adapter.py` under `acmmm/paper_b/pbn3a/`.

- Independent `ProcessedFeatureStore` instances for inertial and visual modalities; each carries immutable feature array, participant ID, modality, explicit `support_start_s`, `support_end_s`, `earliest_availability_s`, `window_end_provenance_verified`, `unknown_or_noncausal_support`, and explicit data-layer read tracking.
- `SupportMetadata` enforces finite increasing supports and `earliest_availability >= support_end`; if window-end provenance is not verified, availability equal to window end is rejected. Visual real/synthetic stores mark `window_end_provenance_verified=True` from official config/loader alignment and `unknown_or_noncausal_support=True`; inertial stores mark verified/no unknown.
- `WearAnnotationStore` is a separate scoring interface; policy view/session accepts no annotation store/labels and returns no label fields.
- `AcquisitionSession` defaults to inertial-only visibility (visual authorized ledger starts all false). `authorize_visual(feature_row, at_tick)` is an explicit event requiring current availability and no duplicate authorization; it charges positive finite `visual_cost` once and never reads the visual payload. `authorize_periodic(stride, phase)` applies exact periodic schedule.
- Strict policy view at decision tick `t`: inertial keys `0<=u<=t` accepted; visual keys accepted only for `u<t` and explicit authorization event tick `< t`; current/future/unauthorized visual keys rejected before payload inspection; `UNAVAILABLE` singleton never inspected; omitted entries zero/mask 0. Policy view does not access store feature arrays. No current/future hidden payload affects view.
- Participant-boundary reset clears masks/history/authorization ledger/visual count/cost and rejects cross-participant stores/events. Deterministic repeated execution yields identical arrays/masks/hashes/counts/cost.

## Task 4 — Synthetic verification and independent replay

- Frozen pre-comparison tolerances: exact sizes/shapes/dtypes/counts/indices/masks/hashes; float64 `atol=1e-10, rtol=1e-10, equal_nan=False` for arithmetic/timestamps, justified by integer sample/frame preprocessing with exact 50Hz/60fps/half-second grid values.
- Unit tests: 12/12 PASSED (`CMJ_PBN3A_UNIT_TESTS_RECEIPT.json`). Names cover spec/manifest preservation, official preprocessing parity, store/timing validation, participant isolation/boundary reset, strict view/sentinel/hidden invariance, unauthorized visual payload rejection, periodic schedules strides 2/3/5/10 with exact counts/cost, PB-N1 single-exchange invariant generalization, label isolation/annotation interface, determinism/malformed inputs, real data summary/smoke, and scope/distinction text.
- Independent replay (`independent_replay.py`, no production imports): 12/12 checks PASSED, `VERIFIED`, failure_count 0, numeric comparisons 254 / elements 2,269 / max errors 0.0 / tolerance violations 0. It independently recomputes official window starts/counts/hashes, periodic schedules, strict views/masks/cost, boundary reset, hidden invariance, determinism, PB-N1 exchange invariants, and checks frozen manifest/summary/unit receipt integrity.
- Simulated access vs feature computation vs physical sensor acquisition: PB-N3A models software authorization/visibility events on already precomputed processed feature arrays only. Feature computation (inertial windowing/I3D extraction) happened offline before PB-N3A; physical camera/smartwatch acquisition is neither modeled nor controlled. No energy-saving or physical acquisition latency claim is made.

## Blockers and unresolved assumptions

- **Blockers:** none for the authorized PB-N3A scope.
- **Unresolved assumption U1:** official I3D extraction script/checkpoint absent; internal receptive field/flow boundary beyond declared clip and preprocessing fit scope unverified; flagged in adapter.
- **Unresolved assumption U2:** no feature normalization/standardization fit scope documented in inspected official repository files; stored values preserved without invented normalization.
- **Unresolved assumption U3:** software access only; no physical capture/energy claim.

## Resource accounting

- CPU conservative total **0.005 core-hour** (measured final scripts ~1.34 CPU-s plus acquisition 2.05 CPU-s and repeats/shell overhead; cap 4.0 core-h).
- GPU **0 h**; no Slurm jobs.
- Dataset transfer **268,835,228 B** (~0.2504 GiB; cap 5 GiB decimal).
- Private storage **268,840,956 B** (~256.3 MiB; cap 8 GiB).
- Temporary public-reference material **14,033,597 B** (~13.4 MiB; cap 150 MiB); public PB-N3A additions well below 5 MB. Peak RSS 576,312 KB (data qualification process). See `CMJ_PBN3A_RESOURCE_ACCOUNTING.json` and `CMJ_PBN3A_VERIFICATION_RECEIPT.json`.
- Stop after PB-N3A; no PB-N3B execution.
