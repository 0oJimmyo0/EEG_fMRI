# A1-Q Adapter Verification Report — Q0 Safeguards, Q3 Deterministic Synthetic Adapters, Independent Replay, and Test Evidence

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Contract:** `A1Q_REVISED_RESEARCH_CONTRACT.md` SHA-256 `0f5cb04416af2b34a1c07b4c70fd3cc958e3f984978897e85bd994c0636bf2cf`  
**Status:** **Q0 all seven safeguards PASS; Q3 deterministic synthetic adapters PASS; independent replay VERIFIED; complete Paper A tests `29/29` PASS.** No real benchmark payload/fitting/scoring; A1-P code and receipts unchanged (verified hashes below).

## 1. A1-Q Implementation Files and Hashes

| File | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `acmmm/paper_a/q0_safeguards.py` | 32,582 | `557c6a2a28f1266df85d2156a5ea3641c5f18496445b657dc4ab79d9ea57571f` | Additive Q0 safeguards wrapping frozen A1-P adapter |
| `acmmm/paper_a/q1_oracle_diagnostics.py` | 38,671 | `dcc232ca93a84e1bc0489c97455fd6d0b0c1f07eae53eee5cd39a18582db0c43` | Q1 exact discrete oracle + official PID/LSMI qualification driver |
| `acmmm/paper_a/q1_independent_replay.py` | 18,149 | `fd4b962d64428f155af5ae2af739627951f03bcc45d199e85bb7e3547e0f354c` | Q1 zero-production-import replay (AST-tested) |
| `acmmm/paper_a/benchmark_adapters.py` | 23,564 | `cffa5459d960feb0b37e6cae817fa8d956002cb9e57ffd14e4456f66217f9251` | Deterministic CREMA-D-Irony/HM adapters, synthetic/metadata only |
| `acmmm/paper_a/q3_synthetic_standins.py` | 5,140 | `3da407e2fd5af74fbfefda396ff4287f036853f4e0cf1ed091fe219db81b60ac` | Deterministic synthetic stand-ins |
| `acmmm/paper_a/q2_metadata_audit.py` | 22,899 | `da05a570e160c35d638d9dc38937e9b8796562cf1a275cc32acd6d0c5c005f79` | Q2 metadata-only audit |
| `acmmm/paper_a/a1q_q0_verification.py` | 18,150 | `74fbc9055fc71e1a70415b8235b643da3cb8c39b623989f7cfd7868050588070` | Q0 formal verification driver |
| `acmmm/paper_a/a1q_q3_verification.py` | 19,751 | `233194983625e68736d84b654e85d05be591699ae139a53750d1bb97230de65c` | Q3 formal verification/replay driver |
| `acmmm/paper_a/tests/test_a1q_q0_safeguards.py` | 17,719 | `1823f1c45c6137e784dab3928ca0572640fb4cf8f5050e05d9af9aefc0741835` | Q0 unit tests |
| `acmmm/paper_a/tests/test_a1q_oracle.py` | 3,925 | `f821bbaaa946ae186e78bb3bffd519f75b2f0df3859eca256206b16565131242` | Q1 oracle/replay AST tests |
| `acmmm/paper_a/tests/test_a1q_adapters.py` | 12,086 | `74c63fec71a9a8ff601d5e855507a90baf1ac43609989da76b13724984cd22c2` | Q3 adapter fail-closed tests |
| `acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md` | 19,591 | `0f5cb04416af2b34a1c07b4c70fd3cc958e3f984978897e85bd994c0636bf2cf` | Frozen contract (freeze `e0f00c9` + pre-run correction `2805189`) |

**A1-P preservation check:** `git diff --name-only 3ca3b50 --` against `adapter.py`, `independent_replay.py`, `synthetic_verification.py`, `test_a1p_diagnostic.py`, and all three A1-P receipts returned empty; hashes remain `adapter.py 125dcfd5...`, `independent_replay.py 18d3cf47...`, `synthetic_verification.py e966f7ec...`, A1-P contract `0db41d36...`. All new files are additive; Q3 verification drives the unmodified A1-P replay module to independently replay new synthetic adapter records.

## 2. Q0 Safeguards (Formal Receipt: `A1Q_Q0_RECEIPT.json`, SHA-256 `d4b3b7db...26e2c`)

Formal driver `python -m acmmm.paper_a.a1q_q0_verification` ran on a synthetic 60-row/5-role/3-class fixture, with independent recomputation of labels, coverage, donor actual feature fraction, micro/group-macro temperature objectives, physical exclusion/mutation invariance, EMAP multi-seed subset identity/variability, and versioned log preservation. Result: **all 7 criteria PASS**.

| Safeguard | Implementation / independent verification evidence |
|---|---|
| **Q0-1 Integer labels before conversion** | `validate_integer_labels_pre_conversion` rejects float/string/object/bool/non-integral/out-of-range labels before any int64 cast and before `make_q0_bundle`. Formal checks: valid int accepted; float rejected; silent truncation `[0.0,1.9]` rejected; bool/object/range rejected. |
| **Q0-2 Required per-role class coverage** | `validate_role_class_coverage` requires all classes `0..C-1` in every present/required role (missing class raises). Formal independent class presence checks for all 5 roles match stored coverage; test rejects missing class separately in every role. |
| **Q0-3 Actual donor changed-feature fraction** | `validate_donor_diagnostic_q0` / `run_q0_diagnostic` computes pair-change and actual row-wise `modality_b` changed-feature count/fraction. Formal independent recomputation matches stored for CC roles: `10/12 = 0.833333333333` changed features (counts equal to changed pairs on distinct synthetic features); tests cover effective donor, all-singleton control, and duplicate-feature no-actual-change classified `effective=False, status=ineffective_control, reason=no_actual_feature_change`, plus invalid donor rejection. |
| **Q0-4 Explicit micro-vs-group-macro temperature objectives** | `fit_temperature_objectives_q0` fits source_select-only bounded temperature separately under named `micro` and `group_macro` objectives, records both temperature/logT/objectives/bounds/flags, preserves `micro` as default A1-P calibration; test includes unequal-group fixture where optima differ. Formal independent SciPy recomputation over all 8 approved models matches stored temperatures (`max diff 0.0`) and objectives (`max diff 0.0`); optima `<= T=1` objective. |
| **Q0-5 Physical confirmation exclusion from development** | `make_role_safe_bundle` slices out confirmation rows before constructing development bundle; `run_q0_diagnostic` runs only on kept rows and validates no confirmation roles/rows appear. Formal fixture kept 48 rows, excluded 12; development outcomes/predictions contain no confirmation role; mutating source confirmation features/labels yields identical kept manifest hash and max array difference `0.0`. Q0 tests also verify mutation invariance of predictions/selected comparators/normalization. |
| **Q0-6 EMAP subset identity and subset-variability support** | Primary A1-P EMAP preserved; `run_q0_diagnostic(..., emap_subset_seeds=(0,1,2))` computes frozen-state multi-seed subsets/targeted projections, subset hashes, exact original/projected row identity, raw/calibrated gaps, pairwise Jaccard overlaps, gap min/max/mean. Independent selector recomputation matches all subset indices; original subset row identity true; Jaccard matches; tests verify multiple distinct valid subsets and tampered-seed identity mismatch fail. |
| **Q0-7 Versioned failed-log preservation** | `versioned_log_path`/`write_versioned_log` exclusive-create increments `__v0001`, `__v0002`, ... and never overwrites. Formal self-test in actual external `logs_v1` preserves first bytes across two logs; actual A1-Q failed logs remain under separate versioned names (Section 5). |

## 3. Q3 Deterministic Adapters and Synthetic Stand-Ins

Formal receipt `A1Q_Q3_RECEIPT.json` SHA-256 `d5201b0b...9814124`. Adapters convert explicit synthetic manifests + aligned synthetic feature arrays to `PaperABundle` via Q0 validation; **no real data was loaded/processed/fitted/scored**.

### 3.1 Positive synthetic verification

- **CREMA-D-Irony stand-in:** 70 rows (14/role across 5 roles), 7 classes per role (6 emotions + SAR), two speakers/role, ironic donor swaps within role with official contradiction map, deterministic hashes equal across repeated conversion. Group families verified pairwise role-disjoint (`video_speaker_id`, `audio_speaker_id`, `video_clip_id`, `audio_source_clip_id`); donor role-closure and contradiction map true; coverage complete every role; `to_development_bundle` physically removed 14 confirmation rows; mutated confirmation rows/features leave development manifest hash identical.
- **Hateful Memes stand-in:** 40 rows (8/role across 5 roles), 2 classes per role, `image_subdir="img_clean"`, all group families pairwise role-disjoint (`group_id`, `template_group_id`, `phrase_group_id`, `source_group_id`, image hash, normalized text), deterministic conversion; `to_development_bundle` removed 8 confirmation rows; confirmation feature mutation leaves development bundle hash identical. (Unit tests also cover 20-row default stand-in.)
- **Physical exclusion via Q0 runs + A1-P independent replay:** tiny synthetic diagnostic runs (`hidden_dim=32`, epochs 2, capacity tol 0.05, CC intervention, EMAP) produce development artifacts with no confirmation rows/roles: CREMA kept 56 rows; HM kept 32 rows. Each private root was independently replayed by unmodified `acmmm/paper_a/independent_replay.py` CLI (zero production imports; AST test in A1-P tests passes):
  - CREMA replay: **VERIFIED**, `772` core checks max `0.0`; provenance checks (all-fold/seed model forward + EMAP projection) max `2.384e-07`; gates pass; public replay receipt SHA `63156c3b...bba2`.
  - HM replay: **VERIFIED**, `832` core checks max `0.0`; provenance max `1.192e-07`; gates pass; public replay receipt SHA `7dcc926c...7e67`.

### 3.2 Fail-closed negative verification (all true)

Formal script and unit tests cover: CREMA duplicate sample ID, duplicate clip ID, cross-role video speaker leakage, cross-role audio donor clip, nonexistent donor, self-donor, contradiction-map violation, float/out-of-range label, feature/sample row identity drift, nonfinite feature, missing modality, missing class in development role, missing provenance; HM duplicate ID, duplicate normalized text, duplicate image hash, cross-role leakage in every group family (`group_id`,`template_group_id`,`phrase_group_id`,`source_group_id`), `image_subdir='img'` OCR-leak rejection, `test_unseen` unlabelled rejection, empty text, missing feature modality, row drift, nonfinite, missing class in confirmation role, non-integer label. Deterministic repeated conversion and row hashes verified.

## 4. Complete Paper A and Legacy Tests

| Test suite / command | Result | Versioned log |
|---|---|---|
| Complete Paper A `unittest discover -s acmmm/paper_a/tests -v` (system Python 3.11.4, single-thread) | **29/29 PASS**, `11.445s`, exit 0 (A1-P 16 + Q1 4 + Q0 5 + Q3 4) | `logs_v1/paper_a_complete_tests__v0001.log` SHA `4d1d55eb...cbce` |
| Legacy TIL `unittest discover -s acmmm/til/tests -v` | **99/99 PASS**, `262.855s`, exit 0 | `logs_v1/acmmm_til_legacy_tests__v0001.log` SHA `3d6e518a...4e4c` |
| Legacy acmmm tests with system Python (`acmmm/tests`) | **147 tests, 7 errors** solely `ModuleNotFoundError: No module named 'nibabel'` in existing system interpreter; no A1-Q failure; log preserved | `logs_v1/acmmm_legacy_tests__v0001.log` SHA `a4f98b75...7490` |
| Legacy acmmm tests rerun with pre-existing compatible `venv-nifti/bin/python` (NumPy 2.4.2, SciPy 1.17.0, nibabel 5.3.2, PyTorch 2.12.1; no installs) | **164/164 PASS**, `14.472s`, exit 0 | `logs_v1/acmmm_legacy_tests_venv_nifti__v0001.log` SHA `f3c31323...2fd1` |

`py_compile` passed for all new A1-Q Python files. No shared environment/package was modified.

## 5. Preserved Failures and Repairs (Honest Record)

- **Initial Q3 adapter unit-test run (test-side only):** 3 failures: (i) CREMA duplicate clip mutation left old audio source causing an earlier `is_ironic inconsistent` branch; fixed by updating audio source/speaker in the test mutation; (ii) & (iii) confirmation mutation in positive tests set all confirmation labels to 0, violating Q0 role class coverage expectedly; fixed tests to mutate features only for CREMA and flip binary labels for HM. Production adapters required no weakening; rerun `4/4` pass. Failure summary recorded (raw initial output not persisted separately; final test logs preserved versioned).
- **Q0 formal verification first run:** verification-script key typo `objective_opt_selected` vs independent `objective_opt`; failed log `q0_formal_verification_failed__v0001.log` preserved; fixed script; formal run `__v0001.log` PASS.
- **Q1 formal first run:** numerical/oracle/LSMI execution succeeded, but summary logging assumed all criteria values dicts (`bool` attribute error); failed log `q1_oracle_formal_run_failed__v0001.log` preserved; failed private artifacts copied to `oracle_v1/failed_run_v0001/`; fixed summary/log filtering; formal run PASS.
- **Q1 replay first run:** independent MargKernel replay broadcasting bug (`var[None]` extra axis) failed log `q1_oracle_replay_formal_run__v0001.log` preserved; fixed independent replay; second run `__v0002.log` VERIFIED.
- **Q2 metadata audit first run:** wrong config key (`default_cfg.model.args` absent in `cremad/default.json`; `num_classes` is in `synib_u.json`); failed log `q2_metadata_formal_run_failed__v0001.log` preserved; fixed driver; formal run PASS.
- **Q1 official PID:** dependency-blocked import logs `q1_pid_official_blocked__v0001.log`/`__v0002.log` preserved; blocker documented, not hidden.
- **System Python legacy acmmm tests:** 7 nibabel import errors preserved in `acmmm_legacy_tests__v0001.log`; resolved by using existing `venv-nifti` interpreter (no install) yielding `164/164` pass.

## 6. Resource and Scope Accounting (Q0/Q3)

- Q0 formal script self CPU `3.42s`; Q3 formal script self CPU `3.48s`; Q1 formal self `2.70s`; Q2 metadata self `1.94s`; replay/test timings as above. GPU `0` hours throughout. Conservative A1-Q aggregate CPU including legacy tests/dev sanity is far below `4.0` CPU-core-hours (measured components sum `<0.1` CPU-core-hour; even counting 266s TIL test single-core `0.074` CPUh, total conservative `<0.15` CPUh).
- External `acmmm-data/paper_a-a1q` total apparent bytes `20,773,467 B` (`~20.8 MB`, including ~19.8 MB new PID/SynIB reference clones; private A1-Q synthetic/state/log artifacts `<1 MB`; far below `500 MB` storage and `100 MB` reference transfer caps). Public additions small (`<1 MB` code/docs/receipts). No historical artifacts deleted.
- Scope: no benchmark payload/checkpoint downloads, no package installs, no real-data fitting/scoring, no new learning architecture, no literature review, no historical worktree modifications; A1-P PASS preserved; TIL-2/A1-E not executed.
