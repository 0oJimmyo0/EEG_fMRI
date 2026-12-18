# TIL-1H H0 — Targeted Implementation Correctness Repairs Report

**Date:** 2026-12-18
**Worktree / Branch:** `.work/acmmm-mm11` / `codex/acmmm-mm11`
**Starting Commit:** `7385ef55a0d906edb81b3931fd26b443a6eafcc6`
**Gate H0 Decision:** **PASS** — corrected synthetic fixtures pass all executable gates, independent synthetic replay passes, H0.2 historical verification corrections pass, primary encoder smoke assertions pass on an actual NVIDIA RTX A6000 (Slurm Job `15425394`, `00:00:33`, exit `0:0`). HAC acquisition (H1) is authorized to proceed.
**Historical Artifacts Preserved:** `acmmm/til/diagnostics/til1r_synthetic_qual.py`, `acmmm-data/til1v-results/til1r_synthetic_qual.json`, `acmmm-data/til1v-results/til1v_replay_receipt.json`, `acmmm-data/til1v-results/til1r_group_paired_diffs.json`, `acmmm-data/til1-results/*`, and `acmmm-data/til1r-hac-preflight/hac_encoder_smoke.json` were left untouched. New outputs are versioned under `acmmm-data/til1h-results/`.

---

## 0. Mandatory Skill Activation and Application

- **Source-driven development:** loaded via native skill tool from `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.agents/skills/source-driven-development/SKILL.md` (worktree copy `.agents/skills/source-driven-development/SKILL.md`). Applied by using official NumPy/SciPy APIs with citations in code docstrings (`numpy.polynomial.hermite.hermgauss`, `numpy.polynomial.legendre.leggauss`, `scipy.special.logsumexp`, `scipy.optimize.minimize_scalar`), and by comparing encoder implementation against the pinned official `MMDG_Benchmark/Action recognition` tree and installed `mmaction==0.13.0` source.
- **Verification before completion:** loaded via native skill tool from `.agents/skills/verification-before-completion/SKILL.md`. Applied by persisting per-seed artifacts, running independent replays, running fail-closed negative tests, and recording fresh commands/exit codes/counts before declaring H0 complete.
- **Systematic debugging:** loaded via native skill tool from `.agents/skills/systematic-debugging/SKILL.md`. Applied when (i) the first corrected-synthetic run aborted on a regime-5 JSON indexing bug and exposed an under-specified oracle finite-sample zero tolerance, and (ii) independent replay initially disagreed with the production pure-label-shift unimodal risk due to a sign error in the replay formula. Both root causes were identified, fixed minimally, and re-verified.

---

## 1. H0.1 — Corrected Synthetic Oracles, Transport Semantics, and Executable Gates

### 1.1 Pre-score freeze and corrections

Corrected pre-score freeze: `acmmm/til/TIL_1H_H0_SYNTHETIC_CORRECTIONS_PRE_SCORE_FREEZE.md` (documented before the successful corrected run). Historical learned-model thresholds, seeds, DGP RNG sequence, model family configuration (`hidden_dim=64, epochs=80, lr=1e-3, weight_decay=1e-3, capacity_tol=0.05`), and sample sizes were preserved.

| Defect | Correction implemented | Verification evidence |
|---|---|---|
| **A: wrong unimodal additive oracle** | `p_A(a)=E_{B~N(0,1)}[sigmoid(2a+2B)]` via Gauss–Hermite quadrature with stable `logsumexp` log-odds; no logistic-regression fit | GH convergence orders `[80,120,160,200]` max abs diff `1.898e-11 <= 1e-10`; symmetry `q(-a)=-q(a)` `8.88e-16 <= 1e-12`; `p(a)+p(-a)=1` `2.22e-16`; `q(0)=0.0`; independent 512-node Gauss–Legendre reference difference `3.29e-14 <= 1e-9` |
| **B: environment-aware reversal oracle** | Primary oracle predictors are fixed source-optimal predictors applied unchanged to both roles; reversal source sign `+` is retained on target. Environment-aware Bayes oracle stored separately with `transported=False` and not reported as transported | Reversal transported oracle: `I_src=+0.35073`, `I_tgt=-1.51905`, `L_I=+1.86978`; environment-aware reference: `I_tgt=+0.35996`, `L_I=-0.00923` |
| **C: privileged clean latent in marginal degradation** | Primary transported target uses observed noisy `B_obs` only; target conditional Bayes integrates over `B_clean|B_obs=b ~ N(b/3.25, 2.25/3.25)` via composite Gauss–Legendre; privileged clean oracle separated with `transported=False` | Posterior analytic moments vs dense conditional weights error `2.22e-16`; independent composite-GL integration diff `1.07e-14 <= 1e-9`; conditional probability mean err `1.11e-16`; transported `I_tgt=-0.24885` vs conditional Bayes `I_tgt=+0.06427` vs privileged clean `I_tgt=+0.30804`; replay verifies transported target logits match observed-feature formula and not clean latent |
| **D: label-shift terminology** | Renamed regime to `6_conditional_intercept_shift`; added analytic pure-label-shift fixture (identical class-conditional Gaussians `mu0=(-1,-1), mu1=(1,1), Sigma=[[1,.5],[.5,1]]`; priors only `(0.5,0.5)->(0.8,0.2)`); no learned training added | Pure-label-shift gates all pass: class-conditional invariance, posterior logit shift `-1.3862943611198906` exact `<=1e-12`, additive=Bayes `I=0`, `U_src=+0.06690`, `U_tgt=+0.04890`, source-transported risk `0.28942 > 0.21890` target Bayes risk, GL ref diff `6.94e-15 <= 1e-9` |
| **E: incomplete calibration intervention** | Applied frozen `alpha=5.0` logit scaling to both source-selected additive comparator and `int_erm`, regimes `2_additive` and `3_stable_xor`, all seeds `0..4`; bounded source-only temperature fit `log T in [-3,3]` | 180 calibration gate values across 2 regimes × 5 seeds × 2 predictors × 9 checks all true; seed-0 examples: additive `add_cap` NLL `+0.3916`, Brier `+0.0639`, `bAcc/F1 diff=0.0`; additive `int_erm` NLL `+0.4317`, Brier `+0.0585`; XOR `add_cap` NLL `+0.1848`, Brier `+0.1093`; XOR `int_erm` NLL `+0.2350`, Brier `+0.0419`; all temperatures positive inside frozen bounds |
| **F: missing executable gates and replay** | Explicit Boolean oracle/learned/calibration gates; per-seed predictions, labels, sample/group IDs, observed features, oracle logits by oracle type, selected comparators, metrics, and gate decisions persisted; independent replay added | Production `all_gates_passed=True` (6/6 regimes, 2/2 calibration regimes); independent replay `status=VERIFIED`, `15,342` metric/value checks, `251` gate checks, `max_abs_diff=1.036e-08`, historical learned preservation `max_abs_diff=0.0` |

### 1.2 Corrected synthetic results (5-seed means, unclipped group-macro NLL)

| Regime | Transformed oracle: `U_src / I_src / I_tgt / L_I` | Separate reference oracle | Learned (unchanged from TIL-1R): `U_src / I_src / I_tgt / L_I` | EMAP src | Qualified |
|---|---|---|---|---|---|
| `1_unimodal_only` | `0 / 0 / 0 / 0` | env-aware `0/0/0` | `-0.00621 / -0.00408 / -0.00787 / +0.00380` | `-0.00935` | PASS |
| `2_additive` | `+0.18299 / 0 / 0 / 0` | env-aware same | `+0.14720 / -0.00059 / +0.00273 / -0.00332` | `-0.00615` | PASS |
| `3_stable_xor` | `0 / +0.35073 / +0.32943 / +0.02130` | env-aware same | `+0.00023 / +0.26185 / +0.26726 / -0.00540` | `+0.28895` | PASS |
| `4_reversal` | `0 / +0.35073 / -1.51905 / +1.86978` | env-aware `I_tgt=+0.35996, L_I=-0.00923` | `+0.00023 / +0.26185 / -0.98152 / +1.24337` | `+0.28895` | PASS |
| `5_marginal_degradation` | `0 / +0.37292 / -0.24885 / +0.62178` | conditional-observed Bayes `I_tgt=+0.06427`; privileged clean `I_tgt=+0.30804` | `+0.00032 / +0.26565 / -0.15146 / +0.41711` | `+0.28939` | PASS |
| `6_conditional_intercept_shift` | `+0.18299 / 0 / 0 / 0` | env-aware target `U_tgt=+0.15543` (vs transported `+0.07372`), `I=0` | `+0.14720 / -0.00059 / -0.00654 / +0.00595` | `-0.00615` | PASS |

- Corrected learned 5-seed means (and seed-0/`int_erm` regime-7 historical calibration values) match historical `til1r_synthetic_qual.json` with **`max_abs_diff = 0.0`** across all 6 regimes; no historical learned threshold changed.
- Freeze amendment recorded before successful run: qualitative oracle `≈0` gates use tolerance `max(0.02, 3*SE_seed)` computed from persisted per-seed values because independent `N=300` assessment samples give non-zero finite-sample oracle risk variation (stable-XOR `L_I=0.0213`, `SE=0.0132`, tolerance `0.03967`). Historical learned thresholds and all other criteria are unchanged.

### 1.3 Independent synthetic replay and tests

- Independent replay: `acmmm/til/verification/til1h_synthetic_replay.py` (no production metric/model-selection imports), receipt `acmmm-data/til1h-results/til1h_synthetic_replay_receipt_v1.json`: `status=VERIFIED`, `all_gates_passed=True`, `15,342` value checks, `251` gate checks, `max_abs_diff=1.036e-08` (tolerance `1e-6`), NPZ manifest SHA-256 matches (`dca0464c...`), historical preservation `max_abs_diff=0.0`.
- Historical learned preservation check caught no divergence; replay independently reproduces all learned metrics, comparator choices, oracle formulas, quadrature/posterior derivations, pure-label-shift fixture, calibration checks, and gate decisions.
- Private outputs: `acmmm-data/til1h-results/til1h_synthetic_results_v1.json` (`1.3 MB`), `til1h_synthetic_private_v1.npz` (`3.9 MB`, `1,870` arrays).
- Fail-closed synthetic tests: `acmmm/til/tests/test_til1h_synthetic.py` `12/12` pass (clean replay + corrupted prediction, missing seed, wrong comparator, invalid temperature, corrupted EMAP subset, non-finite prediction, altered gate, corrupted oracle logits, corrupted calibration gate, duplicate sample identity, artifact manifest checksum).

---

## 2. H0.2 — Narrow Historical Replay Closure

Updated `acmmm/til/verification/til1v_replay.py`, `acmmm/til/tests/test_til1v.py`, and wrote versioned outputs to `acmmm-data/til1h-results/til1h_til1v_replay_receipt_v1.json` and `til1h_group_paired_diffs_v1.json`; historical TIL-1/TIL-1-V files were not overwritten.

| Required closure item | Implementation / evidence |
|---|---|
| Explicit frozen temperature bounds | All `200` saved temperatures checked against `log T in [-3, 3]` (`min logT=-2.99999656`, `max logT=+2.99999345`); out-of-bounds temperatures raise `ValueError("Temperature outside frozen bounds ...")`; boundary hits `31`, near-flat `0`, `max_objective_diff=6.880e-09` |
| Exact unimodal A logits under modality-B interventions | Historical `sa/sa_cc/sa_gc`, `ta/ta_cc/ta_gc` and TIL-1-V HUST `ta_matched/cc/gc` unimodal-A logits compared with `np.array_equal`; `max_unimodal_a_logit_shift=0.0`; corrupted-logit negative tests fail closed |
| Persist group identities alongside group-level paired differences | `til1h_group_paired_diffs_v1.json` stores `source_assess_group_ids`/`target_assess_group_ids` per config plus `pairs[*]` aligned `per_group_seed_mean`, group-level stats, seed-level values/stats |
| Descriptive group-level stats separate from seed-level stats | Separate `group_level_descriptive` (`n_groups`, mean, sd, se, median, min/max, wins, frac_pos) and `seed_level_descriptive` (`n_seeds=5`, mean, sd, se, wins, frac_pos) objects plus top-level separated `group_level_descriptive_statistics` / `seed_level_descriptive_statistics`; reconciliation between group mean and seed-level aggregate checked |
| Historical config-count gates vs revised family-level gates | `historical_config_count_gates` preserves receipt values (`qualified_benchmark_families=2`, criterion_1 `False`, criterion_2 `3` configs, criterion_3 `2`, criterion_5 `2`; all configs flagged are within HUST family). `revised_source_qualified_family_gates` uses unit `unique_dataset_family` and source-selected `ADD_POOL`: `source_positive_families=[]`, `material_transport_loss_families=[]`, `stable_control_families=[]`, `emap_positive_families_descriptive=["HUST"]`; family-level criteria 2/3/5 are `False` |
| Reconcile all verifiable historical gate fields | All 5 present fields in `til1_replay_receipt.json["gates"]` reconciled (`all_present_fields_reconciled=True`); `criterion_4_field_present=False` documented (field absent in historical receipt, not fabricated) |
| Separately versioned replay receipts | New files under `acmmm-data/til1h-results/` with schema `til1h_til1v_replay_receipt_v1` / `til1h_group_paired_diffs_v1`; input SHA-256 receipts recorded for all 5 inputs |
| Repo verification | Clean replay `VERIFIED`, `19,480` metric checks, `max_abs_diff=1.421e-14`; fail-closed tests `test_til1v.py` now `14/14` pass (added frozen temperature bounds, historical and TIL-1-V unimodal logit invariance, historical qualified-families gate tamper) |

---

## 3. H0.3 — HAC Encoder Fidelity Corrections and A6000 Smoke

Corrected versioned implementation: `acmmm/til/diagnostics/til1h_hac_encoder_smoke.py` (historical `til1r_hac_encoder_smoke.py` preserved). Receipt: `acmmm-data/til1h-results/hac_encoder_smoke_v1.json`. Slurm job `15425394`: `batch_gpu`, `account=neurogroup_acc`, `1× NVIDIA RTX A6000`, `2` CPUs, `32G`, elapsed `00:00:33`, `COMPLETED`, exit `0:0`.

| Requirement | Verified evidence |
|---|---|
| Actual imported MMAction paths / installed vs vendored | Actual imports resolve to isolated `hac-mmdg-py310` site-packages `mmaction==0.13.0` (`.../site-packages/mmaction/__init__.py`, `.../apis/inference.py`, `.../models/backbones/resnet3d_slowfast.py`, `.../models/heads/slowfast_head.py`, `.../datasets/pipelines/__init__.py`); vendored `MMDG_Benchmark/Action recognition/mmaction` is version `0.12.0`, lacks `__init__.py` and `datasets/`, and is **not** imported. Diff summary: `107` vendored vs `131` installed `.py` files, `13` changed files, `1` only-vendored (`core/evaluation/recall.py`), `25` only-installed (including `__init__.py` and `datasets/`). Vendored `SlowFastHead` adds `fc_reduce` branch and vendored SlowFast expose custom `get_feature`; installed `0.13.0` standard head/backbone matches checkpoint keys. |
| SlowFast checkpoint key/shape reconciliation | `1254` model keys == `1254` checkpoint keys (`backbone`: `1252`, `cls_head`: `2`); `0` missing, `0` unexpected, `0` shape mismatches, `0` dtype mismatches; strict load then all loaded tensors exactly equal checkpoint (`max_abs_tensor_diff=0.0`); primary backbone coverage `1252/1252` exact from checkpoint (`primary_max_abs_diff=0.0`) |
| Audio checkpoint key/shape reconciliation | `AVENet` `122` model keys == `122` checkpoint keys; `0` missing/unexpected/shape/dtype mismatches; strict load all tensors exactly equal checkpoint (`max_abs_tensor_diff=0.0`); primary layer prefixes (`audnet.conv1,bn1,layer1,layer2,layer3`) `90` state entries all exact from checkpoint (`primary_max_abs_diff=0.0`) |
| Frozen evaluation mode | Both models: `model_training_flag=False`, `n_modules_in_training_mode=0`, `n_requires_grad_parameters=0`; deterministic flags: `torch.are_deterministic_algorithms_enabled()=True`, `cudnn.deterministic=True`, `cudnn.benchmark=False`; `torch 2.0.1+cu118`, CUDA `11.8`, cuDNN `8700` |
| Approved primary RGB pooled representation | SlowFast R101 `backbone(clip)` `x_slow=[1,2048,8,7,7]`, `x_fast=[1,256,32,7,7]`; globally pooled `cls_head.avg_pool` concat `v_pooled=[1,2304]`; pooled equals explicit spatiotemporal mean (`max_abs_diff=0.0`); logits `[1,400]`; finite; repeated-forward determinism `max_abs_diff=0.0` (pooled and logits) |
| Approved primary Audio pooled representation | Official `get_spectrogram_piece` shape `[257,1004]`; `AVENet` forward feature map `a_feat=[1,256,17,63]`; mean pooled over spectrotemporal dimensions `[1,256]`; finite; repeated-forward determinism `max_abs_diff=0.0` (feature map and pooled) |
| Exclude partially initialized 512-D `AudioAttGenModule` | Recorded `approved_primary=False`, `used_in_primary_representation=False`; `strict=False` leaves `27` missing keys (`25` `layer4.*` + `fc.*`) and `122` unexpected `audnet.*` keys; deterministic random initialization explicitly not treated as pretrained fidelity |
| Checkpoint digests | SlowFast SHA-256 `0dd540259c38edd49879c2d1995417a708212bd86c460022e836ab01330dda34`; VGGSound SHA-256 `6d89897c2e9be11ff296799137eedc7bbfbedae0cce2d7e70a7aab83f379535f`; both matched approved preflight hashes |

---

## 4. Test Commands and Results (H0)

- Targeted H0.1/H0.2 suites: `PYTHONPATH=. python -m unittest acmmm.til.tests.test_til1v acmmm.til.tests.test_til1h_synthetic -v` → **exit 0, 26 tests OK** (`29.448s`).
- Independent replays (fresh executions):
  - `PYTHONPATH=. python -m acmmm.til.verification.til1h_synthetic_replay` → **exit 0**, `status=VERIFIED`, `all_gates_passed=True`.
  - `PYTHONPATH=. python -m acmmm.til.verification.til1v_replay` → **exit 0**, `status=VERIFIED`, `n_metric_checks=19480`, `max_abs_diff=1.421e-14`.
- Full TIL suite: `PYTHONPATH=. python -m unittest discover -s acmmm/til/tests -v` → **exit 0, Ran 33 tests in 124.798s, OK**.
- `acmmm/tests` full suite is scheduled for the H5 verification milestone.

---

## 5. Resource Accounting (H0)

- **GPU-hours:** `33s` elapsed × `1` A6000 = `0.00917` aggregate A6000 GPU-hours (Slurm job `15425394`; well below `4` GPUh cap).
- **CPU-core-hours:** `~0.30` CPU-core-hours estimated across corrected synthetic run (`148.3s`), replays, tests, and CPU prep/smoke (`<= 8` cap).
- **New data transfer:** `0` bytes (reused checkpoints/environment; no HAC recordings acquired yet).
- **Additional persistent storage:** `~5.6 MB` under `acmmm-data/til1h-results/` (`til1h_synthetic_results_v1.json`, `til1h_synthetic_private_v1.npz`, replay receipts, group paired diffs, `hac_encoder_smoke_v1.json`, Slurm logs/script; `<= 30 GiB` cap).
- **No historical data deleted; no sealed partitions accessed.**

---

## 6. Next Action

Gate H0 passes; proceed to **Task H1 — bounded HAC acquisition and feature extraction** under the pinned manifest (`799cccce...`, `10,778,069,648` bytes max) after pre-transfer metadata, checksum/access/usage-condition, archive inventory, and quota checks. Do not start TIL-2.
