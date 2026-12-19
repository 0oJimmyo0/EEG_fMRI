# TIL-1P P1 — Synthetic Representation Qualification Report

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Gate P1 Decision:** **PASS** (all 10 frozen qualification criteria G1–G10 true; clean rerun after documented oracle-implementation correction; first failed run preserved).
**Frozen Protocol:** `acmmm/til/TIL_1P_SYNTHETIC_PRE_SCORE_PROTOCOL_FREEZE.md` (final SHA-256 `e36cdbd7417fdc3663607d35b247dba5c109cc147677eaf19a7fa021c722a8a5`; original pre-erratum SHA `75e3d61a4f3288ad13beee4e8b4b43c417dcd1d485f21a6064cc6e0081cdfd6b`).
**Reproduction:** Clean run Slurm job `15447963` (`4` CPUs, `00:03:21`, exit `0:0`, elapsed `159.70s`) produced private `acmmm-data/til1p-results/synthetic_v1/til1p_synthetic_private_v1.npz` (SHA-256 `d3e371dbc45a2678b42a774e216dda2860b8f2a76077a4f7b3426966c49367b0`, 3,160 keys) and private results `til1p_synthetic_results_v1.json` (SHA `1ebe9bcf9b2bc642a89dbea21ae66e6acab919feed9bcd05920d0f3d4c133ea6`); public-safe aggregate `synthetic_public_summary_v1.json` (SHA `d879f473a51e1311a0eff07bca47340859817b4bb067b8f0180739068b6a4f3b`). No private arrays/latents committed.

## 1. What P1 Tested

Frozen controlled regimes (`seeds 0..4`, `source_train=1200`, `source_select=300`, `source_assess=500`, `target_assess=500`, groups of 20) used the new versioned approved-only readout implementation (`models_v3p.py`: no MRO; source_train-only normalization; source_select-only selection; capacity-matched `add_cap`/`lowrank_bilinear`; frozen selected-additive residual). The primary decomposition is `U = R(selected_uni)-R(selected_add)`, `I = R(selected_add)-R(int_erm)`, `M = R(selected_uni)-R(int_erm)` on unclipped group-macro NLL; both `source_assess` and `target_assess` roles were evaluated.

Analytic oracle risks were computed in float64 from the known finite latent-state generative model: exact posterior predictive logits for unimodal/interaction, and exact population-optimal additive functions solved by Newton on the uniform finite latent-state distribution, evaluated on the same sampled labels/groups. Oracle decomposition identity `M=U+I` holds to `<=1e-12`; independent replay verifies oracle logits/risks to `max_abs_diff <= 2.43e-11`.

## 2. Frozen Qualification Results (5-Seed Means; `source_assess || target_assess`)

| Regime | Oracle U (src/tgt) | Oracle I (src/tgt) | Oracle M (src/tgt) | Learned U (src/tgt) | Learned I (src/tgt) | Learned M (src/tgt) |
|---|---:|---:|---:|---:|---:|---:|
| `full_information` | `+0.031266 / +0.055938` | `+0.170049 / +0.151779` | `+0.201316 / +0.207717` | `+0.035044 / +0.049917` | `+0.140652 / +0.124623` | `+0.175696 / +0.174540` |
| `unimodal_sufficient_interaction_destroying_compression` | `+0.031266 / +0.055938` | `0.000000 / 0.000000` | `+0.031266 / +0.055938` | `+0.039374 / +0.051486` | `-0.001409 / +0.002906` | `+0.037965 / +0.054392` |
| `interaction_preserving_compression` | `+0.031266 / +0.055938` | `+0.170049 / +0.151779` | `+0.201316 / +0.207717` | `+0.038335 / +0.054676` | `+0.172752 / +0.148861` | `+0.211087 / +0.203536` |
| `matched_dimensionality_random_compression` | `+0.010206 / +0.022925` | `+0.026768 / +0.018359` | `+0.036974 / +0.041284` | `-0.000667 / +0.000890` | `+0.028831 / +0.019658` | `+0.028163 / +0.020548` |
| `temporal_full_resolution_control` | `+0.040428 / +0.045604` | `+0.170508 / +0.163760` | `+0.210936 / +0.209363` | `+0.035797 / +0.047736` | `+0.165025 / +0.169848` | `+0.200823 / +0.217584` |
| `temporal_averaging_removes_interaction` | `+0.040428 / +0.045604` | `0.000000 / 0.000000` | `+0.040428 / +0.045604` | `+0.036038 / +0.052370` | `-0.001558 / +0.002955` | `+0.034480 / +0.055325` |
| `additive_only_control` | `+0.082107 / +0.100362` | `0.000000 / 0.000000` | `+0.082107 / +0.100362` | `+0.078529 / +0.087714` | `-0.005532 / -0.007830` | `+0.072997 / +0.079885` |
| `stable_interaction_positive_control` | `+0.016352 / +0.033836` | `+0.270994 / +0.239733` | `+0.287346 / +0.273569` | `+0.018725 / +0.034799` | `+0.275065 / +0.244504` | `+0.293790 / +0.279303` |
| `unimodal_information_loss_control` | `0.000000 / 0.000000` | `0.000000 / 0.000000` | `0.000000 / 0.000000` | `-0.002519 / +0.000888` | `+0.000394 / +0.000065` | `-0.002125 / +0.000953` |
| `readout_underfit_control` (full-info oracle vs underfit readout) | `+0.031266 / +0.055938` | `+0.170049 / +0.151779` | `+0.201316 / +0.207717` | `+0.003139 / +0.001588` | `-0.003249 / -0.001077` | `-0.000110 / +0.000511` |

Key diagnostic readings:
- **Interaction-information loss without unimodal loss:** destroying the interaction-carrying components leaves oracle unimodal/additive risk `U` identical to full information (`max diff <=2.6e-13`) while `I` is exactly `0.000000`; learned `I` collapses to `-0.0014/+0.0029` while learned `U` remains close to preserving compression (`diff <=0.008`). Temporal averaging over a balanced pattern likewise leaves `U` exactly preserved and removes `I` (`oracle 0.000000`; learned `-0.0016/+0.0030`), while time-resolved native temporal features recover `I = +0.1650/+0.1698`.
- **Information-preserving compression:** interaction-preserving compression retains exactly full-information oracle `U/I/M` and learned interaction utility (`I = +0.1728/+0.1489`), despite reducing dimension from 8 to 2 per modality; nuisance features are irrelevant.
- **Matched-dimensionality random compression:** random 2-of-8 coordinate projections have the same output dimension as preserving/destroying compression but lose substantial interaction information; oracle `I` drops to `+0.0268/+0.0184` and learned `I` to `+0.0288/+0.0197`, closely tracking oracle (seed 0 selected both informative coordinates for both modalities; other seeds selected nuisance/mixed coordinates, illustrating why random subsampling is not equivalent to structured compression).
- **Unimodal-information loss vs underfitting:** the all-nuisance representation collapses both `U` and `M` (oracle and learned near zero), distinct from interaction-only loss where `U` survives. Underfitting the readout on full-information features (1 epoch, lr `1e-4`) yields learned `I=-0.0032` despite high oracle accessibility `I=+0.1700`, whereas the standard full-information readout recovers `I=+0.1407`; the diagnostic therefore separates representation/information loss from optimization/readout underfitting.
- **Positive/negative controls:** additive-only control recovers `U` (`+0.0785`) with near-zero `I` (`-0.0055`); stable interaction positive control yields `I=+0.2751/+0.2445` with positive seeds `5/5` in both roles.
- **General agreement:** maximum absolute difference between learned and oracle mean `I` over all non-underfit regimes/roles is `0.0294` (`full_information` source), well within frozen `0.12`; no G10 violations.

## 3. Frozen Gate P1 Checklist (all required; clean rerun)

| Gate | Criterion | Result | Evidence summary |
|---|---|---|---|
| G1 | Structural/finite/capacity/identity integrity | **PASS** | All 10 regimes ×5 seeds; finite shapes; oracle class-0 zero; decomposition identities `<=1e-12`; add_cap/lowrank relative param diffs `<=0.05`; residual base equals selected additive, base frozen; no MRO model.
| G2 | Additive-only negative control | **PASS** | Oracle `|I|<=1e-8` all seeds/roles; learned `I=-0.0055/-0.0078` (abs `<=0.03`); learned `U=+0.0785>=0.05`.
| G3 | Full vs interaction-preserving compression | **PASS** | Oracle `U/I/M` equality `max <=2.6e-13`; learned `I` both positive `>=0.05`; learned full-vs-preserve mean differences `0.032/0.024 <=0.08`.
| G4 | Unimodal-sufficient interaction-destroying compression | **PASS** | Oracle `I=0` all seeds (`<=1e-8`), oracle `U` equals full; learned `I<=0.03`; learned U diff `<=0.005`; preserve-destroy learned `I` gain `0.1742/0.1460 >=0.05`.
| G5 | Matched-dimensionality random compression | **PASS** | Output dim2 each; valid random indices; oracle attenuation `0.1433/0.1334 >=0.05`; learned attenuation `0.1439/0.1292 >=0.05`; learned-oracle mean `I` gap `0.0021/0.0013 <=0.10`.
| G6 | Temporal averaging removes interaction | **PASS** | Temporal full oracle `I=0.1705/0.1638 >=0.10`; averaged oracle `I=0`; oracle `U` equal `max<=2.6e-13`; learned full `I=0.1650/0.1698`; learned avg `I=-0.0016/+0.0030`; learned U preserved; full-minus-avg learned `I=0.1666/0.1669 >=0.05`.
| G7 | Stable interaction positive control | **PASS** | Oracle `I=0.2710/0.2397>=0.10`; learned `I=0.2751/0.2445>=0.05`; positive seeded `I` `5/5` source and `5/5` target.
| G8 | Unimodal-information loss control | **PASS** | Oracle `U/I/M=0` (`<=1e-8`); learned `|U|<=0.003`, `|I|<=0.006`, `|M|<=0.006` all `<0.03/0.05`.
| G9 | Readout-underfit control | **PASS** | Full oracle `I=0.1700>=0.10`; underfit learned `I=-0.0032` abs `<=0.03`; standard full learned `I=0.1407>=0.05`; standard-minus-underfit `0.1439>=0.05`.
| G10 | General learned/oracle agreement | **PASS** | Maximum `|mean learned-oracle I|=0.0294 <=0.12` across all 9 non-underfit regimes ×2 roles; no violations.

**Gate P1: PASS.**

## 4. Independent Replay and Fail-Closed Verification

- Independent module: `acmmm/til/verification/til1p_synthetic_replay.py` (no production baseline/metric/runner imports; AST check enforced by test).
- Replay command `PYTHONPATH=. OMP_NUM_THREADS=1 ... python -m acmmm.til.verification.til1p_synthetic_replay` → exit `0`, status **`VERIFIED`**, `16,020` value checks, `11` gate checks, `max_abs_diff=2.432365420190763e-11` (float64 tolerance `1e-6`); receipt `acmmm-data/til1p-results/synthetic_replay_receipt_v1.json` (SHA `1e90f55baff3f9a894793cec060b30c51182727a462021931d09cd85a6e67e91`). Replay independently regenerated frozen features/latent/labels/identities from the protocol, rederived analytic oracle logits/risks, recomputed all learned metrics/decompositions/selection/aggregates/gates, and verified artifact/freeze hashes.
- Negative tests `acmmm/til/tests/test_til1p_synthetic_replay.py`: **17/17 passed** (`15.583s`), covering corrupted feature/identity, missing regime/seed/prediction key, duplicate seed, wrong comparator selection, non-finite logits/stored metric, oracle logit mismatch, invalid temporal-averaging feature, group identity leakage, corrupted artifact manifest hash, corrupted freeze hash, out-of-bound label, altered gate decision, clean replay, and zero-production-import AST check.
- Replay debugging record: initial replay failed on `oracle_add.bacc` because two independent population-Newton solutions agreed in logits to `3.5e-11` but differed on exact-zero tie argmax; fixed by requiring continuous oracle-risk metric agreement independently and exact discrete metrics from stored logits (which agree within `1e-5`). No production results or criteria altered.

## 5. First-Run Failure and Correction (Preserved)

- First P1 Slurm job `15447949` (`4` CPUs, `00:03:16`, exit `1`) completed all 50 fits and passed G1/G2/G3/G5/G7/G8/G9/G10, but failed **G4/G6** because the oracle additive implementation minimized cross-entropy using finite-role empirical sample weights rather than the exact uniform latent-state population law; finite-design category imbalance shifted oracle `U` by `~0.001–0.007` between full and compressed features despite true unimodal information preservation. This was a confirmed **implementation bug in oracle risk evaluation**, not a learned-model/data/criterion issue.
- Failed artifacts/logs preserved read-only at `acmmm-data/til1p-results/synthetic_v1_failed_run1/` with `SHA256SUMS.txt` (old results SHA `659ba460...`, old NPZ SHA `8fc9fe13...`, old freeze SHA `75e3d61a...`, Slurm `15447949` logs).
- Correction (`models`/`replay` only): population-optimal additive oracle functions on uniform latent states, documented in freeze erratum Section 8 before clean rerun. **No regime, RNG, seed, split, fitter setting, learned prediction, threshold, or gate criterion was changed.** Clean rerun `15447963` passed all gates; independent replay/tests pass.

## 6. Resource Accounting and Artifacts

- **P1 Slurm:** failed job `15447949` `196s × 4 CPUs = 0.2178` coreh + clean job `15447963` `201s × 4 CPUs = 0.2233` coreh = **`0.4411` CPU core-hours**; `0` GPU-hours. Local interactive P0+P1 verification/analysis estimated `~0.1` coreh; TIL-1P cumulative so far `~0.55` of `16` CPU-core-hours, `0` of `4` GPU-hours.
- **TIL-1P private storage:** `acmmm-data/til1p-results/` `~10.7 MB` apparent (`~0.01 GiB`) of `10 GiB` additional ceiling; no new datasets/checkpoints/packages; no historical deletions.
- **Artifacts:** frozen protocol `TIL_1P_SYNTHETIC_PRE_SCORE_PROTOCOL_FREEZE.md`; production `acmmm/til/diagnostics/til1p_synthetic_qual.py`; replay `acmmm/til/verification/til1p_synthetic_replay.py`; tests `acmmm/til/tests/test_til1p_synthetic_replay.py`; prior P0 files `models_v3p.py`, `test_til1p_baselines.py`, `TIL_1P_IMPLEMENTATION_AUDIT.md`. Private outputs under `acmmm-data/til1p-results/synthetic_v1/` and `synthetic_v1_failed_run1/` never committed.
