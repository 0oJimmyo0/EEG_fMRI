# MEMORY.md — ACM MM 2027 (`codex/acmmm-mm11`)

## 1. Current Objective & Status
- **Active Branch / Worktree:** `codex/acmmm-mm11` at `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`.
- **Branch Starting Commit (TIL-1H):** `7385ef55a0d906edb81b3931fd26b443a6eafcc6` (remote `origin/codex/acmmm-mm11` matched at startup).
- **Current Stage:** **TIL-1H H0 COMPLETE — `GATE H0 PASS`; ready for H1 bounded HAC acquisition.**
- **Preserved Decisions:** `D-071`–`D-089` preserved; new `D-090` records H0 corrections and Gate H0 pass.
- **Current Task:** Execute H1 (bounded HAC acquisition + frozen LODO partition + official preprocessing/encoder extraction + smoke); do not start TIL-2.

## 2. TIL-1H H0 Verified Deliverables & Evidence
- **Report:** `acmmm/til/TIL_1H_H0_CORRECTION_REPORT.md`; plan `acmmm/planning/TIL_1H_TASK_PLAN.md`; freeze `acmmm/til/TIL_1H_H0_SYNTHETIC_CORRECTIONS_PRE_SCORE_FREEZE.md` (includes finite-sample oracle zero-gate amendment before successful run).
- **H0.1 Corrected Synthetic (`til1h_synthetic_qual.py`, 5 seeds, 148.3s):** All 6 regimes + 2 calibration regimes pass; independent replay `til1h_synthetic_replay.py` `VERIFIED`, `15,342` value checks, `251` gate checks, `max_abs_diff=1.036e-08`, manifest SHA `dca0464c...`; historical learned means preserved `max_abs_diff=0.0`; corrected oracles: additive `U_src=+0.18299`, XOR `I_src=+0.35073`, reversal transported `I_tgt=-1.51905, L_I=+1.86978` (env-aware ref `L_I=-0.00923`), marginal transported `I_tgt=-0.24885, L_I=+0.62178` (conditional-observed Bayes `I_tgt=+0.06427`, privileged clean `+0.30804`), conditional intercept `U_src=+0.18299/I=0`.
- **H0.2 Historical Replay Closure (`til1v_replay.py`):** New versioned receipts in `acmmm-data/til1h-results/` (`til1h_til1v_replay_receipt_v1.json`, `til1h_group_paired_diffs_v1.json`); `19,480` checks, `max_abs_diff=1.421e-14`; all 200 temperatures inside `log T in [-3,3]` (`31` boundary hits, `max_obj_diff=6.880e-09`); `max_unimodal_a_logit_shift=0.0`; group identities + separate group/seed descriptive stats persisted; all 5 historical gate fields reconciled (`criterion_4` absent); historical config-count gates vs revised source-qualified family gates separated (`source_positive_families=[]` revised).
- **H0.3 HAC Encoder Smoke (`til1h_hac_encoder_smoke.py`, Slurm `15425394`, A6000, `00:00:33`, exit 0:0):** Actual imports are isolated site-packages `mmaction==0.13.0` (not vendored `0.12.0`); SlowFast `1254/1254` keys exact, primary backbone `1252/1252` exact, pooled `[1,2304]`, deterministic diff `0.0`; AVENet `122/122` keys exact, primary layers `90/90` exact, feature map `[1,256,17,63]`, pooled `[1,256]`, deterministic diff `0.0`; both frozen eval, finite; `AudioAttGenModule` 512-D excluded (`27` missing keys: `25` layer4 + `fc`).
- **Tests:** targeted H0 suites `test_til1v` (14 tests) + `test_til1h_synthetic` (12 tests) `26/26` pass in `29.448s`.
- **Private Results:** `acmmm-data/til1h-results/` (`~5.6 MB`): `til1h_synthetic_results_v1.json`, `til1h_synthetic_private_v1.npz` (`1,870` arrays), `til1h_synthetic_replay_receipt_v1.json`, `til1h_til1v_replay_receipt_v1.json`, `til1h_group_paired_diffs_v1.json`, `hac_encoder_smoke_v1.json`, Slurm log/script.
- **Resources Used (H0):** `0.00917` aggregate A6000 GPUh (`<=4`), `~0.30` CPU-core-hours (`<=8`), `0` B new transfer (`<=10,778,069,648` HAC cap), `~5.6 MB` storage (`<=30 GiB`).

## 3. Active Constraints & Prohibited Actions
- Authorized worktree only; no branch switch/merge/reset/force-push/destructive cleanup; preserve historical artifacts and sealed splits.
- HAC acquisition pin: HF dataset `hdong51/Human-Animal-Cartoon` revision `799cccce4d335a6ff44654ee7d18220802edefb4`; authorized objects only: 6 CSVs + `human.zip` `5,169,481,226` + `animal.zip` `4,116,532,239` + `cartoon.zip` `1,491,971,114`; max total `10,778,069,648` B. No EPIC-KITCHENS, HAC-C, separate optical flow, or other datasets. Never commit recordings/private manifests.
- Approved primary frozen features: SlowFast R101 global pool `2304-D`; AVENet pretrained layer3 map mean-pool `256-D` (not 512-D `AudioAttGenModule`).
- Frozen comparators/models/settings: `UNI_POOL={unimodal_a,unimodal_b}`, `ADD_POOL={add_indep,add_joint,add_cap}`, approved 7 families, 5 seeds `0..4`, source_select-only selection/calibration; no target-based tuning.
- Do not start TIL-2; do not reopen sealed EEG-fMRI/sentiment partitions.
- Update `MEMORY.md`/planning docs and commit/push public-safe verified changes after every milestone.

## 4. Exact Next Action & Pointers
- **Next Action:** Begin **H1.1**: verify HF dataset pinned revision, object names/sizes/checksums, access/usage conditions, remote archive inventory, storage/quota; then resumable bounded download into `acmmm-data/til1h-hac/` (new namespace) with receipts. After download, verify checksums/safe extraction/optical-flow exclusion.
- **Key Pointers:** H0 report `acmmm/til/TIL_1H_H0_CORRECTION_REPORT.md`; HAC manifest `acmmm/til/TIL_1R_HAC_ACQUISITION_MANIFEST.md`; preflight `acmmm-data/til1r-hac-preflight/`; isolated env `acmmm-data/envs/hac-mmdg-py310`; MMDG ref `acmmm-data/til-refs/MMDG_Benchmark/Action recognition` (`82180e88...`); H1 plan `acmmm/planning/TIL_1H_TASK_PLAN.md`.
