# ACM MM NeuroPlatonic handoff

## Current checkpoint — TIL-1P ACTIVE: P1 COMPLETE (`GATE P1 PASS`); proceeding P2 (2026-12-18)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`; P0 commit `649998b`. TIL-1P ceilings: `4` A6000 GPUh, `16` CPU-coreh, `10 GiB` storage, max `2` concurrent A6000, `0` new datasets/checkpoints. Historical TIL-1H decision `HAC INTERACTION NOT ESTABLISHED` and TIL-2 block preserved.

- **P1 COMPLETE / Gate P1 PASS (`D-098`):** frozen synthetic pre-score protocol final SHA `e36cdbd7...` (`TIL_1P_SYNTHETIC_PRE_SCORE_PROTOCOL_FREEZE.md`), 10 regimes ×5 seeds using new approved-only `models_v3p.py`; analytic finite-state population oracle; independent float64 replay `16,020` checks/`11` gate checks/`max_abs_diff=2.432e-11` (`synthetic_replay_receipt_v1.json` SHA `1e90f55b...`); negative tests `17/17` (`15.583s`); report `../til/TIL_1P_SYNTHETIC_QUALIFICATION_REPORT.md`. Key: full/preserve learned source `I=+0.1407/+0.1728`, destroy source `I=-0.0014` with `U` preserved, temporal full `I=+0.1650/+0.1698` vs average `I=-0.0016/+0.0030`, random compression `I=+0.0288/+0.0197` tracking oracle, additive-only `I=-0.0055/-0.0078`, stable positive `I=+0.2751/+0.2445` (5/5 seeds both), unimodal-loss near0, underfit control learned `I=-0.0032` vs oracle `+0.1700`/standard `+0.1407`; G10 max gap `0.0294`.
- **First-run failure preserved:** job `15447949` failed G4/G6 due finite-role empirical oracle additive weights; artifacts under `acmmm-data/til1p-results/synthetic_v1_failed_run1/`; bug fixed only in oracle population-risk calculation with freeze erratum before clean rerun (no threshold/settings/learned changes). Clean job `15447963` (`4` CPUs, `00:03:21`, exit0). P1 Slurm `0.4411` coreh, GPU0, private root `~10.7 MB`, cumulative TIL-1P `~0.55/16` CPUh.
- **Next action:** P2 HAC representation-interface qualification: inspect native temporal tensor support/correspondence and actual decoded timestamps; verify historical R00 parity; define corrected physical timing from real decoded PTS + audio sampling metadata; bounded source-train-only smoke; profile GPU/CPU/storage; extract regression R00/R10/R01/R11 with no undocumented interpolation; persist private feature/timestamp/catalog/receipts under `acmmm-data/til1p-results/`; Gate P2 provenance/timing/sample-identity/deterministic-forward checks. Then P3 frozen scoring/P4 replay. TIL-2 remains blocked.

## Current checkpoint — TIL-1P ACTIVE: P0 COMPLETE (`GATE P0 PASS`); proceeding P1 (2026-12-18)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`, starting commit `2ec82d094ef5ae63c6116189831d97370a3bdbbf` (clean/pushed). TIL-1P additional ceilings: `4` aggregate A6000 GPUh, `16` CPU-core-hours, `10 GiB` additional persistent storage, max `2` concurrent A6000 GPUs, zero new dataset/checkpoint downloads; all new private artifacts isolated under `acmmm-data/til1p-results/`. TIL-1H final decision `HAC INTERACTION NOT ESTABLISHED` and TIL-2 block preserved.

- **P0 COMPLETE / Gate P0 PASS (`D-097`):** read-only audit of historical artifacts; `p0_historical_diagnosis_v1.json` (SHA `a82d92b5...`, `~67 KiB`) verified saved-state forward parity max `7.63e-06`. Confirmed defects: old residual always extended `add_cap`, not selected additive (mean source residual gain vs selected_add `-0.010178/-0.007327/+0.001949`; selected add counts `4/0/1`, `4/0/1`, `1/3/1` over 15 folds); old fitter trained unapproved MRO (`338,633` params). Design limitations: large train→selection NLL gaps (`int_erm` `+0.3974/+0.3809/+0.2298` micro), per-epoch histories not persisted (unavailable evidence), native SlowFast `x_slow [1,2048,8,7,7]`/`x_fast [1,256,32,7,7]`, AVENet feature map `[1,256,17,63]` global `2304+256`, official 24fps assumption (only `297/3357` exact 24fps; `95` end>duration; decoded PTS differs from frame_inds/24), unresolved physical group independence.
- **New versioned implementation:** `acmmm/til/baselines/models_v3p.py` implements approved-only families (never imports/instantiates MRO; excludes historical MRO), residual freezes actual strongest source_select-selected additive among `add_indep/add_joint/add_cap` with base-state invariance and zero-init head, low-rank bilinear capacity-matched to `int_erm` within `5%`, records train/selection history, source_train-only normalization, source_select-only comparator selection. New behavioral tests `acmmm/til/tests/test_til1p_baselines.py` `5/5` passed (`20.074s`) including assessment feature/label mutation isolation, residual selected-base/freeze checks, MRO exclusion, capacity/selection contracts. Historical files/results untouched.
- **Next action:** Execute **P1** synthetic representation qualification: commit synthetic settings/acceptance freeze before execution, implement analytic finite-state oracle/synthetic regimes/independent replay/fail-closed negative tests, run 5 seeds, pass frozen Gate P1 or stop. Then P2 HAC corrected timing/native temporal interfaces; P3 frozen assessment; P4 replay/final decision. TIL-2 remains blocked.

## Current checkpoint — TIL-1H COMPLETE (`HAC INTERACTION NOT ESTABLISHED`; H3/H4/H5 VERIFIED; TIL-2 BLOCKED) (2026-12-18)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`; H2.3 official ERM commit `f63b97d` pushed; final TIL-1H code/results/reports milestone commit `e26650baa09e4f8d724d358760747980e113126a` pushed to `origin/codex/acmmm-mm11` (matching `MEMORY.md`).

- **H3/H4 COMPLETE (`D-095`):** Job `15439438` (`4` CPUs, `00:04:28`) fit all `3 configs × 5 seeds × 7 families`; pre-score PASS `105/105`. Mean source `I_src = -0.005877 / -0.007659 / +0.014599` for `AC_TO_HUMAN / HC_TO_ANIMAL / HA_TO_CARTOON`; positive seeds `1/5`, `2/5`, `4/5`; source group positivity `32.98%`, `30.16%`, `23.04%`; source EMAP gaps `+0.006165`, `+0.018953`, `+0.016120`; temp-scaled `I_src` `-0.019242`, `-0.022873`, `+0.004012`. All configs fail mean `I_src`, group consistency, EMAP gap; two fail positive-seed/temp gates; Gate 4 physical group independence remains unresolved (`passed=null`). H4 fixed source-selected predictors: target `L_I` descriptive only `-0.034761 / -0.026764 / -0.030168`; no source-qualified config, material loss false, stable control false, no causal claim. All `105` temperatures bounded; donor/permutation/stratum/marginal receipts verified; `unimodal_a` exact `0.0` intervention invariance. Reports `../til/TIL_1H_INTERACTION_RESULTS.md`; public `hac_interaction_results_v1.json`; private predictions/results/model states under external `acmmm-data/til1h-hac/results/` (never committed).
- **H5 COMPLETE / VERIFIED (`D-096`):** Zero-production-import float64 replay `acmmm/til/verification/til1h_hac_replay.py`; metric/gate receipt `31,563` checks `max_abs_diff=6.986e-07`; provenance receipt `32,307` checks `max_abs_diff=3.815e-06`, `15/15` model-state files forward-replayed all role/intervention predictions + bounded deterministic seed-0 EMAP forward replay all configs. H5 tests `21/21` (`21.177s`) include corrupted/missing/wrong/nonfinite/out-of-bound/EMAP/donor/paired/gate/family-count failures + clean replay + no-production-import audit. Final full suites: `acmmm/til/tests` `54/54` (`66.863s`, exit 0); `acmmm/tests` in documented `venv-nifti` env `164/164` (`17.696s`, exit 0; system Python lacked nibabel only). Versioned public/private receipts tagged `metric_gate` (`e2b1440b...`) and `provenance` (`0b6a656e...`). Reports `../til/TIL_1H_INDEPENDENT_VERIFICATION_REPORT.md`, `../til/TIL_1H_FINAL_REPORT.md`.
- **Resources at TIL-1H close:** GPU `2.3128/4` A6000 h; Slurm CPU `33.490` coreh (+≈`1.0` interactive ≈`34.5/48`); persistent storage `~17.4/30 GiB`; HAC payload exact `10,778,069,648` B; packages `20,312,331/500MB`. Slurm H3/H4/H5 IDs `15439438` (`00:04:28`), `15439584` (failed `00:00:07`, preserved), `15439615` (failed `00:00:08`, preserved), `15439638` (`00:00:37`), `15439684` (`00:00:33`).
- **Final position:** TIL-1H complete. **Final decision: `HAC INTERACTION NOT ESTABLISHED`.** Limitations preserved: HAC development qualification, unresolved physical group independence, official 24fps assumption mismatch (`8.85%` clips exact 24fps), official ERM vs frozen-feature TIL distinction, no causal claims. **TIL-2 remains blocked; do not start TIL-2 without researcher authorization.**

## Current checkpoint — TIL-1H H2.3 Official ERM Baseline COMPLETE (`GATE H2 PASS`); executing H3 (2026-12-18)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`; H2 milestone commits `1ccb861` (recovered) and `8e389b1` (D-093 resource amendment) pushed.

- **H2.3 COMPLETE / GATE H2 PASS (`D-094`):** Runtime compat adapter `hac_official_erm_compat.py` (official `train_ERM.py`/`dataloader_HAC.py` unmodified on disk; installed `mmaction 0.13.0`/NumPy>=1.24 runtime shims; `num_workers=16` runtime-only wall setting; added `tqdm==4.70.2` local wheel `+386,807` B). Preflight `15436502` PASS (`31,302,677` optimizer params; exact pretrained loads; AudioAttGenModule all `27` learned/BN entries newly initialized + `5` default counters, `122` unexpected; layer4/MLP grads nonzero; unused `cls_head.fc_cls`/`AudioAttGen.fc` grads zero; AVENet unchanged; BN buffers update under official `model.train`). Training jobs `15436569/15437983/15438005` each 20 epochs (~40min, 16 CPUs/1 A6000): official-protocol best target-combined (test+train) top-1 accuracy `70.2235/77.1523/49.4485%` (mean `65.608%`); TIL-compatible final-epoch target-test-only accuracy `67.7536/71.5909/49.5413%` (mean `62.962%`). Eval jobs `15437877/15438006/15438007` exact checkpoint/log parity `abs_diff=0.0`; completion receipt `hac_official_erm_baseline_completion_v1.json`, `gate_h2_passed=true`. Published Table 1 ref `75.91/77.48/53.40` mean `68.93%` (top-1, multi-trial paper protocol; not reproduction claim). Report `../til/TIL_1H_BASELINE_QUALIFICATION_REPORT.md`.
- **Resources at H2 close:** cumulative GPU `2.3128/4` A6000 h (`1.6872` left); cumulative Slurm-allocated CPU `33.098/48` coreh (~`0.6` interactive analysis extra; ~`14.25` left); persistent storage `~17.3/30 GiB`; HAC payload exact unchanged; packages `20,312,331/500MB`.
- **H3 in progress:** pre-score verification `hac_h3_pre_score_verification_v1.json` PASS `105` checks; H3/H4 runner `til1h_hac_runner.py` smoke-tested on synthetic; independent replay `til1h_hac_replay.py` + `test_til1h_hac_replay.py` written; next run H3/H4 full five-seed job then H5 replay/tests/reports/final decision. TIL-2 remains blocked.

## Current checkpoint — TIL-1H Continuation: H2 Milestone Recovered, Amended CPU Authorization (`D-093`), H2.3 Official ERM Baseline Executing (2026-12-18)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`, recovered/pushed H2 milestone commit `1ccb861a976e63a76723043c86f18587c39e8c1b`.

- **R0 recovery complete:** verified expected worktree/HEAD/remote; inspected uncommitted H2 changes; verified no H3/H4 assessment scoring; existing HAC feature/catalog SHA-256 exact matches; compiled throughput script; committed/pushed recovered H2 (`1ccb861`) and preserved `D-071`–`D-092`.
- **Amended authorization (`D-093`):** cumulative CPU ceiling `8 -> 48` CPU-core-hours; all other ceilings unchanged (`4` A6000 GPUh, `30 GiB` storage, HAC payload exact `10,778,069,648` B, packages `500 MB`). Consumed before continuation: `~0.145` GPUh, `~1.11` CPUh, `~15.7 GiB` storage.
- **Next action:** Execute H2.3 faithful single-seed official-recipe RGB+Audio ERM reference baseline for all 3 LODO configs, verify H2, then H3/H4/H5. Do not start TIL-2.

## Current checkpoint — TIL-1H H2 Protocol Freeze & Official ERM Baseline Audit COMPLETE (`STOP FOR RESEARCHER REVIEW — CPU RESOURCE CEILING`; H3–H5 NOT STARTED) (2026-12-18, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11` (H1 commit `0d1f221f220cf5793be6944e01fdd546a7f24398` pushed; H2 docs pending commit).

- **H2.1 protocol freeze complete:** `../til/TIL_1H_PRE_SCORE_PROTOCOL_FREEZE.md` freezes exact HAC dataset/feature/manifest hashes, LODO splits/groups, revisions, checkpoint digests, 7 approved model families, 5 seeds, hyperparams, comparators, metrics/calibration, interventions, H3/H4 gates, ceilings **before any assessment scoring**.
- **H2.2 official RGB+Audio ERM audit complete (Slurm `15426046`, A6000, `17s`, `0.00472` GPUh):** Exact pinned recipe audited (`mlp 2816->512->7`, SlowFast fc_cls replaced 2304->7, SlowFast fast/slow layer4 + cls_head + partially initialized `AudioAttGenModule` 512-D trainable, AVENet frozen; Adam lr1e-4 wd1e-4 no scheduler; CE; bsz16; nepochs20; seed0; official train/val/test loop where target test includes target train; `31,302,677` unique optimizer params). Measured throughput batch16: train `0.32996 s/step`, eval `0.26798 s/step`, CPU train preprocessing `0.30464 CPU-s/clip`. Extrapolated default 3-config 20-epoch run: GPU `1.06176 h` (within remaining `~3.86` h) but CPU data loading **`17.16656` core-hours** vs remaining `~6.9` of `8` cap (even one config `5.72` coreh; paper multi-trial/3-seed protocol far exceeds). Official paper Table 1 ERM Video+Audio HAC reference: `75.91 / 77.48 / 53.40`, mean `68.93%` (not reproduction claim). **Did not launch full official baseline; no weaker substitute.** Report: `../til/TIL_1H_BASELINE_QUALIFICATION_REPORT.md`; decision `D-092`.
- **Stopped for researcher review:** Additional CPU resources / approval of a separately labeled bounded alternative (or optimized official-recipe-compatible loader) required before faithful official ERM. **H3, H4, H5 NOT started; no HAC qualification decision issued; TIL-2 remains blocked.**
- **Cumulative TIL-1H resources at stop:** `~0.145` A6000 GPUh of `4`; `~1.11` CPU-core-hours of `8`; HAC payload `10,778,069,648` B exact (+`1,884,829` B metadata range) + package `19,925,524` B; private storage `~15.7 GiB` of `30 GiB`.

## Current checkpoint — TIL-1H H1 Bounded HAC Acquisition & Feature Extraction COMPLETE (`GATE H1 PASS`; ready for H2) (2026-12-18, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11` (H0 commit `f34511c181b46a440a6983aa996c8ae486237caa` pushed).

- **H1 complete (`0.1311` GPUh, `0.485` Slurm CPU-coreh; Slurm `15425813` debug 12s, `15425819` smoke 47s, `15425871` extraction 413s):** Downloaded exact pinned HAC payload `10,778,069,648` B (`9/9` objects, all checksums verified, public Apache-2.0); remote Zip64 inventory `1,884,829` B; embedded optical flow `6,776` entries `4,977,986,002` compressed B (`46.20%` unavoidable transfer) excluded from extraction; extracted `7,796` non-flow files `6,010,044,053` B safely (`0` failures). Froze 3 group-disjoint LODO manifests (source test=`source_assess`, target test only=`target_assess`, target train unused; source-train overlap exclusions `23/26/47`; identity/duplicate audit revealed human 24 duplicate clip IDs, animal 3 overlapping source-video groups, cartoon exact video duplicate, animal 3 mixed-label groups; physical independence approximate; HAC development qualification). Documented official dataloader/runtime incompatibilities (`np.int`, `RawFrameDecode`, `Compose`, target train concat, vendored head) + installed `av 11.0.0` local wheel (`+19,925,524` B); minimal adapter `hac_adapter.py`; source_train smoke parity `0.0` preprocessing/encoder/determinism; full extraction all `3,357` unique official clips `0` failures (`RGB [3357,2304]` SHA `61f334ef...`; audio `[3357,256]` SHA `51c3a4d6...`; manifest links `0` errors; all audio `16000 Hz`; official 24fps timing limitation: only `297/3357` videos exactly 24fps, `95` end>duration). Reports: `../til/TIL_1H_ACQUISITION_RECEIPT.md`, `../til/TIL_1H_FEATURE_FIDELITY_REPORT.md`, `TIL_1H_TASK_PLAN.md`, `DECISION_LOG.md` (`D-091`).
- **Next action:** Execute **H2** prospective protocol freeze before any assessment scoring, then H2.2 official RGB+Audio ERM positive-control recipe audit + runtime estimate; do not start TIL-2.

## Current checkpoint — TIL-1H H0 Targeted Correctness Repairs COMPLETE (`GATE H0 PASS`; ready for H1) (2026-12-18, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`, starting commit `7385ef55a0d906edb81b3931fd26b443a6eafcc6`.

- **H0 complete & verified (`0.00917` A6000 GPUh, `~0.30` CPUh, `0` B new transfer, `~5.6 MB` storage; Slurm `15425394` A6000 `00:00:33` exit `0:0`):** Corrected synthetic fixtures with explicit executable gates and independent replay (`15,342` value checks, `251` gate checks, `max_abs_diff=1.036e-08`, historical learned means preserved `max_abs_diff=0.0`; additive oracle corrected via Gauss–Hermite; transported reversal `L_I=+1.86978` separated from env-aware ref `-0.00923`; marginal target conditional-observed Bayes `I_tgt=+0.06427`, privileged clean `+0.30804`, transported fixed `-0.24885`; conditional intercept shift renamed + pure-label-shift analytic fixture; 180 calibration gates pass). Narrow historical replay closure (`19,480` checks `1.421e-14`, temperature bounds enforced `200/200`, exact unimodal-A logits `0.0`, group identities + separate group/seed descriptive stats, all 5 historical gate fields reconciled, versioned receipts, fail-closed tests `26/26`). Encoder fidelity smoke: installed `mmaction==0.13.0` site-packages (not vendored `0.12.0`), SlowFast `1254/1254` keys exact + pooled `[1,2304]` deterministic `0.0`, AVENet `122/122` keys exact + layer3 pooled `[1,256]` deterministic `0.0`, 512-D `AudioAttGenModule` excluded. Report: `../til/TIL_1H_H0_CORRECTION_REPORT.md`; plan: `TIL_1H_TASK_PLAN.md`; decision `D-090`.
- **Next action:** Proceed to **H1.1** bounded HAC acquisition prechecks (pinned revision `799cccce4d335a6ff44654ee7d18220802edefb4`, exact 6 CSVs + 3 zips max `10,778,069,648` B, checksums/access/usage/remote inventory/quota) then resumable download; do not start TIL-2.

## Historical checkpoint — TIL-1R Verification Closure & Revised Qualification COMPLETE (`READY FOR HAC QUALIFICATION`) (2026-12-18, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **TIL-1R complete & verified (`0.0` GPUh, `~0.25` CPUh, `~2.75 GB` pkg+ckpt transfer, `0` B HAC videos, `~4.86 GiB` storage):** Closed TIL-1-V gaps (`19,480` checks `max_abs_diff=1.421e-14`, `10/10` fail-closed tests, group paired diffs, temp audit `max_obj_diff=6.880e-09`, reproducible MMSA audit); drafted revised contract `v2` (`M_e = U_e + I_e`, unclipped NLL primary, `ADD_POOL`); qualified `7/7` synthetic regimes (`276.4s`); built isolated `hac-mmdg-py310`, acquired SlowFast R101 (`0dd54025...`) & VGGSound `AVENet` (`6d89897c...`) checkpoints, verified deterministic `0.0` batch-one forwards, and froze `10.04 GiB` RGB+Audio HAC manifest (`sha: 799cccce...`). Reports: `../til/TIL_1R_FINAL_REPORT.md`, `DECISION_LOG.md` (`D-089`).
- **Next action:** Stop for researcher review before `TIL-1-H` HAC acquisition or `TIL-2`.

## Historical checkpoint — TIL-1-V Interaction Validity & Transfer Observability Audit COMPLETE (`CURRENT TIL FORMULATION REQUIRES RESEARCHER REVISION`) (2026-12-18, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **TIL-1-V complete & verified (`0.0` GPUh, `~0.22` CPUh, `0` B transfer, `4.01 MiB` storage):** Refit parity `max_abs_diff = 0.00e+00`; independent replay `18,400` checks (`max_abs_diff = 1.42e-14`, `max_unimodal_a_shift = 0.0`); `5/5` fail-closed negative tests pass (`test_til1v.py`). HUST Motor's apparent `add_cap` gain is **COMPARATOR-SENSITIVE** (`G_add_sel` vs `add_selected` is `-0.0163`, `-0.0059`, `-0.0185`, `-0.0690` across all 4 LODO folds; fusion gain is additive); `MMSA (MOSI -> CH-SIMS)` is **`FEATURE PROVENANCE UNRESOLVED`** (English vs Mandarin text, `38.64%` `|z| > 10` audio shift, `1.90` clipped vs `14.12` unclipped `G_tgt`); HAC preflight prepared (`0` B). Reports: `../til/TIL_1V_A_IMPLEMENTATION_FIDELITY_AUDIT.md`, `../til/TIL_1V_EXECUTION_REPORT.md`, `../til/TIL_1H_HAC_EXECUTION_PROPOSAL.md`, `DECISION_LOG.md` (`D-088`).
- **Next action:** Stop for researcher review; revise TIL comparator/benchmark formulation before `TIL-1-H` or `TIL-2`.

## Historical checkpoint — TIL-1 Multi-Dataset Characterization COMPLETE (`PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED`) (2026-12-18, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **TIL-1 complete & verified (`0.0` GPUh, `~0.42` CPUh, `2.89 GiB` transfer, `4.18 GiB` storage):** Qualified `HUST Motor` (4 LODO configs, chronological 1024-pt FFT-512 blocks with 1-window margins + `MMDG_Benchmark` 1D CNN control) and `MMSA (MOSI train -> CH-SIMS test)`. `HAC` is `BLOCKED` (`mmcv`, `soundfile`, `imageio` missing; `0` B downloaded). 5-seed evaluation (`408.1s`) + independent zero-shared-import replay (`6,500` checks, `max_abs_diff=2.66e-15`, `unimodal_a` repairing shift `0.0`): Criteria 4 & 5 met on `HUST` (`10HZ` `G_src=+0.0809, G_tgt=+0.1336`; `20HZ` `G_src=+0.0680, G_tgt=+0.3985`; `EMAP_src=+0.0537..+0.2568`), while `MMSA` showed weak `G_src=+0.0075` and target audio scale shift (`ta=7.3562`). Criteria 1 (`2/3`), 2 (`1/2`), 3 (`1/2`) unmet. Full report: `../til/TIL_1_FINAL_REPORT.md`, `DECISION_LOG.md` (`D-087`).
- **Next action:** Stop for researcher review; do not start `TIL-2` or acquire `HAC` without environment resolution.

## Historical checkpoint — MM-5D-P Prospective Qualification Preparation COMPLETE (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Task A corrections on dev caches (`0` B transfer, `0` GPUh):** Fixed `MM-5C-Q` circular-shift null to joint `(Y, N1)` shifts (`FPR = 9/40 = 22.5%` under synthetic `AR(1)` shared nuisance -> retained strictly as descriptive reference `0.2328 ± 0.0192`); corrected `Timing_2D` to physical `[run_id, STARTS * 2.0]` (`N0=0.2257`, `N1=0.2298` at chance); computed matched-gallery `GRAD–IMGRAD` interaction (`K_match=[18..6..18]`, `interaction = +0.0515 ± 0.0269` SE, `6/8` wins).
- **Task B & C prospective readiness:** Froze `MM_5D_PROSPECTIVE_PROTOCOL_FREEZE.md` (`8` dev fitting -> `8` qual `sub-010..017` zero-shot, `3` random seeds, `12` sealed), implemented `mm5d_prospective.py` + `test_mm5dp.py`, and completed metadata-only preflight `MM_5D_ACQUISITION_PREFLIGHT.md` (`352` objects, `~19.5 GB` transfer, `~36 GB` storage, `~0.15` A6000 GPUh, `1.3 TiB` free). `DECISION_LOG.md` (`D-080`).
- **Next action:** Stop and await researcher approval to acquire `sub-010..sub-017` and execute `MM-5D`.

## Historical checkpoint — MM-5C-Q Task-Conditioned Correspondence Qualification COMPLETE (`SUPPORTED FOR FURTHER QUALIFICATION`) (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **MM-5C-Q complete & verified (`0` B transfer, `0` GPUh, `1.05 MB` storage):** Pre-score gate passed (`143` tests); synthetic `AR(1)` circular-shift null conservative (`0/40` FPR); independent zero-shared-import replay `max_abs_diff = 3.600e-13`. Under corrected inner-CV nuisance residualization and nested alpha tuning (`N1_y_only`), `GRAD`-only `CB_pre_enc -> ROI_clean` achieved `MRR = 0.2934` (`xy=0.2815, yx=0.3054`, circular-shift null `0.2322 ± 0.0172`, `p=0.01`), outperforming `CB_rand_enc` (`0.2303`, `8/8` wins), `N1_tech_25D` (`0.1142`, `8/8` wins), `Timing_2D` (`0.2309`, `7/8` wins), and `EEG_bp_cov` (`0.2417`, `5/8` wins), whereas `IMGRAD`-only was at chance (`0.1953`, `p=0.57`). Pooled NeuroPlatonic remains `KEEP NO-GO` (`D-071`/`D-078`). Full report: `../audits/MM_5CQ_EXECUTION_REPORT.md`, `DECISION_LOG.md` (`D-079`).
- **Next action:** Stop and await researcher decision on bounded `GRAD`-only follow-up qualification.

## Historical checkpoint — MM-5C-R Controlled NeuroPlatonic Re-evaluation COMPLETE (`KEEP NO-GO`) (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **MM-5C-R complete & verified (`0` B transfer, `0` GPUh, `1.03 MB` storage):** Pre-score gate passed (`140` tests). Built `mm5cr_roi_psc_detrended_v1_private.npz` (`943 KB`, `32` runs, `269` windows, `raw_parity_max_diff=1.160e-04`). Correcting `ROI_raw` (`P1=0.7743`) to `ROI_clean` (`%SC`+DCT+motion) collapsed `C1` `bAcc` to chance (`0.5065`/`0.5029`). Across `R0`–`R6`, combined `R6` retrieval (`EEG->ROI_clean=0.1236`, `CB->ROI_clean=0.1211`, `CB->SwiFT=0.1164` vs `Rand=0.1210`) remained below `perm_null_200` mean (`0.1265`, `p95=0.1397`); `C2` `delta_r=-0.0026`; `C4` `B=1..7` flat at chance; `replay_max_diff=0.000e+00`. Decision: **`KEEP NO-GO`** (`D-078`). Full report: `../audits/MM_5CR_EXECUTION_REPORT.md`.
- **Next action:** Stop and await researcher decision on overall ACM MM 2027 research pivot.

## Historical checkpoint — RA-0 Retrospective Implementation Fidelity Audit COMPLETE (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **RA-0 complete (`0` new real-data scoring):** Audited `MM-3A` (`40a636b`), `MM-4A/B/C` (`03a5dae`..`e4387e1`), `MM-5B-O/5C` (`1a7e52e`..`e416469`), `EV-1S..Step 4B` (`9179f30`), and `NC-0/0R` (`7133ec1`..`799db9b`). Confirmed **D1 (CRITICAL)** raw unnormalized BOLD intensity (`SD=31.77` vs `0.85`; synthetic LOSO ROI `R²=-0.0204` vs `+0.5509`) and **D2 (HIGH)** `_truncate_rank(B_ridge, 4)` vs true RRR (`0.3580` vs `0.4782` MRR), plus **D4** inverted fMRI-side HRF weighting and **D5–D7** capacity/alpha/replay gaps. `EV-1S..Step 4B` and `NC-0R` passed.
- **Recommendation:** `KEEP NO-GO` for `MM-3A`, `MM-4A/B/C`, `EV-1S..Step 4B`, and `NC-0/0R`; **`REOPEN FOR CONTROLLED VERIFICATION`** for **`MM-5C` (`ds006040` `N=8`)** using existing caches (`%SC`+DCT+motion ROI, true RRR, EEG-side HRF). Full audit: `../audits/RA_0_RETROSPECTIVE_FIDELITY_AUDIT.md`, `DECISION_LOG.md` (`D-077`).
- **Next action:** Stop and await researcher decision.

## Historical checkpoint — NC-0R Corrected NeuroComplement Feasibility Evaluation COMPLETE (`NEGATIVE`) (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **NC-0R complete & verified:** Built provenance-bound `nc0r_beh_targets_v2_private.npz` (`51 KB`, `comment_320`/`literal_1120`/`fwhm9` + strictly causal `beh` 8-D) and `nc0r_roi_psc_detrended_v1_private.npz` (`445 KB`, per-run `%SC` + 6 DCT cosines + 6-DOF motion, `raw_parity_max_diff=1.160e-04`). Pre-score gate passed (`133` tests). On primary `vtc_c320__primary_7` LOSO (`111` windows), `N1_eeg=0.02166 (+0.0270)` and `F1_nuis_eeg=0.02028 (+0.0889)` showed modest unimodal EEG signal, but `N3_fusion=0.02204 (+0.0098, 3/7 wins)` failed Criterion 1 and `F3_nuis_fusion=0.02099 (+0.0569, 4/7 wins)` failed Criterion 2. Independent primal replay `max_diff = 2.005e-15`. Outcome: **NEGATIVE** (insufficient evidence of EEG+fMRI complementarity on `N=7`/`N=8`); Task D not run. Full report: `../audits/NC_0R_EXECUTION_REPORT.md`, `DECISION_LOG.md` (`D-076`).
- **Next action:** Stop and await researcher direction.

## Historical checkpoint — NC-0A Implementation Fidelity Audit & Controlled Repair COMPLETE (`HOLD` pending `NC-0R` review) (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Audit & Repairs complete (`0` new real-data scoring):** Audited `CPT_withinSubject1_v2.m` (`1f751e0d...`), `prepare_mm5bo_cpu.py`, `prepare_mm5c_cpu.py`, `mm5c_cpu_features_private.npz`, and `nc0_results_private.json`. Identified 4 defects: (1) historical `<150 ms` RT heuristic vs official MATLAB assignment (`r=-0.333..+0.226`) and MATLAB `RTCutOff=[560,1120]` vs comments `560/320 ms`; (2) misstated dimensions (`285/18/7/25/445` actual) and unversioned cache reuse; (3) raw unnormalized `roi_common_lag0` (`between-subject SD=31.77` vs `within-run SD=0.63–1.34`); (4) `sub-007` `n=2` single-observation inner-CV tie (`M2 MSE=62.02074`), inherited `M2` penalty, and missing neural-only baselines. Repaired `nc0_complementarity.py` and added 6 regression tests in `test_nc0_complementarity.py`. Preserved `D-074` and all historical caches untouched. Full audit: `../audits/NC_0_IMPLEMENTATION_FIDELITY_AUDIT.md`; proposed protocol: `../audits/NC0R_CORRECTED_PROTOCOL.md`; `DECISION_LOG.md` (`D-075`).
- **Next action:** Stop and await researcher decision on the 4 unresolved scientific choices in `NC0R_CORRECTED_PROTOCOL.md`.

## Historical checkpoint — NC-0 Functional Complementarity Feasibility COMPLETE (`NEGATIVE`) (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Task B–E complete:** Qualified `ds006040` `GRADON` behavioral endpoints (`16` runs, `127` zero-NaN windows; `IMGRADON` has no `_beh.tsv`; `sub-006` excluded in `primary_7` due to `35.1%/36.6%` Go response rate) and froze `NC0_PRE_SCORE_PROTOCOL_FREEZE.md`. Task C nested block-ridge LOSO (`vtc_mean__primary_7`: `M0=0.01578`, `M1=0.01634`, `M2=0.01727`, `M3=0.01578`, `M4=0.01797`, `M5=0.01611`) and secondary endpoints (`go_hit_rate`, `log_sd_rt`) + `sensitivity_8` all failed the progression gate (`Task D SKIPPED`). Independent primal replay matched dual predictions (`max_abs_diff = 1.735e-17`); `126` tests pass. Full report: `../audits/NC_0_EXECUTION_REPORT.md`, `DECISION_LOG.md` (`D-074`).
- **Next action:** Stop after NC-0 closeout; await researcher direction. Preserve `D-071` (`NO-GO` NeuroPlatonic) and `D-072` (`NO-GO` practical EV correction).

## Historical checkpoint — NC-0 Task A Initialized (`MEMORY.md`, Reconciled MM-5C Limitations) (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Task A complete:** Created repository-root `MEMORY.md` and added permanent memory-maintenance rules to `AGENTS.md`. Reconciled the 7 previously identified MM-5C limitations in `MM_5C_EXECUTION_REPORT.md` (§R) without rescoring MM-5C. Preserved `D-071` (`NO-GO` NeuroPlatonic) and `D-072` (`NO-GO` practical EV correction; Step 5 `NOT RUN`).
- **Next action:** Execute **NC-0 Task B** — qualify `ds006040` behavioral endpoint (RT variability) on existing `N=8` `beh/` files and official `MoonBrainLab` definitions before Task C scoring.

## Historical checkpoint — Evaluation-Validity Synthetic Audit (`EV-0` through `Step 4B`) & `MM-5C` Closeout (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Synthetic Evaluation-Validity Findings (`EV-1S`, `EV-2`, `Tranche 1`, `Step 4`, `Step 4B`):** Bilateral shared-design ridge residualization (`lambda = 1.0`) induces a training-linked `HM^T != 0` design fingerprint in low-$N_{\text{tr}}$ regimes (`EV-2`: `+0.37097 ± 0.00617`; `Tranche 1` decoupled-fit drop `-0.22283 ± 0.00626` with invariant row-Gram geometry), inflating null MRR to `~0.372`. Under grouped/serial $Z$, naive post-fit shuffles (`100%` FPR), pre-transform permutations (`78.5%` FPR), and a `6`-group calibration-fitted Gaussian AR(1) resampler (`18/200` = `9.0%` on matched null) fail nominal FPR control (`<= 15/200`), and even the exact oracle reaches only `35/200` (`17.5%`) power on `weak_planted` (`pw = 0.15`). Practical calibrated correction is **`NO-GO`**; Step 5 (`RAVDESS`) remains **`NOT RUN`**. Full audit: `../audits/EV_SYNTHETIC_CALIBRATION_AUDIT_REPORT.md`, `ALIGNMENT_EVALUATION_VALIDITY.md` (§5), `DECISION_LOG.md` (D-072).

## Historical checkpoint — MM-5C `ds006040` `N=8` diagnostics EXECUTED & VERIFIED: `NO-GO` on current NeuroPlatonic formulation (2026-12-16, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Cohort & Acquisition (`PASS`):** Expanded `ds006040` v1.0.2 to `8` development subjects (`sub-001, sub-002, sub-004..sub-009`, `252` new objects = `14,638,309,536` B; `20` subjects `sub-010..sub-029` untouched). All `32` runs passed `190` `TR` = `190` BOLD sync QA; contiguous-segment EEG filtering retained `269` zero-NaN windows; `445`-ROI common support excluded 5 EPI-dropout Schaefer parcels without zero-filling; native unpooled token cache (`546,511,931` B) passed `0.0` Identity/repeat diff.
- **Results (`C1–C4`) & Decision (`NO-GO`):** `P1` run-disjoint `bAcc` confirms within-subject task retention (`ROI_common=0.7743`, `SwiFT_pre_bins16=0.7222`, `CB_pre_enc_global=0.6988` vs `N1_tech_25D=0.6567`), but `P2` LOSO cross-modal instance retrieval (`0.1136–0.1377` vs `0.1241` chance), continuous ROI prediction (`delta_r=-0.0512±0.1029`), native temporal readouts (`R1..R3` `0.110–0.128` vs `R0` `0.125/0.119`), and `C4` calibration curves (`B=1..7` flat at chance) are all null/near-chance. Independent replay passed (`16` checks, `max_abs_error=1.110e-16`). Full report: [MM_5C_EXECUTION_REPORT.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/audits/MM_5C_EXECUTION_REPORT.md), `DECISION_LOG.md` (D-071).
- **Resources (within all caps):** `+14,638,309,536` B transfer (`<= 20 GB`); `+26 GiB` allocated storage (`35 GiB` total, `<= +40 GB`); `0.9872` CPU-core-h (`<= 12 h`); `0.0189` A6000 GPUh (`<= 0.5 h`); `0` new checkpoints. `accre_storage` `/data/neurogroup` = `24.0 / 25.5 TiB`.
- **Mandatory stopping point:** Stop here; do not implement NeuroPlatonic or acquire additional datasets/subjects. Reframe future ACM MM research around within-participant/participant-adapted task observability or physiological-neural decoupling.

## Historical checkpoint — MM-5B-O `ds006040` active-task pilot EXECUTED & VERIFIED (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Dataset substitution:** ATR `atr-EfP-2025` recorded as **DEFERRED / ACCESS BLOCKED**; replaced with open-access `ds006040` v1.0.2 (`CC0`, `70db5b19189043462a46772e814d70d252e8844d`). Acquired `92` objects (`4,915,980,672` B; `sub-001`, `sub-002`; `GRAD`/`IMGRAD` run-1/2 = 8 runs); `26` `ds006040` subjects and `ds007216` untouched.
- **Technical & Token Verification (`PASS`):** Exact `190` `TR` = `190` BOLD vols (`dt = 2.0 s`), `desc-anc0qrsrm` EEG (`5000 Hz` -> `200 Hz`), `449`-ROI common support (excluding Schaefer `317` due to `sub-002` run-2 EPI dropout), native unpooled CBraMod `[36,19,30,200]` & SwiFT `[36,288,2,2,2,20]` (`0.0` Identity/repeat diff), and `MM5BO_INDEPENDENT_REPLAY_PASS` (`2` checks, `0.000e+00` err).
- **Results & Decision:** `within_run_disjoint_bacc` confirms active-task signal (`ROI_common_449=0.7639`, `CB_pre_proj_global=0.6667`, `CB_pre_enc_hrf=0.6111`, `WithinRunPos_1D=0.5000`) alongside physiological modulation (`N1_tech_25D=0.7361`, `ECG_7D=0.7222`), while 2-subject LOSO (`1` train subj) is underpowered (`0.3889–0.5556` `bAcc`, `0.1043–0.1274` MRR vs `0.1160` chance). Full report: [MM_5BO_EXECUTION_REPORT.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/audits/MM_5BO_EXECUTION_REPORT.md), `DECISION_LOG.md` (D-070).
- **Resources (within all caps):** `4,915,980,672` B transfer (`<= 6 GB`); `9.0 GiB` allocated / `7,643,705,188` B apparent (`<= 12 GB`); `0.5122` CPU-core-h (`<= 16 h`); `0.0167` A6000 GPUh (`<= 0.5 h`); `0` new checkpoints. `accre_storage` `/data/neurogroup` = `24.0 / 25.5 TiB`.
- **Exact next action:** Review conditional **MM-5C** proposal (`6–8` `ds006040` dev subjects, `>= 18` reserved) to evaluate `N=8` LOSO + `N1` controls + native unpooled temporal readouts before deciding `GO-A` / `NO-GO`.

## Historical checkpoint — MM-5B ATR technical pilot BLOCKED on local access endpoint (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Exact blocker (`BLOCKED`, not `NO-GO`):** Inspected ACCRE project storage, `acmmm-data/`, and user home; no ATR `atr-EfP-2025` download endpoint, provider file listing, pre-staged files, or local authenticated session exists yet. Per Section 4, credentials/tokens are not requested in ordinary prompts and the dataset is not automatically substituted.
- **Resources & state:** `accre_storage` `/data/neurogroup` = `24.0 / 25.5 TiB` (`2026-12-15 15:43:06`). `0` B transferred, `0` CPUh, `0.0` GPUh. Full report: `../audits/MM_5B_EXECUTION_REPORT.md` and `DECISION_LOG.md` (D-069).
- **Exact next action:** Researcher confirms DUA compliance for local ACCRE agent processing and establishes a local authenticated ATR session or pre-stages the authorized ATR file listing / 2-subject Prisma subset on ACCRE (without pasting credentials in prompts), then resume MM-5B Tasks A–J (`<= 6.0 GB` transfer, `<= 12.0 GB` peak, `<= 16` CPUh, `<= 0.5` A6000 GPUh).

## Historical checkpoint — MM-5A active-task qualification & token-preservation contract (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **ATR (`atr-EfP-2025`) & `ds000116` qualification:** Verified ATR N-back (`0-back vs 2-back`, `2×60` trials × `1.5 s` = `90 s`/block) fits `3×30 s` CBraMod and `5×16 s` Prisma SwiFT (`TR = 0.8 s`) windows cleanly, with 4-ch CWLs for artifact control (`oddball` retained as secondary ERP/GLM positive control). Verified `ds000116` fallback lacks `eeg/` in modern OpenNeuro `sub-01`, `R1.0.0` tarball 404s, and legacy `R2.0.0` uses a monolithic tarball and custom 43-bipolar-pair cap. Researcher confirmed ATR permission obtained (2026-12-15).
- **Mandatory unpooled token contract:** Implemented and unit-tested `acmmm/qa/mm5a_token_contract.py` preserving native CBraMod `[N, 19, 30, 200]` and SwiFT `[N, 288, 2, 2, 2, 20]` tensors alongside `global_avg`, `ordered_bins`, `hrf_or_task_weighted`, and `hamming_control` readouts.
- **Consolidated MM-5B proposal:** [MM_5A_ACTIVE_TASK_QUALIFICATION_AND_REQUEST.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/planning/MM_5A_ACTIVE_TASK_QUALIFICATION_AND_REQUEST.md) proposes a bounded 2-subject Prisma pilot (`<= 6.0 GB` transfer, `<= 12.0 GB` peak, `<= 16` CPUh, `<= 0.5` A6000 GPUh) with conditional progression to `6–8` Prisma subjects (reserving `>= 10` untouched) and final `GO-A/B/C / NO-GO / BLOCKED` gate.
- **Exact next action:** Supply local ATR download credentials/endpoint and approve MM-5B 2-subject Prisma pilot execution.

## Historical checkpoint — MM-4C functional observability & Decision T (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Residualization hazard recorded:** [ALIGNMENT_EVALUATION_VALIDITY.md](file:///data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/planning/ALIGNMENT_EVALUATION_VALIDITY.md) preserves the MM-4B `xy_both` failure case (`0.6558` LOSO / `0.9558` `within_22` MRR on pure noise vs `0.1139 / 0.1635` for `y_only`).
- **Functional observability & affect correspondence (`ds002725`):** No musical stimulus IDs exist; `valence`/`arousal` are continuous joystick ratings (`Motor_cursor` `loso_r = 0.9435 / 0.9503`). `ROI-450` (`loso_r = 0.6653 / 0.6061`, `within_r = 0.1079 / 0.1452`) and `log_band_power` (`loso_r = 0.3630 / 0.3753`) show weak within-run tracking, while `SwiFT_pretrained` drops to `-0.0089 / +0.2442` (`mse > 53`). Unsupervised `EEG->ROI-450` affect `mAP/P@5` (`0.3360 / 0.2654`) is weaker than `Motor_cursor` (`0.3726 / 0.2908`) and `TrialTiming` (`0.3624 / 0.3186`) shortcuts and falls to `P@5 = 0.2587` (chance `0.2500`) after `N1+Motor`.
- **`N1` verification:** MM-4B `uniform_a100` `delta_r = +0.0310` worsened MSE (`+1.0986`) and failed on `sub-04` (`-0.1107`); `block_aware_10_300` shrank `loso_delta_r` to `+0.0176`.
- **Decision T (Active-Task Qualification):** ATR `atr-EfP-2025` (`10.1038/s41597-026-06734-1`, 39 subjects, visual oddball, n-back, 4-ch CWLs, `TR=0.8 s`) selected as primary active-task candidate (requires signed DUA to `dbi_db` before selective metadata/file-size inspection); `ds000116` retained as public oddball reserve.
- **Verification & Resources:** Independent replay passed (`2` checks, `max_abs_error=4.441e-16`); full `unittest` suite passed. `0` B transfer, `0.0` GPUh, `+34,653` B JSON (`ds002725-mm4a` total `6,335,635,724` B / `7.4 GiB`), `~9.7 s` CPU (`~0.0027` CPUh vs `8 h` cap). Full report: `../audits/MM_4C_EXECUTION_REPORT.md`, `DECISION_LOG.md` (D-067).
- **Exact next action:** Researcher submits ATR `atr-EfP-2025` DUA (`https://bicr.atr.jp/dbi/download/dataset-of-eeg-fmri-with-cwl/`) to unlock metadata + 2-subject pilot qualification, or authorizes OpenNeuro `ds000116` pilot qualification if DUA is delayed.

## Historical checkpoint — MM-4B zero-download root-cause diagnostics executed & verified (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Nuisance audit & `xy_both` rejection (Tasks A–B):** Verified MM-4A `AllNuisance` (`40-D`) was fit strictly in-fold on `Y` only (`y_only`), with zero eval leakage. Tested symmetric `xy_both` residualization on pure independent Gaussian noise + real `N3` and rejected it because it injects a shared `Z_ev`-indexed deterministic term (`0.6558` LOSO / `0.9558` `within_22` MRR on pure noise), whereas `y_only` remains at chance (`0.1139` / `0.1635`). Under `N1` (`Motion+ECG`, `y_only`), `Conv_bp_cov` retains `0.1066` LOSO MRR (`lag0`) and `+0.0310` incremental `mean_roi_r` (`alpha=100.0`). Conditioning on `N2` (`TrialTiming+FEELTRACE`) or `N3` (`AllNuisance`) collapses retrieval (`0.0914–0.1003`) and incremental `delta_r` (`-0.0115` to `-0.0587`).
- **Within-participant vs LOSO, Temporal Readouts, Low-Sample PCA (Tasks C–E):** On identical `K_eval = 22` half-galleries (2-window `80-s` purge, chance `0.1678`), `within_22` under `N0` reaches `0.2060` (`Conv->ROI lag0`) vs `0.1612` (`loso_matched_22`), but `N3_all (y_only)` drops `within_22` below chance (`0.1363–0.1455`). Cached `ROI-450` readouts (`roi_4bins_pca32`, `roi_hrf_weighted`, `roi_hamming_control`) and EEG readouts (`eeg_3x10s_bp_pca16`, `eeg_10s_center`), plus train-only PCA (`d=8/16/32`), do not yield reproducible `N3`-residualized gains (`max` `within_22 N3` `0.1825` for `3x10s`). Unpooled CBraMod `(44, 19, 30, 200)` and SwiFT `(44, 288, 2, 2, 2, 20)` tokens were not saved during MM-4A GPU extraction.
- **Verification & Resources:** Independent replay passed (`3/3` checks, `max_abs_error=0.000e+00`); full `unittest` suite passed. Zero downloads, `0.0` GPUh, `+302,576` B JSON (`ds002725-mm4a` total `6,335,601,071` B / `7.4 GiB`), `~62 s` local CPU (`~0.017` CPUh vs `8 h` cap). Full report: `../audits/MM_4B_EXECUTION_REPORT.md` and `DECISION_LOG.md` (D-066).
- **Exact next action:** Stop for scientific review. Decide whether to qualify an active/high-SNR simultaneous EEG–fMRI paradigm for Direction A or test `N1`-controlled stimulus-driven music alignment on a larger `ds002725` subset (18 subjects remain untouched).

## Historical checkpoint — MM-4A executed & verified on `ds002725` (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **Gates 1–5 (`PASS`):** Acquired exact 27-object `ds002725` v1.0.0 allowlist (`sub-01`, `sub-02`, `sub-04` `classicalMusic`; `1,070,814,953` B; 27/27 ETag/MD5 + SHA-256 verified). Reconciled `n=930` direct scanner `TTL` (`trial_type=10`, `2.000 s` exact spacing) with BOLD counts (`sub-01` `930` vols -> `dummy_offset=0`; `sub-02`/`sub-04` `934` vols -> verified 4-vol initial T1-saturation transient `dummy_offset=4`). Verified `1000 Hz` 19-channel EEG (`0.3–75 Hz` + `50 Hz` notch -> `200 Hz`, `/100.0` CBraMod scaling). Profiled `sub-01` then ran `sub-02`/`sub-04` through `fsl/6.0.7.20` + ANTsPy `A3` (`2009cAsym 2mm`), achieving `100%` 450-ROI (`Tian-S3 + Schaefer-400`) support (`0/450` parcels `< 99%`, Dice `0.903–0.925`). Froze `K=44` disjoint 40-s windows/subject (`MM_4A_PRE_SCORE_PROTOCOL_FREEZE.md`, macro chance `0.0994`).
- **Diagnostics A–C & Independent Verification (`EXECUTED`):** Planted positive control passed (`1.0` MRR, `0.991` CKA). Across real signals, unresidualized `EEG->ROI-450` CKA (`0.443–0.455`) and LOSO MRR (`0.109–0.114`) are weaker than or matched by nuisance/stimulus baselines (`Motion->ROI` CKA `0.488–0.494`, `TrialTiming->ROI` Ridge `0.126`, `FEELTRACE->ROI` `0.119`, `EEG->ECG` `0.127`). Regressing out `AllNuisance` on training folds collapses `EEG->ROI-450` Ridge/RRR-4 MRR to `0.0978–0.1003` (`cca4` `0.1084` at `lag4s`). Setting CBraMod `proj_out=nn.Identity()` does not yield cross-subject retrieval above chance (`0.088–0.113`), and neither CBraMod nor SwiFT outperforms conventional features or `SwiFT_random`. Independent numerical replay passed **252/252 checks (`max_abs_error=0.000e+00`)**.
- **Resources (within all approved caps):** `1,070,814,953` B new transfer (cap `5 GB`); `7.4 GiB` (`6.34 GB` apparent) steady `ds002725-mm4a` storage (cap `15 GB`); `9.54` allocated CPU-core-hours across 8 Slurm jobs including 4 failed/OOM attempts (cap `24 h`); `0.02056` A6000 GPU-hours (`74 s` alloc, `59.64 s` active; cap `1.0 h`); `0` new checkpoints; no NeuroPlatonic training; 18 `ds002725` subjects untouched. Full report: `../audits/MM_4A_EXECUTION_REPORT.md` and `DECISION_LOG.md` (D-065).
- **Exact next action:** Before expanding cohort size or training Direction A models, execute a bounded zero-download analysis on the already-cached `ds002725` features testing **within-subject contiguous-block retrieval** vs cross-subject LOSO (and unpooled 2-s/temporal-token vs 40-s mean pooling) to pinpoint whether weak LOSO reflects `N=88` cross-subject transfer variance or weak passive music neural coupling after nuisance removal.

## Historical checkpoint — MM-4A.0 `ds002725` qualification & consolidated request (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`.

- **`accre_storage` verified:** `/data/neurogroup` is at `24.0 TiB / 25.5 TiB` (`~1.5 TiB` lab headroom); User Home `40.6 / 186.3 GiB`; User Nobackup `32.0 KiB / 186.3 GiB`.
- **`ds002725` v1.0.0 qualified (public metadata across all 21 subjects):** 21/21 have `1000 Hz` EEG, all 19 canonical CBraMod 10-20 channels, and `classicalMusic` BOLD/T1w; 20/21 have exact `n=930` direct scanner `TTL` (`trial_type=10`) pulses at `2.000 s` spacing (`1,860 s`, up to 46 disjoint 40-s windows).
- **Consolidated proposal ready:** `MM_4A_STAGE_REQUEST.md` & `../audits/MM_4A_QUALIFICATION_AND_REQUEST.md` — 3 development subjects (`sub-01`, `sub-02`, `sub-04`), 27 objects (`1,070,814,953` B, private allowlist SHA-256 `dd1809d9eea1995a27da5d42b4d198ee007d33426b8c9f6fe1c976f026195fac`), cluster `fsl/6.0.7.20` MNI registration + `MM_2F` 450-ROI + Diagnostics A/B/C (`<= 5 GB` transfer, `<= 15 GB` peak, `<= 24` CPU-core-hours, `<= 1.0` A6000 GPU-hour).
- **Next action:** Researcher approves `MM_4A_STAGE_REQUEST.md` (and establishes GitHub HTTPS credentials/SSH to push `codex/acmmm-mm11`), then execute MM-4A acquisition, FSL preprocessing, and Diagnostics A–C.

## Historical checkpoint — MM-3B root-cause audit & permanent records (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`. Permanent records created/updated: `RESEARCH_DIRECTION_CHECKLIST.md` (Direction A primary; B/C conditional) and `DATA_STORAGE_LEDGER.md` (~1.94 GB apparent / ~3.04 GB allocated total ACM MM storage).

**Environment & test verification:** All 97 repository unit tests pass in `mm2f-work/venv-nifti/bin/python -m unittest discover -s acmmm/tests` (Python 3.11.4, NumPy 2.4.2, SciPy 1.17.0, nibabel 5.3.2, MNE 1.12.1, PyTorch 2.12.1). Earlier `pytest` collection failures occurred only because the suite uses `unittest` and `pytest` is not installed.

**MM-3B-N findings (NATVIEW):**
1. **CBraMod readout audit:** `mm3a_extract_frozen_features_private.py` did not set `proj_out = nn.Identity()` (unlike official `model_for_isruc.py`), so MM-3A extracted pretraining reconstruction projection outputs rather than 12-layer encoder embeddings.
2. **DEV-2/DEV-3 eligibility:** Existing `mm3a_per_run_timing_qualification_private.json` shows DEV-2 (`K=7`) and DEV-3 (`K=5`, plus 98-sample event/urevent residual) both fall below the frozen `K>=8` disjoint gallery floor; a reduced montage cannot rescue them, and MM-2T C0/C5 uncertainty remains.

**MM-3B-C findings (CineBrain & reserves):**
1. **CineBrain HF `fMRI_preprocessed_data.tar` is disqualified** for SwiFT/Brain-JEPA: `cifit2npy.py` extracts 1D masked `91k fsLR` CIFTI ROI vectors, applies `+4 s` shift, and z-normalizes across 20 concatenated runs.
2. **Continuous raw CineBrain** (`CineBrain_EEG_Raw` `.mff` + `CineBrain_fMRI_Raw` BIDS) supports continuous TR=0.8 s / 1000 Hz signals, but smallest unit is 1 full subject TAR pair (~24.6–26.6 GB compressed; ~80–90 GB peak with extraction + fMRIPrep) and requires MR-EEG artifact removal + fMRIPrep.
3. **OpenNeuro CC0 reserves:** `ds002725` (21 subjects, music, all 19 CBraMod 10-20 channels verified in `sub-01`, 3–4 pulse offset) and `ds003768` (33 subjects, rest/sleep, `R128` triggers, selective per-run download).

**Next action:** Researcher selects and authorizes one bounded data-qualification target (either 1 subject of continuous raw CineBrain if ~90 GB peak + fMRIPrep/MR-EEG is approved, or 2–3 selective runs of `ds003768` / `ds002725` for Diagnostic A/B), and separately authorizes testing `proj_out = nn.Identity()` vs `proj_out` in Diagnostic C.

## Historical checkpoint — MM-3A (2026-12-15, America/Chicago)

Worktree `.work/acmmm-mm11`, branch `codex/acmmm-mm11`; diagnostic implementation is committed through `93baa6a723e0ee4cc9fb42b1d7a9784f4d58fd50`. The report update is being prepared as a scoped local documentation commit. No remote push or merge.

The approved MM-3A development scope acquired only 51 allowlisted objects (382,041,187 bytes). The 34 reserved objects were not acquired or accessed. DEV-0 and DEV-1 passed paired technical eligibility with disjoint galleries K=13 and K=8. DEV-2 lacked required canonical channels; DEV-3 lacked channels and had an unresolved 98-sample event/urevent residual. No replacement was selected. C0 and C5 remain separate source-supported timing sensitivities, not verified synchronization.

D0 passed frozen timing/candidate, cache identity, role-separation, gallery and locked-data-denial checks. Batch-one pretrained/random CBraMod and SwiFT extraction passed the independent cache audit. D1–D3 were scored and independently replayed (2,700 numeric checks; maximum error 7.8e-16). The complete repository test suite passed 97 tests. Findings are inconclusive for RQ1/RQ2; preliminary RQ3 is not established. The conditional confirmation gate failed, so the two reserved participants remain sealed and unacquired. No NeuroPlatonic method was implemented or trained. Full aggregate report: `../audits/MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`.

MM-3A resource use: 382,041,187 B total transfer; approximately 1.92 GB working storage; 58 A6000 allocation seconds (0.0161 GPU-hours), including failed and duplicate-collision jobs; 1,376 allocated CPU-core-seconds and 422 elapsed job-seconds. No checkpoints or datasets were added, and no ICME/ICML artifacts or permissions changed. One duplicate extraction submission stopped at the existing-output guard and did not modify the cache; it remains included in resource accounting.

**Next action:** return for scientific review. Do not open reserved participants, acquire more data, run paired timing/lag selection, or begin method development based on this pilot alone. If continuing, first identify a specific evidence gap that can change the scientific decision; exact timing clarification or a separately justified and authorized larger development cohort may be considered. Preserve all negative/inconclusive findings and the standing publication-quality expansion principle.

## Historical recovery checkpoint — MM-2T (2026-12-14)

The checkpoint below is historical; the current MM-3A checkpoint is above.

This block supersedes older “current stopping point” text below. Correct worktree is nested `eeg-fmri/.work/acmmm-mm11`, branch `codex/acmmm-mm11`, current pre-documentation commit `487581777609fbbf5e5c6dc2b96a9e64df45ecc0`. MM-2T is **PARTIAL / timing decision B**: two source-supported indexing conventions (C0/C5) remain. The exact run’s raw volume count and CCS drop invocation are unavailable. The existing 17-file package was re-identified (17/17, 129,120,194 bytes); no new signal/checkpoint payloads, inference, paired metrics, GPU jobs or Slurm jobs occurred.

The paper reports dropping five initial volumes, while the pinned CCS entrypoint passes `numDropping=0`. Do not choose a convention using similarity or retrieval. The proposed later sensitivity contract reports C0 (`BOLD j ↔ observed R128 j`) and C5 (`BOLD j ↔ observed R128 j+5`, observed events only), excludes unmatched/gap-crossing supports, and keeps physical synchronization separate from physiological delay. Existing-run support arithmetic gives no more than 13 disjoint 42-second full-SwiFT contexts; this is a technical gallery estimate, not a scientific result. See `../audits/MM_2T_VERIFICATION_REPORT.md` and `RECORDING_TIMING_CONTRACT.md`.

The public metadata-only cohort inventory supports a proposed six-person MM-3A feasibility package: existing inspected development participant + three new development participants + two reserved evaluation participants. The private exact allowlist holds 85 objects, 636,217,505 bytes, SHA-256 `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`; do not expose participant IDs or private paths. No MM-3A authorization or transfer is active. The request is in `MM_3A_STAGE_REQUEST.md`: 2 GB transfer cap, 5 GB additional storage cap, 0.5 A6000 GPU-hours, and 8 CPU cores/4 elapsed hours. Obtain one consolidated approval and fresh receipts before transfer or signal access.

Next action: review/approve or revise the exact MM-3A request. Until approval, do not transfer additional participant data, read reserved evaluation signals, extract features, calculate paired metrics, or run GPU jobs. Preserve all ICME/ICML permissions and locked NeuroBOLT protections. MM-2G CBraMod/SwiFT independent qualifications remain as accepted; no novel NeuroPlatonic method is approved. The publication-quality expansion principle remains active for later scientifically justified and separately authorized scope.

**Updated:** 2026-12-14 after MM-2F CPU spatial work. **Repository:** nested `eeg-fmri` worktree, branch `codex/acmmm-mm11`; starting revision for this handoff update: `9b3bae137c33541838ffcf2f3250f22e16c3a7b3`. All commits described here are local and unpushed.

## Scientific objective and evidence standard

Study pair-efficient alignment of independently pretrained EEG/fMRI representations under temporal-observability mismatch (RQ1 geometry, RQ2 physiological delay/context, RQ3 predictive views under limited paired supervision, RQ4 generalization/function). No NeuroPlatonic architecture is approved. Early work is deliberately small to find a valid path quickly; a technical smoke is not publication-grade evidence. When verified findings justify a scientific claim or answer a reviewer concern, propose the smallest adequate expansion in participants, independent datasets, model families, supervision budgets, functional/multimedia tasks and statistical analysis, with a cost estimate and separate bounded authorization. The resource envelopes are planning estimates, not permanent final-paper limits.

## Verified stage state

- MM-0: PASS. MM-1: PARTIAL, accepted for bounded feasibility investigation. Historical NeuroSync qualification is preserved but excluded from mandatory reproduction.
- MM-2A: exactly 17 NATVIEW files, 129,120,194 bytes, previously acquired under its expired one-run scope. They were not re-downloaded in MM-2F. This single recording has been inspected and cannot be described as untouched confirmation.
- MM-2D: PARTIAL. Source-consistent ordinal scanner-event mapping exists; run-specific dummy-volume handling remains unresolved. MNI152 3-mm source identity is supported by the pinned NATVIEW/CCS template and exact source-grid affine, but the original qform/sform codes are scanner-anatomical. Do not edit headers or infer lag from model similarity.
- MM-2B-E: one frozen CBraMod forward was verified with a project-specific input adaptation; this result is frozen, not rerun in MM-2F. It does not establish complete native EEG preprocessing equivalence.
- MM-2F spatial: nine exact public spatial assets (242,634,642 payload bytes) were acquired from the pinned allowlist. The CCS-to-TemplateFlow path was applied; target-space visual coverage and atlas occupancy were checked; the ordered 450×288 float32 ROI matrix was independently replayed exactly after float32 serialization. Atlas overlaps were retained independently. This is a source-backed spatial adaptation, not original Brain-JEPA preprocessing.
- MM-2F independent Brain-JEPA forward: BLOCKED. No Brain-JEPA checkpoint, gradient map, or original normalization statistics were acquired; no fMRI model weights were loaded and no fMRI forward was run. Brain-JEPA author issue #18 remains open, with no permission or normalization-statistics response. Meta's code/loader license does not grant rights to the original author checkpoint or gradient file.
- Gate B synchronized alignment: BLOCKED by unresolved run-specific dummy-volume/time-origin convention. No cross-modal similarity, alignment, retrieval or lag optimization occurred.

## Exact private evidence and scope

All identities, participant-level filenames, source hashes, receipts, numerical arrays, and derived volumes remain under approved private ACCRE storage and outside Git. The public-safe asset manifest `MM_2F_spatial_assets.json` is intentionally frozen unchanged because its digest is bound to the private asset receipt. The current private CPU receipt is bound to code revision `9b3bae137c33541838ffcf2f3250f22e16c3a7b3`, all nine assets and the already-verified 17-file package. Private ROI matrix shape is 450×288, float32, all finite/nonconstant, with metadata recording label order and preprocessing. No new neural data or checkpoint bytes were transferred. At final `du -sh`, `mm2f-work` used about 1.3 GB and the separate asset folder about 290 MB including its private receipt; combined use is about 1.59 GB, below the 10 GB cap. GPU use is 0 hours.

The previous MM-2F permission expires at stage completion. Do not treat this as continuing authorization to read files, acquire assets or run models. No changes were made to ICME/ICML permissions or guards; all five locked NeuroBOLT test participants remain inaccessible. The earlier SwiFT source-pack checkpoint fetch/deviation and the MM-2B sidecar minimization lapse remain preserved in their historical audits.

## Brain-JEPA source/use status

- Original source pin: `Eric-LRL/Brain-JEPA` `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`.
- Maintained Meta model wrapper/loader pin: `facebookresearch/neuroai` `feb4a95409e7e3510bfc09f9be607d40a1662d40`.
- The Meta contract documents `[B,450,N]`, Tian-S3 1–50 then Schaefer 1–400, 16-frame patches, ROI-major 768-D tokens, and mean-padding to a multiple of 16. Original training/downstream use includes 160 frames and pretraining frequency 0.4535147 Hz.
- The exact checkpoint is `jepa-ep300.pth.tar`, Drive ID `1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR`, Meta-listed size 1,513,861,285 bytes. The pinned loader uses `weights_only=True` and validates target-encoder key coverage, but no provider SHA-256 is published. Neither fact settles legal use or provider identity.
- The original downstream normalization uses population robust scaling, whole-recording z-scoring and resampling to pretraining frequency. The required population statistic archive is absent. The Meta NeuralBench per-recording detrend/z-score path at 1 Hz is an adaptation, not original normalization.
- The gradient-position file is a separate 450×30 public source asset without a verified license. Its numerical contents were not acquired or used.

## Exact next work package

1. Request or obtain authoritative Brain-JEPA maintainer clarification (not yet sent): noncommercial academic use and restrictions for both checkpoint and gradient CSV; provider-authenticated checkpoint digest/identity; and original normalization-statistic location, identity and use terms.
2. If the reply authorizes the assets, prepare one consolidated exact asset allowlist/receipt revision and verify the source/data/license/integrity gates. If not, do not use these artifacts. If original normalization remains unavailable, request a separate explicit decision for a scientifically named adaptation before any fMRI inference.
3. Do not rerun spatial extraction or CBraMod unnecessarily. Do not proceed to native inference until a fresh scope is explicitly authorized and all dependent gates pass. Independent inference is not a paired experiment.
4. Keep Gate B blocked until authoritative run-specific dummy-volume and physical-time correspondence are resolved. No cross-modal similarity, retrieval, or lag search before then.

## Required practices and stopping point

The repository-local skills `source-driven-development`, `verification-before-completion`, and `systematic-debugging` were read and manually applied; automatic activation is not claimed. Preserve the source-fidelity, fresh-receipt, data privacy, license, cluster and locked-data gates. No remote push. Current stage stops after MM-2F's actual CPU spatial qualification and explicit model inference blocker. Do not launch another broad survey; next useful work is the specific author/use-statistics clarification above. Publication-quality evidence remains the target, and future scope expansion must answer a defined scientific or reviewer question.

## Latest checkpoint — MM-2G (2026-12-14; supersedes the MM-2F current-stage paragraph above)

The researcher authorized a separate bounded MM-2G SwiFT qualification; that stage is now complete and its authorization has expired. The authorized implementation revision was `39f9c4ae3b6b4084bf7c5f3784c722a0831c6bb5`, branch `codex/acmmm-mm11`; no remote push. The scoped MM-2G audit/planning documentation commit is `a431fee` (`Record verified SwiFT fMRI qualification`). The MM-2G implementation, source/checkpoint, input, inference and output identities are captured in fresh private receipts. Public result: `../audits/MM_2G_VERIFICATION_REPORT.md`.

**Result:** one batch-one frozen forward using pinned official SwiFT source and exact contrastive checkpoint passed strict load, tensorwise backbone equality, finite/nonconstant output, and same-input repeatability. Output is `[1,288,2,2,2,20]` float32. It is a documented 3-mm-to-2-mm spatial/input adaptation, not exact native preprocessing. The model has full attention over its 20-frame temporal context. A batch-two comparison failed the frozen numerical tolerance and is unqualified; do not widen the tolerance or use batch two. PyTorch 2.12.1 was used instead of upstream's 2.0.1; no independent golden output fixture was available. CBraMod remains a prior, frozen, input-adapted EEG result. Together these are independent modality qualifications only.

**Gate B remains BLOCKED** by unknown run-specific dummy-volume/time-origin convention. Do not perform paired similarity, retrieval, alignment, lag optimization, training, or final evaluation. No further signals, assets, or checkpoints are authorized. All five locked NeuroBOLT participants and ICME/ICML protections remain unchanged.

Resource totals for MM-2G: 54,309,305 new bytes (one checkpoint and two minimal pinned dependency wheels), 279,333,758-byte private workspace, 218 aggregate CPU job seconds, 150 Slurm elapsed A6000 allocation seconds (0.0417 GPU-hours), conservative receipt cap accounting of 0.2764/0.5 GPU-hours, and zero new signal bytes. The single inspected participant is development-only, not independent confirmation.

**Exact next proposed package:** MM-2T, a bounded timing-provenance resolution using existing private evidence and authoritative NATVIEW/CCS source or provider clarification. First establish a fresh scope/receipt before reading the existing signals or communicating externally. If timing is resolved, submit a separate paired-experiment proposal with frozen preprocessing and candidate construction. For publication-quality claims, expand participants, data, backbones and functional/multimedia outcomes only when verified findings identify the scientific/reviewer need; estimate cost and request bounded approval. Early resource budgets do not cap the final ACM MM evidence.


## Current checkpoint — MM-3A authorization (2026-12-14)

Researcher approved MM-3A. The exact manifest is unchanged: 85 objects, 636,217,505 bytes, SHA-256 `b9a84567b8f4f621d7018b18ce938f3a79b7c223c65aa2837df5339dc3258a68`. Initial operational subset: 51 development objects (382,041,187 bytes); do not acquire or inspect reserved evaluation payloads before development protocol/cache freeze and progression gate. Current worktree is `.work/acmmm-mm11`, branch `codex/acmmm-mm11`, pre-scope-commit HEAD `9a96da7373351009a148ff25f13dc2016183804c`. MM-2T remains PARTIAL / Decision B. Report C0 and C5 separately; do not call either verified synchronization. MM-3A limits: 2,000,000,000 transfer bytes, 5,000,000,000 working-storage bytes, 0.5 A6000 GPU-hours, 8 CPU cores/4 elapsed hours/32 CPU-core-hours. No new model/checkpoint, dataset, training, method implementation, locked data, or ICME/ICML changes. Generate fresh receipts before transfer or any signal access; check current resource account before jobs.

## Latest checkpoint — MM-5D (2026-12-17)

MM-5D prospective qualification on `ds006040` `sub-010..sub-017` (`352/352` objects acquired, `sub-018..sub-029` kept sealed) is complete with decision **`NEGATIVE`** (`D-081`, `../audits/MM_5D_EXECUTION_REPORT.md`). Frozen zero-shot transfer failed all 4 gates on `GRAD` `N1_y_only` (`CB_pre_enc=0.2052` vs 3-seed `CB_rand_enc=0.2111`, `chance=0.2092`, `Timing_2D=0.2235`, `EEG_bp_cov=0.2074`, matched-gallery `GRAD–IMGRAD` interaction `+0.0065 ± 0.0245` SE). Independent replay passed (`max_abs_diff=0.000e+00`). Stop and await researcher direction.

## Latest checkpoint — GT-0 (2026-12-17)

GT-0 synthetic granularity-aware cross-modal transfer qualification is complete (`D-082`, `../audits/GT0_SOURCE_MAPPING_AND_PROTOCOL.md`, `../audits/GT0_EXECUTION_REPORT.md`). Reused `MST-Distill/KD_methods/KD.py` (`053c9154...`) and adapted `multimodal_alignment` (`f71239e7...`) latent decomposition (`test_gt0.py` `4/4` pass; `0` GPUh, `0.0416` CPUh, `~109.3 MB` storage). Under `N_train=160` labeled student samples, `event_level_kd` (`0.5600`) avoided the `100%`-corruption collapse of `exact_pair_kd` (`0.5180`), though no KD method exceeded `unimodal` (`0.5615`) or `label_smoothing` (`0.5590`) when all student samples already carried clean labels. Stop and await researcher review.

## Latest checkpoint — GT-1 (2026-12-17)

GT-1 label-scarce cross-modal transfer qualification (`seeds 10..19`, `32` labeled / `128` unlabeled) is complete with decision **`SUPPORTED FOR REAL-DATA QUALIFICATION`** (`D-083`, `../audits/GT1_PRE_SCORE_PROTOCOL_FREEZE.md`, `../audits/GT1_EXECUTION_REPORT.md`). Passed all 4 Task E gates on `50%` `cross_event_mismatch`: `event_level_soft=0.5710±0.0267` vs strongest student baseline (`+0.1083±0.0150` SE, `10/10` wins), `exact_pair_soft=0.4647` (`+0.1063`, `10/10` wins), `shuffled_event=0.4320` (`+0.1390`, `10/10` wins), and clean `p=0.00` (`+0.0993..+0.1103`). `event_level_hard=0.5707` matched `event_level_soft`. `0` GPUh, `0.1672` CPUh, `676 KB`. Stop for researcher review.

## Latest checkpoint — GT-2 (2026-12-17)

GT-2 real-data qualification on `CMU-MOSI` (`mosi_raw.pkl` `valid` split, `test` sealed) is complete with decision **`NEGATIVE`** (`D-084`, `../audits/GT2_PRE_SCORE_PROTOCOL_FREEZE.md`, `../audits/GT2_EXECUTION_REPORT.md`). Task C positive controls passed (`teacher_lr=0.7016`, `student_inst_lr=0.5833`), but on `scarce_20` `50%` `cross_segment_mismatch` (`5` seeds), student-only `supervised_event_agg` (`0.5499`) and `student_event_pseudo` (`0.5397`) outperformed all teacher transfer methods (`event_level_soft=0.5301`, `exact_pair_soft=0.5353`), failing Gates 1 & 2. Replay `max_diff=0.000e+00`. `0` GPUh, `0.571` CPUh, `341M` transfer, `428.3M` storage. Stop for researcher review.

## Latest checkpoint — GT-2-V (2026-12-17)

GT-2-V implementation fidelity & transfer observability audit (`mosi_raw['train']`-only dev split; `valid` & `test` untouched) is complete (`D-085`, `../audits/GT2V_EXECUTION_REPORT.md`). Repaired 2 confirmed defects (`~lab_mask` mismatch, empty `conf_unlab` fallback), `wd=1e-4`, and full gate replay (`max_diff < 1e-12`). Dev observability (`inst_bacc=0.5381`, agreement `0.4029`) and corrected comparison (`strongest_student=0.5168` vs `event_level_soft=0.5053`) confirm weak cross-modal observability rather than implementation bugs. Recommendation: **`CLOSE CURRENT FORMULATION`**. Stop for researcher review.

## Latest checkpoint — TIL-0 (2026-12-17)

TIL-0 (`Transportable Interaction Learning: Benchmark and Implementation Qualification`, Gates A–G) is complete with status **`TIL-0 QUALIFIED FOR TIL-1`** (`D-086`, `../til/TIL_0_FINAL_REPORT.md`, `../til/TIL_0H_TIL1_EXECUTION_PLAN.md`). Pinned `MMDG_Benchmark`, `MRO`, `EMAP`, `LSMI`, `MultiBench`; passed all 5 synthetic fixtures (`test_til0.py` `3/3`); ran bounded 3-seed smoke tests on `MOSI` (`train`-only) & `ds006040` (`dev8`-only, replay `0.000e+00`); and prepared the 3-dataset `TIL-1` plan (`HUST Motor`, `MMSA MOSI+CH-SIMS`, `HAC`). `0` GPUh, `0.0166` CPUh, `~97.4 MB`. Stop for researcher review.
