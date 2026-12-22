# DATA_STORAGE_LEDGER.md — PB-N5A–PB-N5F CAMPAIGN FINAL LEDGER


- **2026-12-22T07:28:53Z final ledger:** PB-N5A–PB-N5F additional private storage under `paper-b/pbn5a..pbn5f` = 828,963,679 B (~0.83 GiB) of 10 GB cap (pbn5a 694,420,167; pbn5b 3,818; pbn5c 25,072,191; pbn5d 38,713,249; pbn5e 2,255,795; pbn5f 68,498,459). Dataset/checkpoint transfer 0 B; temp references 0 B; public additions 2.97 MB of 20 MB cap; GPU 3.0675 A6000 h / 20 cap; CPU conservative 24.79 core-h / 60; max concurrent GPUs 2. Historical PB-N3B–N5 ledger below preserved.

---

# DATA_STORAGE_LEDGER.md — PB-N3B–PB-N5 CAMPAIGN FINAL LEDGER

- **2026-12-22T04:47:16Z final ledger:** cumulative campaign transfer 2,191,308,252 B (PB-N3A 268,835,228 + PB-N3B 1,922,473,024); campaign private storage under `paper-b/pbn3a..pbn5` = 6782772792 B (~6.3 GiB) of 30 GB cap; total `paper-b/` including pre-existing preserved CMJ artifacts = 34567157379 B (context only, not campaign-created). Public additions 7811285 B of 30 MB cap; temp reference material 14157590 B of 500 MB cap; GPU 3.099 h / 60; CPU job 5.001 h / conservative 5.501 / 120. Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — Campaign (PB-N4 COMPLETE)

- **2026-12-22T04:00:13Z PB-N4:** private policies/metrics under `paper-b/pbn4` (65030359 B); no new dataset transfer; GPU 1.359 h, CPU 1.916 core-h; failed aggregate/record preserved publicly.

---

# DATA_STORAGE_LEDGER.md — Campaign (PB-N3D COMPLETE)

- **2026-12-22T02:23:42Z PB-N3D:** baselines private metrics/params; no new dataset transfer; GPU 0.376 h, CPU 0.364 core-h; public aggregate only.

---

# DATA_STORAGE_LEDGER.md — Campaign (PB-N3C COMPLETE)

- **2026-12-22T02:05:29Z PB-N3C:** private rotation-standardized cache 4,382,182,016 B + 12 checkpoints/private logits; no new dataset transfer; GPU actual 0.143 h, CPU actual 0.130 core-h; public additions small; no private logits/weights/labels committed. Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — Campaign PB-N3B..PB-N5 (PB-N3B COMPLETE `VERIFIED`)

- **2026-12-22T01:50:15Z PB-N3B:** new transfer 1,922,473,024 B; cumulative PB-N3A+PB-N3B feature transfer 2,191,308,252 B (<8 GB); private root `paper-b/pbn3b/features` stores sbj_3..17 inertial/I3D (`1,922,473,024 B`); PB-N3A reused read-only unchanged; public additions under `acmmm/paper_b/pbn3b/` ~0.6 MB; no checkpoints/raw labels committed. Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B PB-N3A (COMPLETE — VERIFIED)
## PB-N3A WEAR data acquisition and qualification ledger
- **Start/expected verified remote HEAD:** `eb4a953301eec78e5f784af4cef72eded5625f99`; final closeout commit/push local=remote verified in completion response. **Scope:** executor-only official WEAR metadata/provenance record, bounded acquisition of first-split training participants `sbj_1`/`sbj_2` processed inertial+I3D features, temporal adapter, synthetic tests, independent replay; no training/scoring/policy fitting/oracle analysis/HMC/external benchmark/raw video/combined substitution/full archive/PB-N3B.
- **Public artifacts under `acmmm/paper_b/pbn3a/`:** frozen spec SHA `d429e2e0...`, acquisition manifest SHA `7ee3de62...`, source provenance matrix, data modules/adapter, synthetic runner/results, data qualification script/summary, unit tests/receipt 12/12, independent replay/receipt 12/12 `VERIFIED`, resource accounting, verification receipt SHA `954bb07f...`, factual report; total public additions well below 5 MB; no raw participant features/annotation JSON/private manifests/credentials committed.
- **Authorized private root (outside Git):** `268,840,956 B` (~256.3 MiB; cap 8 GiB) containing annotation JSON `221,596 B`, inertial `sbj_1`/`sbj_2` `26,659,328 B`/`34,204,928 B`, I3D `sbj_1`/`sbj_2` `90,996,864 B`/`116,752,512 B`, and `receipts/data_verification_receipt.json`; all 5 acquired files size/SHA/schema/shape/dtype/finite/participant/timestamp verified; no combined features/raw video/other participants/checkpoints.
- **Transfer/temporary:** dataset transfer actual `268,835,228 B` (~0.2504 GiB; cap 5 GiB decimal); temp public-reference material `14,033,597 B` (~13.4 MiB; cap 150 MiB), not committed. Initial local verifier bug (np.load on JSON) occurred before feature payload download; corrected, no payload corruption/substitution; actual transfer includes annotation.
- **Resources actual conservative:** CPU `0.005` core-h (18.0 CPU-s conservative; cap 4), GPU 0 h, no Slurm jobs, peak RSS `576,312 KB`; public PB-N3A artifacts <5 MB. **Preserved:** PB-N1/PB-N2 frozen artifacts and all historical records unchanged. **STOP after PB-N3A.**

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B PB-N2 (COMPLETE — IMPLEMENTATION_VERIFIED)
## PB-N2 controlled temporal acquisition value learnability ledger
- **Start/expected verified remote HEAD:** `1516e9e28097eca272675159e01817f345ff1610`; final closeout commit/push local=remote verified in completion response. **Scope:** synthetic controlled implementation/scoring only; no real data, private caches, HMC, external benchmarks/downloads, neural training, TTA, additional experiments or frozen PB-N1 modifications.
- **Public artifacts under `acmmm/paper_b/pbn2/`:** frozen spec SHA `52fa3f22...`; strict observation adapter, generator/exact population, experiment runner, unit tests, independent replay; results JSON SHA `2c60fe60...` (`225404` B), results CSV SHA `eb968f63...` (259 data rows), unit tests receipt SHA `4c34f269...`, verification/independent replay receipt SHA `6caa299a...`, factual implementation report; total public PB-N2 artifacts ~0.4 MB (<5 MB cap); no private data/labels/logits/checkpoints/credentials/caches committed.
- **Temporary public-reference material:** no new PB-N2 downloads/copies; existing PB-N1 CAPE/GDFS snippets 24,500 B (<100 MB); not committed. No dataset/checkpoint acquisition.
- **Resources actual:** CPU production `0.000024355` + tests `0.000016480` + replay `0.000043075` = `0.000083910` core-h (`0.302075` CPU-s; cap 2 core-h); GPU 0; dataset/checkpoint acquisition 0 B; peak RSS 176,580 KB; public artifacts <5 MB.
- **Preserved artifacts:** PB-N1 frozen artifacts unchanged; CMJ-R0/CMJ-0C3-H-E/earlier stages unchanged. **STOP after PB-N2.**

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B PB-N1 (COMPLETE — IMPLEMENTATION_VERIFIED)
## PB-N1 synthetic implementation ledger
- **Start/expected verified remote HEAD:** `35965975de8ec21c6bac2c57818c780cd5754726`; final closeout commit/push local=remote verified in completion response. **Scope:** separate explicitly authorized synthetic implementation stage only; no real data, private caches, HMC evaluation, external dataset downloads, model fitting, tuning, TTA, SIGReg, CMJ-R1 or subsequent PB stages.
- **Public artifacts under `acmmm/paper_b/pbn1/`:** frozen spec SHA `5a51f970...`; four modules + production runner + unit tests + independent replay; production results SHA `143c2315...` (`359,189 B`); unit tests receipt SHA `4ec99db5...`; independent replay/verification receipts; factual implementation report. Total public PB-N1 artifacts ~0.46 MB (<5 MB cap); no private data/labels/logits/checkpoints/credentials/caches committed.
- **Temporary public-reference material:** CAPE/GDFS pinned raw source snippets inspected under cache temp directory: 24,500 B (<100 MB limit); not committed; no dataset/checkpoint acquisition.
- **Resources actual:** CPU production `0.000259711` + tests `0.000147712` + replay `0.000259527` = `0.000666950` core-h (2.401 CPU-s; cap 1 core-h); GPU 0; dataset/checkpoint acquisition 0 B; peak RSS 175,296 KB; public artifacts <5 MB.
- **Preserved artifacts:** CMJ-0A–0C3-H-E and CMJ-R0 artifacts unchanged by PB-N1. **STOP after PB-N1.**

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-R0 (COMPLETE — NO_QUALIFIED_DIRECTION)
## CMJ-R0 research/documentation ledger
- **Start/expected verified remote HEAD:** `effc16c644d993a5c2ae4a548991a51a49aeea30`; final closeout commit/push local=remote verified in completion response. **Scope:** research/documentation only; no experiments, private data/cache inspection, new acquisition, validation rescoring, dev_test/sealed access, CMJ-R1 execution, CMJ-0M or CMJ-1.
- **Public artifacts under `acmmm/paper_b/cmjr0/`:** historical closeout, literature/evidence matrix MD+JSON, candidate comparison, recommendation, verification script/receipt — well below 5 MB public documentation cap; no third-party code copies, no private data/labels/logits/checkpoints/credentials/caches committed. Governance updates in root MEMORY/AGENTS and Paper B handoff/decision/progress/ledger.
- **Temporary public-reference material:** arXiv API metadata/HTML, public proceedings/project pages and official repo metadata/README/key code snippets under approved cache temp directory: ~11.4 MB (<250 MB cap); not committed; no datasets/checkpoints acquired.
- **Resources actual conservative:** CPU ≤0.05 core-h (cap 1 core-h; local CPU lightweight parsing/web inspection/documentation only); GPU 0; dataset/checkpoint acquisition 0 B; no Slurm/GPU jobs.
- **Preserved artifacts:** CMJ-0A–0C3-H-E frozen public/private artifacts unchanged; pointwise erratum only in active governance docs (frozen validation JSON `9a22ebc5...`, replay receipt `7c4fe093...`, final report unchanged). **Stop for researcher review.**

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C3-H-E (COMPLETE — VERIFIED CLOSEOUT)
## CMJ-0C3-H-E recovery execution ledger (complete; failed artifacts preserved unchanged)
- **Start/expected remote HEAD:** `5dc10c9033e3d92ad67d4b1b5fbaaf844ab9e764`; final closeout commit/push local=remote verified in completion response. **Scope:** amendments A/B freeze, label-free action computation, label-isolated analyzer, independent replay, final report; no dev_test/sealed access; GPU 0; dataset acquisition 0 B; no refitting/new feature extraction/ridge-grid/online adaptation/SIGReg/CMJ-0C3-E/CMJ-0M/CMJ-1.
- **Caps (amended B):** CPU ≤0.25 core-h; GPU 0; cumulative additional private storage ≤1,000,000,000 B with 80% threshold 800,000,000 B; public aggregate soft cap ≤2,000,000 B; acquisition 0 B.
- **Public artifacts under `acmmm/paper_b/cmj0c3h/`:** protocol V1 preserved + V2 amendment/protocol + V2.1 implementation fix/protocol/verifications; root-cause verification + preserved failed attempts; action-logit freeze receipt; validation results JSON (1,041,932 B) + CSV; independent replay receipt; workload profile V2; core tests V2; failed analyzer runs receipt; final report; resource receipt; scripts/evidence. Final `cmj0c3h/` footprint ~1.76 MB (<2,000,000 B cap; above 1.6 MB advisory threshold due to detailed public results JSON; no cap increase/coverage reduction). No private data/labels/logits/checkpoints committed.
- **Private root (outside Git):** cumulative `492,682,204 B` (49.27% of 1 GB cap; 61.59% of 800 MB threshold): preserved failed parity array/logs `246,277,779 B` unchanged (array `246,267,128 B` SHA `aba40ee7...`; logs v1-v3), frozen action logits `246,267,128 B` SHA `82e0ccfd...`, private analysis `headroom_validation_results_private_v1.json`, private receipts/logs/metadata. Failed analyzer attempts logs preserved; no temp duplicates remaining.
- **Resources actual conservative:** CPU ~0.0646 core-h (14 recovery Slurm jobs 178.542 CPU-s = 0.049595 core-h + pre-recovery blocker bound 0.01 + lightweight local 0.005; 25.8% of 0.25 cap, below 80% 0.20); GPU 0 h; acquisition 0 B; peak RSS ~1,447,324 KB; filesystem `panfs` >2.02e15 B available and same filesystem for repo/private; quota tooling unavailable/no limit reported.
- **Closeout:** `CMJ_0C3H_FINAL_REPORT.md`, `CMJ_0C3H_RESOURCE_CONSUMPTION_RECEIPT.json`; `CMJ_0C3H_INDEPENDENT_REPLAY_RECEIPT.json` VERIFIED 22/22; historical V1 protocol/blocker record below preserved unchanged. **Stop for researcher review.**

---

# Historical DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C3-H-E (BLOCKED AT PARITY PREFLIGHT; SUPERSEDED)
## Historical CMJ-0C3-H-E execution ledger (stopped; failed artifacts preserved privately)
- **Base/start HEAD:** `7bd114b81787ddf8364e2d606155eaa4bab9dabb` (verified remote at start); final closeout commit/push local=remote verified. **Scope:** Task 0 freeze + Task 1–2 label-free action logit computation attempted; blocked at historical parity tolerance; analyzer not run; validation labels not opened; no dev_test/sealed access; GPU 0; dataset acquisition 0.
- **Public-safe artifacts added under `acmmm/paper_b/cmj0c3h/`:** frozen protocol + protocol freeze verification, core tests receipt, synthetic workload profile, blocker report + receipt, production/verification scripts (`cmj0c3h_common.py`, `compute_action_logits.py`, `analyze_headroom.py`, `independent_replay.py`, `profile_cmj0c3h.py`, `test_cmj0c3h_core.py`, `verify_cmj0c3h_protocol.py`). Total public `cmj0c3h/` ~0.36 MB (<2 MB soft cap). No private data/labels/logits/checkpoints committed.
- **New private root (outside Git):** ~246.3 MB total, containing preserved failed logs (`compute_action_logits_v1.log`, `compute_action_logits_v2.log`, `compute_action_logits_v3.log`) and unfrozen failed action-logit array under `failed_parity_v1/` (246,267,128 B; not used/frozen). This failed artifact is within private storage cap 500 MB and below 80% bound 400 MB; no final headroom results/private analysis files created.
- **Resources actual conservative:** GPU **0 h**; acquisition **0 B**; failed compute ~30 s single-thread CPU (conservative 0.01 core-h); total preparation/freeze/profile/failed preflight conservative ≤0.02 core-h (cap 0.25); public artifacts ~0.36 MB; labels unopened.
- **Stop:** Blocked pending researcher decision on compatible CPU-vs-GPU parity tolerance criterion; no CMJ-0C3-E/CMJ-0M/CMJ-1/online adaptation/SIGReg. Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C3-H-P (PREPARATION ONLY)
## CMJ-0C3-H-P preparation ledger (complete; stop for researcher approval)
- **Base/start HEAD:** `7e1695a31674bee5a7de76b2463a8543664cb9ea` (verified equal to remote at start); final closeout commit/push local=remote verified. **Scope:** preparation only; no new private feature/prediction/model directory created; no refit/new feature extraction/validation scoring; read-only private hash/header verification only; validation labels present 20/20 but not opened; no dataset acquisition; no GPU use.
- **Preparation actuals:** GPU **0 h**; new dataset acquisition **0 B**; CPU conservative accounting **0.05 core-h** (cap **0.25**); public artifacts under `acmmm/paper_b/cmj0c3h/` **~0.17 MB including verification receipt** (exact bytes/hashes in `CMJ_0C3H_PREPARATION_VERIFICATION.json`). Original CMJ-0C3-P draft/receipts and historical CMJ-0C2 artifacts remain unchanged.
- **Public-safe deliverables:** `CMJ_0C3H_AUDIT_AMENDMENT.md`, `CMJ_0C3H_READINESS_REPORT.md`, `CMJ_0C3H_LITERATURE_REVIEW.md`, `CMJ_0C3H_PROTOCOL_PROPOSAL.md/.json`, `CMJ_0C3H_GAP_REPORT.md`, `CMJ_0C3H_PREPARATION_VERIFICATION.json`, `verify_cmj0c3h_preparation.py`. No raw labels, private features/predictions/caches/checkpoints/credentials committed; no private path tokens in public files.
- **Proposed CMJ-0C3-H-E execution budget (not authorized):** GPU 0 h; CPU ≤0.25 core-h; private output storage ≤500,000,000 B; public aggregate artifacts soft cap ≤2,000,000 B; dataset acquisition 0 B. Planning projection CPU ≤0.10 core-h, private storage ≤300 MB, one CPU process; mandatory CPU/fixture profile and parity preflight; stop if projected >80% caps (CPU >0.20 core-h, private storage >400 MB, GPU >0). Dense action logits remain private and are never committed; existing frozen artifacts reused read-only after hash verification.
- **Stop:** Stop for researcher approval; do not initiate CMJ-0C3-H-E, CMJ-0C3-E, CMJ-0M or CMJ-1. Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C3-P (PREPARATION ONLY)
## CMJ-0C3-P preparation ledger (complete; stop for researcher approval)
- **Base/start HEAD:** `ede556d37c26b83cfc89884277a623df35fad506` (verified equal to remote at start); final closeout commit/push local=remote verified. **Scope:** preparation only; no new private feature/prediction/model directory created; audit read existing private CMJ-0C2 metadata/saved weights read-only; no refitting, rescoring, real-data extraction or dataset acquisition.
- **Preparation actuals:** GPU **0 h**; new dataset acquisition **0 B**; CPU conservative accounting **0.10 core-h** (cap 0.5); public artifacts under `acmmm/paper_b/cmj0c3/` (~0.22 MB including verification receipt) only. Historical CMJ-0C1/0C2 artifacts/receipts remain unchanged; current CMJ-0C2 private root is not modified by CMJ-0C3-P. Public preparation artifact hashes are recorded in `CMJ_0C3_PREPARATION_VERIFICATION.json`.
- **Public-safe deliverables:** `CMJ_0C3_HISTORICAL_AUDIT.md/.json`, `CMJ_0C3_LITERATURE_REVIEW.md`, `CMJ_0C3_MATHEMATICAL_ANALYSIS.md`, `CMJ_0C3_PROTOCOL_PROPOSAL.md/.json`, `CMJ_0C3_GAP_REPORT.md`, `CMJ_0C3_PREPARATION_VERIFICATION.json`, `verify_cmj0c3_preparation.py`. No raw labels, private features/predictions/caches/checkpoints/credentials committed.
- **Proposed CMJ-0C3-E execution budget (not authorized):** caps 2 concurrent A6000 GPUs, aggregate GPU ≤2 h, CPU ≤8 core-h, storage ≤2 GB, acquisition 0; planning projection GPU 0.20 h, CPU 3.0 core-h, storage 800 MB, planned max 1 GPU; mandatory synthetic profile before real data and stop if projected >80% caps (GPU >1.60 h, CPU >6.40 core-h, storage >1.60 GB, concurrency >2). Dense corrupted embeddings planned to be streamed/not persisted; existing checkpoints/source features reused read-only only after hash verification.
- **Stop:** Stop for researcher approval; do not initiate CMJ-0C3-E, CMJ-0M or CMJ-1. Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C2 (FINAL CLOSEOUT)
## CMJ-0C2 Final Ledger (Complete; Private Root Outside Git)
- **Start HEAD:** `376db5f6fe228a1472c450d0d50cde6f16d13626`; final closeout commit/push local=remote verified. **Caps:** max concurrent A6000 2, aggregate GPU ≤2 h, CPU ≤8 core-h, storage ≤2 GB, zero acquisition.
- **Final actuals:** 11 Slurm jobs, GPU **0.4594 h** (1,654 s; 23.0% cap), CPU **0.5742 core-h** incl. conservative local 240 s (cap 8), storage **1,297,924,046 B** total = private **1,296,103,960 B** + public **1,820,086 B** (<2 GB; profile projected 1.5807 GB within 80% rule), new dataset/network **0 B**, max concurrent GPUs 1. Receipt `CMJ_0C2_RESOURCE_CONSUMPTION_RECEIPT.json`.
- **Public-safe artifacts (Git) under `acmmm/paper_b/cmj0c2/`:** frozen protocol/proposal/gap/role manifest/profile/freeze verification, corrected prep verifier v2/historical v1, production scripts/common/tests/fixture/profile/verifier/replay, extraction/quality/supervised-source/model-freeze/score-freeze receipts, validation results JSON/CSV, final report, independent replay receipt, resource receipt. No raw data, labels, private features/predictions/caches/checkpoints/credentials in Git.
- **Private root (outside Git):** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0c2/` (`1,296,103,960 B`): `features/` base 128-d embeddings; `quality/` compact indicators; `models/` fitted predictors/classifiers/detectors/probes and calibration; `supervised_source/` compact source synthetic residual features; `evaluation/` frozen validation logits/ratios/latent metrics/private analysis/independent replay receipts/logs; `receipts/` extraction/model/score/resource receipts/logs, preserved failed profile/pipeline/replay/verifier logs, provisional pre-final-protocol receipts (`provisional_run_pre_final_protocol_v1/`), protocol historical copies, job scripts. Existing CMJ-0B cache/checkpoints reused read-only; no dev_test/sealed access.
- **Stop for researcher review.** No CMJ-0M/CMJ-1, dev_test/sealed access, retraining, online adaptation, SIGReg or CM-JEPA-TTA. Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C2 Execution (Active; Task 0 Frozen)
## CMJ-0C2 Active Execution Ledger (Task 0 Frozen; Tasks 1–4 Pending)
- **Start HEAD:** `376db5f6fe228a1472c450d0d50cde6f16d13626`. **Caps:** max 2 concurrent A6000, aggregate GPU ≤2 h, CPU ≤8 core-h, storage ≤2 GB, zero acquisition.
- **Profile (job 15460574):** projected GPU 0.2673 h, CPU 1.5 core-h, storage 1,580,727,782 B (79.0% cap; within 80% rule); workload includes source supervised corruption feature streaming. Failed profile job 15460566 log preserved privately (`.../paper-b/cmj0c2/receipts/cmj0c2_workload_profile_failed_key_v1.log`) and fixed.
- **Public-safe files under `acmmm/paper_b/cmj0c2/`:** frozen protocol/proposal/gap/profile/role manifest/freeze verification, corrected prep verifier v2/receipt, historical prep verifier v1/receipt, production scripts/common/train/tests/fixture/profile/replay/verifier scripts. No private data/features/labels/predictions/checkpoints in Git.
- **Private root:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0c2/` currently receipts/fixture/profile/failed logs only (~small); future private features/models/evaluation outputs must stay within 2 GB cap. **Stop for researcher review after execution; no dev_test/sealed access, retraining, online adaptation, SIGReg, CMJ-0M/CMJ-1.** Historical ledgers below preserved.

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C2-P / Historical CMJ-0C1/0B/0A/0P/CMST (`codex/acmmm-robust-fusion`)

## CMJ-0C2-P Public/Private Ledger (Preparation Complete; No Execution Authorized)
- **Start HEAD/remote:** `e2c91cac3ed167f496956ef886576556dc0d87d3`; final prep commit/push verified local = remote. **Preparation caps:** CPU ≤0.25 core-h, GPU 0, acquisition 0. **Preparation actuals:** local CPU 30 s conservative total = **0.008333 core-h** (verifier script self CPU 0.0536 s), GPU **0 h**, dataset acquisition **0 B**, no Slurm jobs, no real-data feature extraction/predictor fitting.
- **Public-safe deliverables (Git) under `acmmm/paper_b/cmj0c2/`:** `CMJ_0C2_PROTOCOL_PROPOSAL.json` (~59 KB; status DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL, all execution flags false, 17 unresolved decisions), `CMJ_0C2_PROTOCOL_PROPOSAL.md`, `CMJ_0C2_GAP_REPORT.md`, `verify_cmj0c2_preparation.py`, `CMJ_0C2_PREPARATION_VERIFICATION.json` (15/15 VERIFIED). Also corrected `acmmm/paper_b/cmj0c1/CMJ_0C1_FINAL_REPORT.md` §4 text only + correction note; no numerical results/tables/protocol/historical receipts changed. No raw data, labels, private features, predictions, checkpoints, credentials or restricted third-party code in Git.
- **Private artifacts (outside Git):** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0c2/receipts/cmj0c2_preparation_verify_failed_key_v1.log` (777 B; preserved failed first verifier key-typo log, fixed/reverified; no dataset/feature/prediction content). No CMJ-0C2 feature cache, embeddings, predictions or predictor outputs exist.
- **Future proposed execution caps (not consumed):** two A6000 max concurrent, aggregate GPU ≤2 h, CPU ≤8 core-h, storage ≤2 GB, zero new acquisition/downloads; estimates ~0.8 GPU-h, ~3 CPU-core-h, ~1.1 GB features/outputs (float32 embeddings ~832 MB + ≤250 MB outputs); profile first, stop if projected >80% cap. **No execution until researcher resolves 17 decisions and approves protocol freeze.**
- **Historical CMJ-0C1/0B/0A/0P/CMST records below remain preserved read-only and unchanged.**

---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0C1 / Historical CMJ-0B/CMJ-0A/CMJ-0P/CMST (`codex/acmmm-robust-fusion`)

## CMJ-0C1 Public/Private Ledger (Final Closeout Complete)
- **Start HEAD:** `1a5e9953aff28e3e1aabbde9cbbfcdb51107733b` (clean; CMJ-0B accepted complete); protocol/implementation milestone `4fac641716252bbf5d86e8094aeb53debf4557c1`; final closeout commit/push verified local = remote. **Caps:** aggregate GPU ≤1.5 h (max two concurrent A6000s), CPU ≤4 coreh, storage ≤500 MB, new dataset acquisition 0. **Final actuals:** 4 Slurm jobs, GPU **0.8483 h** (`3,054 s`; failed profile `15459603` 14 s + successful profile `15459604` 18 s + validation eval `15459612` 3,022 s), Slurm CPU **3,133 s** plus conservative local CPU 120 s = **0.9036 core-h**; private+public storage **60,561,581 B** (~60.56 MB) = private `59,958,476 B` + public `603,105 B`; new dataset/network acquisition 0; max concurrent GPUs observed 1.
- **Public-safe deliverables (Git) under `acmmm/paper_b/cmj0c1/`:** frozen protocol `CMJ_0C1_PROTOCOL_FROZEN.json` (SHA `1feebbc0...`), `CMJ_0C1_PROTOCOL_FREEZE_VERIFICATION.json` (18/18 VERIFIED), frozen code/tests (`normalization.py`, `evaluate_validation.py`, `analyze_validation.py`, `independent_replay.py`, `verify_cmj0c1_protocol.py`, `profile_cmj0c1.py`, `make_cmj0c1_fixture.py`, `test_cmj0c1_normalization.py`), `CMJ_0C1_VALIDATION_RESULTS.json`, `CMJ_0C1_RESULTS_TABLE.csv`, `CMJ_0C1_FINAL_REPORT.md`, `CMJ_0C1_INDEPENDENT_REPLAY_RECEIPT.json` (19/19 VERIFIED), `CMJ_0C1_RESOURCE_CONSUMPTION_RECEIPT.json`. No raw data, individual labels, private predictions, caches, checkpoints, credentials or restricted third-party code in Git.
- **Private root (outside Git):** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0c1/` (`59,958,476 B`): `evaluation/validation_predictions_v1.npz` (55 MB), `validation_aux_v1.npz`, `validation_metadata_v1.json`, `validation_analysis_private_v1.json`, `independent_replay_v1.{json,log}`, `evaluate_validation.log`, `analyze_validation.log/time.log`; `receipts/` deterministic synthetic fixture, workload profile receipt/log, preserved failed pre-fix profile job `15459603` log, protocol freeze private copy/log, normalization tests log. Existing CMJ-0B validation cache/checkpoints reused read-only; no sealed/dev_test access.
- **Failed/preserved records:** pre-fix profile job `15459603` failed (14 s GPU) due to custom BN module device placement; failed log preserved; fixed by device-preserving replacement, tests rerun, successful profile job `15459604`; no production methodology/data/result changes. Historical CMJ-0B failed receipts remain preserved unchanged.
- **Historical CMJ-0B/CMJ-0A/CMJ-0P/CMST records below remain preserved read-only and unchanged.**

---


---

# DATA_STORAGE_LEDGER.md — ACM MM Paper B CMJ-0B / Historical CMJ-0A / CMJ-0P / CMST-0 (`codex/acmmm-robust-fusion`)

## CMJ-0B Public/Private Ledger (Final Closeout Complete)
- **Milestone HEAD:** prior verified start/commit `2dc421b59940994ef6d44cbc2a116934c13580ce`; final closeout commit/push on `codex/acmmm-robust-fusion` verified local = remote. **Caps:** CPU ≤24 coreh cumulative incl. Task 0, GPU ≤6.0 GPUh, derived/temp storage ≤15 GB, new dataset acquisition 0; CMJ-0B-C additional cap CPU ≤1 coreh/GPU 0/storage ≤100 MB/downloads 0.
- **Final resource usage:** cumulative **35 Slurm jobs**, Slurm CPU **2.1944 core-hours** (`7,900 s`), GPU **0.99 GPU-h**, private root apparent **11,289,529,625 B** (<15,000,000,000 B), new dataset/network acquisition 0. CMJ-0B-C added independent replay v3 job `15459495` (`42 s` Slurm CPU) plus conservative local CPU `~40 s`; total including local conservative **2.2056 coreh**; storage increase during closeout `~37.8 KB` (<100 MB); GPU 0. Full job list/caps in `acmmm/paper_b/cmj0b/CMJ_0B_RESOURCE_CONSUMPTION_RECEIPT.json`.
- **Public-safe deliverables (Git) under `acmmm/paper_b/cmj0b/`:** frozen protocol/config, preprocessing/training/TTA/dev/verification/final/focused-audit reports, public dev summary aggregates/per-subject paired-gain and chronology CSVs, independent replay v3 public receipt, resource receipt, production code/tests and `independent_replay.py`. No raw data, individual labels, private predictions, caches, checkpoints, credentials or restricted third-party code staged in Git.
- **Private persistent artifacts (outside Git):** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/` containing `cache/` (130 subjects, 117,227 epochs normalized float32 HDF5 + separate int8 labels; initial apparent 11,245,571,471 B), `checkpoints/` (source seed 2027–2029 private hashed checkpoints), `evaluation/` (frozen config true copy, dev probs/labels/metadata/subject metrics/private analysis; independent replay v1 failed, v2, v3 final; focused fidelity audit v2 final and failed-harness v1 preserved), and `receipts/` (failed/preserved and final verification logs/sacct). Existing CMJ-0A raw files reused read-only; no sealed-subject access; no new dataset acquisition.
- **Historical CMJ-0A/CMJ-0P/CMST-0/CMST-0V records below remain preserved read-only and unchanged.**

---

## Historical CMJ-0A Public/Private Ledger (Complete; `DATA AND ENVIRONMENT QUALIFIED`)

## CMJ-0A Public/Private Ledger (Complete; `DATA AND ENVIRONMENT QUALIFIED`)
- **Verified start HEAD:** `0ebaf8a07cda9b31ed8988cf42b5e834af2bac07` (local = remote). **Final classification:** **`DATA AND ENVIRONMENT QUALIFIED`** (documented anomalies for researcher review; no silent repair/exclusion/preprocessing). **Caps:** CPU 8 core-hours; GPU 0.25 GPU-hours smoke only; network 20 GB; new persistent storage 20 GB; no full-dataset archive/duplicated raw caches; zero sealed-subject access.
- **Private root (outside Git):** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/`; total apparent **`14,430,195,437 B`**, allocated blocks `18,085,220,352 B` (~18.09 GB decimal; cap 20 GB). Persistent private reference store `refs/cmj0p/` = 79 artifacts/462,480 B (407,249 B selected source/licenses + 12,011 B HMC metadata + 43,220 B official `SHA256SUMS.txt`), hashes match CMJ-0P manifest; private portable manifest 25,764 B SHA `1cb5a8fa...`. No unresolved-license source in Git.
- **Raw HMC data:** private `raw/recordings/` only; **390 files** = exact 390-file allowlist for 130 nonsealed subjects (`source_train` 90, `validation` 20, `dev_test` 20), **14,425,265,765 B**, all official SHA-256 verified, 0 failures, 0 missing/extra/partial, zero sealed paths/accesses; no full archive/checkpoint. Private per-file receipt `.../acquisition/acquisition_private_receipt_v1.json`; QA private results `.../qa/qa_private_results_v1.json`; pre-tolerance-fix QA preserved under `.../qa/pre_tolerance_fix/`; env receipts `.../receipts/env/`; partition private mirror/replay `.../partition/`.
- **Public-safe deliverables under `acmmm/paper_b/cmj0a/` (21 files, total `427,465 B` at final ledger write; raw data/individual clinical annotations absent):** `CMJ_0A_ENVIRONMENT_QUALIFICATION_REPORT.md` (`5,669 B`), `CMJ_0A_INDEPENDENT_REPLAY_RECEIPT.json` (`5,886 B`), `CMJ_0A_INDEPENDENT_VERIFICATION_REPORT.md` (`7,266 B`), `CMJ_0A_QA_SUMMARY.json` (`249,600 B`), `CMJ_0A_RECORDING_AND_ANNOTATION_QA_REPORT.md` (`9,674 B`), `CMJ_0A_RESOURCE_CONSUMPTION_RECEIPT.json` (`6,054 B`), `CMJ_0A_SEALED_ACCESS_VERIFICATION_REPORT.md` (`4,064 B`), `CMJ_0P_PORTABILITY_REPAIR_RECEIPT.json` (`4,034 B`), `HMC_ACQUISITION_AND_PROVENANCE_MANIFEST.json` (`1,809 B`), `HMC_FROZEN_PARTITION_MANIFEST.json` (`8,151 B`, SHA `d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07`, payload SHA `936543aa0c3e3d780c2cd7f1923d8ef5198ebf6f426970acc64ec2153a487b94`), `HMC_PARTITION_REPLAY_RECEIPT.json` (`2,934 B`), `acquire_hmc.py`, `env_probe.py`, `generate_partition.py`, `qa_recordings.py`, `replay_cmj0a_independent.py`, `replay_partition.py`, `sealed_guard.py`, `test_cmj0a_synthetic.py`, `test_sealed_guard.py`, `verify_cmj0p_portable.py`. Original CMJ-0P `acmmm/paper_b/cmj0p/` 7 files preserved unchanged (hash-verified).
- **Resource actuals:** Slurm CPU jobs env `15456062/15456077`, head-check `15456115`, acquire `15456125`, inspection `15456143/15456144`, preflight `15456152`, QA `15456154/15456163`, replay `15456179`: cumulative allocated CPU `2,166 s = 0.6017 coreh` (conservative `<0.8`, cap 8.0); GPU smoke `15456092/15456094/15456100`: `59 s = 0.0164 GPUh` (cap 0.25); peak Slurm MaxRSS `4,195,272 KB`; network acquisition body `14,425,265,765 B` + metadata/HEAD `<2 MB` (`<14.43 GB`, cap 20 GB); no duplicated raw caches; public repo `<0.5 MB`; raw data only private outside Git. Receipt `CMJ_0A_RESOURCE_CONSUMPTION_RECEIPT.json`.
- **Verification:** CMJ-0P portable replay **64/64 VERIFIED**; partition independent replay **17/17 VERIFIED**; sealed guard tests **6/6 pass**; QA final `130/130` timestamps/stages/EDF+ structural; independent replay job `15456179` **26/26 VERIFIED**, failure_count 0; synthetic unittest v2 **4/4 pass** (v1 failure/pre-fix QA receipts preserved privately).
- **Historical CMJ-0P/CMST-0/CMST-0V records below remain preserved unchanged.**

---

## Historical CMJ-0P Public/Private Ledger (Complete; BLOCKED at Technical Gates)
- **Verified start HEAD:** `74c38ea343bd9b32e861be5b2eaf27b34fe54a3b` (local = remote). **Stage:** CMJ-0P technical preparation/audit only; no CMJ-1, training, real-data scoring, dataset/checkpoint downloads, or sealed-partition access. **Final classification:** **`BLOCKED — TECHNICAL ISSUES UNRESOLVED`** (deliverables/verification complete; open gates in readiness report/PB-D-032).
- **Public-safe deliverables under `acmmm/paper_b/cmj0p/` (7 files, total `107,988 B`):**

| File | Bytes | SHA-256 | Purpose |
|---|---:|---|---|
| `CMJ_0P_HMC_TECHNICAL_CONTRACT.md` | 10,466 | `6fea0d82740074161875d1f581ff78e713d81451ae499448ba835fd606f8a7c5` | Official HMC v1.1 contract; data-access gates marked |
| `CMJ_0P_OFFICIAL_REFERENCE_IMPLEMENTATION_AUDIT.md` | 30,755 | `4e64241147eb0152128c0c690dc20cc9f6f6adab4e48442ca86c344b0d1fd8aa` | Pinned LeJEPA/SIGReg, Tent, SAR, EATA, READ, ATTA audit |
| `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json` | 27,024 | `2abc2aea8fb4491ce2bd57052eef927c486c33af138b3e6bb6be65d42c6519c7` | HMC metadata + selected official source pins/bytes/hashes |
| `CMJ_0P_IMPLEMENTATION_READINESS_REPORT.md` | 17,894 | `dee9c69a83166ec030ce1d5a47bb4bb712264af7985095f723807a1710a00c9f` | Interfaces, env compatibility, fidelity, fixtures/replay, blockers |
| `CMJ_0P_INDEPENDENT_VERIFICATION_REPORT.md` | 7,485 | `d1a1e2544c26bc390097370404cdaccec2cf9f629f9026de205e35bae789d0c2` | Independent harness/replay evidence (`59/59` checks) |
| `CMJ_0P_RESOURCE_CONSUMPTION_RECEIPT.json` | 3,165 | `3af710553e5aad1ba9103cff095fb30a0d856a435cb7d6a80e6a59165f54c335` | Budgets/actuals/network/storage/verification receipt |
| `verify_cmj0p.py` | 11,199 | `9b8dda1ecdc28df82a5499204813f141c715c7da2033b860cfadc9d3142dfc25` | Independent manifest/HMC/static/SIGReg-probe harness |

- **Provenance payload:** official HMC metadata `12,011 B` (`RECORDS`, `Subjects_info_aggregated.txt`, `HMCdatabase_quickcheck.xml`); selected official reference source/license files `407,249 B`; transient cache `/panfs/accrepfs.vampire/home/jiangm5/.cache/codex-tmp/opencode/{cmj0p_refs,cmj0p_meta}` total `590,021 B` outside Git (includes GitHub tree API JSON `65,653 B`); zero physiological recordings/headers/annotations/checkpoints downloaded. Network/docs retrieval documentation/reference code only, well below 100 MB cap.
- **Verification/resources:** harness final run `status=VERIFIED`, `failure_count=0`, `check_count=59`; wall `2.42 s`, user `3.17 s`, sys `0.43 s` (`3.60 s = 0.0010 coreh`), peak RSS `607,840 KB`; overall CMJ-0P CPU conservative `<0.01 coreh` (cap 1.0); 0 GPU-hours; no CMJ-0P Slurm jobs (unrelated `15455151` preserved untouched); new private paper-b storage `0 B`; public-safe stage storage `107,988 B`; no shared env or historical private root modifications.
- **Historical CMST-0/CMST-0V records below remain preserved unchanged** (CMST closed; HMS deferred; active candidate CM-JEPA-TTA).

---
# Historical DATA_STORAGE_LEDGER.md — ACM MM Paper B CMST-0 (`codex/acmmm-robust-fusion`)

**Branch:** `codex/acmmm-robust-fusion`
**Worktree:** `.work/acmmm-robust-fusion`
**Verified CMST-0 Start / OOG-0 Closeout HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
**Scope:** CMST-0 synthetic CPU-only qualification complete; public-safe code/tests/docs in Git; private artifacts and reference copies under designated `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/` outside Git. No raw datasets/checkpoints/credentials/full hidden labels committed; historical B0/B1A/OOG-0 artifacts untouched.

---

## CMST-0V Public/Private Ledger (`codex/acmmm-robust-fusion`, separate root)

**CMST-0V start HEAD:** `679a8b51b8495d75ee88c579d20e19cad6f89d25` (remote verified); **CMST-0V final conclusion:** **`FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`**; **CMST-0 decision preserved:** `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`. Historical `cmst0/` private artifacts are read-only and untouched (hashes re-verified).

| Path | Purpose | Status / size / hash |
|---|---|---|
| `acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md` | Frozen CMST-0V Task A/B/C protocol, search procedure, caps, conclusion precedence | Committed `84d99d13...`; `19,451 B`; SHA `c301d3e9ac5a6bd38adda20ba2985da4d9567c8ab8eb4d587022dfa6b9c545c5` |
| `acmmm/paper_b/cmst/CMST_0_ERRATUM_KRONECKER_ORDERING.md` | Separate Kronecker erratum (`L_obs⊗I_T`), historical freeze not rewritten; production/replay verified correct | Verified; `4,683 B`; SHA `2a4fafed...`; combined `27/27` tests |
| `acmmm/cmst/cmst0v_core.py` | Public-safe Task A exact bounds, Task B frozen search, erratum ordering, no-hidden-label guard | Committed `603a33d3...`; SHA `23c59b99...` |
| `acmmm/cmst/cmst0v_runner.py` | Frozen runner; freeze receipt, Task A/B execution, witness verification, private artifacts, decision | Committed `d9ce4f9f...` (aggregation key fix); SHA `a01c81a1...` |
| `acmmm/cmst/cmst0v_replay.py` | Independent no-production-import replay (Task A/B/witnesses/small fixtures/erratum/decision/caps) | Committed `603a33d3...`; SHA `0cb5343f...` |
| `acmmm/tests/test_cmst0v.py` | Self-contained CMST-0V tests (bounds, ordering, init/search, guards) | Committed `603a33d3...`; SHA `ea6df1cb...`; combined `27/27 pass` |
| `acmmm/paper_b/cmstv/CMST_0V_ANALYTICAL_FINDINGS.md` | Task A/B/C analytical findings, per-seed evidence, decision, limitations | Complete; `19,464 B`; SHA `99e990dd...` |
| `acmmm/paper_b/cmstv/CMST_0V_INDEPENDENT_REPLAY.md` | Independent replay coverage/diffs/failures/resources/verification receipt | Complete; `9,108 B`; SHA `1d062bcf...` |
| `acmmm/paper_b/cmstv/CMST_0V_FINAL_REPORT.md` | Exact final conclusion `FUNDAMENTAL RANKING AMBIGUITY ESTABLISHED`, evidence/resources/commits/stop | Complete; `13,744 B`; SHA `aca25f94...` |

**CMST-0V private root:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/` (separate from historical `cmst0/`).

| CMST-0V private artifact | Contents / size / SHA-256 | Status |
|---|---|---|
| `cmst0v_freeze_receipt_v1.json` | Protocol SHA/commit, pre-execution HEAD `d9ce4f9f...`, source/historical hashes, caps, preserved CMST-0 decision; `1,862 B`; SHA `78ec47b6...` | Bound before accepted Task A/B execution |
| `cmst0v_private_results_v1.json` | Task A 270 cell records/summary, small verification, Task B 30 seed records/summaries, erratum check, decision, resources; `984,424 B`; SHA `047f5f923c6abf9c8d128abcf095abdd5e3c697212f8115db0fe5cf665ee1f56` | Final production results |
| `cmst0v_public_summary_v1.json` | Public-safe aggregate/summary/per-seed scalars; `158,979 B`; SHA `c5cf9c201bc8a2c4f66cd6cbab62f56d2612776a9d8d1c195feb8f0ff82ab9dd` | Final public summary (private copy) |
| `cmst0v_witnesses_v1.npz` | 120 constructed feasible binary witness arrays (30 seeds × train/test×neg/pos), no hidden ground-truth labels; `79,102 B`; SHA `6515f684b2db4ff3c611776565fc720c80eb2084a79562bab68efb3d686c65a2` | Verified by production+replay |
| `cmst0v_resource_receipt_v1.json` | Production resource actuals/artifact hashes; `3,039 B`; SHA `7069ee84f7205ed2e6f5ee2f4105ad42b8bfaa3e873956dc12a5c6ba7eb793a9` | Final production receipt |
| `cmst0v_replay_receipt_v1.json` | Independent replay status `VERIFIED`, failure_count 0, counts/max diffs/decision/resources; `14,431 B`; SHA `6ace2be55f4a72ecc9cbb4207eaf6e0d0b1132495de6c89871b588009214903f` | Final replay verification receipt |
| `failed_runs/attempt1_failed_aggregation_keyerror/` | Preserved failed pre-execution runner attempt (`cmst0v_failed_receipt_v1.json` SHA `3eb3c51a...`; `cmst0v_freeze_receipt_v1.json` SHA `8ad9eba8...`) | Preserved read-only, not accepted evidence; fixed in `d9ce4f9f...`; no Task B execution/results |

**CMST-0V final private storage:** `1,245,286 B` apparent (~`1.19 MiB`; cap `100 MB` / 100,000,000 B). No raw hidden fine labels read/stored by Task A/B; constructed witness completions stored privately only; no private/raw/hidden tensors committed.

**CMST-0V resources:** production CPU `6.994748 s` (`0.001943 coreh`), wall `7.10 s`, peak RSS `112,972 KB`; replay CPU `6.518901 s` (`0.001811 coreh`), wall `6.5748 s`, peak RSS `113,000 KB`; combined exact `0.003754 coreh` (cap `1.0`); 0 GPU; 0 dataset/checkpoint downloads; CMST-1 `No`; failed pre-execution attempt/test overhead negligible/well below `0.01 coreh`.

---

## 1. CMST-0 Public-Safe Files (Git, Complete)

| Path | Purpose | Status / size |
|---|---|---|
| `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` | Frozen CMST-0A math contract, CMST-0B fixtures, CMST-0C screen, CMST-0D gates | Committed freeze `fcd20dfa...`; `32,075 B`; SHA-256 `7b8e8c46611adee8513d4dffd3403156e1cc53a31b68f1a4bba6d674e9fa5d75` |
| `acmmm/paper_b/cmst/CMST_0_IMPLEMENTATION_AUDIT.md` | Implementation/objective/trust-region/reference provenance/tests audit + CMST-0C/0D addendum | Complete; `15,510 B` |
| `acmmm/paper_b/cmst/CMST_0_SYNTHETIC_RESULTS.md` | Frozen screen results/metrics/support gaps/runtime-memory/resources | Complete; `16,832 B` |
| `acmmm/paper_b/cmst/CMST_0_INDEPENDENT_REPLAY.md` | Independent replay/fixture/gate receipts, preserved failed replay repairs | Complete; `12,631 B` |
| `acmmm/paper_b/cmst/CMST_0_FINAL_REPORT.md` | Exact final decision/evidence/resources/commits/limitations | Complete; `14,988 B` |
| `acmmm/cmst/__init__.py`, `cmst0_core.py`, `cmst0_runner.py`, `cmst0_replay.py` | Public-safe core, frozen screen runner, independent no-production-import replay | Committed (`6216aef9...`, `0a86eac2...`, `d14a1e28...`); `84 B`, `43,393 B`, `44,693 B`, `93,521 B` |
| `acmmm/tests/test_cmst0.py` | Public-safe analytical/fail-closed/replay-guard tests; fresh `19/19 pass` | Committed; `30,471 B` |
| Root `MEMORY.md`; branch `HANDOFF.md`, `DECISION_LOG.md`, `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md` | Persistent state/decisions/progress/resources | Updated; final docs milestone committed/pushed with remote verified |

No raw/private/hidden labels, predictions, checkpoints, credentials, or caches committed. Visible `r_joint`/gate outcomes and synthetic aggregate results only in public-safe docs. OOG-0 historical docs/artifacts preserved (content `1b26bcc...`, closeout `3d5fc51...`).

---

## 2. CMST-0 Private Persistent Storage (Outside Git)

Root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`

| Artifact | Contents / size / SHA-256 | Status |
|---|---|---|
| `refs/wsbounds` | Shallow read-only clone `felipemaiapolo/wsbounds` commit `0f540b7fbd4fc6276df12dde9279d2fe64d2b094` (~9.7 MB apparent) | Provenance inspection only (CMST-0A); not forced into contract/not modified |
| `refs/LogME` | Shallow read-only clone `thuml/LogME` commit `56551ca94a3295bcc37e6a01b1291911af985f07` (~1.3 MB apparent) | Provenance inspection only; not forced into contract/not modified |
| `cmst0_freeze_receipt_v1.json` | Protocol SHA/commit binding + pre-screen HEAD `0a86eac...`; `875 B` | Created before frozen-seed screen scoring; validated by replay |
| `cmst0_private_results_v1.json` | 720 screen seed records/intervals/witness/KKT summaries/aggregate cells/small records/hidden reference scalars; `6,780,705 B`; SHA `182b722c146828db586a4cd4f5e48297044f461181747cdb5d1562b3440baeda` | Final screen artifact; matches replay/resource receipt hashes |
| `cmst0_public_summary_v1.json` | Public-safe aggregate summary; `109,737 B`; SHA `39947bac03a66ffb9af4fe8b351449371d900dfc09ecce4309b41650cf317c22` | Final screen summary; matches receipts |
| `cmst0_private_arrays_v1.npz` | Keys only `c_values` (218,880 float64), `c_offsets`, `c_cell_indices` (540 = b≥2 cells), `H1_all`/`H2_all` (30×3×32×64), `seeds`, `scenario_names`; `4,711,586 B`; SHA `f52eed1412c95dcf8773eded6819b804aef1e3ea8485fa4e4379c7b65c2c7eea` | Final screen private arrays; raw `c` only `b≥2`, `b=1` hash-only, no full hidden label tensors |
| `cmst0_resource_receipt_v1.json` | Screen resource actuals/artifact sizes/hashes; `2,083 B`; SHA `4a28a0763290651aabc857d962e136c28e233cda49780c03a63e1fd8b0c71c13` | Final screen receipt |
| `cmst0_replay_receipt_v1.json` | Independent replay status `VERIFIED`, failure_count 0, counts/max diffs/checks/gates/decision/resources; `7,060 B`; SHA-256 `7bea9d2d81b372669e1876e07b80bcf017969d16ee016ce2133778ff1c6a151b` | Final replay verification receipt |
| `failed_runs/cmst0_replay_receipt_v1_keyerror_M_fro.json` | Preserved failed replay receipt status `BLOCKED` (key-name `M_fro` vs `M_fro_norm`); `542 B` | Preserved read-only, not accepted evidence; fixed in `d14a1e28...`; screen unchanged |
| `failed_runs/cmst0_replay_receipt_v2_aggregate_keyerror.json` | Preserved failed replay receipt status `BLOCKED` (aggregate `"b1"` parse after 720 cells with 0 failures); `895 B` | Preserved read-only, not accepted evidence; fixed in `d14a1e28...`; screen unchanged |
| `cmst0_closeout_resource_v1.json` | Final closeout resource summary (exact screen+verified replay plus conservative failed-attempt estimate and final private storage); `4,817 B`; SHA `8f31029ef6c630a44b828cbff271e71004620d4a89e732a2539f169d442757b0` | Final closeout receipt; no hidden tensors |

**Final private storage:** measured apparent total `22,663,394 B` (~`21.61 MiB`; `~33 MB` disk blocks), far below cap `500 MB` (`500,000,000 B`). Full hidden label tensors remain isolated/in-memory for generator/reference verification only; never persisted or committed. **No raw/private/restricted artifact staged or committed.**

---

## 3. Resource Ledger Summary

- GPU-hours `0` (cap `0`); new dataset/checkpoint downloads `0`; CMST-1 launched `No`.
- Screen CPU `0.06905 coreh` (`248.5897 s`), wall `250.06 s`, peak RSS `256,636 KB`.
- Verified independent replay CPU `0.15372 coreh` (`553.3910 s`), wall `557.58 s`, peak RSS `152,656 KB`.
- Exact combined screen+verified replay `0.22277 coreh` (`801.9808 s`; cap `2.0 coreh`); conservatively including preserved failed replay attempts total `<~0.4 coreh`, far below cap. No active jobs.
- Public-safe code/tests/docs only in Git; private storage under designated dir preserved; historical B0/B1A/OOG-0 untouched; final exact decision `TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`; stop for researcher review.
