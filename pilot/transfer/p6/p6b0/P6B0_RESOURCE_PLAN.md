# P6-B0 — Recalculated Resource Plan for P6-B1, P6-C and P6-D

Status: **planning arithmetic only; P6-B0 executed no feature extraction, model inference, target decode, scientific fitting/scoring, GPU job, payload acquisition or checkpoint download. P6-B1/C/D are NOT AUTHORIZED.** This plan recalculates actual matrix counts, feature-cache bytes, prediction/artifact storage and compute/runtime requirements from the frozen P6-B0 design; it supersedes earlier incomplete projections and records the prospective erratum in `P6B0_RESOURCE_REPORT_ERRATUM.md`. Proposed caps below are authorization requests for future stages, not grants.

## 1. P6-B0 planning-stage resource use and caps

| Resource | P6-B0 cap | Accounting rule |
|---|---:|---|
| Allocated CPU-core-hours | ≤4.0 | interactive source/document/utility/test/verifier commands accounted conservatively at one core-equivalent; no GPU/fitting jobs |
| New private storage | ≤500,000,000 B | task-local private planning logs/receipts/source-check scratch only; public deliverables under Git are documentation/scripts/configs/JSON |
| GPU-hours | 0 | none |
| New neural payload | 0 B | none; no real feature extraction or target decode |
| New checkpoints | 0 | none; existing P6-A1 source/checkpoint metadata only read-only |
| Shared environment edits | 0 | none; existing read-only Python/numpy/scipy/sklearn used for synthetic tests only |

P6-B0 actual logs and measured private bytes/CPU are recorded in `P6B0_VERIFICATION_REPORT.md`; the stage remains far below its 4 CPU-h / 500 MB caps.

## 2. Fresh read-only environment/quota snapshot (2026-12-20 UTC)

- `accre_storage`: home `52.7G/186.3G` soft quota/`232.8G` hard limit, `297,213` files (3,000,000/3,500,000 file limits); nobackup `32.0K`; group `/data/neurogroup` `24.3T` used /`25.5T` quota/`25.9T` limit last reported `2026-12-19 21:43:07`; global `panfs` `4.0/5.8 PiB` used (`69%`, `1.9 PiB` available; global df is not project quota). Unrelated active scheduler job `15455151` was present and not touched.
- Existing P6-A1 isolated environments/checkpoints/source trees (≈5.03 GB apparent /≈8.8 GB block at P6-A1 closeout) are reused read-only in any future authorized P6-B1/C, with fresh receipts; no shared-environment modification and no new checkpoint/download is planned (all six qualified family checkpoints are already local/verified). No new neural payload transfer is required because the 12-participant discovery cohort is existing authorized training-role data.
- **Quota risk note:** group quota had only ~1.2 TiB headroom at snapshot; P6-B1/C/D must enforce per-stage private storage caps and use bounded private write checks before/after writing, and must not rely on global `df` to justify growth.

## 3. Readout/feature-count anchors from measured historical work

- **P5-B0 Arm A/C CPU anchor:** Stage A `run_04` executed 768 outer fit configurations /1,152 Arm-A inner partitions (384 Arm-A configs ×3 inner folds ×11 α grid + outer refits; 384 Arm-C configs) in `103.007 s` wall on 8 workers = `824.06` allocated CPU-seconds = `0.2289` allocated core-hours; measured CPU `0.1061 h`. Equivalent ≈13,440 Ridge solves gives conservative **~0.0613 CPU-seconds per Ridge solve** for dims≈520/800 and rows≤1440; Stage B independent refit consumed `140.525 s` wall×8 = `0.3123` allocated core-hours for full replay/refit. Historical fit artifacts were `272,956,416 B` for 768 configs = `355,412 B/config` average, consistent with our per-config artifact model.
- **P6-A1 GPU/CPU qualification anchors:** F1/F2 combined 3-slot GPU job `42 s` wall (F1 receipt cumulative elapsed18.06 s; F2 37.76 s; peak GPU allocated 81.4 MB F1 /144.1 MB F2); M1 job `53.64 s` wall (3 slots, peak GPU603.3 MB, max RSS2.59 GB); M2 job `37.28 s` wall (3 slots, peak GPU383.7 MB, max RSS2.53 GB); conventional CPU job `97.79 s` wall (3 slots, max RSS2.93 GB). These are qualification timings, not production throughput guarantees; P6-B1/C must run a small predeclared timing/parity smoke before scaling. GPU extraction is a small fraction of planned runtime; Ridge fitting/independent refit and artifact I/O dominate CPU/storage.
- **Artifact size formulas (planning estimates):** stored fit artifact ≈ `8·d·64` coefficient bytes + `2·8·d` scaler bytes + `30,000 B` metadata ≈ average primary ordered `462,256 B/config` (avg d=818.67), global variants `193,468 B/config` (avg d=309.6), PCA artifact ≈ `720,986 B/config` (includes components `d×K` float64 plus coefficients, avg K=96); predictions stored float32 = `15 scans ×501 frames×64 ROIs×4 B = 1,923,840 B` per `(budget,N,draw,representation,arm)` condition summed over its four outer folds (each of 15 scans predicted once across folds); metadata/metrics/verification overhead budgeted separately below as margin. These are conservative planning estimates; future implementation may use lossless compression/streaming where verified, but caps below are set against uncompressed worst-case.

## 4. P6-B1 proposed execution scope and recalculated requirements (NOT AUTHORIZED)

**Scope:** 12 discovery participants/15 training scans only; six P6-A1-qualified 19ch families primary ordered + supporting global/native sensitivity + historical 26ch bridge C1/C2/F1/F2; four outer folds×12 draws× budgets B1440/B720/B360×N3/N6/N9 (432 canonical allocations); Arms A extended-grid primary, H historical-grid sensitivity, C fixed-effective-df control, PCA controls ranks64/128, supporting global/native pooling Arm A/C, historical 26ch bridge Arm A/C; predeclared common-reference metrics and statistical analysis; fresh independent verification. No new payload/checkpoints/training/neural fine-tuning; reuse existing verified task-local environments/checkpoints/source trees read-only with fresh receipts.

### 4.1 Matrix counts and runtime arithmetic

| Component | Configurations / units | Inner partitions / solves | Basis |
|---|---:|---:|---|
| Primary ordered 19ch, Arm A extended grid | 6 families ×432 allocations = **2,592** outer fits | 3 inner folds×13 α+1 outer =40 solves/config → **103,680** solves | B1440/720/360 ×N3/6/9 ×4 folds×12 draws |
| Primary ordered, Arm H historical grid sensitivity | **2,592** outer refits worst case | inner curves reuse Arm A first11 points; ≤2,592 outer solves | no new inner fits |
| Primary ordered, Arm C fixed effective df | **2,592** outer fits | 2,592 solves + SVD-bisection | rho=0.01, 300-step |
| Primary ordered, PCA controls ranks64/128 | 2 ranks×6 families×432 = **5,184** outer fits | 5,184×40 = **207,360** solves | fold-local scaler+PCA Arm A extended only |
| Primary ordered inner partitions total | — | 2,592×3 +5,184×3 = **23,328** inner partitions | Arm A/PCA; H/C no separate inner fits |
| Supporting global/native pooling (C1,C2,F1,F2,M1), Arm A extended | 5×432 = **2,160** outer fits | 2,160×40 = **86,400** solves; 6,480 inner partitions | Arm A only |
| Supporting global/native pooling, Arm C fixed | **2,160** outer fits | 2,160 solves | Arm C only |
| Historical 26ch bridge (C1,C2,F1,F2), Arm A extended + Arm C | 4 families×432 allocations×2 arms = **3,456** outer fits (ArmA1,728 + ArmC1,728) | ArmA inner 1,728×3=**5,184**; solves ArmA 1,728×40=69,120 + ArmC1,728 = **70,848** | Separate feature matrices/dimensions; cannot reuse 19ch fits; Arm A + Arm C only |
| **P6-B1 base total (primary ordered+global+PCA)** | **17,280** outer fits | **29,808** inner partitions; **404,784** Ridge solves/equivalent | Matches `P6B0_FROZEN_CONFIG.json` planning summary |
| **P6-B1 conservative bridge-inclusive total** | **20,736** outer fits | **34,992** inner partitions; **475,632** Ridge solves/equivalent | Used for cap sizing/margin, not a separate authorization |

**Important bridge nuance:** the 26ch bridge has separate feature matrices/dimensions from 19ch and therefore cannot reuse 19ch fits; if P6-B1 runs it (as the frozen protocol requires the separate historical bridge), add **3,456 outer fits** (4 families×432×2 arms), **5,184 inner partitions**, and **70,848 solves**, increasing P6-B1 matrix to **20,736 outer fits**, **34,992 inner partitions** and **475,632 Ridge solves/equivalent**. Our proposed caps below cover this larger conservative count. Raw cache arithmetic already includes the 26ch bridge cache. The base count `17,280` in the config planning summary covers primary ordered+global+PCA (excluding separate 26ch bridge fits); this plan explicitly budgets the larger bridge-inclusive figure for cap sizing so earlier/provisional planning is not insufficient.

### 4.2 Feature-cache / prediction / fit-artifact storage arithmetic

| Item | Exact calculation | Bytes |
|---|---|---:|
| 19ch ordered+global raw feature caches (15 scans×501×4B) | ordered dims sum4912 + global dims sum1548 =6460 dims ×501×4×15 | **194,187,600** |
| Historical 26ch bridge raw caches (C1 520+C2 1924+F1 800+F2 800=4044 dims) | 4044×501×4×15 | **121,562,640** |
| All feature-cache raw total | above sum | **315,750,240** (~315.75 MB) |
| Predictions float32, base matrix (primary A/H/C + global A/C + PCA) | 4,320 aggregate conditions ×1,923,840 B/condition (648+648+648+540+540+1296 conditions; conditions aggregate 15 scans over folds per budget/N/draw/rep/arm) | **8,310,988,800** (~8.31 GB) |
| Fit artifacts, base matrix | primary ordered A/H/C: 3×2,592×462,256 B; global A/C: 2×2,160×193,468 B; PCA: 5,184×720,986 B | **8,167,875,840** (~8.17 GB) |
| Base raw total (caches+predictions+fit artifacts) | above sums | **16,794,614,880** (~16.79 GB) |
| Conservative bridge-inclusive addition (26ch fits + predictions) | 3,456 extra fits ×462,256 B =1,597,556,736 B + 26ch predictions (4 families×3 budgets×3 N×12 draws×2 arms=864 conditions×1,923,840 B=1,662,197,760 B) | **3,259,754,496** (~3.26 GB) |
| Conservative bridge-inclusive raw total | 16,794,614,880 + 3,259,754,496 | **20,054,369,376** (~20.05 GB) |
| Metadata/metrics/inner curves/verification logs/failed attempts/temp margin | planning reserve for bridge-inclusive 20.05 GB raw | ~5–8 GB |
| **Proposed P6-B1 peak private storage cap** | must cover conservative raw + metadata/temp/failed/verification with margin | **40,000,000,000 B decimal (40 GB)** |

**Proposed P6-B1 caps (planning request only):** allocated CPU **≤24.0 core-hours** (base ~404,784 solves×0.0613≈6.89 CPU-h + PCA/refit overhead + bridge + independent replay + extraction/QA/failed/immediate verification reserve; conservative cap **24.0**); A6000 GPU **≤6.0 GPU-hours** total including failed attempts/verification, max 1 concurrent A6000, isolated task-local env only (feature extraction workload for 15 scans×501 frames×all six families +26ch F1/F2 bridge; qualification timing anchors imply <~1–2 GPU-h extraction with generous margin; cap6); peak private storage **≤40,000,000,000 B**; new neural dataset payload **0 B**; new checkpoints **0 B**; new source/dependency transfer **0 B** (reuse existing verified environments/sources/checkpoints read-only; any unexpected dependency change requires fresh authorization/cap); shared env edits **0**; no neural training/fine-tuning; max walltime per GPU job ≤30 min as existing scheduler convention; all failed attempts included. **Actual runtime must be re-profiled on one batch/scan per family before full scaling; if caps insufficient, stop and report rather than expanding silently.**

## 5. P6-C proposed architecture-matched random-control scope/resources (NOT AUTHORIZED)

**Scope:** technically qualified primary matches F1 CBraMod and F2 LaBraM only × five seeds `[11,23,47,89,137]` =10 fully random downstream encoders; matched architecture/source/preprocessing/pooling/precision/readout; primary budgets B1440/B720, N3/N9 primary, 12 draws×4 folds, Arm A extended-grid + Arm C fixed only; no B360/global/PCA/historical-grid random matrix in primary P6-C (supporting scope explicitly limited to avoid hidden expansion). F3/F4 blocked; M1/M2 random designs not qualified/deferred.

| Item | Exact calculation | Value |
|---|---|---:|
| Configurations per arm | 4 folds×12 draws×2 budgets×2 N×10 encoders = **1,920** outer fits/arm; **3,840** outer fits total (A+C) | 3,840 |
| Inner partitions / solves | Arm A inner 1,920×3=**5,760**; solves Arm A 1,920×40=76,800 + Arm C1,920 = **78,720** | 5,760 /78,720 |
| Random feature caches (ordered+global per encoder) | F1/F2 ordered800+global200=1000 dims ×501×4B×15 scans×10 encoders = **300,600,000 B** | ~300.6 MB |
| Predictions float32 | 2 arms×2 budgets×2 N×12 draws×10 encoders=**960 conditions** ×1,923,840 B | **1,846,886,400 B** |
| Fit artifacts | 3,840 × conservative avg462,256 B (F1/F2 dims800/800; actual slightly lower than primary avg) | **1,737,216,000 B** |
| **Raw total** | cache+predictions+fits | **3,884,702,400 B** (~3.88 GB) |
| Metadata/temp/failed/verification margin (~50–100%) | conservative planning reserve | ~4–6 GB |
| **Proposed P6-C caps** | CPU **≤12.0 core-h** (fits ≈78,720×0.0613≈1.34 CPU-h + verification/extraction/QA/failed reserve); A6000 GPU **≤4.0 GPU-h** including failed/verification (10 random encoders F1/F2×15 scans×501 frames; timing anchors ~1–2 GPU-h with margin); peak storage **≤10,000,000,000 B**; payload0; checkpoints0; source/dep0; shared-env0; max1 concurrent A6000; no training | — |

Seeds are repeated initialization controls within participant, not biological replicates; all seeds reported and participant-level seed mean used for pretrained-vs-random contrasts.

## 6. P6-D proposed mechanistic/sensitivity scope/resources (NOT AUTHORIZED)

**Scope:** descriptive diagnostics on existing P6-B1 artifacts (no new fits for decomposition/rank/geometry/boundary/ESS/universe variability) plus (i) bounded normalization-access intervention refits `calib64_disjoint` and `transductive_full501` on six primary ordered 19ch reps ×B1440/B720 ×N3/N9 ×4 folds×12 draws at frozen P6-B1 Arm A selected α; requires extraction of features on 64 disjoint off-support calibration frames per scan for six families; (ii) bounded UBM full-record-vs-training-scaler diagnostic re-extraction for primary ordered M1 on the same scans (official alt scaler; 192 UBM outer fits at frozen α; C1 primary reference reused); no new payload/checkpoints/shared-env edits.

| Item | Exact calculation | Value |
|---|---|---:|
| Normalization intervention configurations | 6 reps×2 budgets×2 N×4 folds×12 draws = **1,152** per access regime; two regimes = **2,304** outer fits at frozen α | 2,304 |
| Calibration feature cache (64 off-support frames/scan) | 6 ordered dims sum4912×64×4B×15 scans = **18,862,080 B** | ~18.9 MB |
| Calibration/transductive prediction storage float32 | 288 aggregate conditions/regime×2 regimes ×1,923,840 B = **1,108,131,840 B** | ~1.11 GB |
| Normalization fit artifacts | 2,304×conservative avg462,256 B = **1,065,037,824 B** | ~1.07 GB |
| UBM alternative-scaler feature cache (ordered1536-d) | 1536×501×4×15 = **46,172,160 B** | ~46.2 MB |
| UBM alternative predictions float32 | 48 conditions ×1,923,840 B = **92,344,320 B** | ~92.3 MB |
| UBM alternative fit artifacts | 192 × (1536×64×8+2×1536×8+30,000) = **161,473,536 B** | ~161.5 MB |
| **Raw total** | sum above | **2,492,021,760 B** (~2.49 GB) |
| Metadata/temp/failed/verification margin | conservative reserve | ~3–5 GB |
| **Proposed P6-D caps** | CPU **≤12.0 core-h** (2,304 fixed-α refits +192 UBM refits + diagnostics/independent replay/failed reserve); A6000 GPU **≤1.0 GPU-h** (bounded alternative-scaler UBM re-extraction; official M1 qualification anchor suggests well under1 h including margin); peak storage **≤10,000,000,000 B**; payload0; checkpoints0; source/dep0; shared-env0; max1 concurrent A6000 | — |

## 7. Non-negotiable controls and stop conditions for any future authorization

- No automatic execution: each stage requires explicit researcher authorization, fresh pre-access config/protocol freeze binding source/config/code/feature/target/checkpoint/environment/role hashes, private role guard, resource ledger and fresh readiness receipt; no expansion of caps without new approval.
- Only the 12-participant/15-training-scan discovery cohort is allowed; development is closed; exposed locked-test is unavailable; no external payload/dataset acquisition; no new checkpoint downloads; no neural training/fine-tuning; no shared-env edits; no ACM MM modification.
- All failed attempts, cancelled jobs, independent verification and temporary storage count toward caps; report measured vs conservative estimates; stop on technical invalidity, cap/timebox risk, role/leakage violation or unresolved provenance; preserve all historical artifacts/receipts/results.
- Resource projections are planning estimates anchored to historical measurements, not authorization or guarantee; profile one batch/scan and verify actual cache/model identity before scaling. P6-B1/C/D are **NOT AUTHORIZED**; STOP after P6-B0.
