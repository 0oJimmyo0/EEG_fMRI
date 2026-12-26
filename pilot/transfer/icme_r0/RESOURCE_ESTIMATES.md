# ICME-R0 — Resource Estimates for Multi-Dataset Evaluation

Status: planning/resource arithmetic only. **No payload acquisition, preprocessing execution, container download, model extraction/fitting/scoring, GPU job or checkpoint creation occurred in ICME-R0.** All estimates below are planning estimates derived from measured historical anchors and public metadata, not commitments or authorization. Values are approximate decimal GB unless explicitly stated; planning ranges are deliberately conservative. Access/licensing/independence blockers are recorded in `DATASET_FEASIBILITY_MATRIX.csv` and `MULTICLARID_TECHNICAL_PREREQUISITES.md`.

## 1. Measured historical anchors (same-cohort discovery work)

| Anchor | Measured resources | Source artifact |
|---|---|---|
| NeuroBOLT full P6-B1 matrix (12 participants / 15 scans; 20,736 outer fits / 34,992 inner partitions / 475,632 solves-or-equivalent) | Cumulative CPU **16.180964 / 24 allocated core-h** (smoke+full+replay); A6000 GPU **0.285485 / 6 GPU-h**; private storage **20,140,008,268 B** (~20.1 GB decimal) full+smoke; extraction alone CPU 0.355019 core-h / GPU 0.188864 h; private cache 60 files / 316,064,280 B; full artifacts 9,610,099,200 B; predictions 9,973,186,560 B; scoring wall 368.8 s (0.102 core-h); replay 8.006 core-h | `pilot/transfer/p6/p6b1/P6B1_FULL_RESOURCE_LEDGER.md`, `P6B1_FULL_EXECUTION_REPORT.md` |
| P6-C random controls (5 seeds F1/F2; 3,840 outer fits / 78,720 solves) | Cumulative CPU **5.278119 / 12 core-h**; GPU **0.180510 / 4 GPU-h**; private storage **3,755,941,537 B** (~3.76 GB); extraction failed+retry GPU jobs ≤338 s each; matrix 1.778 core-h | `pilot/transfer/p6/p6c/P6C_FULL_RESOURCE_LEDGER.md` |
| P6-D-A diagnostics + interventions (4,512 outer models) | Cumulative CPU **5.475769 / 24 core-h**; GPU **1.484734 / 3 GPU-h** (max one concurrent, max GPU job 1,286 s ≤30 min); private storage **8,026,677,721 B** (~8.03 GB); transductive fit 1.121 core-h; UBM extraction 4 GPU jobs ~0.35 GPU-h each; replay 1.573 core-h | `pilot/transfer/p6/p6d/P6DA_FULL_RESOURCE_LEDGER.md` |
| P7-A1a ds003768 3-pilot technical run | Conservative CPU **1.20 core-h** (measured final 3-run processing 338.02 CPU-s ≈0.094 core-h; failed attempts counted); RAM max ~5.0–5.1 GB; peak private storage **1,338,560,312 B** (~1.34 GB apparent/2.3 GiB block incl raw 0.837 GB + env 0.456 GB); transfer 836,738,141 B in 21.03 s; GPU 0; checkpoints 0 | `pilot/transfer/p7/p7a1a/P7A1A_RESOURCE_LEDGER.md` |
| P4-B1 NATVIEW acquisition/qualification | Transfer **4,808,204,848 B** (~4.81 GB) / 436 objects in 33.3 s; local private root ~4.87 GB; zero GPU | `pilot/transfer/p4/P4B_TECHNICAL_QUALIFICATION_REPORT.md` |
| P7-A2-P/R Charité planning | fMRIPrep 23.0.1 registry size **3,680,911,050 B** (not downloaded); FAQ ~8 GB RAM, ~1–2 h wall per subject at 4–16 CPUs (~8–16 CPU-h/subject), no-surface/no-recon-all caveat; TemplateFlow ~1–3 GB estimated; revised proposed caps: payload ≤8 GB, source/container ≤15 GB, peak storage ≤100 GB, CPU ≤300 CPU-h, RAM ≤30 GB, GPU 0, checkpoints 0 (NOT AUTHORIZED) | `pilot/transfer/p7/p7a2p/P7A2P_RESOURCE_AND_ACQUISITION_PLAN.md`; `pilot/transfer/p7/p7a2r/P7A2R_SUPPORT_AND_RESOURCE_ARITHMETIC.md` |
| P7-R0/P7-A0 metadata search | Metadata scratch ~218 MiB / ~46 MB P7-A0 private; public metadata downloads <2 MB P7-A2-R, <500 MB caps respected; no payload | `P7R0_VERIFICATION_RECEIPT.json`, `P7A0_RESOURCE_PLAN.md` |
| Storage/quota snapshot (ICME-R0 read-only, 2026-12-21) | Home 53.7G/186.3G soft/232.8G hard, 304,723 files; group volume 24.3T/25.5T quota/25.9T limit (shared ~95%, tight); PanFS 4.0/5.8 PiB used, 1.8 PiB free | `ASSET_INVENTORY.md` |
| ICME-R0 current task caps/use | CPU cap ≤8 core-h (use measured for verifier plus exploration; conservative <1 core-h); RAM ≤32 GB; new storage ≤2 GB (actual new public artifacts <1 MB); public downloads ≤250 MB (0 planned); GPU 0; payload 0; checkpoints 0; fitting/scoring 0 | This stage |

## 2. Per-candidate additional acquisition, storage, CPU/GPU and runtime estimates

### 2.1 NeuroBOLT reference

| Item | Estimate / status |
|---|---|
| Additional acquisition | **0** (existing verified training-role caches only; development CLOSED; former locked-test EXPOSED/unavailable; no new payload) |
| Peak storage | Existing project `.work/runs` ~72 GB across all historical stages + `.work/env` ~13 GB; ICME-R0 adds <1 MB; no new external dataset storage |
| CPU | Historical measured anchors above; no new run planned/authorized |
| GPU | Historical measured anchors above; no new run planned/authorized |
| Runtime | No new run in ICME-R0; audit/verification CPU-only minutes |
| Blockers | Same-cohort only; no external generalization; sealed/exposed partitions unavailable |

### 2.2 Charité EBRAINS 50 (priority metadata candidate; access pending)

| Item | Planning estimate | Basis / caveat |
|---|---|---|
| Additional acquisition | Selective 3-pilot resting subset **~3.2–3.9 GB** (cap proposed ≤8 GB decimal) **only if EBRAINS supports selective per-subject download**; if only full package is offered, **~50–65 GB** resting subset (~40–65 GB depending exclusions; P7-A2-P per-participant ~1.0–1.3 GB ×50; P7-R0 earlier ~40–50 GB) and exceeds selective cap → STOP for new authorization. Includes raw EEG (~0.85 GB/participant at 5 kHz 64 ch 22 min), BOLD ~0.17 GB, T1w ~0.02 GB, fieldmaps ~0.005–0.025 GB, sidecars. | Public metadata inference; exact manifest unavailable until Gate 0. DUA/CC BY-SA/legal review pending; account/application not submitted. |
| Peak storage | 3-pilot conservative envelope **≤100 GB decimal** (fMRIPrep SIF/container + TemplateFlow 1–3 GB + 3.2–3.9 GB raw + staging/cleaned arrays ~0.2 GB + fMRIPrep outputs/workdirs several GB/subject + logs). Full 50-participant raw+processed outputs planning **~150–250 GB** (plus model caches/matrix artifacts ~20 GB if later authorized). | P7-A2-P revised proposal; actual image uncompressed/workdir size not measured. |
| CPU | 3-pilot proposed cap **≤300 CPU-h** including container conversion/TemplateFlow/failed attempts/verification. Typical fMRIPrep no-surface ~8–16 CPU-h/subject → 24–48 CPU-h for 3 pilots; EEG processing ~0.1–1 CPU-h; qualification/verification margin. Full 50 participants fMRIPrep ~**400–800 CPU-h**; EEG preprocessing ~2–4 CPU-h; later feature extraction ~0.8–1.5 CPU-h linear from 15-scan 0.355 CPU-h anchor; matrix/replay planning ~30–100 CPU-h depending design. | Official FAQ estimate; synthetic/real qualification only after authorization. |
| GPU | **0** for payload/fMRIPrep/technical qualification. If later model extraction authorized: ~0.6–1 GPU-h linear for 50 scans from measured 0.189 GPU-h/15 scans, plus random-control extraction ~1–2 GPU-h; 0 neural training/checkpoints. | Historical extraction anchor; not authorized. |
| Runtime | fMRIPrep ~1–2 h wall/subject at 4–16 CPUs (no-surface), so 3 pilots ~3–6 h sequential at 4 CPUs (plus container pull/conversion/BIDS validation); full 50 at 4 CPUs ~50–100 h sequential, or ~25–50 h wall with two parallel 4-CPU instances within ≤8 cores (subject to license/RAM). EEG preprocessing minutes/run; feature extraction minutes–tens of minutes. EBRAINS access/DUA approval timing unknown/blocking. | FAQ runtime guidance; container not downloaded; FreeSurfer license absent. |
| Key blockers | EBRAINS restricted access/DUA/request; CC BY-SA/legal; selective download unresolved; FreeSurfer license absent; fMRIPrep container/TemplateFlow absent; SDC/slice-timing/dummy metadata unresolved; formal exposure confirmation; combined AAS+BCG fixed-projector defect unresolved; proposed caps need explicit approval. | `P7A2P_ACCESS_INDEPENDENCE_AUDIT.md`, `P7A2R_SCIENTIFIC_DECISION.md` |

### 2.3 MULTI-CLARID ds005795 (first direct-open external priority; preprocessed-EEG track)

| Item | Planning estimate | Basis / caveat |
|---|---|---|
| Additional acquisition | OpenNeuro declared total snapshot **6,887,944,978 B (~6.9 GB)**; selective rest-only subset TBD from payload manifest (≤6.9 GB). Direct CC0 download; no DUA/application. | Public OpenNeuro snapshot metadata; no payload acquired. |
| Peak storage | 3-pilot selective planning **~20–35 GB** (raw/rest subset + resampled/cached features + container/TemplateFlow + fMRIPrep work/outputs); full 34 planning **~90–200 GB** incl fMRIPrep outputs/workdirs (~2–5 GB/subject ×34 = ~68–170 GB) + container ~4–10 GB + payload ≤6.9 GB + feature/matrix artifacts ~1–5 GB. If a lighter predeclared non-fMRIPrep fMRI pipeline is qualified, storage could be lower but requires source-driven protocol and qualification. | Per-subject BOLD/EEG sizes from snapshot average (~0.2 GB/subject) + fMRIPrep FAQ output estimates; not measured. |
| CPU | 3-pilot technical qualification: fMRIPrep ~24–48 CPU-h + distributed-EEG 500→200 Hz resampling/epoch/QC ~1–3 CPU-h + feature extraction ~0.1–0.5 CPU-h. Full 34: fMRIPrep ~272–544 CPU-h + EEG/feature ~2–5 CPU-h + later P6-style matrix/replay ~30–60 CPU-h (extrapolated from P6-B1 7.36+8.0 core-h at 12 participants, external design differences uncertain). | fMRIPrep FAQ + P6 measured anchors; estimates only. |
| GPU | **0** for technical qualification. Later F1 CBraMod/F2 LaBraM extraction ~0.4–1 GPU-h linear for 34 scans from 0.189 GPU-h/15 scans; architecture-matched random controls (5 seeds) ~1–2 GPU-h if pretraining attribution targeted; 0 neural training/checkpoints. | P6-B1/P6-C measured anchors; not authorized. |
| Runtime | 34-subject fMRIPrep ~1–2 h/subject at 4 CPUs → ~34–68 h sequential (or ~17–34 h wall with 2×4-CPU parallel jobs within 8 cores); 3-pilot ~3–6 h wall; EEG conversion/feature extraction minutes–hours; container download not performed. | FAQ runtime; no container/SIF present. |
| Key blockers | Preprocessed-EEG track deviation (author AAS/BCG/CWL correction cannot be re-run; raw only on request); BOLD/trigger parity, reference/units, residual artifact/QC unverified; S=501 and B1440/N3 impossible (max 292 preprocessed /228 AAS); reduced-support/budget protocol amendment required; fMRIPrep/FreeSurfer license/container absent; exposure/pretraining formal audit; matched discovery bridge/sensitivity if pipeline changes; see `MULTICLARID_TECHNICAL_PREREQUISITES.md`. | Metadata only; real-data eligibility UNVERIFIED. |

### 2.4 ds003768 (raw; 3 pilots TECHNICAL_NO_GO; remediation only under separate authorization)

| Item | Planning estimate | Basis / caveat |
|---|---|---|
| Additional acquisition | Existing pilot 3 participants 836,738,141 B already present/exposed. Remaining 30 selective rest subset ~**8–18 GB** (≈0.28 GB/participant for one rest run+T1w/BOLD/fieldmap from pilot; P7-A0 minimal rest allowlist 436 objects/18,292,039,434 B ≈18.3 GB for full rest set; full snapshot 92.9 GB; sourcedata 313 GB excluded). | P7-A1a/P7-A0 metadata; payload not acquired for remaining 30. |
| Peak storage | 3-pilot remediation ~**3–10 GB**; full remaining 30 payload ~8–18 GB + fMRIPrep outputs/work ~60–180 GB + caches/matrix ~20–40 GB → conservative peak **~100–200 GB** if fMRIPrep used; lighter custom pipeline could lower but requires protocol/qualification. | Based on fMRIPrep FAQ + P7-A1a measured 1.34 GB for 3-pilot incl env/raw/results. |
| CPU | Measured anchor: P7-A1a 3 runs preprocessing 338 CPU-s (~0.094 CPU-h) total, max RSS ~5.1 GB, conservative 1.20 CPU-h incl env/attempts. Planning: 3-pilot remediation fMRIPrep ~24–48 CPU-h + EEG/QC ~0.2–1 CPU-h; full 30 fMRIPrep ~240–480 CPU-h + EEG ~1–2 CPU-h + feature/matrix/replay ~30–60 CPU-h. | P7-A1a measured + FAQ; estimates only. |
| GPU | **0** for technical qualification; later F1/F2 extraction ~0.4 GPU-h linear for 30 scans + random controls ~1–2 GPU-h; 0 neural training. | P6 anchors. |
| Runtime | EEG preprocessing 3 runs ~5–6 min wall measured; fMRIPrep ~1–2 h/subject → 3 pilots ~3–6 h wall, 30 subjects ~30–60 h sequential at 4 CPUs (~15–30 h wall with 2 parallel 4-CPU jobs within 8 cores); requires BCG/preprocessing repair first. | FAQ + measured; not authorized. |
| Key blockers | P7-A1a `TECHNICAL_NO_GO` hard failures (BCG ratio 0.509–0.648 >0.30; pilot_B flatline; contiguous support 115/0/238 <240); 3 pilots exposed; remaining 30 unverified; AAS `(32,32)` max 214 (B1440 N6/B720 N3 now fail); no 501 support; fieldmap SDC unusable (magnitude only); dummy/trigger provenance; no fMRIPrep/FreeSurfer/license; remediation protocol not authorized. | `P7A1A_SCIENTIFIC_DECISION.md`, `P7R0_DATASET_MATRIX.csv`. |

### 2.5 ATR CWL 39 (backup; application/noncommercial gate)

| Item | Planning estimate | Basis / caveat |
|---|---|---|
| Additional acquisition | Repository sizes not public without access; planning resting subset **tens of GB (estimate 20–40 GB)**; 3-pilot selective subset ~**2–3 GB** (inferred from 5 kHz EEG 64 ch ~0.4–0.5 GB/run + BOLD/T1w/fieldmap ~0.3–0.5 GB/participant); full 43.6 h total recordings could be much larger (>50–100 GB) if all tasks/scanners; exact manifest required after registration. | Public metadata/paper acquisition specs; not measured; registration/application required. |
| Peak storage | 3-pilot ~**30–60 GB** incl container/TemplateFlow/fMRIPrep work; full resting subset ~**100–250 GB** + feature/matrix artifacts ~10–40 GB; exact subset/fieldmap storage TBD. | fMRIPrep FAQ/container estimates. |
| CPU | 3-pilot fMRIPrep ~24–48 CPU-h + raw EEG AAS/CWL preprocessing ~1–3 CPU-h; full 39 fMRIPrep ~312–624 CPU-h + EEG ~1.5–3 CPU-h + feature extraction ~1 CPU-h + matrix/replay ~30–80 CPU-h. | FAQ + scaling from P7-A1a/P6 anchors; estimates only. |
| GPU | **0** for technical qualification; later ~0.5–3 GPU-h for F1/F2 extraction/random controls depending arms; 0 neural training. | P6 anchors; not authorized. |
| Runtime | fMRIPrep ~1–2 h/subject at 4 CPUs → 3 pilots ~3–6 h wall; 39 subjects ~39–78 h sequential at 4 CPUs (~20–39 h wall with 2 parallel jobs within ≤8 cores); raw EEG preprocessing script execution/qualification hours; application/access timing unknown. | FAQ + metadata; not authorized. |
| Key blockers | Registration/email application + privacy statement + noncommercial terms (article CC BY-NC-ND 4.0; data noncommercial); exact repository size and number with Prisma resting run unverified (≥20 eligibility not established); Prisma/Verio split; raw EEG requires own AAS/BCG (CWL scripts only after registration); no fMRIPrep/DiMo-64 derivatives; FreeSurfer license/container absent; TR 0.8 exact obs-count but duration-matched fails; Verio AAS support max 151; exposure/pretraining audit required. | `P7R0_DATASET_MATRIX.csv`. |

### 2.6 Excluded candidates (no new resource commitment)

| Dataset | Additional acquisition | Peak storage | CPU / GPU / runtime | Status |
|---|---|---|---|---|
| NATVIEW | 0 (already acquired 4,808,204,848 B; do not rerun) | existing ~4.6 GB | 0 new | EXCLUDED (P4-B1/P4-R) |
| ds006040 | none authorized; P4-S0 Q1 proposal 224 objects / 16,190,249,905 B (≤40 GB peak; ≤4 CPU-h; zero GPU) NOT AUTHORIZED | no ICME storage; separate ACM MM private location not inspected | 0 (excluded) | NO-GO / restricted 16/28 exposed, 12 sealed |

## 3. Important resource caveats

1. **Capacity for multiple datasets is not additive without risk:** group storage is ~95% of quota (~1.2 TiB headroom at snapshot) and shared; each future payload/preprocessing stage must declare explicit transfer/peak-storage caps and monitor `accre_storage`/`df`. The ≤2 GB new storage cap for ICME-R0 applies to this audit only; future stages require separate authorization.
2. **fMRIPrep/FreeSurfer/license cost dominates raw-EEG candidates:** fMRIPrep container/SIF (~3.68 GB registry size, uncompressed/workdir larger), TemplateFlow (~1–3 GB), FreeSurfer license (ABSENT), and 8–16 CPU-h/subject are not yet available; a lighter source-driven fMRI pipeline is not qualified and cannot be assumed.
3. **GPU estimates are planning extrapolations** from measured P6-B1/P6-C extraction anchors; they exclude neural training (prohibited) and depend on whether F3/F4 or M1/M2 or random controls are included. No GPU work is authorized by ICME-R0.
4. **Runtime estimates assume no failures/retries**; historical P5/P6/P6-C/P6-D-A ledgers show failed attempts/verifications must be counted conservatively (typically +10–30%). Any future caps should include failure/verification margin.
5. **No acquisition/model execution authorized by ICME-R0;** these estimates do not authorize payload transfer, container download, preprocessing, feature extraction, model fitting/scoring or GPU jobs. STOP after ICME-R0.
