# PB-B0 — Direction A Archival Closeout & Direction B Feasibility Report

- **Stage:** PB-B0 (**STOP after PB-B0**)
- **Base HEAD:** `f4605c2f45bc2ba674d1a1f644ccf153cbe0a1a3`
- **Audit Spec:** [`PB_B0_AUDIT_SPEC.md`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/PB_B0_AUDIT_SPEC.md)
- **Direction A Status:** **`ARCHIVED_PAUSED`** (vanilla barycentric method marked `PAUSED`; no further refinement or scoring)
- **Direction B Status:** **`FEASIBLE_WITH_DOCUMENTED_GAPS`** (primary benchmark: OpenPack v1.0.0 non-RGB)

## 1. Direction A Archival Closeout & Manifest Digest Erratum

All PB-R1A–PB-R2D-R2 results, failed receipts, and the **3 unresolved `3m_uniform` projection gaps** (`rot=5 nat 1.70e-6`, `rot=6 nat 6.32e-6`, `rot=16 pca16 1.50e-6`) are preserved unchanged.

- **Manifest Digest Erratum ([`CMJ_PBB0_R2DR2_MANIFEST_DIGEST_ERRATUM.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb0/CMJ_PBB0_R2DR2_MANIFEST_DIGEST_ERRATUM.json)):**
  - Root cause: `pbr2dr2_r2c_indep_verify.py` hashed JSON `{p: [int(i)...]}` instead of `pbr1a_common._rows_digest`'s binary format (`slot.to_bytes(8, "little", signed=False) + np.asarray(rows, dtype=np.int64).tobytes()`).
  - Independent verification (zero production imports): **`68/68` exact matches** on seed 42 (**`340/340`** across all 5 seeds × 17 rotations × 4 conditions), **`0` mismatches**.
- **Full inventory:** [`CMJ_PBB0_DIRECTION_A_ARCHIVE_INVENTORY.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb0/CMJ_PBB0_DIRECTION_A_ARCHIVE_INVENTORY.json) documents established findings, prior-art dependencies (`arXiv:2009.00606`, `arXiv:2302.09526`, `arXiv:1808.02681`), limitations, reusable infrastructure, and retired scientific assumptions.

## 2. Direction B Feasibility Matrix

Full machine-readable audit: [`CMJ_PBB0_DIRECTION_B_FEASIBILITY.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb0/CMJ_PBB0_DIRECTION_B_FEASIBILITY.json)

| Dataset | Procedural Structure | Disjoint Visual-Source / IMU / Anchor / Eval | Key Modality & License Status | Verdict |
|---|---|---|---|---|
| **OpenPack v1.0.0** (`0485a97`) | 10 work ops (`100–1000`) + Null/Exclude (`8100–8106`); 20,129 op & 52,529 action instances; scenarios S1 (sequential) → S2–S4 (order change, irregular, rush) | **YES**, only after grouping **5 alias pairs** (`U0103↔U0210`, `U0105↔U0202`, `U0107↔U0205`, `U0108↔U0203`, `U0110↔U0204`) → **16 distinct people** (`6` S1-only, `5` both, `5` S2–S4-only). Official Challenge 2022 split is **NOT** person-disjoint. | Non-RGB Zenodo (`5.13 GiB` zip / `13.53 GiB` extracted, CC BY-NC-SA 4.0): 4× ATR IMU 30 Hz + 2D/3D Kinect kpt 15 Hz + IoT/annotations. RGB is Google Drive academic-only, size `UNVERIFIED`. | **PRIMARY — FEASIBLE** |
| **MM-Fit** (`e4b6b7e`) | Set-level exercise intervals + rep counts; no multi-step exception workflow | `unseen_test` `[2,3,4,9]` disjoint from train+val; standard split overlaps | S3 zip license `UNVERIFIED`; Zenodo video CC-BY-4.0 (`39.11 GB`); legacy Py3.6/PT1.6 env | **SECONDARY / LIMITED** |
| **WEAR** (`65cb6c4`) | Isolated exercise bouts (frame-level recognition) | Already used in Direction A (`sbj_1..17`) | Development cache local; lacks procedural workflow semantics | **NO (keep archived)** |

### Key OpenPack Audit Findings (Pinned `0485a97`)
- **Zenodo index completeness (`release/v1.0.0/file_index/zenodo.csv`):** All `22` zip archives are listed (`21` subject zips + `preprocessed-IMU-with-operation-labels.zip`). Only **`17` subject IDs** have unpacked file listings (`84` sessions: `U0104` has `4`, other `16` have `5`); **`U0107`, `U0108`, `U0111`, `U0201` are zip-only** in the index and must be audited upon authorized download.
- **Modality completeness (among 84 listed sessions):** `operations-1hz` `84/84`, `actions-1hz` `84/84`, `outliers` `84/84`, `atr01..04` `84/84`, `kinect/2d-kpt` `84/84`, `kinect/3d-kpt` `76/84`, `e401/acc` `83/84`, `system/ht` & `printer` `84/84`.
- **Required shortcut controls:** Strip/forbid IoT logs (`system/ht`, `system/printer`, `system/order-sheet`), box/session IDs, subject metadata, and future box boundaries; evaluate **S1** and **S2–S4** separately; benchmark task progress against linear-time baseline and next-operation prediction on transitions against Markov/canonical-order baseline.

## 3. Blockers & MVP Readiness
1. **Unverified session→scenario mapping:** `docs/data-collection/scenarios.md` returned HTTP 404 at pinned commit `0485a97`; exact `S0100–S0500 → S1–S4` mapping must be verified before freezing cross-scenario splits.
2. **4 zip-only IDs in `zenodo.csv`:** Verify `U0107`, `U0108`, `U0111`, `U0201` contents after authorized download.
3. **Authorization / storage:** Zero local OpenPack caches or packages installed; MVP requires downloading OpenPack v1.0.0 non-RGB Zenodo archives (`5.13 GiB` zip / `13.53 GiB` extracted / `18.66 GiB` combined, CC BY-NC-SA 4.0). Do not download RGB initially.
4. **Compute estimate:** `~2–5` CPU core-hours for preprocessing & simple baselines; `~1–2` GPU-hours for 1-fold MVP deep sequence/keypoint-teacher run (`~10–40` GPU-hours full grid).
5. **PB-B0 resource usage:** `<0.01` CPU core-hours (well under `3` core-h cap), `0` GPU, `0` private payload bytes (`<= 512 MiB`), public additions `<100 KB` (`<= 3 MB`), `0` dataset downloads/installs.

**STOP after PB-B0.**
