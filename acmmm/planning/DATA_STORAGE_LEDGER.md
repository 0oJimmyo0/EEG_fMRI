# ACM MM 2027 — Data & Artifact Storage Ledger (Public-Safe)

**Last updated:** 2026-12-15  
**Scope:** Public-safe inventory of ACM MM datasets, spatial assets, checkpoints, derived feature caches, and stage-private environments. Participant-level filenames, private storage paths, and participant IDs are kept in private receipts outside Git.

---

## 1. Storage Quota & Aggregate Measurement (2026-12-16, post-MM-5C)

- **Shared cluster filesystem:** `/panfs/accrepfs.vampire/` — Size `5.8P`, Used `4.0P` (`69%`), Avail `1.9P` (`df -h`).
- **ACCRE group & user quota (`accre_storage`, 2026-12-15 18:43:06):**
  - **Group `/data/neurogroup`:** `24.0 TiB` used / `25.5 TiB` quota (`25.9 TiB` limit) — **`~1.5 TiB` remaining across the lab**.
  - **User Home:** `44.2 GiB` used / `186.3 GiB` quota (`232.8 GiB` limit; `235,727` / `3,000,000` files).
  - **User Nobackup:** `32.0 KiB` used / `186.3 GiB` quota (`232.8 GiB` limit).
- **MM-5B ATR `atr-EfP-2025` pilot (DEFERRED / ACCESS BLOCKED, 0 B acquired):** Substituted with `ds006040` v1.0.2 in MM-5B-O/5C.
- **Measured ACM MM storage footprint:**
  - **NATVIEW/MM-2F/2G/3A store** (outside Git worktree): `1,919,669,751` apparent bytes (`du -sb`); `3.0 GiB` allocated (`du -sh`).
  - **MM-4A/4B/4C `ds002725` store** (outside Git worktree): `6,335,635,724` apparent bytes (`6.0 GiB` apparent); `7.4 GiB` allocated (`raw=1.3 GiB`, `derived=6.0 GiB`, `work=172 MiB`).
  - **MM-5B-O / MM-5C `ds006040` store** (outside Git worktree): `29,924,864,309` apparent bytes (`du -sb`); `35 GiB` allocated (`du -sh`: `+14,638,309,536` B MM-5C transfer, `546,511,931` B `mm5c_gpu_native_tokens_private.npz`; `+26 GiB` over MM-5B-O `9.0 GiB`, within `+40 GB` cap).
  - **Synthetic evaluation-validity stores (EV-1S, EV-2, Tranche 1, Step 4, Step 4B; outside Git worktree, `0` participant data):** `~50 MiB` allocated (`1.9 MiB` EV-1S + `19 MiB` EV-2 + `29 MiB` `ev-mm-synthetic` covering Tranche 1 `20 MiB`, Step 4 `5.6 MiB`, Step 4B `3.4 MiB`).
  - **ACM MM Git worktree** (`.work/acmmm-mm11`): `~3.5 MB` apparent; `~19 MiB` allocated.
  - **Private metadata/receipt store** (`.work/acmmm-mm2r-private`): `36,405` apparent bytes; `296 KiB` allocated.
  - **CBraMod checkpoint store** (`.work/weights/cbramod`): `19,775,842` apparent bytes; `24 MiB` allocated.
  - **Combined ACM MM total:** `~38.20 GB` apparent (`~45.44 GiB` allocated), within the `150 GB` full-project provisional target.

---

## 2. Artifact Family Ledger

| Artifact family | Source & release revision | Scientific purpose | Approved scope | Counts (no IDs) | Expected / actual transfer bytes | Archive / extracted / temp / cache size | Actual allocated (`du -sh`) & apparent (`du -sb`) | Checksum / identity | Storage class | Retention policy & reuse status | Acq / verified date |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **NATVIEW MM-2A.2 recording** | NKI/FCP-INDI NITRC/AWS S3 (`nat_view`); CC BY 4.0 | Technical-development EEG–fMRI pipeline & timing/spatial QA | MM-2A.2 (expired); reused in MM-2D/2B/2F/2G/2T/3A | 1 dev participant, 1 Inscapes run (17 files) | `129,120,194` B / `129,120,194` B | Uncompressed/gzipped NIfTI & EEGLAB `.set` stored directly (no tarball overhead) | Included in primary private store (`~155 MB` processed + `376 KB` raw) | 17/17 local SHA-256 verified in private receipt | Private persistent store (outside Git) | **Retain**; immutable source data; **Reused** as DEV-0 in MM-3A | Acq 2026-12-14 / Ver 2026-12-15 |
| **MM-2F Spatial Assets (A1–A9)** | TemplateFlow / Schaefer / Tian / NATVIEW CCS pinned manifest (`MM_2F_spatial_assets.json`) | 3mm-to-2mm spatial alignment & 450-ROI extraction | MM-2F (expired); reused in MM-2G/3A | 9 public atlas/template files | `242,634,642` B / `242,634,642` B | No archive expansion; plus `~1.3 GB` MM-2F work/venvs/intermediate overlays | `290 MB` (`mm2f-spatial-assets`) + `1.3 GB` (`mm2f-work` incl. venvs) | 9/9 SHA-256 verified in `MM_2F_spatial_assets.json` & private receipt | Private persistent store (outside Git) | **Retain**; **Reused** in MM-2G & MM-3A | Acq 2026-12-14 / Ver 2026-12-15 |
| **CBraMod checkpoint** | `wjq-learning/CBraMod` (`b9e961003214326972c567eff390e75b0287e32a`) | Primary independent EEG foundation encoder | Pre-existing authorized checkpoint; reused in MM-2B/3A | 1 checkpoint (`pretrained_weights.pth`) | `0` B new transfer (pre-existing) | `19,775,842` B file; no temp | `24 MB` allocated / `19,775,842` B apparent | SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` | Shared project weights dir (outside Git) | **Retain**; read-only reuse; **Reused** in MM-3A | Ver 2026-12-14 / 2026-12-15 |
| **SwiFT checkpoint & pinned wheels** | `Transconnectome/SwiFT` (`0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`); PyPI `monai==1.2.0`, `einops==0.6.1` | Primary independent fMRI foundation encoder | MM-2G (expired); reused in MM-3A | 1 checkpoint + 2 wheels | `54,309,305` B (`52,998,337` ckpt + `1,310,968` wheels) | `pydeps` / `official-deps` overlays + prepared inputs/outputs | `373 MB` allocated (`mm2g-swift`) | Git blob `b7a2ef4021d61e07e7874a8c0e783b79459d5ee3`; local SHA-256 `5922c84b...940cce3e` | Private persistent store (outside Git) | **Retain**; **Reused** in MM-3A | Acq 2026-12-14 / Ver 2026-12-15 |
| **MM-3A NATVIEW development cohort & derived caches** | NKI/FCP-INDI NITRC/AWS S3 (`nat_view`); manifest `b9a84567…58a68` | Multi-participant D0–D3 diagnostics (DEV-0..DEV-3) | MM-3A (expired; 34 reserved objects unacquired/sealed) | 3 new dev participants (51 dev objects; 34 reserved unacquired) | `382,041,187` B / `382,041,187` B | Raw/processed files + spatial/EEG feature caches (`302,469` B pooled features) + diagnostics JSON (`155,407` B) | `880 MB` allocated (`mm3a-development`) | 51/51 SHA-256 verified; 57 cache checks pass | Private persistent store (outside Git) | **Retain** raw & diagnostic caches; **Reuse** for MM-3B-N metadata audit | Acq 2026-12-15 / Ver 2026-12-15 |
| **MM-2T timing receipts & QA** | Derived from MM-2A.2 + `NATVIEW_EEGFMRI` | Timing provenance & C0/C5 contract verification | MM-2T (expired) | Metadata/receipts only | `0` B | `15 MB` | `15 MB` allocated | Bound to git commit & private SHA-256 receipts | Private persistent store (outside Git) | **Retain**; historical provenance | 2026-12-14 |
| **MM-4A `ds002725` v1.0.0 development subset & derived caches** | OpenNeuro `ds002725` v1.0.0 (`classicalMusic`); manifest `dd1809d9...95fac` | Gates 1–5 qualification, `fsl/6.0.7.20` MNI registration, 450-ROI & SwiFT/CBraMod caches, Diagnostics A–C | MM-4A (3 dev participants, 27 objects; 18 participants untouched) | 3 dev participants, 1 `classicalMusic` run each (27 objects) | `1,070,814,953` B / `1,070,814,953` B | Raw `1.3 GiB` (`1,070,814,953` B); derived `6.0 GiB` (`5,124,539,440` B, incl. 3× `1.65 GB` `swift_norm_crop96_f16.npy`, `180.9 MB` EEG/nuisance cache, `1.35 MB` GPU features); work `172 MiB` (`139,916,101` B after chunk cleanup) | `7.4 GiB` allocated / `6,335,298,495` B (`6.0 GiB`) apparent | 27/27 ETag/MD5 + SHA-256 verified; GPU & EEG caches SHA-256 receipted | Private persistent store (outside Git) | **Retain** raw + derived caches for zero-download MM-4B; `sub-*/bold_mni_2mm_chunk*` cleaned | Acq 2026-12-15 / Ver 2026-12-15 |
| **MM-5B-O `ds006040` v1.0.2 pilot subset & native token caches** | OpenNeuro `ds006040` v1.0.2 (`GRAD` & `IMGRAD`); manifest `f56646f2...4e213` | Tasks A–O qualification, `desc-anc0qrsrm` EEG & fMRIPrep MNI BOLD QA, `449`-ROI common support, native unpooled CBraMod & SwiFT tokens | MM-5B-O (2 dev participants, 8 paired runs, 92 objects; 26 participants untouched) | 2 dev participants, 4 runs each (92 objects) | `4,915,980,672` B / `4,915,980,672` B | Raw `5.8 GiB` (`4,915,980,672` B); derived `3.2 GiB` (incl. `146,280,745` B `mm5bo_gpu_native_tokens_private.npz`, SwiFT float16 inputs, CPU features); receipts `452K`; logs `200K` | `9.0 GiB` allocated / `7,643,705,188` B apparent | Manifest `f56646f2...4e213`; GPU tokens `cb9e057c...19eb`; 92/92 verified | Private persistent store (outside Git) | **Retain** for conditional MM-5C (`N=6–8` dev expansion) | Acq 2026-12-15 / Ver 2026-12-15 |
| **NC-0 behavioral targets & complementarity results** | Derived from existing `ds006040` `N=8` `GRADON` `_beh.tsv`, `.set` markers, and `mm5c_cpu_features_private.npz` | NC-0 Tasks B–C behavioral alignment and nested block-ridge complementarity evaluation | NC-0 (`0` new transfer, `<= 1 GB` storage) | `0` new objects (`8` existing dev subjects) | `0` B | `nc0_beh_targets_private.npz` (`24 KB`) + `nc0_results_private.json` (`109 KB`) | `133 KB` | Primal replay `max_abs_diff = 1.735e-17` | Private persistent store (`ds006040-mm5bo/derived/`) | **Retain**; read-only audit | 2026-12-16 |

---

## 3. Cleanup & Regeneration Notes

- **No automatic deletion performed.** All raw NATVIEW files, verified checkpoints, spatial assets, and MM-3A failure/diagnostic artifacts are preserved.
- **Potential future cleanup candidates (only with explicit approval):** `mm2f-work` intermediate overlay images/logs (`~1.3 GB` dominated by `venv`, `venv-ants`, `venv-nifti`) — note that `venv-nifti` is currently the active Python 3.11.4 test/verification environment (`97/97` tests pass) and must **not** be deleted.
