# PB-B1 — OpenPack Acquisition, Integrity & Procedural Predictive Opportunity Qualification

- **Stage:** PB-B1 (**STOP after PB-B1**)
- **Direction A:** `ARCHIVED_PAUSED` (unchanged)
- **Direction B Verdict:** **`QUALIFIED_WITH_SHORTCUT_CONTROLS`** (genuine procedural uncertainty beyond canonical order & semantic history; elapsed-time shortcut confirmed and must be controlled)
- **Freeze commit (before annotation access):** `85b4a021c23c0316d56f04c8aed69fb64e5ef660` (`CMJ_PBB1_ROLE_MANIFEST_FROZEN.json` SHA-256: `a4ace3b4e650d0d9329f3ddc54dc2bc6c0da20d7f8837d37adb8ada05c31d49d`)
- **Independent verification:** **`15/15 PASSED`** (`zero_production_imports: true`)

## 1. Official Source Correction (PB-B0 Erratum)
Pinned `openpack-dataset@0485a97c508c74018320dfc3eb90a1b6bc2d7d54` `docs/data-collection/sessions.md` and `subjects.md` verified ([`CMJ_PBB1_PBB0_SOURCE_CORRECTION_V1.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb1/CMJ_PBB1_PBB0_SOURCE_CORRECTION_V1.json)):
- **104 documented sessions:** `S1=54, S2=20, S3=20, S4=10` (`U01* = S1`, `U0104` has `4` sessions; `U0201 = [S2,S3,S3,S4,S2]`; `U0202–U0210 = [S2,S2,S3,S3,S4]`).
- **5 alias pairs / 16 distinct workers:** `U0103=U0210, U0105=U0202, U0107=U0205, U0108=U0203, U0110=U0204`.
- **19 known recording errors** preserved verbatim (including `U0104 S0200/S0400` swapped `atr03/atr04`, `U0109 S0100` boxes 17–20 missing `kinect/atr`, `U0209 S0400/S0500` `atr03` wrong direction, and the official `U0107 S0400` `atr03` vs `ATR01` text inconsistency).

## 2. Acquisition & Integrity (`104/104`, `0` discrepancies)
Official Zenodo record `10.5281/zenodo.8145223` (`v1.0.0`, `cc-by-nc-sa-4.0`, non-RGB only): **22/22 ZIP files**, `6,100,342,091 B` (`5.681 GiB` / `6.0 GiB` cap), all MD5-verified and safely extracted into per-user directories (`U0101–U0210` + `preprocessed-IMU-with-operation-labels/`).
- **Important archive-layout catch:** Individual subject ZIPs lack a top-level `<USER>/` prefix; extracting into a shared directory caused overwrites and was immediately caught and re-extracted cleanly per user from verified ZIPs.
- **Coverage (`CMJ_PBB1_INTEGRITY_RECEIPT.json`):** `operations-1hz` `104/104`, `operations` `104/104`, `actions-1hz` `104/104`, `kinect/2d-kpt` `104/104`, `all_4_atr` `104/104`, `order-sheet` `104/104`, `kinect/3d-kpt` `94/104`.
- **4 previously ZIP-only IDs (`U0107`, `U0108`, `U0111`, `U0201`):** all 4 present with `5` sessions each (`op1hz/kpt2d/all_4_atr` all `5/5`; `kpt3d` `3/5` for `U0107`, `5/5` others).
- **ATR sampling frequency (`416` streams):** `30.30–33.33 Hz` (mean `32.485 Hz`).
- **Sealed & unlabeled workers:** integrity/schema/timestamp checks **only** (`sealed_semantic_annotations_read: false`, `unlabeled_semantic_annotations_read: false`).

## 3. Procedural Predictive Opportunity Qualification (Dev Annotations Only)
Accessed **only** `S1` labeled visual source (`U0101, U0102, U0104`) and exposed `U02` qualification (`U0206, U0208, U0209`). Results: [`CMJ_PBB1_PROCEDURAL_QUAL_RESULTS.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb1/CMJ_PBB1_PROCEDURAL_QUAL_RESULTS.json).
- **Transitions:** `5,006` within-box, `535` cross-box (`5,541` total); Null/Exclude preserved separately (`8100: 132s`, `8200: 66s`).
- **Scenario divergence (within-box):**
  - `S1` (`n=2,406`): `98.46%` canonical, `0.75%` repeat, `0.37%` skip, `0.46%` backward
  - `S2` (`n=1,053`): `85.47%` canonical, `9.97%` skip, `4.56%` backward
  - `S3` (`n=1,034`): `81.53%` canonical, `11.41%` skip, `7.06%` backward
  - `S4` (`n=513`): `79.14%` canonical, `13.26%` skip, `7.80%` backward
- **Top recurring procedural branches:**
  - `op 700` (Scan Label): `H=0.999 bits` (`800: 78.6%`, `1000: 16.1%`, `700: 2.7%`; 6 successors)
  - `op 800` (Attach Shipping Label): `H=0.957 bits` (`900: 66.2%`, `1000: 33.4%`; 4 successors)
  - `op 1000` (Fill out Order): `H=1.005 bits` (`800: 78.1%`, `900: 15.5%`, `700: 4.9%`; 4 successors)
- **Empirical conditional entropy (monotonic):** `H(cur)=0.3501`, `H(cur,h1)=0.2876`, `H(cur,h2)=0.2784`, `H(cur,h3)=0.2761`, `H(cur,elapsed)=0.3166`, `H(cur,h1,elapsed)=0.2635` bits.
- **Out-of-worker & cross-scenario predictive loss (smoothing `α=0.5`):**

| Eval setting | `canonical` LL | `marginal` LL | `cur_op` LL (top-1) | `cur_op_h1` LL (top-1) | `cur_op_elapsed` LL | `cur_op_h1_elapsed` LL |
|---|---:|---:|---:|---:|---:|---:|
| Within `S1_SRC` LOWO (`n=2,406`) | `1.4032` | `2.2002` | `0.1054` (`98.5%`) | `0.1040` (`98.4%`) | `0.1862` | `0.1949` |
| Within `U02_QUAL` LOWO (`n=2,600`) | `1.5769` | `2.2025` | `0.5554` (`86.5%`) | `0.5353` (`83.5%`) | `0.5848` | `0.5821` |
| **`S1 → U02` all (`n=2,600`)** | `1.5769` | `2.2169` | **`0.8881`** (`82.7%`) | `0.9115` (`83.0%`) | **`0.8127`** | `0.8207` |
| `S1 → S2` (`n=1,053`) | `1.5459` | `2.1973` | `0.7697` | `0.7918` | `0.7031` | `0.7248` |
| `S1 → S3` (`n=1,034`) | `1.5892` | `2.2319` | `0.9248` | `0.9502` | `0.8526` | `0.8549` |
| `S1 → S4` (`n=513`) | `1.6154` | `2.2268` | `1.0571` | `1.0792` | `0.9575` | `0.9487` |

- **Key scientific takeaway:** Semantic history (`h1–h3`) does **not** improve `S1 → U02` log loss (`0.9041–0.9115` vs `cur_op 0.8881`, `12.4%` unseen successors). **Elapsed time** *does* reduce cross-scenario log loss (`0.8881 → 0.8127`), proving it is a genuine shortcut that any future sensor-based model **must** control against.
- **History-matched shuffle & causal anticipation windows:**
  - `99.34%` of within-box transitions reside in `(scenario, cur_op, h1)` contexts with `>=2` instances (`98.56%` `>=5`; `55/95` contexts across `>=2` workers).
  - Non-boundary-crossing causal anticipation support: `1 s: 4,984/5,006 (99.6%)`, `3 s: 4,658/5,006 (93.0%)`, `5 s: 3,934/5,006 (78.6%)`.
- **Exposed workers:** `U0206, U0208, U0209` are now permanently marked `EXPOSED` and excluded from future untouched evaluation. All 5 dual-cohort workers (`U0103/U0210, U0105/U0202, U0107/U0205, U0108/U0203, U0110/U0204`) and independent workers (`U0201, U0207`) remain **strictly sealed**.

## 4. Resources
- Downloads: `5.681 GiB` / `6.0 GiB` cap (`cc-by-nc-sa-4.0`, non-RGB only)
- Private storage (`pbb1/`): `22.389 GiB` (`24,040,078,630 B`) / `25.0 GiB` cap
- CPU: `~0.05` / `10.0` core-hours; GPU: `0.0`; installs: `0`; RGB/depth/LiDAR: `false`

**STOP after PB-B1.**
