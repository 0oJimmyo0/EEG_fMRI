# B1A Benchmark Feasibility: Multi-Family Qualification Panel

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified B1A Start HEAD:** `f71792d4c15945aea1bb48150238cf63c884e189`
**Scope:** Public-metadata and prior-artifact feasibility assessment only. **No dataset or checkpoint downloads, no feature extraction, no training, no scoring/rescoring, no sealed-partition access.** New-dataset observations are metadata-level unless explicitly marked as existing private/read-only B0 evidence. `TIL-2` remains blocked.

---

## 1. Purpose and Hard Gates

The purpose of this feasibility audit is to determine which existing development resources and prospective datasets could support a future **multi-family problem-qualification protocol** for B1B, without assuming that any candidate dataset is approved, licensed, downloadable under current limits, or suitable merely because it is multimodal.

Before any future acquisition or execution, every dataset/family must pass all of these gates:

1. **Provider/version manifest frozen:** official source URL/repository, exact version/revision, file list/checksums, provided size, access method.
2. **Access and license basis verified:** terms compatible with the intended research use and public-safe artifact handling; institutional/cluster requirements satisfied; no redistribution of restricted data; no raw data/private manifests/IDs committed.
3. **Task and shift definition predeclared:** a genuine **natural domain shift** (target domain/condition not a random row split or overlapping window), plus a separate predeclared controlled modality-degradation plan. If the only split is a random/actor/group holdout, label it group generalization, not natural domain shift.
4. **Leakage-resistant grouping:** roles split by physical recording/source participant/actor/video/session/identity cluster; no duplicate or near-duplicate content or overlapping windows across roles; source/channel/YouTube/identity overlap audited; report group/sample counts. Target official train is sealed and not loaded.
5. **Modality/feature provenance:** modality definitions, preprocessing, feature extractor identity/revision/checkpoint hashes, dimensionality, units, timing/alignment known; unresolved provenance blocks quantitative qualification (as with historical MMSA).
6. **Strong-baseline feasibility:** frozen official features or a costed feature pipeline support source-selected unimodal (`unimodal_a`, `unimodal_b`), additive (`add_indep`, `add_joint`, `add_cap`), and interaction (`int_erm`) comparators under the same budget; official benchmark baseline fidelity gaps are resolved or explicitly labeled project protocol.
7. **Resource/compute feasibility and stop rules:** measured/estimated transfer, storage, CPU, GPU, and wall-clock costs fit an explicitly approved future cap; if the manifest exceeds the cap or licensing/leakage is unresolved, stop before transfer.

B1A cap is **≤500 MB additional storage and ≤500 MB source/literature transfer** with **0 GPU-hours**; none of the new datasets below was downloaded in B1A.

---

## 2. Existing Development Resources (Read-Only/Reworkable Assets)

### 2.1 HAC (existing private development resource)

| Field | Assessment |
|---|---|
| Task/modalities | Human/animal/cartoon action recognition; RGB + audio official protocol (optical flow also part of broader official data family but not used in B0 frozen TIL features). Existing frozen features include SlowFast-based RGB features and AVENet audio features. |
| Scale/domains | 3,357 clips; three rotating LODO domains: `human`/`animal`/`cartoon`; one measurement family, not three independent datasets. Existing `source_assess`/target group counts in B0: 376/494/434 source groups; target 276/158/218 groups across configs. |
| Access/status | Existing private read-only cache under `acmmm-data/til1h-hac/` and `til1h-results/`; historical acquisition/version receipt binds official payload/revision (B0 ledger: zips 10,778,069,648 B + extracted non-flow `HAC_Splits/` 6,010,044,053 B + derived features/receipts; combined historical roots ~18.67 GB apparent). No new B1A transfer. Reconfirm access/license terms from existing receipt before any public release/reuse. |
| Natural shift | Rotating domain holdout (`AC_TO_HUMAN`, `HC_TO_ANIMAL`, `HA_TO_CARTOON`); development-level only. |
| Controlled degradation | Feature-space planned; native temporal grids have no established cross-modal bin-level correspondence, so degradation must respect interface definitions and report timing limitations. |
| Leakage/grouping | B0 flagged approximate physical group independence (source-video/exact-video clusters; mixed-label animal groups; duplicate audio tracks); rotating LODO target domains; timing mismatch (`297/3357` clips exactly 24 fps; 95 end>duration; corrected timing differs in `3,053/3,357`). Must retain as explicit benchmark warnings, not quietly repair. |
| Official baseline status | Pinned `MMDG_Benchmark/Action recognition/train_ERM.py` executed in B0 via runtime shim, RGB+Audio, 3 configs × 20 epochs, seed 0; official combined target accuracy mean 0.656081, TIL-compatible target-test-only mean 0.629619, distinct from published multi-trial 68.93% context and distinct from frozen-feature TIL. Fidelity is documented but single-seed/shim/protocol-limited. |
| Feasibility verdict | **High feasibility for reuse as development anchor; low suitability as independent confirmation.** Retain as a development/sensitivity family, not an untouched replication family. Existing features/artifacts reduce cost; benchmark limitations must be foregrounded. |

### 2.2 HUST (existing private development resource)

| Field | Assessment |
|---|---|
| Task/modalities | Motor-state classification (6 classes) across four speed conditions (`5HZ`, `10HZ`, `20HZ`, `30HZ`); triaxial vibration/signal channels fused per official preprocessing into two feature branches in TIL. |
| Scale/domains | 24 raw TXT files, 234,422,288 B raw payload (~223.6 MiB); source roles are chronological blocks from the **same 18 physical recordings** (`[0,88)`, `[89,110)`, `[111,135)`), target has 6 groups (one recording per class/speed). One measurement family. |
| Access/status | Existing private read-only cache `acmmm-data/til1-hust/` + `til1-results/` / `til1v-results/`; no new B1A transfer/access. License/access terms in existing receipt; reconfirm before release. |
| Natural shift | Speed-condition shift across four LODO folds; historical target block `[136,160)` differed from source `[111,135)`, motivating B0 time-matched sensitivity `[111,135)` which changed mean total multimodality sign for `5HZ`. |
| Controlled degradation | Feature-space perturbations feasible; source roles share recordings and HUST has only 6 target groups, so reliability curves may have high group uncertainty. |
| Leakage/grouping | Source roles are not independent recordings; chronological blocks are adjacent segments of same 18 physical recordings; target groups limited to six; official benchmark random overlapping 800/200 `.mat` split not used in TIL. Must report as project protocol unless exact official recipe is separately executed/audited. |
| Official baseline status | **Partial/architecture-only**: B0 reused pinned official `ERM_Model.py::CNN` inside project loop for `HUST_LODO_30HZ` seed 0 (not exact `train_HUST_EMR.py` recipe/optimizer/random split); no archived HUST per-fold states/checkpoints; official exact fidelity remains unestablished. |
| Feasibility verdict | **High reuse for development/sensitivity; not eligible as independent confirmation or as an official-recipe benchmark without remediation.** Retain as development anchor and explicitly test temporal-block sensitivity; if used as a standalone official benchmark claim, first execute/freeze exact official recipe under separate approval/audit. |

---

## 3. New Candidate Families (Prospective Metadata Assessment)

### 3.1 EPIC-KITCHENS-100

| Field | Assessment |
|---|---|
| Task/modalities | Egocentric kitchen action recognition; video (RGB), audio, optical flow; 45 kitchens, ~100 hours, ~20 M frames; action recognition split approximately 75/10/15 with unseen participants in val/test (public metadata). |
| Official source/revision | Annotations: `https://github.com/epic-kitchens/epic-kitchens-100-annotations`, HEAD `ea8b40457a400c3fffa1c7f406ef3dc169cc2522`; download scripts: `https://github.com/epic-kitchens/epic-kitchens-download-scripts`, HEAD `4f11fb2b579833f360c3c7bb917bf1e24a9787b5` (SHA snapshots 2026-12-19). Existing project has official HAC/EPIC/HUST benchmark code in pinned `MMDG_Benchmark`, but no EPIC data payload locally. |
| Access/license | Public metadata indicates CC BY-NC 4.0 via GitHub annotations and data.bris non-commercial government licence for data; confirm exact per-asset terms and institutional eligibility before any transfer. |
| Size/cost | Full data reported ~**741.2 GiB** (public metadata), far beyond B1A limit and large for initial B1B; transfer/time/storage and decoding/feature-extraction costs high. Exact feature-only subset size not verified in B1A. |
| Split/leakage risks | Official action-recognition split keeps participants unseen in val/test, but MMDG literature uses D1/D2/D3 domain-adaptation splits (MM-SADA-style) with possible participant/video overlap and different provenance. Must not mix official action split and MMDG adaptation split without declaring task/protocol; audit participant/video overlap before use. |
| Natural shift / degradation | Multiple kitchens/participants provide natural domain-shift candidates if a predeclared kitchen/participant-domain split is frozen; controlled audio/video degradation applicable after feature extraction. |
| Feasibility verdict | **Secondary scale-up only; not initial B1B.** Full payload exceeds practical initial cost, requires license/noncommercial and split/leakage provenance audit, and no local EPIC features exist in the reviewed assets. Consider only after feature-subset manifest and explicit future budget approval. |

### 3.2 CREMA-D

| Field | Assessment |
|---|---|
| Task/modalities | 7,442 clips, 91 actors, 6 emotional categories; audio + video (original corpus includes neutral text sentences used to elicit speech; test protocol need not use text). |
| Official source/revision | Paper Cao et al., IEEE Transactions on Affective Computing 2014, DOI `10.1109/TAFFC.2014.2336244`; repo `https://github.com/CheyneyComputerScience/CREMA-D`, HEAD `1658cd342dff90010aa843eaeebd53610a08b1dc` (SHA snapshot 2026-12-19). Access via request form; git clone reported ~7.55 GB (metadata; verify provider manifest). |
| Access/license | Repo metadata indicates ODbL/DbCL and request/access form; confirm exact clip-level terms and permitted derived-feature sharing before acquisition. |
| Size/cost | ~7.55 GB clone metadata; manageable relative to EPIC but requires acquisition form and storage/transfer approval; no download in B1A. |
| Split/leakage risks | **No single official train/val/test split in original repo.** Many actor-independent splits exist; TFDS audio-only split counts (5,144/738/1,556) are not a video protocol. Must predeclare an actor-disjoint split by source roles and verify grouping; actor identity/voice/acoustic leakage is critical if clips from the same actor span roles. Repo notes some file/audio issues; audit corrupted/missing clips before freezing manifest. |
| Natural shift / degradation | Actor-disjoint/speaker holdout is a grouping generalization test, not automatically a natural domain shift; natural shift requires a predeclared actor/demographic/corpus stratum supported by complete metadata. Otherwise use CREMA-D primarily for **controlled modality degradation and actor-disjoint robustness**, not as primary natural-shift evidence. |
| Feasibility verdict | **Conditional primary new family** (actor-disjoint split and natural-shift definition must be approved; strong for controlled degradation/actor generalization). Moderate size/access burden; leakage resolution required before scoring. |

### 3.3 AVE (Audio-Visual Event)

| Field | Assessment |
|---|---|
| Task/modalities | 4,143 10-second videos, 28 audio-visual event categories; audio + video; official audio/visual feature release reported ~7.7 GB (metadata; verify official feature archive and provenance). |
| Official source/revision | Paper Tian et al., ECCV 2018 / CVPRW 2019 version; repo `https://github.com/YapengTian/AVE-ECCV18`, HEAD `93f843fed72fb17394df76330df958b0c2dbde76` (SHA snapshot 2026-12-19). Official split reported in external literature table as 3,339/402/402; verify split files in repo before freezing roles. Dataset via Google Drive; a third-party Hugging Face port reported ~5.67 GB but its official-equivalence/size is **unverified**—do not rely on this estimate without manifest check. |
| Access/license | No license file confirmed in B1A metadata; YouTube/AudioSet provenance; verify dataset terms/license before acquisition/redistribution. |
| Size/cost | Official audio/visual feature release ~7.7 GB reported; original media may differ in size; manageable only after exact official source/manifest and license check; no B1A download. |
| Split/leakage risks | Official split exists but **no official domain labels**; YouTube/AudioSet provenance means possible repeated videos/audio, source/channel overlap, and train/test near-duplicates. Must audit source IDs/URLs/AudioSet identifiers and predefine source/channel grouping; if domain labels cannot be established from label-free metadata, natural-domain shift remains unproven. Official split itself must be checked for group/identity overlap. |
| Natural shift / degradation | Natural audio-video domain diversity is plausible but requires predeclared source/channel/production-stratum split or cross-source grouping; otherwise controlled audio/video degradation is the stronger qualification axis. |
| Feasibility verdict | **Conditional primary new family.** Feature-track size is workable in principle; license and source/YouTube overlap/leakage audits are mandatory and may block. Do not use unverified third-party size/feature port as official evidence. |

### 3.4 FakeAVCeleb

| Field | Assessment |
|---|---|
| Task/modalities | Audio-video deepfake/authenticity detection; 4 authenticity cells `RR` (real-real), `RF`, `FR`, `FF` (real/fake audio–video combinations; exact mapping to source corpus should be verified in paper/code) plus 4–5 synthesis methods (verify exact method list/count). |
| Scale/source | Paper reports 500 real + ~19,500 fake clips (later literature subsets vary); real source VoxCeleb2 clips; 500 identities involved in source-target swaps. **Exact total payload/storage size not numerically confirmed in B1A; must be measured from approved provider manifest before transfer.** |
| Official source/revision | Paper Khalid et al., NeurIPS Datasets & Benchmarks 2021; DOI `10.23056/FAKEAVCELEB_DASHLAB`; repo `https://github.com/DASH-Lab/FakeAVCeleb`, HEAD `0d8d22a44e1750dd2885c5741d7b0a7796304a99` (SHA snapshot 2026-12-19). |
| Access/license | Public metadata indicates code MIT and data CC BY 4.0 non-commercial with request form/DUA; exact terms and redistribution restrictions must be confirmed before access/use. |
| Size/cost | Not numerically verified in B1A; likely requires substantial storage/time for video/audio processing; acquisition form/DUA may delay. Do not assume it fits a small budget until manifest measured; request only under a future approved transfer/storage cap. |
| Split/leakage risks | **Identity-level leakage is critical:** 500 identities with source-target swaps can appear across splits; no strict single official split is assumed—predeclare identity-disjoint roles (and source-clip disjointness where feasible), verify no same-identity/source-content leakage, and report cell/method composition per role. DUA also restricts sharing raw media/IDs. |
| Natural shift / degradation | Strong natural shift proxies: real vs fake, cross-forgery-method, and audio-only/video-only authenticity cells; controlled audio/video degradation can probe reliability under mismatched/fake evidence. Must be framed carefully: this is authenticity/forgery shift, not general natural-environment shift, and cross-method generalization may be confounded with generator/identity factors. |
| Feasibility verdict | **Conditional primary new family with high leverage but high gating risk.** Strong natural-shift alignment; must resolve DUA/license, identity-disjoint split, and exact payload size before approval. If DUA/size cannot fit approved caps, remove from initial panel rather than weakening leakage controls. |

---

## 4. Comparative Feasibility Matrix

| Dataset family | Existing acquisition? | Modalities/task | Natural-shift strength | Access/license status (metadata) | Payload/time cost | Key split/leakage blocker | Official-baseline status | Recommended role |
|---|---|---|---|---|---|---|---|---|
| **HAC** | Yes (private read-only) | RGB+audio action recognition | Medium (3 rotating domains; one family) | Existing receipt; reconfirm terms | Existing ~18.7 GB roots; low new cost | Approx. physical groups; 24-fps/temporal mismatch; rotating LODO | Official ERM executed with shims/single seed; differs from multi-trial context | **Development anchor / sensitivity**; not independent confirmation |
| **HUST** | Yes (private read-only) | Vibration/feature branches; 6 classes × 4 speeds | Low–medium (speed shift; same recordings) | Existing receipt; reconfirm terms | 223.6 MiB raw; low new cost | Same 18 source recordings; historical block mismatch; 6 target groups | **Partial/architecture-only**; exact official recipe not executed | **Development/sensitivity anchor**; not independent confirmation unless remediated |
| **EPIC-KITCHENS-100** | No | Video+audio+flow action recognition | High potential (multi-kitchen/participant), split protocol needs freeze | CC BY-NC/non-commercial metadata; verify | **~741.2 GiB full**; high decode/extract cost | Official vs MMDG adaptation splits/participant-video overlap; need protocol freeze | Official MMDG code exists locally; no data | **Secondary scale-up**; defer |
| **CREMA-D** | No | Audio+video emotion | Weak alone (actor-disjoint group generalization); needs metadata-stratified shift | ODbL/DbCL metadata + request form; verify | **~7.55 GB clone** reported; moderate | **No single official split**; actor-disjoint roles; file/audio issues | Need frozen feature extractor/baselines; no official MMDG split located | **Conditional primary new family** (controlled degradation/actor generalization) |
| **AVE** | No | Audio+video event recognition | Conditional (source/channel diversity, no official domain labels) | License not confirmed; YouTube/AudioSet terms need audit | Features reported **~7.7 GB**; original media/third-party port size unverified | No official domain labels; source/YouTube overlap risk; official split 3,339/402/402 to verify | Need frozen features/baselines; feature archive provenance check | **Conditional primary new family** (leakage/license gates) |
| **FakeAVCeleb** | No | Audio+video real/fake authenticity | Strong real-vs-fake/cross-method shift (domain-specific) | Data non-commercial/DUA request + code MIT metadata; verify | **Not numerically confirmed**; must manifest before transfer | 500 identities/source-target swaps; need **identity-disjoint** roles; no strict assumed split | Need frozen feature extractor/baselines; verify paper protocol | **Conditional primary new family** (DUA/identity/size gates) |

---

## 5. Recommended Panel and Decision Gates

### 5.1 Recommended primary panel

**Recommended panel (for researcher consideration only; not authorized for acquisition now):**

- **Five-family primary panel:** **HAC, HUST, CREMA-D, AVE, FakeAVCeleb**.
  - **HAC and HUST** remain **development/sensitivity anchors** because they are already embedded in B0, have existing read-only artifacts, and carry known benchmark/fidelity limitations. They are **not** independent confirmation families for B0-derived hypotheses.
  - **CREMA-D, AVE, FakeAVCeleb** are the **three new candidate independent measurement families** with ≥3 suitable initial qualification potential. Their suitability is **conditional** on predeclared shift definitions, access/license completion, leakage-resistant splits, and measured payload/cost.
- **Secondary scale-up (not initial):** **EPIC-KITCHENS-100**, deferred because full payload is ~741.2 GiB, official vs MMDG adaptation split/leakage provenance must be frozen, and noncommercial terms/compute cost are large. A constrained official-feature subset could be reconsidered only after separate manifest/license/cost approval.
- If the future qualification requires every primary family to be independent of B0 development, the effective new panel is **CREMA-D + AVE + FakeAVCeleb** (three families), with HAC/HUST moved to external context/sensitivity; do **not** count HAC interfaces, HUST speed folds, seeds, or multiple configs as independent families.

### 5.2 Minimum gates before any new-family scoring

1. **License/access closure:** written confirmation of permitted research use and derived-feature handling; institutional/cluster compliance; no public redistribution of restricted media.
2. **Provider manifest costing:** exact file list/sizes/hashes; compare platform transfer/storage/wall-clock cost to an explicitly approved future cap; stop if exceeded.
3. **Role/split freeze:** four-role split (`source_train`, `source_select`, `source_assess`, `target_assess`); group-disjoint by actor/identity/source/video/participant/recording; target official train sealed; natural-shift definition predeclared and defensible (if only actor/group holdout, label accordingly); target labels only offline after predictor freeze.
4. **Leakage audit:** identity/actor/source/URL/AudioSet/duplicate/near-duplicate overlap checks, especially CREMA-D actor leakage, AVE YouTube/AudioSet overlap, FakeAVCeleb identity/source-target swaps; report composition by class/cell/method and group counts.
5. **Feature provenance and official fidelity:** freeze preprocessing/extractor/checkpoint hashes; confirm official split semantics; for HUST resolve official-recipe gap or label project protocol; for new families define strong feature baselines and verify no target data enters normalization/selection/calibration.
6. **Protocol and threshold freeze before scoring:** effect thresholds, uncertainty rules, comparator pools, seeds, degradation grid, alternative-explanation diagnostics, and stop conditions must be frozen by the researcher before model fitting/evaluation; no post hoc threshold or pool changes.
7. **Only then** authorize a scoped B1B execution contract with explicit resource caps. B1A does not authorize any of these steps.

### 5.3 Feasibility conclusion

- **Conditionally feasible:** yes, a multi-family qualification panel exists in principle, with **HAC/HUST as development anchors and CREMA-D/AVE/FakeAVCeleb as the three new independent candidates**, plus EPIC as secondary scale-up.
- **Not ready to launch:** panel suitability is gated by unresolved licensing/DUA terms, unverified FakeAVCeleb payload size, CREMA-D natural-shift weakness/actor leakage, AVE source/YouTube overlap and license, HAC/HUST structural limitations, and absent B1B protocol/resource authorization.
- **B1A resource compliance:** zero new dataset/checkpoint transfers, zero new dataset storage, zero GPU-hours, no training/scoring, no raw/private data committed. All revisions above are metadata-level `git ls-remote` snapshots at 2026-12-19, not archived clones or executed pipelines.
