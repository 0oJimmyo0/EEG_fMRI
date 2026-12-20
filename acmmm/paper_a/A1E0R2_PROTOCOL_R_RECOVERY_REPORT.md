# A1-E0R2 R1/R2 Report — Missing Original Audio Recovery, Protocol R Roles, and Protocol O Comparison

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Starting HEAD:** `a4652013c77f71c344360d46b4a7a48bba5aa734` (verified clean before execution)  
**Status:** **COMPLETED AND FROZEN.** Exact 716 missing original CREMA-D WAVs were selectively acquired from the pinned provider after pointer resolution and identity/cap verification. Protocol R deterministic speaker partition, role-local official donor assignments (seed `109`, `alpha=1.0`), media-quality exclusion, original-audio provenance, and all disjointness/closure/class/label/determinism gates pass. Protocol O is preserved unchanged. No test/confirmation payload was acquired or accessed.

## 1. R1 Missing Original Audio Acquisition

- **Scope:** only the approved `716`-file allowlist from the existing private E0R missing-audio manifest (`paper_a-a1e0r/derived/missing_original_audio_manifest_private_v1.json`, SHA-256 `9fea8cffbf0804fc67f3bc7501e92891f21e7607e3caa0284a570c5dfdd3f35d`); provider `CheyneyComputerScience/CREMA-D`, commit `1658cd342dff90010aa843eaeebd53610a08b1dc`; paths `AudioWAV/<clip>.wav`; payload endpoint `media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/<commit>/<path>`.
- **Pointer resolution first:** all 716 Git LFS pointers were resolved and verified before payload transfer: 716 unique LFS OIDs, all pointer Git blob SHA-1s verified, expected total `57,263,126` B (`<500,000,000` B cap), quota preflight passed. Pointer receipt SHA-256 `3ed80ad562df564f7247317a304cc3bf28c7c53fe78b3b9edea7cd0136746ff8`.
- **Selective acquisition:** no full clone, no automatic media download, no other alpha configs, no test/confirmation payload, no donor-audio substitution. Exactly 716 files written to external private `acmmm-data/paper_a-a1e0r2/missing_audio_716/`: `590` train (`47,011,406` B) + `126` validation (`10,251,720` B) = `57,263,126` B. Every file independently re-hashed in replay: byte size and SHA-256 match both pointer/LFS OID and acquisition record; every WAV is valid `16000` Hz mono PCM16 (mean duration `2.4978885` s, min `1.468125` s, max `4.2041875` s). Acquisition receipt SHA-256 `89fc53c0c323c442d5cd093a8bef3f877af9ae371b27d8265f0ef4601faf592d`.
- **Coverage:** parquet-recoverable original audio identities `4,205` + selectively acquired missing identities `716` = all `4,921` clip identities. Retained Protocol R roles use `4,205` recovered + `715` provider-acquired original audios (`1` acquired clip belongs to the excluded zero-frame row); missing after acquisition = `0`. Public receipt is aggregate-only (no clip/speaker IDs).

## 2. R2 Frozen Protocol R Partition and Role-Local Donors

- **Metadata-only partition algorithm (frozen before donor generation):** sort the 63 official training video-speaker IDs numerically ascending; first `43` speakers -> `source_train`, next `10` (indices `43..52`) -> `source_select`, last `10` (indices `53..62`) -> `source_assess`; all `14` official validation speakers -> `development_assess`. Model predictions, outcomes, labels-at-fit, or donor graph were not used to assign speakers.
- **Media-quality rule (`protocol_r_video_usability_v1`):** exclude only the single genuinely unusable zero-frame train row before donor generation (original NEU, ironic/SAR label, `frame_count=0`); retained `4,920` rows (`source_train 2,753`, `source_select 628`, `source_assess 661`, `development_assess 878`). The 1-frame row is retained with official zero-padding and the 124-frame outlier retained/flagged (also used for validation materialization). No other row dropped.
- **Row ordering and official donor algorithm:** each role uses the official `data_splits_val.pkl["1"]` entry order filtered to retained role rows. The pinned official SynIB `IronyCremadDataset._apply_ironic_pairs_if_enabled` source (SHA-256 `1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16`) was executed unchanged independently per role with seed `109`, `ironic_rate=1.0`, contradiction map `{0:[],1:[2,3,4,5],2:[1],3:[1],4:[1],5:[1]}`, ironic label id `6`. No cross-role donors or substitution policy were introduced. Re-running each role produced identical assignments; independent replay reimplemented the official draw loop and reproduced all 4,920 row donor/label/ironic assignments exactly.
- **Verification gates (all pass):** 7-class label coverage in all roles and 6-class original-emotion coverage in all roles; donor closure within role; contradiction map/label integrity; captured-vs-base label identity for non-ironic rows; speaker/clip/audio-speaker/audio-source-clip pairwise overlaps all `0`; role manifest hash frozen (`private_role_manifest_sha256` `27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55`, private external only); original audio complete for every retained clip/donor. Protocol R receipt SHA-256 `afba03404e0296cc59100f1351655a1ed962b8181781650e3bcbae7ccf2a523d`.

### Frozen Protocol R role summary (public-safe aggregates)

| Role | Speakers | Rows | Ironic (frac) | 7-class labels NEU/HAP/SAD/FEA/DIS/ANG/SAR | Original 6 counts NEU/HAP/SAD/FEA/DIS/ANG | Unique donor clips | Donor freq min/max/mean | Original audio recovered/provider | Clip-donor graph components (singletons/largest) |
|---|---:|---:|---:|---|---|---:|---|---|---|
| source_train | 43 | 2,753 | 459 (0.166727) | 407/488/334/353/341/371/459 | 480/573/390/426/423/461 | 377 | 1/5/1.217507 | 2,363/390 | 2,294 (1,980/6) |
| source_select | 10 | 628 | 105 (0.167197) | 87/109/74/81/81/91/105 | 108/128/89/103/94/106 | 87 | 1/3/1.206897 | 533/95 | 523 (449/9) |
| source_assess | 10 | 661 | 110 (0.166415) | 98/116/78/83/79/97/110 | 116/137/92/94/106/116 | 87 | 1/4/1.264368 | 557/104 | 551 (475/7) |
| development_assess | 14 | 878 | 146 (0.166287) | 127/155/95/119/116/120/146 | 150/188/112/138/152/138 | 124 | 1/3/1.177419 | 752/126 | 732 (628/6) |

Every role's speaker-level donor graph has exactly one connected component (`43`, `10`, `10`, `14` speakers). Video/audio speaker, video-clip, and audio-source-clip overlap counts are all `0` for every role pair.

## 3. Protocol O vs Protocol R Differences (O Preserved Unchanged)

- **Rows:** Protocol O train `4,043` vs Protocol R source roles combined `2,753 + 628 + 661 = 4,042` (`-1`, exactly the excluded zero-frame row); Protocol O validation `878` vs Protocol R `development_assess 878` (`0`). Development-assess 7-class and original-emotion counts match Protocol O validation exactly.
- **Labels/original emotions:** O train labels `{NEU:571, HAP:689, SAD:484, FEA:521, DIS:527, ANG:577, SAR:674}` vs R source-combined `{592,713,486,517,501,559,674}`; original emotions O train `{NEU:705, HAP:838, SAD:571, FEA:623, DIS:623, ANG:683}` vs R source-combined `{NEU:704, HAP:838, SAD:571, FEA:623, DIS:623, ANG:683}` (NEU differs by excluded zero-frame row). O validation label/original counts equal R `development_assess` in full.
- **Ironic prevalence:** O train `674` ironic edges, fraction `0.1667078902`; R source combined `674` edges (`459+105+110`), fraction `0.1667491341`; O validation `146`; R development `146`.
- **Donor structure:** O train unique donor clips `572`, donor frequency min/max/mean `1/3/1.178322`; R role-local source donors total `377+87+87=551`, with role-local max reuse `5` in `source_train`, `3` in `source_select`, `4` in `source_assess` (no cross-role donor edges). O validation unique donors `124`, donor freq `1/3/1.177419`; R development unique donors `124`, freq `1/3/1.177419`.
- **Graph dependence:** Protocol O speaker-level donor graph is one connected component across all `63` train speakers and all `14` validation speakers; Protocol R preserves single connected components within each separate role (`43/10/10/14`) while eliminating all cross-role links. Clip-donor components per Protocol R role are recorded above. Naive independent per-speaker bootstrap remains invalid; E1 dependence-aware component/role inference and donor-realization sensitivity remain required.

## 4. Receipts, Logs, Boundaries

- Public receipts: `acmmm/paper_a/receipts/A1E0R2_MISSING_AUDIO_POINTER_RECEIPT.json`, `A1E0R2_MISSING_AUDIO_ACQUISITION_RECEIPT.json`, `A1E0R2_PROTOCOL_R_RECEIPT.json`; scripts `a1e0r2_missing_audio_acquisition.py`, `a1e0r2_protocol_r_role_construction.py`; formal logs in external `paper_a-a1e0r2/logs_v1/` preserved versioned. Private pointer/acquisition results, role manifest, and raw media remain external and are never committed.
- **Not authorized / not executed:** full backbone training, A1-E1 feature extraction/scoring/calibration, confirmation unsealing/access, additional dataset payload, TIL-2. Stop after A1-E0R2.
