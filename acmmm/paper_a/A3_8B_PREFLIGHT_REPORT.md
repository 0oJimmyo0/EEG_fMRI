# A3-8B Preflight Report — Identical-Example Taxonomy Validation

**Date:** 2026-12-27  
**Branch:** `codex/acmmm-audit`  
**Starting HEAD:** `d9f299d76a9dcfe99927c6db0d406d633f3e6d9b` (local = remote; tracked worktree clean)  
**Status:** `A3_8B_PREFLIGHT_VERIFIED`  
**Receipt:** `receipts/A3_8B_PREFLIGHT_RECEIPT.json`  
**Scope:** Experiment A only; cached CREMA-D only; CPU-only; no downloads, installs, sealed access, historical overwrites, or manuscript work.

## Preflight checks (all passed)

- **Rows and roles:** `source_train 2,753`, `source_select 628`, `source_assess 661`, `development_assess 878` (4,920 rows).
- **Strict same-role donor membership:** every row passes; no donor clip comes from another role (`4,920/4,920`).
- **Cross-role isolation:** all pairwise video-clip, audio-clip, video-speaker, and audio-speaker overlaps are `0`.
- **Labels and donor consistency:** non-ironic rows have `label == original_emotion` and donor clip equal to video clip; ironic rows have `label == 6` and donor clip different from video clip; donor-clip/speaker fields are internally consistent.
- **Features:** cached 512-D audio/video features align row-for-row with manifests, are finite, have identical repeated donor-audio features (`max diff = 0`), and pass the aligned support check.
- **Support:** cached 19-cell support is identical across all four roles and matches the authoritative construction counts. The five neutral-base cells omitted from A3-P (`(0,1)..(0,5)`) are present in CACHED19.

## Donor/speaker shortcut diagnostics

- Each role's donor-connected speaker graph has **one connected component**.
- Maximum donor-clip reuse per role: `source_train 5`, `source_select 3`, `source_assess 4`, `development_assess 3`.
- Donor clips are shared across up to 5/3/4/3 video speakers respectively; donor dependence is expected and is handled in inference by speaker-level primary aggregation plus two-way speaker+donor cluster-robust sensitivity.
- Same-speaker ironic rows are rare: `7/459` train, `7/105` select, `16/110` assess, `6/146` development, vs `100%` same-speaker for non-ironic rows in every role. This asymmetry is a severe shortcut risk and is evaluated explicitly in A3-8B.

## A3-8A `donor_local` erratum

A3-8A's `donor_local` expression contained a tautological `or cid in clip_emo` clause. Historical A3-8A artifacts are preserved unchanged; `A3_8A_DONOR_LOCAL_ERRATUM.md` records the weakness, and the A3-8B preflight independently re-verifies strict same-role donor membership and clip/speaker/label consistency. A3-8A scientific conclusions are unchanged.

## Historical exposures (disclosed before outcomes)

- The A1E1A frozen 512-D audio/video features came from backbones trained only on `source_train` (2,753 rows) with checkpoint selection on `source_select` (628 rows); `source_assess` and `development_assess` labels were not used for backbone training or selection.
- A1E1A extracted features for all four roles; A1E1B/A1E1C and A3-4/A3-4R/A3-5/A3-6R historically evaluated these cached features. A3-8B is therefore **within-exposure prospective validation on cached CREMA-D**, not a pristine unseen dataset.
- Historical A3-4R/A3-6R outcomes were not used for A3-8B tuning or selection.

## Protocol freeze

`A3_8B_FROZEN_PROTOCOL.json` and `receipts/A3_8B_FROZEN_PROTOCOL_RECEIPT.json` were frozen before any A3-8B training or numerical outcome (`protocol_sha256 e59e9917c8e19f238d795d6525bef006e0c0033827b794bec63ef7ddbd667d26`). The split override is fixed: `source_train=fit`, `source_select=selection`, `source_assess=calibration`, `development_assess=evaluation`.
