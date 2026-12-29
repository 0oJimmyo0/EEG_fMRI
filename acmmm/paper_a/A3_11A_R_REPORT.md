# A3-11A-R Report — Completed GRID Certification & Official Encoder Readiness

**Date:** 2026-12-28 · **Status:** `A3_11A_R_BUILD_VERIFIED` / `A3_11A_R_VERIFY_VERIFIED` (`zero_production_imports=True`, `9/9` checks, `7/7` actual mutated-input rejections)  
**Historical A3-11A:** preserved unmodified. Metadata and official documentation ONLY (zero media, checkpoints, installs, feature extraction, or training).

## 1. Corrected Gate Table (No Unconditional PASS)

| Gate | Status | Verified Finding |
|---|---|---|
| G1 — Official metadata & checksums | **PASS** | Zenodo `3625687` (`10.5281/zenodo.3625687`, v1.0, `CC-BY-4.0`, open); exact MD5 verified for `alignments.zip` and `jasagrid.pdf` (`19.23 MiB`). |
| G2 — Speaker availability (`33/34`) | **PARTIAL** | `34` alignment speakers (`34,000` real utterances); **`s21.zip` missing on Zenodo** → `33` video speakers. Disjoint `20 fit / 3 dev / 10 eval = 33` fits cleanly. |
| G3 — Fixed-background nested `k20 ⊂ k200` design | **PASS** | `200` updates/epoch, common background `20` groups × `10` blocks (`160` rows, cycled `10×/epoch`), distinguishing `1` block (`16` rows/update), exact per-update speaker parity (`k20` `10×/block`, `k200` `1×/block`, `10` updates/speaker). |
| G4 — Certificates, 16 Boolean risks, bounds, slot balance | **PASS** | Exact schedule-weighted `P(C,K)` (`max_err=1.11e-13` build / `1.13e-14` raw verifier), slot label imbalance `0`, singleton version space `{0011}` (`C`) / `{0101}` (`K`), additive/unimodal bound `ln(2)`. |
| G5 — 4-state & 2-target nuisance audit + crop timing | **PARTIAL** | **Corrected from A3-11A unconditional PASS:** `k200` max 4-state categorical deviation from chance is **`0.07875`** (`>0.03` threshold; driven by `letter` match skew). `col_end → prep_onset` gap has **`median = 0.0 s`**: even **`20 ms`** right-padding overlaps `prep` in **`98.88%`** of `k200` recordings (`50 ms`: `99.06%`, `100 ms`: `99.69%`, `200 ms`: `99.81%`). |
| G6 — Official encoder qualification | **PASS_WITH_CAVEATS** | Qualified 3 official candidates from live HF/GitHub docs (table below); zero checkpoints downloaded. |

## 2. Official Encoder Qualification (Documented Live, Zero Downloads)

| Candidate | Modality | Live Pin / SHA | License | Training Data / GRID Exposure | Status & Caveats |
|---|---|---|---|---|---|
| **`facebook/wav2vec2-base-960h`** | **Audio-only** | `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` | `apache-2.0` (ungated) | LibriSpeech 960h (**ZERO GRID exposure**) | **PREFERRED audio-only.** Pure speech hidden states, 16 kHz waveform. |
| **`mpc001/auto_avsr`** (`vsr_trlrs3_base.pth`) | **Video-only** | `182b62837773ab01052d4ac21ef1d2203ea7d267` | Code `Apache-2.0`; active/unarchived | LRS3 438h (**ZERO GRID exposure**) | **PREFERRED video-only.** Weight terms inherit LRS3/TED terms; Google Drive host; requires mouth cropping + `pytorch-lightning`/`sentencepiece`/`av`. |
| **`facebookresearch/av_hubert`** | Audiovisual joint | `258fb50e155134eec2c4b49c2ae8de267075fd18` | Custom Meta AV-HuBERT License (`NOASSERTION`) | LRS3 + VoxCeleb2 (audiovisual joint pretraining) | **NOT preferred.** Archived repo, non-standard license, NOT modality-isolated even when run video-only. |

## 3. Exact Remaining Blockers Before Any GRID Execution
1. **`s21` video archive missing** on Zenodo (excluded from `20/3/10` split).
2. **4-state `letter` nuisance deviation (`0.07875 > 0.03`)**: add letter-balanced pairing or dedicated letter-nuisance control probe before freezing any training protocol.
3. **Zero-gap word boundaries (`median gap = 0.0 s`)**: command-color-only cropping must use strict `0 ms` right-padding (exact alignment end) or report subsequent-word (`prep`) contamination explicitly.
4. **Weight terms & dependencies for `auto_avsr` (`vsr_trlrs3_base.pth`)**: confirm LRS3-derived weight terms and Google Drive download route; note `av_hubert` is archived/non-standard/joint-AV.
5. **Separate explicit authorization** required for any GRID media or encoder checkpoint download.

## 4. Verification & Resources
- **`A3_11A_R_VERIFY_VERIFIED`:** `9/9` checks, **`7/7` actual mutated-input rejections** (`corrupted_label`, `duplicate_recording`, `wrong_speaker_role`, `broken_nesting`, `state_mass_error`, `incorrect_additive_bound`, `nuisance_report_discrepancy`).
- **Resources:** CPU `<10s / 2.0 core-hours`, GPU `0`, private `<40 MiB / 1.0 GiB`, zero media/checkpoint downloads or installs.
- **Artifacts:** [A3_11A_R_FROZEN_SPEC.json](A3_11A_R_FROZEN_SPEC.json), [A3_11A_R_BOOLEAN_RISKS.csv](A3_11A_R_BOOLEAN_RISKS.csv), [A3_11A_R_NUISANCE_4STATE.csv](A3_11A_R_NUISANCE_4STATE.csv), [A3_11A_R_BUILD_RECEIPT.json](receipts/A3_11A_R_BUILD_RECEIPT.json), [A3_11A_R_VERIFY_RECEIPT.json](receipts/A3_11A_R_VERIFY_RECEIPT.json).

**STOP after A3-11A-R.** No media, checkpoints, installs, feature extraction, training, or redesign.
