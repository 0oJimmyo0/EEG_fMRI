# A3-11A-R2 Report — GRID Final Construction Correction

**Date:** 2026-12-28 · **Status:** `A3_11A_R2_BUILD_VERIFIED` / `A3_11A_R2_VERIFY_VERIFIED` (`zero_production_imports=True`, `6/6` checks, `6/6` reason-checked mutations rejected)  
**Historical A3-11A / A3-11A-R:** preserved unmodified. Metadata and official docs ONLY.

## 1. Corrected Gate Table

| Gate | Status | Verified Finding |
|---|---|---|
| G1 — Official metadata & checksums | **PASS** | Zenodo `3625687` (`10.5281/zenodo.3625687`, `CC-BY-4.0`, exact MD5). |
| G2 — Speaker availability (`33/34`) | **PARTIAL** | `34` alignment speakers / `34,000` real utterances; **`s21` missing video on Zenodo** → `33` speakers (`20/3/10` exact). |
| G3 — Canonical `200`-update 8-schedule design | **PASS** | Resolved contradictory draft text: **`200` updates/epoch × (`160 bg + 16 dist`) = `32,000 + 3,200` presentations/epoch**; fixed background (`20` groups × `10` blocks cycled `10×/epoch`); exact per-update speaker parity (`k20=10×/blk`, `k200=1×/blk`); all `8` schedules verified (`max_p_err = 1.105e-13`, singleton `{0011}`/`{0101}`). |
| G4 — Convexity-derived additive `NLL >= ln(2)` | **PASS** | Per-recording weighted label balance verified in **both** audio and video slots for **both** targets (`C`, `K`) and **all `8` schedules**: **`max |grad| at s=0 = 0.0` exact**, certifying global minimum `ln(2)` by convexity. |
| G5 — 3 nested nuisance-balanced assignments vs `.03` | **FAIL (unrelaxed)** | Distinct-letter packing cut `letter` max dev from `0.07875 → 0.04000` (exact `0.0` match rate vs `0.04` chance, `|0.0 - 0.04| = 0.04 > 0.03`). All other attributes (`prep ≤ 0.026`, `dig ≤ 0.025`, `adv ≤ 0.018`) pass `.03`. **Threshold `.03` NOT relaxed.** |
| G6 — Timestamp units & zero-pad crop spec | **PASS** | All `34,000/34,000` alignments end at exact **`74,500` samples = `2.98 s` at `25,000 Hz`**. Exact `[cmd_start, col_end]` crop with **`0 ms` right-pad**; `25 fps` rounding `floor(cmd_start*25)..ceil(col_end*25)`; timing-only shortcut control specified. |
| G7 — Encoder qualification (zero downloads) | **PASS_WITH_CAVEATS** | `facebook/wav2vec2-base-960h` (`22aad52d…`, `apache-2.0`, LibriSpeech 960h, zero GRID exposure) & `mpc001/auto_avsr` `vsr_trlrs3_base.pth` (`182b6283…`, code `Apache-2.0`, LRS3 438h, zero GRID exposure; LRS3 weight terms/Drive host/mouth-crop deps). `av_hubert` (`258fb50e…`) archived/custom license/joint-AV. |

## 2. Verification & Remaining Pilot Blockers
- **`A3_11A_R2_VERIFY_VERIFIED`:** `6/6` zero-import raw-input checks + **`6/6` exact reason-checked mutations rejected** (`corrupted_schedule → schedule_speaker_parity_mismatch`, `corrupted_background → background_coverage_error`, `corrupted_pairing → self_pair_error`, `corrupted_label → conditional_label_mismatch`, `corrupted_bool_risk → boolean_risk_mismatch`, `corrupted_nuisance → nuisance_record_mismatch`).
- **Remaining pilot blockers:** (1) `letter` match-rate target should match `~0.04` chance (not `0.00` greedy distinctness) to satisfy `.03`; (2) `s21` missing video on Zenodo; (3) `auto_avsr` weight terms/Drive acquisition route/mouth-crop deps; (4) separate explicit authorization required before any GRID media or encoder checkpoint download.

**STOP after A3-11A-R2.** No media/checkpoint downloads, installs, extraction, training, literature review, or redesign.
