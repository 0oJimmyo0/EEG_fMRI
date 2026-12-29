# A3-11A-R3 Report — GRID Construction Closeout

**Date:** 2026-12-28 · **Status:** `A3_11A_R3_BUILD_VERIFIED` / `A3_11A_R3_VERIFY_VERIFIED` (`zero_production_imports=True`, **`24/24` schedules verified from raw `alignments.zip`**, **`7/7` full-bundle mutations rejected for exact intended reasons**)  
**Historical A3-11A / A3-11A-R / A3-11A-R2:** preserved unmodified. Metadata and official documentation ONLY (zero media/checkpoint downloads, installs, extraction, or training).

## 1. Audit of A3-11A-R2 Implementation vs Report
1. `a3_11a_r2_build.py` certified the **historical** A3-11A schedules rather than the 3 newly constructed alternative inventories.
2. `a3_11a_r2_verify.py` replayed the convexity-derived additive `ln(2)` bound only for `k200/up/alpha=0.10` (`1/8` historical schedules, `0/24` alternative schedules).
3. `a3_11a_r2_verify.py` mutation tests called isolated helper functions on scalars/lists rather than routing actual corrupted manifests/schedules/receipts through a single full verifier function.

All three gaps are resolved in A3-11A-R3 via `a3_11a_r3_build.py` and `a3_11a_r3_verify.py::verify_bundle(raw, manifest, receipt)`.

## 2. Gate Table

| Gate | Status | Verified Finding |
|---|---|---|
| G1 — Official metadata & checksums | **PASS** | Zenodo `3625687` (`10.5281/zenodo.3625687`, v1.0, `CC-BY-4.0`, open); exact MD5 verified (`19.23 MiB`). |
| G2 — Speaker availability (`33/34`) | **PARTIAL** | `34` alignment speakers / `34,000` real utterances (all ending at exact `74,500` samples = `2.98 s @ 25 kHz`); **`s21.zip` missing on Zenodo** → `33` video speakers (`20 fit / 3 dev / 10 eval`). |
| G3 — 3 nested assignments × 8 schedules (`24/24`) | **PASS** | `3` nested `k20 ⊂ k200` assignments (`assign0..2`), exact speaker (`1/spk` in `k20`, `10/spk` in `k200`) and cmd/col incidence (`10/each` in `k20`, `100/each` in `k200`), `200` updates/epoch × (`160 bg + 16 dist`) = `35,200` presentations/epoch, fixed background (`20 × 10` cycled `10×/epoch`), exact per-update speaker parity. **All `24/24` schedules reconstructed & verified from raw `alignments.zip`** (`max_p_err = 1.105e-13`, singleton `{0011}` / `{0101}`). |
| G4 — Convexity-derived additive `NLL >= ln(2)` (`24/24`) | **PASS** | Per-recording weighted label balance verified in **both** audio and video slots for **both** targets (`C`, `K`) across **all `24/24` schedules**: **`max |grad| at s=0 = 0.000e+00` exact**. |
| G5 — Nuisance audit vs unrelaxed `.03` threshold | **FAIL (corpus-structural root cause)** | **No silent relaxation of `.03`.** Under natural random-rate packing (40 trials/assign, no distinct-letter forcing): `k200` max 4-state categorical dev = **`0.04625` (`assign0`), `0.05500` (`assign1`), `0.049996` (`assign2`)**; `k20` max dev = **`0.08750`** (all 3, driven by `n=80` rows/state finite-sample variance). `dig` (`0.0125–0.0163`), `adv` (`0.0200–0.0300`), and `prep` (`0.0225–0.0338`) sit near/below `.03`, while **`let` (`0.0463–0.0550`) systematically fails** because of a real GRID corpus structure: within-speaker `(cmd, col) -> letter` is NOT uniform independent (e.g., `s1` covers only **`9/25` letters per `(cmd, col)` cell** repeated `7–10×`, and `16–17/25` letters per `cmd`). Consequently `state 00 ≈ 0.09`, `01 ≈ 0.07`, `10 ≈ 0.015`, `11 ≈ 0.03` (creating a genuine `letter` label-association of `|E[let|y=1]-E[let|y=0]| = 0.0525` in `assign0` `k200` `dist` `up`). |
| G6 — Timestamp units & zero-pad crop diagnostics | **PASS** | All `34,000/34,000` alignments end at exact `74,500` samples (`2.98 s @ 25 kHz`). In `assign0` `k200` (`1,600` unique recs): `median gap col_end → prep_onset = 0.0 s`; right-pad overlap is `0.0%` at `0 ms`, **`99.44%`** at `20 ms`, `99.75%` at `50 ms`, `99.88%` at `100 ms`, `100.0%` at `200 ms`. Strict `0 ms` right-pad crop mandatory. |
| G7 — Official encoder qualification (zero downloads) | **PASS_WITH_CAVEATS** | `facebook/wav2vec2-base-960h` (`22aad52d435eb6dbaf354bdad9b0da84ce7d6156`, `apache-2.0`, ungated, LibriSpeech 960h, zero GRID exposure, 16 kHz audio-only). `mpc001/auto_avsr` `vsr_trlrs3_base.pth` (`182b62837773ab01052d4ac21ef1d2203ea7d267`, code `Apache-2.0`, LRS3 438h, zero GRID exposure, video-only; LRS3 weight terms, Google Drive host, mouth-crop + `pytorch-lightning`/`sentencepiece`/`av` deps unresolved). `av_hubert` (`258fb50e155134eec2c4b49c2ae8de267075fd18`) archived/custom license/joint-AV — NOT preferred. |

## 3. Exposure & Repetition Concentration Audit (`assign0`, `k20` vs `k200`)

| Budget / Alpha | Unique Recs (dist) | Unique Ordered Pairs (dist / comb) | Pres/Rec (dist / comb min–max) | Count Gini (dist / comb) | Weight Gini (comb) | Top-10% Weight Share (comb) |
|---|---|---|---|---|---|---|
| `k200`, `α=0.01` | `1,600` | `3,200` / `6,400` | `4` / `44–44` | `0.0000` / `0.0000` | `0.0000` | `0.1000` |
| `k200`, `α=0.10` | `1,600` | `3,200` / `6,400` | `4` / `44–44` | `0.0000` / `0.0000` | `0.0000` | `0.1000` |
| `k20`, `α=0.01` | `160` (`⊂ k200`) | `320` / `3,520` | `40` / `40–80` | `0.0000` / `0.0818` | `0.0090` | `0.1090` |
| `k20`, `α=0.10` | `160` (`⊂ k200`) | `320` / `3,520` | `40` / `40–80` | `0.0000` / `0.0818` | `0.0900` | `0.1900` |

## 4. Development-Only Acquisition & Storage Requirements (Not Executed)
- **Full Zenodo corpus:** `33` video archives (`~13.6 GB`) + `audio_25k.zip` (`2.43 GiB`) = **`~16.0 GB`**.
- **Development-only (`20 fit + 3 dev = 23` speakers, `10 eval` deferred):** `23` video archives (`~9.5 GB` est. at `~0.41 GB/speaker`) + `audio_25k.zip` (`2.43 GiB`, single archive) = **`~11.9 GB`**.
- **External encoder checkpoints (not downloaded):** `wav2vec2-base-960h` (`~360 MB`, Hugging Face) + `vsr_trlrs3_base.pth` (Google Drive, LRS3 terms).

## 5. Verification & Full-Bundle Mutation Tests (`A3_11A_R3_VERIFY_VERIFIED`)
- **Zero production imports**, raw `alignments.zip` + manifest + build receipt only (`6.4 s` wall).
- **`24/24` schedules verified** (`max_p_err = 1.105e-13`, `max_grad = 0.000e+00`, singleton `{0011}` / `{0101}`).
- **`7/7` actual corrupted manifest/schedule/receipt injections through `verify_bundle(...)` rejected for exact intended reasons:**
  1. `corrupted_schedule_parity` → `schedule_speaker_parity_mismatch`
  2. `corrupted_background` → `background_coverage_error`
  3. `corrupted_nesting` → `nesting_violation`
  4. `corrupted_self_pair` → `self_pair_error`
  5. `corrupted_bool_risk` → `boolean_risk_mismatch`
  6. `corrupted_convexity_receipt` → `convexity_certificate_mismatch`
  7. `corrupted_nuisance_receipt` → `nuisance_report_mismatch`

## 6. Exact Remaining Pilot Blockers
1. **Structural GRID `(cmd, col) -> letter` association (`G5: FAIL` under unrelaxed `.03`):** any future GRID pilot must explicitly control/probe `letter` identity (e.g., letter-match control probe or constrained cross-cell pairing) rather than assuming uniform independent letters.
2. **`s21` missing video archive** on Zenodo (already excluded from `20/3/10` split).
3. **`auto_avsr` (`vsr_trlrs3_base.pth`) operational route:** LRS3 weight terms, Google Drive host acquisition, and mouth-crop/dependency setup (`pytorch-lightning`, `sentencepiece`, `av`).
4. **Separate explicit authorization** required before any GRID media download, encoder checkpoint download, install, feature extraction, or training.

## 7. Resources & Artifacts
- **Resources:** CPU `~100s` total (`<< 6.0` core-h cap), GPU `0`, private storage `< 50 MiB / 1.0 GiB` cap, `0` downloads/installs/training.
- **Public artifacts:** [A3_11A_R3_FROZEN_SPEC.json](A3_11A_R3_FROZEN_SPEC.json), [a3_11a_r3_build.py](a3_11a_r3_build.py), [a3_11a_r3_verify.py](a3_11a_r3_verify.py), [A3_11A_R3_NUISANCE_AUDIT.csv](A3_11A_R3_NUISANCE_AUDIT.csv), [A3_11A_R3_BUILD_RECEIPT.json](receipts/A3_11A_R3_BUILD_RECEIPT.json), [A3_11A_R3_VERIFY_RECEIPT.json](receipts/A3_11A_R3_VERIFY_RECEIPT.json).

**STOP after A3-11A-R3.** No media/checkpoint downloads, installs, extraction, training, literature review, redesign, or publication verdict.
