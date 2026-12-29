# A3-11B0 Report — GRID Development Acquisition & Feature Readiness

**Date:** 2026-12-29 · **Status:** `A3_11B0_ACQUISITION_VERIFIED` / `A3_11B0_ENCODERS_ACQUIRED` / `A3_11B0_ENCODER_LOAD_VERIFIED` / `A3_11B0_PILOT_BLOCKS_V2_VERIFIED` / `A3_11B0_EXTRACT_VERIFIED` / `A3_11B0_VERIFY_VERIFIED`  
**Starting HEAD:** `123e68a698953d53700716e2a1b0f58521813640` (`codex/acmmm-audit`)  
**Historical artifacts:** A3-11A / R / R2 / R3 / R4 and `grid_pilot_blocks_v1.json` preserved unmodified. No classifier training, outcome scoring, or evaluation media access occurred.

## 1. Frozen Pilot Selection & Role Isolation
Deterministic selection from R4 roles frozen in [A3_11B0_FROZEN_SPEC.json](A3_11B0_FROZEN_SPEC.json) before any media access (`random.Random(42).sample(r4_fit, 6)` sorted by speaker ID; all 3 R4 `dev` retained; all 10 `eval` sealed):
- **`pilot_fit` (6):** `s1, s6, s7, s16, s17, s29`
- **`pilot_dev` (3):** `s13, s18, s28`
- **`sealed_eval` (10, untouched):** `s2, s3, s5, s9, s12, s14, s15, s23, s32, s33`
- **`s21`:** excluded (missing video archive on Zenodo `3625687`).

## 2. Official GRID Acquisition & Critical Zenodo Provenance Finding
- **Pilot video archives (`9/9`):** exact MD5 verified against Zenodo `3625687` (`3.412 GiB`, `1,000` real `.mpg` per speaker + `1,000` AppleDouble `._*.mpg` ignored).
- **Monolithic `audio_25k.zip`:** accessed via **selective HTTP Range** (9 contiguous speaker runs; **`681.6 MiB` fetched**, **`25,001` non-pilot members skipped**, **zero eval audio bytes downloaded**); `1,000` real `.wav` per pilot speaker, CRC32 verified.
- **`alignments.zip`:** MD5 `df892a5adea6595339b331cc065501f9` verified. Total GRID download: **`4.047 GiB`** (cap `15.0 GiB`).
- **CRITICAL FINDING — Zenodo `3625687` `alignments.zip` speaker permutation:** during the first extraction attempt (`320/624`, `304` missing-file failures, `61.7 s`), we discovered that `alignments.zip` folder labels are **permuted** relative to `s{id}.zip` / `audio_25k.zip` for **5/9 acquired pilot media speakers** (`1,000/1,000` exact filename match verified; `s1, s7, s16, s17` match identically):
  `s6→s5`, `s13→s12`, `s18→s19`, `s28→s29`, `s29→s28`.
  Zero evaluation **media** was ever accessed. **Implication for future stages:** R4 metadata-only splits indexed `alignments.zip` labels rather than true media speaker IDs; historical R4 is preserved unmodified and flagged here.

## 3. Encoder Readiness & Isolated Environment
Isolated Python 3.10.13 venv: `acmmm-data/envs/a3-11b0-py310` (`torch 2.0.1+cu118`, `transformers 4.44.2`, `opencv-python-headless 4.10.0.84`, `mediapipe 0.10.21`, `scikit-image`, `av 11.0.0`, `sentencepiece`, `pytorch-lightning 2.1.4`).
- **Audio — `facebook/wav2vec2-base-960h` @ `22aad52d435eb6dbaf354bdad9b0da84ce7d6156`:** Apache-2.0, ungated; `model.safetensors` LFS SHA-256 `8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a` verified. Loaded `Wav2Vec2Model` only (`94,371,712` params, no CTC head/logits).
- **Video — `mpc001/auto_avsr` @ `182b62837773ab01052d4ac21ef1d2203ea7d267` `vsr_trlrs3_base.pth`:** code Apache-2.0; official Google Drive checkpoint `1,001,892,616 B`, README MD5 prefix **`c00a7`** exact match (`c00a7749eaf49bfe3c95c33b5e3b8ab5`, SHA-256 `ef7fef5639a25c5837a48dd71ba1b366ca2c10f9215f9e99a913c7ec0fb5a148`). Loaded strictly `E2E.frontend + proj_encoder + encoder` (`182,028,224` params, no decoder/CTC/beam search).
- **Weight terms caveat:** `auto_avsr` README states pre-trained weights may carry terms derived from their training dataset (LRS3 438h, TED talks research/non-commercial terms). Verify institutional terms before public redistribution or commercial use.

## 4. Pilot Blocks (`v2`), Exact-Rational Nuisance Audit & R4 IEEE-754 Correction
Using the verified `media→align` bijection (`grid_pilot_blocks_v2.json`, all `624` media verified on disk; `v1` preserved unmodified):
- **Fit:** `60` blocks (`10/spk`), `480` unique recordings, exact `max_abs_dev = 7/240 (0.02917)` **`<= 0.03` PASS** (`2.03 s`).
- **Dev:** `18` blocks (`6/spk`), `144` unique recordings, exact `max_abs_dev = 1/36 (0.02778)` **`<= 0.03` PASS** (`2.34 s`).
- **R4 IEEE-754 reporting correction (new outputs only):** all 3 R4 assignments have `56/800 = 7/100` (`let` state `00`), exact `abs_dev = 3/100 = 0.03` (`<= 0.03` exact), whereas raw IEEE-754 float printed `0.030000000000000006`.

## 5. Timing, Anti-Leakage Cropping & Extraction Quality (`624/624`)
- **Anti-leakage finding in `auto_avsr`:** default `VideoProcess` applies centered `±6`-frame (`±240 ms`) landmark smoothing. We slice **both** audio (at 25 kHz before resampling to 16 kHz) and video (interior frames `[ceil(cmd_start*fps), floor(col_end*fps)]`) strictly to `[cmd_start_s, col_end_s]` **before** detection/cropping/encoding, with **`window_margin=0`** and causal-hold imputation for missed landmarks.
- **Timing & quantization (`fps=25.0`):** `left_trim_ms = [0.0, 20.0, 30.0]`, `right_trim_ms = [0.0, 10.0, 30.0]`, **`right_overshoot_max_ms = 0.0`** (strict zero right-pad).
- **Extraction (`SLURM 15572426`, `nvidia_rtx_a6000`):** `624/624` extracted (`480` fit + `144` dev), `0` failures, `0` nonfinite audio/video, `10` missing landmark frames total (causal-hold), `113.86 s`, peak GPU **`1,137.66 MiB`**.
  - Audio: `Wav2Vec2Model.last_hidden_state`, dim `768`, `Ta = [12, 28.0, 51]`, mean-pooled + fp16 seq cached.
  - Video: `auto_avsr` encoder-only, dim `768`, `Tv = [6, 14.0, 25]`, mean-pooled + fp16 seq cached.
  - Fit-only normalization computed exclusively from `480` fit recordings.
  - `pooled_features.npz` SHA-256: `5bbefbe2eb50262f87c219ad3d3eaabce8805fe2f13bd8b57ff1b7cae0cb5821`.

## 6. Independent Verification, Replay & Corruption Injection (`A3_11B0_VERIFY_VERIFIED`)
- **Zero production imports**, `0.29 s`, `pooled_features_sha256_verified=true`, `eval_media_absent_verified=true`.
- **Determinism replay (`12` representative fit/dev recs):** **`max_abs_diff_audio = 0.0`**, **`max_abs_diff_video = 0.0`**.
- **`7/7` actual corrupted inputs rejected for exact intended reasons:** `eval_speaker_leak`, `wrong_speaker_role`, `nonfinite_feature_error`, `right_pad_violation`, `fit_norm_leakage`, `nuisance_bound_violation`, `receipt_count_mismatch`.

## 7. Resources vs Caps
- **GPUs:** `1 × NVIDIA RTX A6000` (`<= 2` cap); total GPU time **`~0.06 GPU-h`** across both jobs (`<< 10.0` cap).
- **CPU:** `~7.0` CPU-core-h total (dominated by killed hung HiGHS `task-236` at `~6.8` core-h; fixed with pure-feasibility objective solving in `4.37 s`; `<< 30.0` cap).
- **Downloads:** `4.047 GiB` GRID + `1.308 GiB` encoders = **`~5.36 GiB`** (`<< 15.0` cap).
- **Private storage:** `acmmm-data/paper_a-a3_11b0/` `~14 GiB` + venv (`<< 40.0` cap).

## 8. Remaining Blockers
1. **Zenodo `3625687` speaker-label permutation (`alignments.zip` vs media)** — must be explicitly audited across all 20 fit + 3 dev speakers before full-cohort acquisition/training.
2. **`auto_avsr` LRS3-derived weight terms** — institutional/redistribution check required before public release or commercial use.
3. **`s21` missing video archive** on Zenodo (already excluded).
4. **Separate explicit authorization** required before any full-cohort download, classifier training, outcome scoring, or evaluation access.

## 9. Public Artifacts
[A3_11B0_FROZEN_SPEC.json](A3_11B0_FROZEN_SPEC.json) · [a3_11b0_acquire.py](a3_11b0_acquire.py) · [a3_11b0_fetch_encoders.py](a3_11b0_fetch_encoders.py) · [a3_11b0_build_pilot_blocks.py](a3_11b0_build_pilot_blocks.py) · [a3_11b0_build_pilot_blocks_v2.py](a3_11b0_build_pilot_blocks_v2.py) · [a3_11b0_extract.py](a3_11b0_extract.py) · [a3_11b0_extract.sbatch](a3_11b0_extract.sbatch) · [a3_11b0_verify.py](a3_11b0_verify.py) · receipts in `acmmm/paper_a/receipts/A3_11B0_*.json`.

**STOP after A3-11B0.** No classifier training, outcome scoring, evaluation media access, literature review, or redesign.
