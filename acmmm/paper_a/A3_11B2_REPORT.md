# A3-11B2 Report — Audio Accessibility & Underestimation Audit

**Date:** 2026-12-29 · **Status:** `A3_11B2_EXTRACT_AUDIT_VERIFIED` / `A3_11B2_TRAIN_COMPLETE` / `A3_11B2_VERIFY_VERIFIED`  
**Starting HEAD:** `f798de66cdef78e691ae18f005062d91af808f83` (`codex/acmmm-audit`)  
**Scope:** Existing `6` fit + `3` dev pilot speakers (`10` eval sealed), `5` seeds `[42,1027,3407,67,666]`, B0/B1 preserved unmodified. Negative primary gates preserved honestly; no dev-based selection or post-hoc tuning.

## 1. `'sp'` Extraction Correction & Corrected B1 Replay
- **Fixed alignment filter** (`t[2] not in ('sil', 'sp')`) across all `624` pilot recordings; re-extracted the `10` affected recordings (`8` fit, `2` dev) for both audio and video (`right_overshoot_ms = 0.0`).
- **Corrected B1 delta vs historical B1 (`L12 mean`):**
  - `cmd_mismatch`: `FUSE2 AUROC -0.0107`, `U -0.0059`; `ADD2 +0.0008`; `AUDIO_ONLY/VIDEO_ONLY 0.0000`.
  - `col_mismatch`: `FUSE2 AUROC +0.0160`, `U +0.0153`; `ADD2 +0.0002`; `AUDIO_ONLY/VIDEO_ONLY 0.0000`.

## 2. Official `wav2vec2-base-960h` Audio Fidelity Audit
- **`hidden_states[12]` vs `last_hidden_state`:** **`0.00e+00`** exact parity (`13` hidden states: `0=feat_proj, 1..12=transformer layers`).
- **Official `Wav2Vec2FeatureExtractor` (`do_normalize=True`, `sr=16000`) vs B0 manual `std`:** max waveform diff `1.06e-03`, max unaffected `L12` mean diff `4.56e-03` (minor `ddof=1` vs `ddof=0` nuance, not a bug).
- **Local CTC diagnostic:** `lm_head` present in `model.safetensors` (`212` keys), but **`vocab.json` is NOT cached locally** → `ctc_runnable_without_download = false` (no downloads authorized).

## 3. Fit-Only 6-Speaker LOSO Layer / Pooling / Regularization CV (`75` Configs, Zero Dev Access)
Closed-form L2-regularized one-vs-rest Ridge with intercept, fold-local standardization, `alpha in [0.01, 0.1, 1, 10, 100]`. **Every `(layer, pooling)` pair peaked at `alpha=100.0`** (strong under-regularization at small `alpha`).

| Layer | `mean` (768-d) cmd / col / **mean** | `2bin` (1536-d) cmd / col / **mean** | `4bin` (3072-d) cmd / col / **mean** |
|---|---:|---:|---:|
| **`L3`** | `0.3500` / `0.6458` / `0.4979` | `0.3583` / `0.6729` / `0.5156` | `0.3854` / `0.6792` / `0.5323` |
| **`L6`** | `0.4021` / `0.7396` / `0.5708` | `0.3896` / `0.7479` / `0.5687` | `0.3667` / `0.7708` / `0.5687` |
| **`L9`** | `0.3562` / `0.6750` / `0.5156` | `0.3750` / `0.6917` / `0.5333` | `0.3479` / `0.7021` / `0.5250` |
| **`L12`** | `0.3312` / `0.6646` / `0.4979` | `0.3333` / `0.6458` / `0.4896` | `0.3292` / `0.6188` / `0.4740` |
| **`mean6_9`** | `0.3854` / `0.7104` / `0.5479` | `0.4042` / `0.7312` / `0.5677` | **`0.4042` / `0.7542` / `0.5792`** |

- **Selected by frozen tie-break rule (zero dev access):** **`mean6_9`, `4bin` (`3072-d`), `alpha=100.0`** (`+0.0813` mean LOSO acc over `L12 mean`).

## 4. Privileged Word-Accessibility Diagnostics (Separate from Primary Gates)
- **Ground-truth word-boundary RF pooling (`stride=320, rf=400`, `alpha=100.0`):** `mean6_9` yields `LOSO cmd=0.4062 / col=0.6063`, `DEV cmd=0.4028 / col=0.6319` (`L12`: `0.3229 / 0.4542` LOSO) — `col` word-only pooling performs *worse* than full-crop `4bin` (`0.7542`).
- **Within-speaker 5-fold CV vs 6-speaker LOSO (`4bin`, `alpha=100.0`):** `mean6_9` `cmd` drops **`0.4958 → 0.4042`** (`-0.0916` speaker gap), while `col` stays strong cross-speaker (`0.6854 → 0.7542`).
- **B2 word classifiers (`mean6_9_4bin` audio vs `sp`-corrected `768-d` video, 4-class dev acc):**
  - `cmd`: audio **`0.4347` lin / `0.4167` mlp** (vs B1 `0.3569 / 0.3625`); video `0.8667 / 0.9125`.
  - `col`: audio **`0.6986` lin / `0.7417` mlp** (vs B1 `0.5514 / 0.5806`); video `0.8778 / 0.8861`.
- **Privileged posterior matching (`mean6_9_4bin`):** `cmd`: `PM_lin=0.6712 / PM_mlp=0.6760`; **`col`: `PM_lin=0.8290 / PM_mlp=0.8445`**.

## 5. B2 Interaction Models (`mean6_9_4bin` Audio + Unchanged B1 Video, Asymmetric Dims)
Parameter counts (zero padding leakage): `AUDIO_ONLY=200,962`, `VIDEO_ONLY=53,506`, `ADD2=254,468`, `FUSE2=262,594`.

| Target | Model | Dev AUROC (SD) | Acc | NLL | `U` | Train AUROC | Gap | Per-Speaker AUROC (`s13 / s18 / s28`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`cmd_mismatch`** | `AUDIO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6963` | `-0.0032` | `0.5000` | `+0.0000` | `0.500 / 0.500 / 0.500` |
| **`cmd_mismatch`** | `VIDEO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6971` | `-0.0039` | `0.5000` | `+0.0000` | `0.500 / 0.500 / 0.500` |
| **`cmd_mismatch`** | `ADD2` | `0.5014` (`0.0057`) | `0.5042` | `0.7014` | `-0.0083` | `0.4998` | `-0.0016` | `0.501 / 0.501 / 0.503` |
| **`cmd_mismatch`** | **`FUSE2`** | **`0.5747`** (`0.0222`) | `0.5573` | `0.8237` | **`-0.1306`** | `0.9995` | `+0.4248` | `0.623 / 0.412 / 0.690` |
| **`col_mismatch`** | `AUDIO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6963` | `-0.0032` | `0.5000` | `+0.0000` | `0.500 / 0.500 / 0.500` |
| **`col_mismatch`** | `VIDEO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6971` | `-0.0039` | `0.5000` | `+0.0000` | `0.500 / 0.500 / 0.500` |
| **`col_mismatch`** | `ADD2` | `0.4979` (`0.0050`) | `0.5007` | `0.7014` | `-0.0083` | `0.5012` | `+0.0032` | `0.500 / 0.496 / 0.498` |
| **`col_mismatch`** | **`FUSE2`** | **`0.7544`** (`0.0179`) | `0.6708` | `0.6208` | **`+0.0724`** | `0.9997` | `+0.2453` | `0.791 / 0.765 / 0.707` |

- **Primary gates (unchanged):** `cmd_mismatch` **FAIL (0/3)** (`d=+0.0733`, `U=-0.1306`); `col_mismatch` **FAIL (2/3)** (`AUROC=0.7544 < 0.80`, **`d=+0.2565 >= 0.10` PASS**, **`U=+0.0724 > 0` PASS**).
- **Shortcut/nuisance flags (`> 0.60`):** **None** (`timing_only`: `0.5197 / 0.5504`, `nuisance_only`: `0.5166 / 0.5054`).

## 6. Demonstrated Findings vs Hypotheses
- **Demonstrated:** `wav2vec2-base-960h` **`L12` severely underestimated `col` audio accessibility**; switching purely via fit-only 6-speaker LOSO to **`mean6_9_4bin`** jumped `col` audio word dev acc `58.1%→74.2%`, privileged `PM_mlp` `0.778→0.845`, and `FUSE2 AUROC` **`0.6797→0.7544` (`+0.0747`)** with **`U=+0.0724`** and **`FUSE2−ADD2=+0.2565`**.
- **Demonstrated:** `cmd` remains audio-limited (`43.5%` dev acc, `PM_mlp=0.6760`, `s18` drops to `0.412`), with massive 6-speaker overfitting (`train AUROC = 0.9995–0.9997`).
- **Hypothesis (untested):** scaling from `6` to `20` fit speakers and adding stronger regularization (`alpha >= 100` / higher weight decay) may close the remaining `0.046` gap on `col` (`0.7544 → ≥0.80`) and improve `cmd`.

## 7. Verification, Replay & Resources
- **`A3_11B2_VERIFY_VERIFIED`:** zero production imports, **`max_metric_err = 0.00e+00`**, extraction replay **`0.000e+00`** (`12` recs), training replay **`0.000e+00`** (`28` arrays), **`7/7` exact-reason mutations rejected** (`eval_speaker_leak`, `selection_decision_mismatch`, `nonfinite_logits_error`, `metric_mismatch`, `gate_decision_mismatch`, `replay_determinism_mismatch`, `cv_grid_incomplete`).
- **Resources:** `1 × A6000` (`36.7 s` total, `<< 5 GPU-h`), CPU `< 0.05 core-h` (`<< 20`), additional private storage **`102 MiB`** (`<< 5 GiB`), `0` downloads/installs/eval access.

## 8. Remaining Bottlenecks
1. `cmd_mismatch` audio accessibility (`43.5%` dev word acc, `FUSE2=0.5747`).
2. `col_mismatch` `FUSE2=0.7544` sits `0.046` below `0.80` under `6` fit speakers (`tr=0.9997` overfitting; privileged `PM_mlp=0.8445` proves signal is present).
3. Local CTC diagnostic blocked only by uncached `vocab.json` (no downloads).
4. Zenodo `3625687` speaker-label permutation audit across all `20 fit + 3 dev` speakers and `auto_avsr` LRS3 weight terms remain open from B0.

**STOP after A3-11B2.** No full-cohort expansion, downloads, or post-hoc tuning.
