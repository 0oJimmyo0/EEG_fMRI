# A3-11B1 Report — GRID Accessibility Pilot

**Date:** 2026-12-29 · **Status:** `A3_11B1_MAPPING_AUDIT_VERIFIED_WITH_B0_SP_TRUNCATION_NOTE` / `A3_11B1_TRAIN_COMPLETE` / `A3_11B1_VERIFY_VERIFIED`  
**Starting HEAD:** `a3dea2fee8afbe13dc07fb0126bd3592643547bd` (`codex/acmmm-audit`)  
**Scope:** Existing B0 pilot features only (`6` fit / `3` dev speakers; `10` eval sealed). `5` seeds `[42,1027,3407,67,666]`, uniform `AdamW(lr=0.001, wd=1e-4, fused=True)`, fixed `20` epochs, no dev-based tuning. Negative outcomes preserved honestly.

## 1. Pre-Score Independent Mapping & Provenance Audit
- **All `9/9` pilot speakers:** unique exact `1,000/1,000` bijection reconstructed from raw video zips, disk media, and `alignments.zip` (`5/9` permuted: `s6→s5, s13→s12, s18→s19, s28→s29, s29→s28`; `s1,s7,s16,s17` identical). Matches `grid_pilot_blocks_v2.json` exactly.
- **`624/624` V2 recordings:** exact word labels, 6-char codes, and timestamps (`max_ts_err = 0.00e+00`). `pooled_features.npz` SHA-256 verified (`5bbefbe2...`); zero eval media on disk.
- **New B0 data-hygiene finding (`10/624`, `1.60%`):** `8` fit + `2` dev recordings contain an HTK short-pause `'sp'` token between `cmd` and `col`. B0 filtered only `'sil'`, causing strictly early truncation at `sp_end` (`220–410 ms` shorter color segment; zero right-pad overshoot, zero future-word leakage). Existing B0 features were NOT modified; fix `'sp'` filter before full-cohort extraction.

## 2. Primary Model-by-Target Table (Speaker-Macro over 3 Dev Speakers, Mean over 5 Seeds)
Class balance: fit `1,920` directed pairs (`960/960` per target; `480` unique recs); dev `576` directed pairs (`288/288` per target; `144` unique recs).

| Target | Model | Dev AUROC (SD) | Dev Acc | Dev NLL | `U = ln2 - NLL` | Train AUROC | Gap (`tr-dv`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`cmd_mismatch`** | `AUDIO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6967` | `-0.0035` | `0.5000` | `+0.0000` |
| **`cmd_mismatch`** | `VIDEO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6969` | `-0.0037` | `0.5000` | `+0.0000` |
| **`cmd_mismatch`** | `ADD2` | `0.4975` (`0.0021`) | `0.4934` | `0.7005` | `-0.0073` | `0.4989` | `+0.0015` |
| **`cmd_mismatch`** | **`FUSE2`** | **`0.5548`** (`0.0144`) | `0.5354` | `0.7788` | **`-0.0857`** | `0.9580` | `+0.4032` |
| **`cmd_mismatch`** | `FUSE2 - ADD2` | **`+0.0573`** | — | — | `-0.0784` | — | — |
| **`col_mismatch`** | `AUDIO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6967` | `-0.0035` | `0.5000` | `+0.0000` |
| **`col_mismatch`** | `VIDEO_ONLY` | `0.5000` (`0.0000`) | `0.5000` | `0.6969` | `-0.0037` | `0.5000` | `+0.0000` |
| **`col_mismatch`** | `ADD2` | `0.4966` (`0.0038`) | `0.4906` | `0.7005` | `-0.0073` | `0.4996` | `+0.0029` |
| **`col_mismatch`** | **`FUSE2`** | **`0.6797`** (`0.0220`) | `0.6184` | `0.6645` | **`+0.0287`** | `0.9686` | `+0.2889` |
| **`col_mismatch`** | `FUSE2 - ADD2` | **`+0.1831`** | — | — | `+0.0360` | — | — |

### Primary Screening Gate Decisions (No Tuning; Diagnostics Excluded)
| Target | `FUSE2 AUROC >= .80` | `FUSE2 - ADD2 >= .10` | `U > 0` | **Primary Gate** | Timing `> .60` | Nuisance `> .60` |
|---|---|---|---|---|---|---|
| **`cmd_mismatch`** | **FAIL** (`0.5548`) | **FAIL** (`+0.0573`) | **FAIL** (`-0.0857`) | **FAIL (0/3)** | No (`0.5127`) | No (`0.5166`) |
| **`col_mismatch`** | **FAIL** (`0.6797`) | **PASS** (`+0.1831`) | **PASS** (`+0.0287`) | **FAIL (2/3)** | No (`0.5543`) | No (`0.5054`) |

### Per-Speaker `FUSE2` Breakdown (Mean over 5 Seeds)
- **`cmd_mismatch`:** `s13`: AUROC `0.5425` (`U=-0.1226`), `s18`: `0.5822` (`U=-0.0459`), `s28`: `0.5396` (`U=-0.0885`).
- **`col_mismatch`:** `s13`: AUROC `0.7108` (`U=+0.0534`), `s18`: `0.6478` (`U=+0.0118`), `s28`: `0.6807` (`U=+0.0208`).

## 3. Required Diagnostics (Strictly Separate from Primary Gates)

| Diagnostic | `cmd_mismatch` Dev AUROC / `U` | `col_mismatch` Dev AUROC / `U` |
|---|---|---|
| `timing_only` probe (no cmd/col/filename) | `0.5127` / `-0.0021` | `0.5543` / `+0.0013` |
| `nuisance_only` probe (no cmd/col/filename) | `0.5166` / `+0.0049` | `0.5054` / `-0.0006` |
| `4-bin` temporal `ADD2` (`dim=3072`) | `0.5022` / `-0.0073` | `0.5028` / `-0.0073` |
| `4-bin` temporal `FUSE2` (`dim=3072`) | `0.5344` / `-0.1330` (tr `0.9982`) | `0.6944` / `-0.0055` (tr `0.9972`) |
| `PM_linear` *(privileged posterior matching)* | `0.5970` / `-0.1283` | `0.7701` / `-0.0044` |
| `PM_mlp` *(privileged posterior matching)* | `0.6024` / `-0.2100` | `0.7779` / `-0.0193` |

### 4-Class Word Classifiers (Fit-Only Supervision, Chance = `0.25`)
| Probe | `cmd` Audio (tr / dev) | `cmd` Video (tr / dev) | `col` Audio (tr / dev) | `col` Video (tr / dev) |
|---|---|---|---|---|
| **Linear** | `0.5358` / **`0.3569`** | `0.9808` / **`0.8722`** | `0.6887` / **`0.5514`** | `0.9592` / **`0.8792`** |
| **Encoder-MLP** | `0.9200` / **`0.3625`** | `0.9992` / **`0.9083`** | `0.9275` / **`0.5806`** | `0.9975` / **`0.8722`** |

## 4. Root-Cause Diagnosis
1. **Primary bottleneck = `wav2vec2-base-960h` mean-pooled AUDIO accessibility, NOT fusion/optimization:**
   - `auto_avsr` video cleanly separates both words on unseen dev speakers (`87–91%` 4-class accuracy).
   - `wav2vec2-base-960h` mean-pooled audio barely exceeds `25%` chance on `cmd` (`35.7–36.3%` dev vs `92.0%` train) and reaches only `55.1–58.1%` dev on `col` (`92.8%` train).
   - Even **privileged** explicit posterior matching (`PM_mlp`) caps at `0.6024` (`cmd`) / `0.7779` (`col`).
2. **Severe 6-speaker overfitting:** `FUSE2` reaches `0.958–0.969` train AUROC (`+0.289` to `+0.403` train–dev gap); `4-bin` (`dim=3072`) worsens overfitting (`0.997–0.998` train, negative `U` on both targets) with only `+0.015` gain on `col` and `-0.020` on `cmd`.
3. **Zero shortcut leakage detected:** `AUDIO_ONLY`, `VIDEO_ONLY`, and `ADD2` sit at exact chance (`0.497–0.500`); both timing-only (`0.513–0.554`) and nuisance-only (`0.505–0.517`) probes stay well below the `0.60` flag threshold.

## 5. Independent Verification, Replay & Resources
- **`A3_11B1_VERIFY_VERIFIED`:** zero production imports; independently reconstructed dev labels/supports (`576` pairs) and all primary metrics from raw `alignments.zip`, V2 manifest, and private logits (**`max_metric_err = 0.00e+00`**).
- **Replay determinism (`seed=42`):** **`max_abs_diff = 0.000e+00`** across all `28` saved logit arrays.
- **`7/7` actual corrupted inputs rejected for exact intended reasons:** `eval_speaker_leak`, `wrong_speaker_role`, `label_reconstruction_mismatch`, `nonfinite_logits_error`, `metric_mismatch`, `gate_decision_mismatch`, `replay_determinism_mismatch`.
- **Resources vs caps:** `1 × A6000` (`5.92 s` train, `105.6 MiB` GPU, `<< 5 GPU-h`), CPU `< 0.05 core-h` (`<< 20`), additional private storage **`804 KiB`** (`<< 3 GiB`), `0` downloads/installs/eval access.

## 6. Remaining Blockers (Before Any Full-Cohort Stage)
1. **Primary gate failure (`0/3` `cmd`, `2/3` `col`):** mean-pooled `wav2vec2-base-960h` `last_hidden_state` under `6` fit speakers does NOT reach the `0.80` `FUSE2` AUROC screening threshold. Next step requires an explicit decision on audio representation (e.g., earlier/intermediate wav2vec2 layer or word-windowed/sub-segment audio pooling) and/or speaker count (`20` fit speakers).
2. **B0 `'sp'` early-truncation fix** (`10/624`, `1.60%`) required before full-cohort extraction.
3. **Zenodo `3625687` speaker-label permutation audit** across all `20 fit + 3 dev` speakers and `auto_avsr` LRS3 weight terms remain open from B0.

**STOP after A3-11B1.** No full-cohort acquisition, confirmatory experiments, tuning, or evaluation access.
