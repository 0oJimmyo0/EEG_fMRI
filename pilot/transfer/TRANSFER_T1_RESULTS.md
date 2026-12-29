# T1-E Scientific Results (Training Partition, 12 Participants / 15 Scans)

All metrics are participant-macro, ROI-macro averages over the 4 participant-grouped outer folds (501 common evaluated frames 33–533 inclusive, 64 ordered DiFuMo-64 ROIs). No development or locked-test data were accessed.

## 1. Primary Result (RQ1: F1 Band Power vs. F5 Pretrained CBraMod, Q0 vs. Q3 0.05 Hz)

- **Q0 (Identity):** F1 NMSE = `0.929715` (`r = 0.3130`), F5 NMSE = `0.929606` (`r = 0.2836`); F5 < F1 in **5 / 12** participants.
- **Q3 (0.05 Hz low-pass):** F1 NMSE = `0.934819` (`r = 0.3181`), F5 NMSE = `0.922381` (`r = 0.2899`).
- **Difference-in-differences (`DID = (NMSE_band,0.05 - NMSE_CBraMod,0.05) - (NMSE_band,0 - NMSE_CBraMod,0)`):**
  - **Mean DID:** `+0.012329`
  - **Descriptive 10,000-draw fixed-OOF participant bootstrap 95% interval:** `[+0.000659, +0.026101]` (caveat: dependent CV fits, only 12 participant clusters)
  - **Prespecified `abs(DID) >= 0.02` practical screen:** **FAIL** (`0.012329 < 0.02`)

## 2. Incremental Pretrained Utility (RQ2: F7 vs. Strongest Conventional Reference)

Across all 4 outer folds and all 4 target operators, `F1_band_power` was selected by inner CV as `strongest_conventional`.

| Comparison | Ref NMSE (F1) | F7 NMSE | Macro Rel. Gain `G` | Mean Part. Rel. Gain | Participants Improved | Screen (>=2% & >=9/12) |
|---|---:|---:|---:|---:|---:|---|
| F7 vs. Strongest Conv. (Q0) | `0.929715` | `0.938426` | `-0.94%` (`-0.009369`) | `-0.98%` | `5 / 12` | **FAIL** |
| F7 vs. Strongest Conv. (Q3 0.05 Hz) | `0.934819` | `0.952909` | `-1.94%` (`-0.019351`) | `-1.96%` | `3 / 12` | **FAIL** |

- F8 (`band_power + covariance + random_cbramod`) achieved NMSE `0.931872` at Q0 and `0.940875` at Q3, outperforming F7 (`0.938426` and `0.952909`) in both conditions.

## 3. Target-Specific Fitting vs. Native-Fit-then-Filter (RQ3 at Q3 = 0.05 Hz)

Across **all 8 feature families**, `native_then_filter` outperformed `direct` target-specific fitting at 0.05 Hz.

| Family | Direct NMSE (r) | Native-then-Filter NMSE (r) | Fixed-Native-HP NMSE (r) | Macro Gain `G` (Direct vs. Post) | Direct Better | Screen (>=2%) |
|---|---:|---:|---:|---:|---:|---|
| F1_band_power | `0.934819` (`0.3181`) | `0.905169` (`0.3637`) | `0.934819` (`0.3181`) | `-3.28%` | `0 / 12` | **FAIL** |
| F2_covariance | `0.973763` (`0.2795`) | `0.948028` (`0.3191`) | `0.959695` (`0.2859`) | `-2.71%` | `1 / 12` | **FAIL** |
| F3_band_power_covariance | `0.934819` (`0.3181`) | `0.905169` (`0.3637`) | `0.934819` (`0.3181`) | `-3.28%` | `0 / 12` | **FAIL** |
| F4_random_cbramod | `0.952467` (`0.2077`) | `0.934941` (`0.2564`) | `0.952467` (`0.2077`) | `-1.87%` | `0 / 12` | **FAIL** |
| F5_pretrained_cbramod | `0.922381` (`0.2899`) | `0.901524` (`0.3347`) | `0.922381` (`0.2899`) | `-2.31%` | `0 / 12` | **FAIL** |
| F6_pretrained_labram | `0.928865` (`0.2698`) | `0.909868` (`0.3228`) | `0.928865` (`0.2698`) | `-2.09%` | `0 / 12` | **FAIL** |
| F7_conv_pretrained_cbramod | `0.952909` (`0.3120`) | `0.916532` (`0.3547`) | `0.946056` (`0.3080`) | `-3.97%` | `0 / 12` | **FAIL** |
| F8_conv_random_cbramod | `0.940875` (`0.3056`) | `0.908208` (`0.3575`) | `0.937745` (`0.3122`) | `-3.60%` | `1 / 12` | **FAIL** |

## 4. Full F1–F8 × Operator Direct Results

| Family | Q0.0 NMSE (r) | Q0.15 NMSE (r) | Q0.10 NMSE (r) | Q0.05 NMSE (r) |
|---|---:|---:|---:|---:|
| training_mean | `1.001382` (`0.0000`) | `0.995874` (`0.0000`) | `0.995143` (`0.0000`) | `0.997968` (`0.0000`) |
| F1_band_power | `0.929715` (`0.3130`) | `0.918850` (`0.3175`) | `0.914126` (`0.3237`) | `0.934819` (`0.3181`) |
| F2_covariance | `0.958523` (`0.2747`) | `0.949328` (`0.2810`) | `0.945066` (`0.2902`) | `0.973763` (`0.2795`) |
| F3_band_power_covariance | `0.929715` (`0.3130`) | `0.918850` (`0.3175`) | `0.914126` (`0.3237`) | `0.934819` (`0.3181`) |
| F4_random_cbramod | `0.957804` (`0.2071`) | `0.947959` (`0.2136`) | `0.943317` (`0.2202`) | `0.952467` (`0.2077`) |
| F5_pretrained_cbramod | `0.929606` (`0.2836`) | `0.918316` (`0.2893`) | `0.912417` (`0.2956`) | `0.922381` (`0.2899`) |
| F6_pretrained_labram | `0.935250` (`0.2666`) | `0.924297` (`0.2743`) | `0.918437` (`0.2825`) | `0.928865` (`0.2698`) |
| F7_conv_pretrained_cbramod | `0.938426` (`0.3045`) | `0.927889` (`0.3092`) | `0.923575` (`0.3155`) | `0.952909` (`0.3120`) |
| F8_conv_random_cbramod | `0.931872` (`0.3088`) | `0.921144` (`0.3132`) | `0.917002` (`0.3185`) | `0.940875` (`0.3056`) |

## 5. Timing Controls (±30 TR Nonwrapping Shifts)

At Q0 (identity): aligned NMSE `0.9296–0.9384` (`r = 0.267–0.313`) degraded to `1.0343–1.1041` (`r = -0.0009` to `+0.0403`) under ±30-TR shifts. At Q3 (0.05 Hz): aligned NMSE `0.9224–0.9529` (`r = 0.270–0.318`) degraded to `1.0356–1.1372` (`r = -0.0150` to `+0.0403`).
