# CMJ-0A Recording and Annotation QA Report

**Stage:** CMJ-0A Task 4  
**Scope:** all 130 authorized nonsealed HMC v1.1 recordings (90 `source_train`, 20 `validation`, 20 `dev_test`); no sealed-subject recordings/annotations accessed; no predictive metrics, preprocessing filter selection, normalization, subject exclusion, replacement, or partition changes performed.  
**Tooling:** `acmmm/paper_b/cmj0a/qa_recordings.py` (direct EDF/EDF+ header + TAL parser, direct signal memmap; no MNE dependency in production QA), `SealedGuard`; private full results `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/qa/qa_private_results_v1.json`; public aggregate `acmmm/paper_b/cmj0a/CMJ_0A_QA_SUMMARY.json`.  
**QA Slurm job:** `15456163` (`batch`, 4 CPUs, final run), wall `2:04.01`, actual process CPU `129.89 s`, Slurm allocated CPUTime `8:24` (`0.14 CPU-coreh`), Slurm MaxRSS `4,195,272 KB` (parent `/usr/bin/time` RSS `417,852 KB`). Earlier pre-tolerance-fix run `15456154` and its private receipts are preserved separately under `.../paper-b/cmj0a/qa/pre_tolerance_fix/` (see §5).

---

## 1. Completeness and EDF/header checks

- **Files audited:** **130/130** recordings with all three files present and readable: `edf` total `14,411,649,536 B`; `sleepscoring.edf` total `8,053,760 B`; `sleepscoring.txt` total `5,562,469 B` (total `14,425,265,765 B`, matching the acquisition receipt).
- **EDF headers:** `version == "0"` 130/130; fixed header/signal-header size check 130/130; exactly **8 signals** 130/130; record duration `1.0 s` 130/130; declared file size equals `header_bytes + n_records * record_bytes` 130/130.
- **Duration:** min `3.91778 h`, max `10.93028 h`, mean `7.51794 h` across the 130 recordings; native sampling rate **256.0 Hz** for every channel of every recording; uniform per-record grid across channels 130/130.
- **Cross-channel synchronization:** uniform 256 Hz sampling 130/130; uniform record grid across all 8 channels 130/130; all data finite 130/130; no differing per-channel sampling rates found.

## 2. Channel, unit, range and pre-filter metadata QA

- **Expected channel set/order:** all 130 recordings have the exact 8 native channels in expected order: `EEG F4-M1`, `EEG C4-M1`, `EEG O2-M1`, `EEG C3-M2`, `EMG chin`, `EOG E1-M2`, `EOG E2-M2`, `ECG` (`expected_set_match_count=130/130`; `expected_order_match_count=130/130`).
- **Physical units:** all channels in all 130 recordings report physical dimension `uV` (no unit anomalies).
- **Physical ranges:** EEG/EOG/chin EMG `[-800, 800] uV`; ECG `[-2400, 2400] uV`; digital range `[-32768, 32767]` across channels. All 256 Hz; EDF gain/offset interpreted by explicit physical-scale formula; no unit conversion or rescaling applied to files (only QA statistics).
- **Pre-filter metadata observed (unique strings per channel):**
  - EEG F4-M1, C4-M1, O2-M1, C3-M2, EOG E1-M2, EOG E2-M2: `HP:0.2Hz LP:35.0Hz` and `HP:0.2Hz LP:128.0Hz`.
  - EMG chin and ECG: `HP:1.0Hz LP:150.0Hz` and `HP:0.2Hz LP:1000.0Hz`.
  - Per-recording filter-cutoff counts are preserved in private QA results; no filtering was performed or selected.

## 3. Signal-level anomalies (recorded, not remediated)

QA flags are descriptive technical metrics; they are **not** exclusions or preprocessing decisions.

| Channel | Recordings with clipping | Max clipped fraction | Constant channels | Max flat-adjacent fraction | Recordings with jumps `|Δ| > 0.5×phys_range` | Total such jumps | Max `|Δ|` physical |
|---|---:|---:|---:|---:|---:|---:|---:|
| EEG F4-M1 | 109/130 | 0.04881 | 0 | 0.06933 | 24 | 4,398 | 1600 uV |
| EEG C4-M1 | 115/130 | 0.05597 | 0 | 0.06988 | 29 | 6,467 | 1600 uV |
| EEG O2-M1 | 121/130 | 0.07584 | 0 | 0.09532 | 31 | 3,313 | 1600 uV |
| EEG C3-M2 | 118/130 | 0.02247 | 0 | 0.06986 | 29 | 244 | 1600 uV |
| EMG chin | 118/130 | 0.04039 | 0 | 0.39424 | 89 | 577,869 | 1600 uV |
| EOG E1-M2 | 120/130 | 0.01096 | 0 | 0.06984 | 23 | 63,806 | 1600 uV |
| EOG E2-M2 | 125/130 | 0.01288 | 0 | 0.06980 | 21 | 4,152 | 1600 uV |
| ECG | 123/130 | **0.99995** | 0 | **0.99998** | 79 | 21,939 | 4800 uV |

- **Overall clipping:** all 130 recordings have at least one channel touching a digital/range extreme; total clipped samples `19,571,917 / 7,205,675,008` channel-samples = **0.27162%**. Every channel has 0 constant (whole-channel min=max) channels; 0 nonfinite samples; 0 constant channels.
- **Severe ECG anomalies (researcher attention):** `SN098` (`dev_test`) ECG is **99.9945% clipped** at digital max with flat-adjacent fraction `0.999982` (effectively near-constant/saturated); `SN036` (`source_train`) ECG is **74.04% clipped** with flat-adjacent fraction `0.74121`; `SN111` (`dev_test`) ECG is `4.97%` clipped. Other notable channel maxima: `SN032` (`source_train`) EEG O2-M1 `7.58%` clipped, EEG C4-M1 `5.60%`, EEG F4-M1 `4.88%`, EMG chin `4.04%`; `SN033` (`validation`) EEG C4-M1 `4.06%`; `SN022` (`source_train`) EMG chin `3.34%`. Full per-recording metrics are in the private QA results.
- **Discontinuities:** `119/130` recordings show at least one channel with an adjacent-sample jump exceeding half the channel's physical range (325 channel-recording flags total; EMG/ECG highest). The maximum physical jumps equal the full physical range (1600 uV EEG/EOG/EMG; 4800 uV ECG), consistent with extreme saturation/step transitions; the exact causes are not silently assigned.
- **Proposed technical remediation for researcher approval (not applied):** decide whether saturated/severely clipped ECG recordings (`SN098`, `SN036`, `SN111`) or high-clipping channels should be flagged/masked, excluded, or retained with missingness/quality indicators in the later protocol; define approved saturation/step handling and any per-recording quality memo before preprocessing/model use. **No subject was excluded, no recording replaced, no filter/normalization applied, and no data were altered in CMJ-0A.**

## 4. Annotation QA and stage schema

- **Text annotation files:** `130/130` expected CSV header (`Date, Time, Recording onset, Duration, Annotation, Linked channel`); `117,487` total annotation rows parsed; `0` malformed rows; `130/130` timestamp alignment within the documented `0.050001 s` tolerance (see §5 rounding note).
- **EDF+ scoring files:** `130/130` signal label list `["EDF Annotations"]`; `0` unparsed TAL blocks total; EDF+ annotations vs text annotations match structurally in **130/130** recordings by counts, descriptions, durations and onset within `0.050001 s` (text onset is rounded to 0.1 s; Time column and EDF+ TAL retain millisecond precision).
- **Epoch compatibility:** all recordings have stage rows with exact `30 s` duration (`stage_duration_30s_ok_count=130/130`) and contiguous `30 s` onset grid (`stage_grid_30s_ok_count=130/130`); no malformed or non-grid stage rows found.
- **Lights markers:** all 130 recordings contain exactly one `Lights off` and one `Lights on` marker with onset within recording bounds (`lights_marker_count_ok_count=130/130`, `lights_within_bounds_count=130/130`). `128/130` have duration `0` on markers; **2 recordings have nonzero marker duration**:
  - `SN034` (`source_train`): `Lights on` onset `26591.5 s` (text) / `26591.45 s` (EDF+ TAL), duration **`0.67 s`**; `Lights off` at `41.63 s` duration `0`.
  - `SN095` (`dev_test`): `Lights on` onset `25833.6 s` (text) / `25833.63 s` (EDF+ TAL), duration **`0.41 s`**; `Lights off` at `33.53 s` duration `0`.
  - Proposed remediation for researcher approval: determine whether nonzero `Lights on` duration is an annotation convention or data anomaly; CMJ-0A preserves both text and EDF+ values unchanged and does not zero/normalize them.
- **Source-training exact stage mapping (allowed inspection):** observed annotation strings follow `Sleep stage <code>`; exact source-training counts across 90 recordings are:

| Source-training code | Count |
|---|---:|
| `W` | 14,087 |
| `N1` | 8,956 |
| `N2` | 29,051 |
| `N3` | 16,515 |
| `R` | 12,089 |

  Only these five codes were observed in `source_train` (total `80,698` stage rows); no schema/unknown-code warnings occurred. These counts are **source-training only**.
- **Validation and development-test stage values withheld:** for the 20 validation and 20 development-test recordings, QA performed structural integrity and schema-prefix/epoch-grid checks only; no stage-value distributions, per-stage counts, or stage descriptions were collected/exposed in public summaries or receipts. Their structural checks passed 20/20 each (header, counts, durations, grid, lights, EDF+/text structural alignment); only the `SN095` lights-marker duration anomaly above is reported from `dev_test`.

## 5. Preserved failed/pre-fix attempt and parser tolerance finding

- First full QA run (`15456154`) produced seemingly 5 timestamp-alignment flags (`SN037`, `SN066`, `SN071`, `SN114`, `SN130`) at `max_abs_error_s = 0.05000000000291038`, just above a strict `0.05 s` float threshold. Root cause: text-file onset column is rounded to 0.1 s while the Time column/EDF+ TAL retain ms; true rounding bound is `0.05 s` and binary float comparison exceeded it by ~3e-12 s. No data discrepancy. The parser tolerance was corrected to `0.050001 s` (documented) and the full QA rerun (`15456163`) passed **130/130** timestamp alignment and **130/130** EDF+/text structural alignment. The pre-fix private results/log/public summary are preserved read-only under `.../paper-b/cmj0a/qa/pre_tolerance_fix/`; no raw data were changed.
- **No silent repair:** all anomalies above are reported for researcher review; no recording, annotation, partition, filter, normalization or exclusion was modified.
