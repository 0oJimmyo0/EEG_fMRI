# TIL-0A: Historical Evidence and Reusable-Asset Ledger

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`ce3a08f1948bdbc40aacc5b92d1bb9a9ef06137b`)  
**Scope:** Read-only inventory across `MM-3A`, `MM-4A/B/C`, `MM-5C-R`, `MM-5C-Q`, `MM-5D`, `NC-0R`, `EV-1S..4B`, `GT-0`, `GT-1`, `GT-2`, and `GT-2-V`. All prior decisions (`D-071`..`D-085`) are preserved; no historical experiments were rerun.

---

## 1. Historical Evidence Ledger

### 1.1 Confirmed Empirical Observations
- **NATVIEW (`MM-3A`, `D-063`):** Only `DEV-0` (`K=13`) and `DEV-1` (`K=8`) met eligibility; `DEV-2` (`K=7`) and `DEV-3` (`K=5` + 98-sample residual) failed gallery floors.
- **`ds002725` (`MM-4A/B/C`, `D-065`..`D-067`):** `AllNuisance`-residualized `EEG -> ROI-450` LOSO retrieval collapsed to chance (`0.0978–0.1003` vs `0.0994` chance); `Motor_cursor` (`loso_r = 0.9435/0.9503`) drove apparent affect tracking.
- **`ds006040` Pooled NeuroPlatonic (`MM-5C-R`, `D-071`/`D-078`):** With corrected `%SC + DCT + motion` 445-ROI targets (`ROI_clean`), all `R6` retrieval (`0.1146–0.1236 < perm_null p95 0.1397`), continuous ROI prediction (`delta_r = -0.0026`), and `B=1..7` calibration curves were null/chance.
- **`ds006040` Task-Conditioned Qualification (`MM-5C-Q` -> `MM-5D`, `D-079`..`D-081`):** Exploratory `GRAD`-only `CB_pre_enc -> ROI_clean` on 8 dev subjects (`0.2934`) **failed prospective replication** on `sub-010..sub-017` (`0.2052` vs `0.2092` chance, `0.2111` 3-seed `CB_rand_enc`, `0.2235` `Timing_2D`, `0.2074` `EEG_bp_cov`, matched-gallery `GRAD–IMGRAD` interaction `+0.0065 ± 0.0245` SE).
- **`ds006040` Functional Complementarity (`NC-0R`, `D-076`):** On `vtc_c320__primary_7` (`N=7`), unimodal EEG showed modest signal (`N1_eeg = 0.02166`, `F1_nuis_eeg = 0.02028`), but multimodal `N3_fusion` (`0.02204`, `-0.0172` R², `3/7` wins) and `F3_nuis_fusion` (`0.02099`, `-0.0320` R², `4/7` wins) failed complementarity gates.
- **Evaluation Validity (`EV-1S..4B`, `D-072`):** Bilateral shared-ridge residualization (`xy_both`) induces a training-linked `HM^T != 0` design fingerprint under low $N_{\text{tr}}$ (`EV-2`: `+0.37097 ± 0.00617`; `Tranche 1` decoupled-fit drop `-0.22283 ± 0.00626`), while `6`-group calibration-fitted AR(1) resamplers fail nominal calibration (`18/200 = 9.0%` FPR).
- **Granularity-Aware Transfer (`GT-0..GT-2-V`, `D-082`..`D-085`):** Synthetic label-scarce (`GT-1`) showed `+0.1083` gain for event-level soft KD under `50%` cross-event mismatch (`0.9838` teacher), whereas real `CMU-MOSI` (`GT-2`/`GT-2-V`) failed (`0.5301` `event_level_soft` vs `0.5499` `supervised_event_agg` on `valid`; `0.5053` vs `0.5168` `strongest_student` on `dev_diag`).

### 1.2 Confirmed Implementation Defects (Historical & Repaired)
- **`MM-3A` (`D-063`):** Initial CBraMod extraction omitted `proj_out = nn.Identity()`.
- **`MM-4B` (`D-066`):** `xy_both` shared-design residualization inflated null MRR (`0.6558`/`0.9558`).
- **`MM-5C` (`RA-0`, `D-077`):** Raw unnormalized BOLD intensity (`D1`), coefficient-truncated ridge instead of exact RRR (`D2`), and fMRI-side HRF weighting (`D4`) — all repaired and re-evaluated in `MM-5C-R` (`D-078`).
- **`NC-0` (`NC-0A`, `D-075`):** Behavioral VTC `comment_320` vs `literal_1120` discrepancy, future-dependent history normalization, and raw ROI intensity — repaired in `NC-0R` (`D-076`).
- **`GT-2` (`GT-2-V`, `D-085`):** Mismatched hard (`80%`) vs soft (`100%`) auxiliary masks, silent fallback on empty `conf_unlab`, `wd=1e-2` vs `1e-4`, and un-replayed gates — repaired in `gt2v_repair.py`.

### 1.3 Scientific Limitations & Unverified Explanatory Hypotheses
- **Limitations:** `ds006040` (`N=8` dev, `32` runs) has high physiological/timing confounds (`Timing_2D`, `N1_tech_25D`) and low cross-subject EEG–BOLD SNR; `CMU-MOSI` (`mosi_raw.pkl`) has weak word-level GloVe teacher SNR (`0.5381` `inst_bacc`), class-0 teacher error (`0.5581`), and low text–audio agreement (`0.4029`).
- **Unverified Hypotheses:** Whether *non-additive predictive interactions* (as opposed to cross-modal retrieval or cross-modal distillation) exist and transport across natural environments in multimodal datasets with genuine cross-modal synergy (e.g., audiovisual/physical-sensor benchmarks).

---

## 2. Reusable Assets Inventory (Verified Provenance)

| Asset | Location (Outside Git) | Size / SHA-256 | Observation & Provenance Contract | Intended TIL Role |
|---|---|---|---|---|
| **`ds006040` Dev CPU Features** | `acmmm-data/ds006040-mm5bo/derived/mm5c_cpu_features_private.npz` | `124,303,302` B / `6d2badd82da33ddd4d2be20582fda9526107de28667d69a26fb8c664d34aae1a` | `8` dev subjects (`sub-001,002,004..009`), `269` windows, `285-D` EEG `bp+cov`, `25-D` nuisance, `candidate_starts` | Smoke-test EEG features & nuisance/timing metadata |
| **`ds006040` Dev Native GPU Tokens** | `acmmm-data/ds006040-mm5bo/derived/mm5c_gpu_native_tokens_private.npz` | `546,511,931` B (`522M`) | Native unpooled CBraMod `[N,19,30,200]` (`enc` & `proj`) + SwiFT `[N,288,2,2,2,20]` | Smoke-test frozen foundation representations |
| **`ds006040` Corrected ROI Cache** | `acmmm-data/ds006040-mm5bo/derived/mm5cr_roi_psc_detrended_v1_private.npz` | `965,426` B / `7e22ef69b7148b0ff259b5f486dbc91683b9d38e81199aea69285a82d1cb8d4c` | Bound to `mm5c_cpu_features_private.npz`; `%SC + DCT + motion` `445-ROI` (`269` windows), `kept_start_idx` | Smoke-test fMRI ROI targets & run/window IDs |
| **`ds006040` Behavioral Targets** | `acmmm-data/ds006040-mm5bo/derived/nc0r_beh_targets_v2_private.npz` | `51,669` B | Source-faithful `comment_320` VTC & causal history (`GRADON` windows) | Optional smoke-test behavioral target |
| **MultiBench `CMU-MOSI` Processed** | `acmmm-data/gt2-mosi/mosi_raw.pkl` | `357,186,706` B / `5b8a29b2a603ce37611117d088570369c35246f843dade8865ff59cc5ee6f338` | `train` (`52` vids, `1,283` segs), `text (50,300)`, `audio (50,74)`, `vision (50,35)`, `id`, `labels` | Smoke-test `train`-only video-disjoint splits |
| **Repo Utilities (`acmmm/qa/`)** | `gt0_benchmark.py`, `gt1_reference.py`, `gt2_mosi_data.py`, `mm5cr_roi_prep.py`, `mm5cq_independent_replay.py` | Tracked in Git (`ce3a08f`) | Verified synthetic latent generators, group-disjoint splits, independent replay | Reuse/adapt into `acmmm/til/` |

---

## 3. Untouched / Sealed Evaluation Resources (Prohibited Access)

- **`CMU-MOSI` `mosi_raw['test']` (`31` videos):** Sealed; never opened. (`mosi_raw['valid']` `214` segs previously observed in `GT-2`, must NOT be rescored in `TIL-0`).
- **`ds006040` `sub-018..sub-029` (`12` subjects):** Unacquired and sealed. (`sub-010..sub-017` previously observed in `MM-5D`, must NOT be rescored in `TIL-0`).
- **NATVIEW reserved (`2` subjects) & NeuroBOLT locked (`5` subjects):** Sealed and untouched.
- **External datasets (`HUST Motor`, `HAC`, `CH-SIMS`, `CMU-MOSEI`, `AVE`):** Metadata-only qualification in `TIL-0B`; `0` payload downloads in `TIL-0`.

**Gate A Check:** All historical decisions preserved; sealed vs reusable resources strictly separated; provenance & hashes recorded -> **GATE A PASS**.
