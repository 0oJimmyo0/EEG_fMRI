# TIL-0B: Multi-Dataset Feasibility Matrix & Proposed TIL-1 Acquisition Manifest

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`9ca600e`)  
**Scope:** Metadata-only qualification for external datasets (`0` new payloads downloaded).

---

## 1. Dataset Feasibility Matrix (7 Candidates Across 4 Families)

| Dataset | Source & License | Modalities | Prediction Task | Samples & Independent Groups | Natural Environments / Official Domains | Features / Raw Req & Cost | Leakage / Shortcut Risks | Additive vs Interaction Suitability | TIL-0 Status |
|---|---|---|---|---|---|---|---|---|---|
| **1. CMU-MOSI (MultiBench)** | `pliang279/MultiBench` (MIT) | Text (GloVe `300-D`), Audio (COVAREP `74-D`), Vision (`35-D`) | Binary sentiment (`>0` vs `<=0`) | `2,199` segs (`1,283` train / `214` valid / `686` test); `93` speaker videos | Video/speaker-disjoint splits (`52/10/31` videos); *not* an established multi-domain DG benchmark | Already local (`341M` `mosi_raw.pkl`); `0` B new transfer; CPU-only | Speaker/video leakage if segment-split; weak audio-text alignment | Low interaction headroom in `audio+text` (text dominates) | **IMMEDIATE SMOKE TEST (`train` only)** |
| **2. ds006040 (gradCPT EEG-fMRI)** | OpenNeuro `ds006040` v1.0.2 (CC0) | EEG (`285-D` `bp+cov`, CBraMod tokens), fMRI (`445-ROI` `%SC`, SwiFT tokens) | Task state (`GRAD` vs `IMGRAD`) or behavioral VTC | `8` dev subjects (`269` windows, `32` runs); `12` sealed (`sub-018..029`) | Cross-participant LOSO; runs (`GRAD`/`IMGRAD`) confounded with condition | Already local (`ds006040-mm5bo/`); `0` B new transfer; CPU-only | `Timing_2D`, `N1_tech_25D` motion/ECG shortcuts; run=condition confound | Low cross-subject synergy (`NC-0R`/`MM-5D` negative) | **IMMEDIATE SMOKE TEST (`8` dev only)** |
| **3. HUST Motor** | `MMDG_Benchmark/HUSTmotor` (Academic) | Triaxial Vibration (`3-ch` -> `1-D`) + Acoustic (`1-ch`) | `6`-class motor fault diagnosis (`H, BF, BOW, BROKEN, MISAL, UNBAL`) | Continuous 1D recordings across `4` speeds × `6` states; segmented windows (`2,048` pts) | **4 physical speeds:** `D1` (`5 Hz`), `D2` (`10 Hz`), `D3` (`20 Hz`), `D4` (`30 Hz`); LODO (`3 -> 1`) | Raw `.txt` -> `Motor_Vib.mat` + `Motor_Aud.mat` (`~1.5–3 GB`); CPU or `<1` A6000 GPUh | Overlapping window leakage if train/val split after windowing | **HIGH:** physical vibration–acoustic coupling shifts across speed domains | **PRIMARY TIL-1 CANDIDATE (Physical Sensor)** |
| **4. HAC (Human-Animal-Cartoon)** | HuggingFace `hdong51/Human-Animal-Cartoon` (`MMDG_Benchmark`) | RGB Video, Optical Flow, Audio (`spectrogram`) | `7`-class action recognition (`Sleeping`, `Watching TV`, `Eating`, `Drinking`, `Swimming`, `Running`, `Opening door`) | `3,381` clips (~`1,000`/domain) | **3 visual/species domains:** `Human`, `Animal`, `Cartoon`; official `HAC_Splits` | `~38.4 GB` full repo (or feature-extracted subset); needs A6000 GPU (`~4–8` GPUh) | Visual background shortcuts; cartoon audio synthetic/absent | **HIGH:** audio–visual interaction reliability changes across `Human -> Cartoon` | **PRIMARY TIL-1 CANDIDATE (Multimedia)** |
| **5. CH-SIMS (MMSA)** | `MMSA` (`MMDG_Benchmark/MMSA`) | Text (`BERT-768`), Audio (`33-D`), Vision (`709-D`) | Sentiment regression/classification (`[-1, 1]`) | `2,281` clips (`1,368` / `456` / `457`) | Cross-dataset MMSA DG (`mosi + mosei -> sims`, or `sims -> mosi`) | `~1.2 GB` `sims_unaligned_39.pkl`; `~1` CPUh or `<0.5` GPUh | Language shift (`Chinese` `sims` vs `English` `mosi/mosei`) | **HIGH:** cross-lingual/cross-dataset sentiment shift | **EXPANSION TIL-1 CANDIDATE (Multimedia)** |
| **6. CMU-MOSEI (MMSA)** | `MMSA` (`MMDG_Benchmark/MMSA`) | Text (`BERT-768`), Audio (`74-D`), Vision (`35-D`) | Sentiment (`[-3, 3]`) | `22,856` clips (`16,326` / `1,871` / `4,659`) | Cross-dataset MMSA DG (`mosi + sims -> mosei`) | `~13.7 GB` `mosei_unaligned_50.pkl`; `~2–4` A6000 GPUh | Speaker overlap if ungrouped; large storage (`13.7 GB`) | Medium-High (large-scale affective benchmark) | **EXPANSION (Storage-heavy)** |
| **7. AVE** | Public Audio-Visual Event (`28` classes) | Audio + RGB Video | Audio-visual event localization / classification | `4,143` 10-s videos | Cross-environment / modality-corruption stress tests | `~15–25 GB` raw videos; `~4–8` GPUh | Single benchmark without native multi-domain DG splits | Medium (audiovisual event) | **DEFERRED EXPANSION** |

---

## 2. Gate B Verification & Proposed TIL-1 Execution Panel

- **Gate B Checks:**
  1. `>= 3` dataset families with executable benchmark paths: **PASS** (Affective Multimedia: `CMU-MOSI`/`CH-SIMS`, Audiovisual Action: `HAC`, Physical Sensor: `HUST Motor`, Neural: `ds006040`).
  2. `>= 1` multimedia + `>= 1` physical-sensor feasible: **PASS** (`CH-SIMS` + `HAC` for multimedia; `HUST Motor` for physical sensor).
  3. Official baselines & adaptations documented: **PASS** (`MMDG_Benchmark` ERM, `MRO` adapted wrapper, `EMAP` exact projection).
  4. Zero sealed data accessed & zero external payloads acquired: **PASS**.
  5. Resource compatibility (`/panfs/accrepfs.vampire` has `1.9P` free; A6000 GPUs available): **PASS**.

- **Proposed TIL-1 Panel (for subsequent approval only — NOT started in TIL-0):**
  1. **HUST Motor** (`D1..D4` LODO physical sensor, `~2 GB` storage, `< 1` A6000 GPUh).
  2. **MMSA Cross-Dataset (`MOSI` + `MOSEI` / `CH-SIMS`)** (`~1.8 GB` for `mosi.pkl` + `sims.pkl`, `< 1` A6000 GPUh; or `+13.7 GB` if `mosei.pkl` included).
  3. **HAC** (`Human` / `Animal` / `Cartoon` audiovisual DG, `~38.4 GB` or pre-extracted features, `~4–8` A6000 GPUh).
