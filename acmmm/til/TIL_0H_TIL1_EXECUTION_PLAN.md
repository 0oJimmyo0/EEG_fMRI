# TIL-0H: Proposed TIL-1 Execution Plan

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11`  
**Status:** Proposed execution plan for researcher review; **TIL-1 has NOT started**.

---

## 1. Fixed TIL-1 Benchmark Panel (3 Distinct Measurement Families)

| # | Dataset & Family | Modalities | Official Domain Configuration | Train / Val / Eval Splits | Official Baseline Command & Source | Acquisition Manifest & Storage | Est. Compute (from TIL-0G) |
|---|---|---|---|---|---|---|---|
| 1 | **HUST Motor** (Physical Sensor, `6`-class fault diagnosis) | Triaxial Vibration (`1-D`) + Acoustic (`1-D`) | `4` rotational-speed domains: `D1 (5Hz)`, `D2 (10Hz)`, `D3 (20Hz)`, `D4 (30Hz)` | All 4 LODO folds (`3` source -> `1` target); source val = `200`/class/domain (`train_HUST_EMR.py`) | `MMDG_Benchmark/HUSTmotor/train_HUST_EMR.py -s D2 D3 D4 -t D1` | Raw `.txt` -> `Motor_Vib.mat` + `Motor_Aud.mat` (`~2–3 GB`) | `~1–2` CPUh or `<0.5` A6000 GPUh |
| 2 | **MMSA Cross-Dataset (`MOSI` + `CH-SIMS`)** (Affective Multimedia, binary/regression) | Text (`BERT-768`), Audio, Vision | Cross-dataset shift (`mosi -> sims` and `sims -> mosi`, or `+mosei` expansion) | Official MMSA `train` / `valid` for source; target `test` held out strictly for final eval | `MMDG_Benchmark/MMSA/train_MMSA_ERM.py --source_datasets mosi --target_dataset sims` | `mosi.pkl` (`~0.6 GB`) + `sims_unaligned_39.pkl` (`~1.2 GB`) = `~1.8 GB` | `~0.5–1.5` CPUh (`<0.5` GPUh) |
| 3 | **HAC (`Human-Animal-Cartoon`)** (Audiovisual Action, `7`-class) | RGB Video, Optical Flow, Audio Spectrogram | `3` species/visual domains: `Human`, `Animal`, `Cartoon` | Official `HAC_Splits/HAC_{train,test}_only_{dom}.csv` across all 3 LODO settings | `MMDG_Benchmark/Action recognition/train_ERM.py --dataset hac --num_class 7` | `hdong51/Human-Animal-Cartoon` (`~38.4 GB` full or `~4–6 GB` extracted features) | `~4–8` A6000 GPUh |

---

## 2. Prespecified Model Configurations, Evaluation Units & Limitations

- **Models (5 seeds `[0..4]`):** `unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap` (parameter-matched to `int_erm` within `<= 5%`), `int_erm`, `mro_adapted` (`routing.py`), and `emap_int_erm` (on `N <= 300` subsets).
- **Metrics & Statistical Units:** Primary risk $R_e$ (NLL, $\epsilon=10^{-7}$), operational interaction gain $G_e = R_e(f_{\text{add\_cap}}) - R_e(f_{\text{int}})$, transport loss $\Delta G = G_{\text{source\_val}} - G_{\text{target}}$, `bAcc`, `macro_f1`. Paired per-observation and per-group summaries (`group_id` = recording/video/session).
- **Diagnostic Interventions (TIL-0E):** Marginal degradation, class-conditional re-pairing, group-conditioned re-pairing, and temporal correspondence perturbation run only on authorized held-out diagnostics.
- **Dev vs Evaluation Separation:** All preprocessing, normalization, and `source_val` checkpoint selection use source domains only; target-domain evaluation runs once per frozen configuration with zero test-time adaptation.
- **Limitations:** `MROAdaptedClassifier` wraps `routing.py` without `python_tools`; `LSMI` is deferred to post-TIL-1 information-theoretic diagnostics; `EMAP` scales $O(N^2)$ and is restricted to `N <= 300` subsets.
