# TIL-0 Final Qualification Report

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`)  
**Final Status:** **`TIL-0 QUALIFIED FOR TIL-1`** (`D-086`)

---

## 1. Gate-by-Gate Summary (Gates A–G)

| Stage / Gate | Deliverable | Key Verification & Outcome | Status |
|---|---|---|---|
| **TIL-0A (Gate A)** | [TIL_0A_HISTORICAL_EVIDENCE_AND_ASSET_LEDGER.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/TIL_0A_HISTORICAL_EVIDENCE_AND_ASSET_LEDGER.md) | Preserved `D-071`..`D-085`; inventoried `ds006040` (`mm5c_cpu`, `mm5c_gpu`, `mm5cr_roi`) and `mosi_raw.pkl`; sealed data untouched (`9ca600e`). | **PASS** |
| **TIL-0B (Gate B)** | [TIL_0B_SOURCE_IMPLEMENTATION_MAP.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/TIL_0B_SOURCE_IMPLEMENTATION_MAP.md), [TIL_0B_DATASET_FEASIBILITY_MATRIX.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/TIL_0B_DATASET_FEASIBILITY_MATRIX.md) | Pinned `MMDG_Benchmark` (`82180e88...`), `MRO` (`937c9ca6...`), `EMAP` (`b14bed3d...`), `LSMI` (`13e4db2e...`), `MultiBench` (`49f9be22...`); qualified 7 datasets across 4 families (`713a09e`). | **PASS** |
| **TIL-0C (Gate C)** | [TIL_0C_MATHEMATICAL_AND_EVALUATION_CONTRACT.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/protocols/TIL_0C_MATHEMATICAL_AND_EVALUATION_CONTRACT.md) | Froze $f_A, f_B, f_{\text{add}}^{\text{indep}}, f_{\text{add}}^{\text{joint}}, f_{\text{add}}^{\text{cap}}, f_{\text{int}}, \text{MRO}, \text{EMAP}$, $G_e$, and $\Delta G$ (`6d84671`). | **PASS** |
| **TIL-0D/E/F (Gates D/F)** | [schema.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/protocols/schema.py), [models.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/baselines/models.py), [interventions.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/diagnostics/interventions.py), [fixtures.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/verification/fixtures.py), [test_til0.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/tests/test_til0.py) | Fail-closed group-leakage & official-path guards; exact stratum preservation; all 5 synthetic fixtures (additive, XOR, stable XOR, reversal, nuisance) + leakage boundary passed (`3/3` tests, `43.397s`, `c81758d`). | **PASS** |
| **TIL-0G (Gate G)** | [smoke_tests.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/diagnostics/smoke_tests.py), [ds006040_adapter.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/adapters/ds006040_adapter.py), [mosi_adapter.py](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/adapters/mosi_adapter.py) | Executed 3-seed smoke tests on `MOSI` (`train`-only: `tr=736, val=239, tgt=308`) and `ds006040` (`8`-dev-only: `tr=178, val=22, tgt=69`) in `16.34s`; independent replay `max_diff = 0.000e+00`. | **PASS** |
| **TIL-0H** | [TIL_0H_TIL1_EXECUTION_PLAN.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/til/TIL_0H_TIL1_EXECUTION_PLAN.md) | Prepared 3-dataset `TIL-1` plan (`HUST Motor`, `MMSA MOSI+CH-SIMS`, `HAC`). | **PASS** |

---

## 2. TIL-0G Bounded Existing-Data Smoke-Test Summary (`3` seeds `0..2`)

| Dataset | `unimodal_a` (`bAcc`/`NLL`) | `unimodal_b` (`bAcc`/`NLL`) | `add_cap` (`bAcc`/`NLL`, params) | `int_erm` (`bAcc`/`NLL`, params) | `mro_adapted` (`bAcc`/`NLL`, params) | `G_val` / `G_tgt` / `TLoss` (`int_erm`) |
|---|---|---|---|---|---|---|
| **`mosi` (`train`-only)** | `0.6578` / `0.6466` | `0.5127` / `0.6934` | `0.6732` / `0.6031` (`13,262`) | `0.6646` / `0.5978` (`13,122`) | `0.5931` / `0.8409` (`25,577`) | `-0.0212` / `+0.0053` / `-0.0265` |
| **`ds006040` (`dev8`-only)** | `0.5972` / `0.6477` | `0.5025` / `0.7304` | `0.5375` / `0.6751` (`23,942`) | `0.6115` / `0.6348` (`24,514`) | `0.4945` / `1.4401` (`48,361`) | `-0.0186` / `+0.0402` / `-0.0588` |

---

## 3. Actual Resource Consumption & Verification

- **GPU-hours:** `0.0` (`<= 2` A6000 GPUh limit).
- **CPU-core-hours:** `43.40s` (`test_til0.py`) + `16.34s` (`smoke_tests.py`) = **`0.0166` CPUh** (`<= 8` CPUh limit).
- **Additional Persistent Storage:** `97M` (`til-refs`) + `416K` (`til0-results`) = **`~97.4 MB`** (`<= 5 GB` limit).
- **New dataset downloads / checkpoints / sealed data access:** `0`.
- **Full Test Suite:** Verified after final edits (`unittest discover -s acmmm/tests` + `acmmm/til/tests`).
