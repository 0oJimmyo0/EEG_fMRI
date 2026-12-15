# MM-4A Qualification & Root-Cause Diagnosis Report

**Date:** 2026-12-15  
**Status:** Metadata, storage, timing, EEG, and fMRI pathways **QUALIFIED**; acquisition and Diagnostics A–C **PROPOSED (awaiting researcher approval)**.  
**Worktree / Branch:** `.work/acmmm-mm11` / `codex/acmmm-mm11`  

---

## A. Worktree & Repository State
- Repository root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri`
- Worktree: `.work/acmmm-mm11`, branch `codex/acmmm-mm11`
- Recovered HEAD: `872ba293d71c976c497bcb3a144a0c3d43278f7e` (clean)
- Unmodified tracks: main worktree, ICME, ICML, reserved NATVIEW, and locked NeuroBOLT remain untouched.

## B. Permanent Records
- `acmmm/planning/RESEARCH_DIRECTION_CHECKLIST.md`: Direction A (Primary), Directions B & C (Conditional/Deferred).
- `acmmm/planning/DATA_STORAGE_LEDGER.md`: Updated with `accre_storage` group quota and existing `~1.94 GB` apparent / `~3.04 GB` allocated ACM MM footprint.

## C. ACCRE Quota & Storage Verification (`accre_storage`)
- **Group `/data/neurogroup`:** `24.0 TiB` used / `25.5 TiB` quota (`25.9 TiB` limit) — **`~1.5 TiB` remaining across the entire lab**.
- **User Home:** `40.6 GiB / 186.3 GiB`; **User Nobackup:** `32.0 KiB / 186.3 GiB`.
- **Filesystem (`df -h`):** `/panfs/accrepfs.vampire/` `5.8P` total, `4.0P` used (`69%`), `1.9P` available.

## D–E. `ds002725` Release Metadata & Consolidated Allowlist
- **Source:** OpenNeuro `ds002725` v1.0.0 (`10.18112/openneuro.ds002725.v1.0.0`, CC0), 21 participants (`sub-01`..`sub-21`).
- **Cohort metadata screen (all 21 subjects):**
  - 21/21 have `classicalMusic` EEG (`.edf`), BOLD (`.nii.gz`), and `T1w` (`.nii.gz`).
  - 21/21 have `SamplingFrequency = 1000 Hz` and **all 19 canonical CBraMod 10-20 channels** (`FP1..PZ`, `T7/T8/P7/P8`).
  - 20/21 have exactly `930` direct scanner `TTL` events (`trial_type == 10`); `sub-03` has `929`.
- **Deterministic development selection:** First 3 clean subjects with `n_ttl10 == 930` and zero non-2.000s intervals — **`sub-01`, `sub-02`, `sub-04`** (preserving 18 subjects for potential independent evaluation).
- **Private allowlist:** `27` objects (`9` per subject: `T1w.nii.gz`, `channels.tsv`, `eeg.edf`, `eeg.json`, `events.json`, `eeg/events.tsv`, `bold.json`, `bold.nii.gz`, `func/events.tsv`), **`1,070,814,953` expected bytes (`~1.07 GB`)**, SHA-256 `dd1809d9eea1995a27da5d42b4d198ee007d33426b8c9f6fe1c976f026195fac`.
- **Full proposal:** `acmmm/planning/MM_4A_STAGE_REQUEST.md` (`<= 5 GB` transfer, `<= 15 GB` peak working storage, `<= 24` CPU-core-hours, `<= 1.0` A6000 GPU-hour, `0` new checkpoints).

## F. Synchronization Qualification (Metadata-Verified)
- `events.json` defines two distinct trigger codes:
  - `10` (`TTL`): `"TTL pulse recieved from fMRI scanner"` — **exactly `930` pulses at exact `2.000 s` spacing** (`0` non-2s diffs) in `sub-01` (`30.675–1888.675 s`), `sub-02` (`15.680–1873.680 s`), and `sub-04` (`16.262–1874.262 s`), spanning `1,860 s` (`31 min`).
  - `47` (`TTL-relay`): `"TTL-pulse relayed via experiment paradigm"` — starts at `0.001 s` (with `ExpStart`) and includes pre-scan/post-scan paradigm triggers (`942–989` events).
- **Resolution of prior 3–4 pulse offset note:** Using `trial_type == 10` (`TTL`) gives clean `2.000 s` scanner pulses; exact volume-count reconciliation against `bold.nii.gz` `shape[3]` will be verified on CPU immediately after authorized acquisition.

## G. EEG Preprocessing Qualification
- `eeg.json` & `channels.tsv`: `1000 Hz`, `30` EEG channels (`microV`, `FCz` reference, `50 Hz` line), `1` ECG channel, plus FEELTRACE affect (`ft_valance`, `ft_arousal`, `sams_valence`, `sams_arousal`) and `music` stimulus channels (enabling motor/ocular/affect confound controls).
- Paper (`PMC7295758`) confirms scanner-gradient average artifact subtraction (AAS) was applied; residual BCG/ocular/movement artifacts must be inspected on CPU after acquisition without duplicating gradient AAS.
- Resampling from `1000 Hz -> 200 Hz` and 19-channel canonical ordering (`T7/T8/P7/P8 -> T3/T4/T5/T6`) will reuse `acmmm/qa/cbramod_input.py`.

## H. fMRI Preprocessing & Spatial Qualification
- Raw native BOLD (`64x64x37`, `TR = 2.0 s`) + `T1w` (`256x256x176`).
- **Qualified cluster pathway:** Existing module **`fsl/6.0.7.20`** (`mcflirt` motion correction + `mc.par`, `bet`, `flirt`/`fnirt` T1w->MNI152 2mm, single-step `applywarp` to 2-mm MNI) + existing `MM_2F` 450-ROI atlases (`Tian-S3` + `Schaefer-400`, observed-support without zero-fill) + `mm2g_swift.py` `96x96x96x20` preparation. Zero new container downloads required.

## I. Expected Candidate Counts
- At `TR = 2.0 s` and `930` volumes (`1,860 s`):
  - SwiFT 20-frame input = `40 s` (`38 s` frame-center span); CBraMod = `30 s` centered/two-context.
  - Upper bound: `930 // 20 = 46` disjoint 40-s candidates per subject (vs. `K >= 20` adequacy target and NATVIEW's `K=13`/`K=8`).

## J–L. Diagnostics A, B, and C
- **Not yet executed** (awaiting researcher approval of `acmmm/planning/MM_4A_STAGE_REQUEST.md`).

## M–O. Attribution, Checklist & Next Experiment
- Direction A remains primary; Directions B and C remain deferred.
- **Exact next experiment (upon approval):** Acquire the 27-object `ds002725` development package, verify `bold.nii.gz` volume count vs. `n=930` `TTL` (`10`) triggers, run `fsl/6.0.7.20` MNI registration + 450-ROI QA, and execute Diagnostic A (CPU) followed by Diagnostics B & C (batch-one SwiFT + CBraMod `proj_out=nn.Identity()` vs. `proj_out`).

## P–Q. Verification & Synchronization
- `mm2f-work/venv-nifti/bin/python -m unittest discover -s acmmm/tests`: **97/97 tests pass**.
- `git diff --check`: clean.
- Local commit on `codex/acmmm-mm11`; remote push remains blocked by non-interactive HTTPS authentication.
