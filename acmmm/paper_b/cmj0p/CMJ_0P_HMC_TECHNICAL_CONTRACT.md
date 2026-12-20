# CMJ-0P HMC Dataset Technical Contract

**Stage:** CMJ-0P (ACM MM 2027 Paper B, CM-JEPA-TTA technical preparation only)  
**Official source:** <https://physionet.org/content/hmc-sleep-staging/1.1/>  
**Retrieved (UTC):** 2026-12-20  
**Scope guard:** documentation/metadata only; **no physiological recordings, EDF signal headers, annotation files, or sealed final-test labels were downloaded or inspected**. Any item marked **UNVERIFIED (data-access required)** must be checked under a later authorized acquisition/QA receipt before protocol execution.

---

## 1. Identity, version, subjects, licensing

| Field | Verified official fact | Evidence |
|---|---|---|
| Dataset | Haaglanden Medisch Centrum (HMC) sleep staging database | PhysioNet v1.1 page |
| Version | **1.1**, published **18 March 2022** | Page header and Versions list |
| DOI (v1.1) | **10.13026/t79q-fr32** | Page citation/Discovery |
| Citation | Alvarez-Estevez, D., & Rijsman, R. (2022). *Haaglanden Medisch Centrum sleep staging database* (version 1.1). PhysioNet. | Page citation/BibTeX |
| Original publication | Alvarez-Estevez D, Rijsman RM (2021). *Inter-database validation of a deep learning approach for automatic sleep scoring.* PLoS ONE 16(8): e0256111. DOI `10.1371/journal.pone.0256111`. | Page references |
| License | **Creative Commons Attribution 4.0 International (CC BY 4.0)** | Page Access/License and `view-license/1.1/` |
| Access policy | Anyone may access files subject to the license. No PhysioNet credentialing gate is stated on the v1.1 page. | Page Access section |
| Cohort size | **151 whole-night PSG recordings**; **85 male / 66 female**; mean age **53.9 ± 15.4** years; collected in **2018** at HMC (Netherlands); heterogeneous patients referred for PSG for different sleep disorders. | Page Background; `Subjects_info_aggregated.txt` |
| Ethics / privacy | Fully anonymized to avoid patient identification; ethics approval for reuse granted by Zuid-West Holland institutional review board **METC-19-065**. | Page Ethics |
| Release corrections | v1.1 removed recordings **SN014, SN064, SN135** because they contained erroneous and unfixable signal data. v1.0.0 (2021-07-01) and v1.0.1 (2021-09-27) are historical versions. | Page Release Notes |
| Official metadata downloaded | `RECORDS` (151 lines, 3,171 B), `Subjects_info_aggregated.txt` (163 B), `HMCdatabase_quickcheck.xml` (8,677 B): total **12,011 B**, hashes in `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`. No recordings or labels were transferred. | Manifest |

### Recording / subject identity check
- Official `RECORDS` contains **151 unique recording paths** `recordings/SN001.edf` through `recordings/SN154.edf`; the only absent IDs in 001–154 are the three v1.1-removed IDs **SN014, SN064, SN135**. Verified locally by parsing the downloaded official metadata files.
- Recording identity is exposed only as `SNXXX`; data are fully anonymized. `HMCdatabase_quickcheck.xml` illustrates a patient ID string matching the recording (`SN001 X X X`) for SN001.
- **Subject-disjoint partition feasibility:** at the recording-ID level, `151 = 90 + 20 + 20 + 21` is arithmetically feasible and all 151 IDs are unique. The public documentation does not expose an independent participant-to-recording crosswalk beyond `SNXXX`; subject-disjointness is therefore conditional on the documented convention that each `SNXXX` is one distinct anonymized participant. **Confirm that convention before freezing split membership.** No membership, ordering, seed, or held-out partition is selected or inspected in CMJ-0P.

---

## 2. Recording structure, signals, sampling, units

### Files per recording (official description)
For each `SNXXX`:
1. `SNXXX.edf` — PSG signals (EEG, EOG, chin EMG, ECG derivations), EDF.
2. `SNXXX_sleepscoring.edf` — hypnogram annotations and lights-off/lights-on markers, EDF+.
3. `SNXXX_sleepscoring.txt` — corresponding hypnogram annotations and lights-off/on markers, comma-separated text.

Recording periods made available in the files are **clipped to valid scoring intervals** between lights-off and lights-on markers. Files are in EDF/EDF+; the page references EDF/EDF+ specifications and EDF+ standard annotation texts/polarity rules.

### Native channel montage (8 derivations)
Official v1.1 page lists:

| # | Modality | Native derivation | Count |
|---|---|---|---|
| 1 | EEG | `F4-M1` | 1 |
| 2 | EEG | `C4-M1` | 1 |
| 3 | EEG | `O2-M1` | 1 |
| 4 | EEG | `C3-M2` | 1 |
| 5 | EMG | bipolar **chin EMG** | 1 |
| 6 | EOG | `E1-M2` | 1 |
| 7 | EOG | `E2-M2` | 1 |
| 8 | ECG | **single modified lead II** | 1 |

- The downloaded `HMCdatabase_quickcheck.xml` signal-label list for `SN001.edf` matches the montage: `EEG F4-M1`, `EEG C4-M1`, `EEG O2-M1`, `EEG C3-M2`, `EMG chin`, `EOG E1-M2`, `EOG E2-M2`, `ECG`; `SN001_sleepscoring.edf` has `EDF Annotations`.
- Horizontal EOG `E1-E2` can be derived by subtracting `E1/M2` and `E2/M2` (official Usage Notes). The historical automatic algorithm used EEG `C4/M1` and `C3/M2`, chin EMG, and one horizontal EOG channel; this is historical algorithm context, not an approved CM-JEPA-TTA input contract.
- **Sampling rate:** official page states **all signals were sampled at 256 Hz**. Native epoch scoring is **30 s** per AASM 2.4 guidelines (five stages: wakefulness, N1, N2, N3, R).
- **Physical units:** the official page and downloaded metadata files do **not** state per-channel EDF physical dimensions/units. **UNVERIFIED (data-access required):** inspect EDF headers for physical dimensions (e.g., µV/mV), digital/physical ranges, gain, and polarity before defining signal tensors; do not assume units from memory.
- **Acquisition hardware:** SOMNOscreen PSG, PSG+, and EEG 10-20 recorders (SOMNOmedics, Germany) with AgAgCl electrodes; raw PSG digitized in EDF. No additional digital filtering was applied beyond default analog pre-filter settings; per-recording LP/HP cutoffs are in each EDF pre-filter header and are stated never to be more restrictive than AASM technical recommendations. **UNVERIFIED (data-access required):** actual per-recording filter cutoffs and any channel heterogeneity.

### Synchronization / timing / acquisition cost
- Single whole-night PSG acquisition provides the EEG/EOG/EMG/ECG channels together; native files share the EDF recording timeline. Cross-recording synchronization is not applicable to per-subject night recordings.
- Scored intervals are clipped to lights-off to lights-on; lights-off/on markers are part of the scoring files. **UNVERIFIED (data-access required):** exact per-epoch start-time origin, annotation duration, marker polarity/text handling, and boundary epochs; inspect official EDF+ rules and one approved header before tensorization. Do not infer synchronization offsets from signal similarity.
- **Acquisition/transfer cost from official page:** ZIP download **12.9 GB**; total uncompressed size **15.7 GB**. These values exceed the CMJ-0P 100 MB storage/network cap, so acquisition is **not authorized** in this stage. Deployment requires later approval, destination/quota confirmation, and storage accounting; no provider network throughput was measured because no bulk transfer was permitted.

---

## 3. Annotations and mappings

- Official page states scoring was performed manually by trained sleep technicians under **AASM 2.4**; epochs are classified into five states: **W (wakefulness), N1, N2, N3, R**.
- Hypnogram sleep stages and lights-off/lights-on text markers are coded following **EDF+ standard texts and polarity rules**; available in both `SNXXX_sleepscoring.edf` and `SNXXX_sleepscoring.txt`.
- The public page does **not** provide a literal stage-code-to-`SNXXX_sleepscoring.txt` lookup table, and annotation files were not downloaded in CMJ-0P. **UNVERIFIED (data-access required):** verify exact EDF+ annotation text strings, duration/transition semantics, lights markers, label ordering, and handling of unscored/boundary epochs against the official EDF+ specification and an approved schema. Do not guess label encodings or remap stages silently.

---

## 4. Missing channels and preprocessing constraints

- v1.1 removed three recordings with known erroneous signal data (`SN014`, `SN064`, `SN135`), already absent from the official 151-record `RECORDS` list.
- `HMCdatabase_quickcheck.xml` contains only the SN001 template; it is **not** evidence that all 151 EDFs have identical headers/units/pre-filter settings. **UNVERIFIED (data-access required):** per-recording channel completeness, EDF header consistency, physical dimensions, pre-filter cutoffs, duration/epoch count, and any flat/corrupt segments.
- Official preprocessing baseline: data are raw EDF with default analog pre-filter only; **no additional digital filtering** was applied by the dataset creators beyond header-described analog pre-filters. Any approved CM-JEPA-TTA preprocessing/filtering/windowing/channel derivation and normalization is a later researcher-approved protocol decision; CMJ-0P does not select or implement one.
- Model-input contract required before implementation: 256 Hz native sampling, explicit status for all 8 derivations (use/derive/drop), explicit handling of `E1-E2` derivation, explicit units after header inspection, explicit 30 s epoch alignment, and no label leakage across subject-disjoint partitions.

---

## 5. Partition and storage implications

- Proposed partition **90 / 20 / 20 / 21** is arithmetically feasible for 151 recording IDs (90+20+20+21=151); no split membership is selected or frozen here. If the later protocol uses sealed final-test partitions, those must remain unaccessed until explicitly authorized.
- Full dataset storage estimate from official page: **12.9 GB compressed ZIP / 15.7 GB uncompressed**; any processed caches/checkpoints are additional and must be estimated separately under a future approved resource plan. CMJ-0P adds only public-safe documentation/manifest (<100 MB cap) and small transient official metadata/reference-source cache outside Git.
- Reproducibility provenance: official page URL/version/DOI, license, metadata hashes, exclusions, channel list, sampling rate, and unresolved header checks are recorded in `CMJ_0P_SOURCE_PROVENANCE_MANIFEST.json`.

**HMC contract status:** official documentation contract extracted and verified within CMJ-0P scope; data-access-dependent header/unit/annotation/missing-channel checks remain explicitly open for later authorized stages.
