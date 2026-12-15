# CineBrain product audit — MM-2A.1

**Status: PARTIAL; no signals inspected.** Public source and provider metadata checked 2026-12-13. This document does not authorize acquisition.

## Pinned sources

| Source | Revision/status | Evidence and limit |
|---|---|---|
| [CineBrain/CineSync modeling repository](https://github.com/yanweifu-sii/CineBrain) | `f8b8ab2f210d30caacaab6c77518a52ffa6977a9` | Current `HEAD` from `git ls-remote`; source-only, no-checkout clone inspected. `data_video.py` and `sample_brain_va.py` load one `.npy` EEG/fMRI file per sample; this is a clip-level model loader, not evidence that released files are continuous. The repository is generation-centric and asks users to obtain CogVideo and CineSync weights. No standalone foundation-alignment evaluation was found. |
| [CineBrain project repository](https://github.com/JianxGao/CineBrain) | `01e929b97a96a1ecc3bdcae1e844f434b2e5e77c` | Current `HEAD` from `git ls-remote`; project metadata/source inspected without checking out signal data. |
| [Hugging Face dataset](https://huggingface.co/datasets/Fudan-fMRI/CineBrain) | Provider listing commit `bb3afbd08cb391445aa8cc92e6b3c72f4645945b`; README blob commit `c107b928e98dc55c1a7a165ea7890acc77b6f376` | Provider API exposes per-file byte counts and LFS SHA-256 metadata. Dataset card is tagged Apache-2.0. No payload or hash verification was performed. |
| [CineBrain paper](https://arxiv.org/abs/2503.06940) | arXiv v2, 2025-12-13 | The paper describes six participants, twenty 18-minute runs per participant, 0.8-second fMRI TR and 1 kHz EEG. The source product README instead summarizes 30 episodes across participants. Run/episode identities must be checked in the release before use. |
| [CIFTI product linked by the provider](https://www.modelscope.cn/datasets/Jianxionggao/CineBrain_fMRI_CIFTI) | Revision, files and license not verified | The paper does not specify CIFTI. The provider page was not readable in this pass; do not infer fs_LR space or ordering from the product name. |

## Provider-listed example participant archive sizes

The Hugging Face tree exposes participant-level TARs, not a per-run listing. For one example participant, the exact provider metadata is 11,952,926,720 bytes for `EEG_preprocessed_data.tar`, 4,119,562,240 bytes for `fMRI_preprocessed_data.tar`, and 20,691,783,680 bytes for `fMRI_raw_data.tar`. The two preprocessed archives total **16,072,488,960 bytes**; raw fMRI is not part of that minimum. These are complete participant archives and may contain many runs. Their extracted size and the archive member layout are unknown.

The two preprocessed archives fit the 20 GB transfer cap by listed compressed size, but do not satisfy the one-run inspection cap by themselves. The user’s limits allow a participant archive containing extra runs only if inspection remains strictly limited to one matched run. Extraction footprint cannot be established without a permitted safe archive listing. No subject number or participant-level hash is recorded in this tracked file.

## Signal semantics and temporal concerns

- The paper reports concurrent MRI-compatible 64-channel EEG at 1000 Hz, fMRI TR 0.8 s, and 4-second fMRI lag handling. It describes EEG filtering (0.1–30 Hz and 50 Hz notch) and QRS/ICA artifact treatment. Exact units, reference, channel list/order, continuity and lag sign in the released arrays remain unverified.
- The current dataset card describes EEG as non-overlapping 0.8-second segments and associates each four-second stimulus clip with five EEG segments and five fMRI samples. CineBrain model code loads clip-level `.npy` files. This supports the clip-level published task but does not prove that adjacent archive entries can be concatenated into a continuous run.
- The paper says fMRI preprocessing uses fMRIPrep and reports selected visual/auditory voxel sets. It does not establish that the Hugging Face preprocessed archive is a whole-brain continuous volume or that the separate CIFTI product has standard fs_LR axes.
- The paper’s four-second lag statement does not unambiguously establish the transformation direction, whether fMRI samples were physically shifted or their timestamps reassigned, or whether both released products include the correction. No second lag may be applied until this is resolved from the exact product-generation code/metadata.

## Acquisition conclusion

CineBrain is the strongest current *source-level* candidate: author-linked project/code exist, the HF card provides a license tag, and the participant-level preprocessed pair is below the byte cap. It is **not yet eligible for a native independent fMRI foundation-model smoke test**. The run layout/continuity, fMRI product space, CIFTI provenance and lag convention are unresolved. The separate CIFTI release may offer a UBM route, but its axes, order, access terms and exact file manifest have not been verified. A non-native ROI or clip-level beta substitute is not approved.

## MM-3B-C Qualification Update (2026-12-15)

Source inspection of `JianxGao/CineBrain` (`01e929b97a96a1ecc3bdcae1e844f434b2e5e77c`: `bids2cifti.sh`, `cifit2npy.py`), `Fudan-fMRI/CineBrain` (`bb3afbd08cb391445aa8cc92e6b3c72f4645945b`), and ModelScope (`CineBrain_EEG_Raw` `ce2c837a...`, `CineBrain_fMRI_Raw` `65b583fa...`, `CineBrain_fMRI_CIFTI` `fe185237...`) establishes:

1. **HF `fMRI_preprocessed_data.tar` is disqualified for SwiFT and Brain-JEPA:** `cifit2npy.py` extracts only a visual/auditory/prefrontal/language subset of `91k fsLR` CIFTI grayordinates (`hcp_utils.mmp`), shifts timestamps by `+4 s` (`videoStartTime + 4`), concatenates all 20 runs, and z-normalizes across the concatenated 20-run session. It is 1D masked CIFTI ROI data (not volumetric MNI NIfTI for SwiFT, not Tian-S3+Schaefer-400 for Brain-JEPA), pre-lagged, and cross-run normalized.
2. **HF `EEG_preprocessed_data.tar`:** 65-channel (64 EEG + 1 ECG) 1000 Hz arrays segmented into non-overlapping 0.8-s clip `.npy` files (`5` segments per 4-s clip). Continuity and 10-20 channel identity/ordering across clips remain unverified without archive inspection.
3. **Continuous raw data availability & smallest acquisition unit:** Continuous raw `.mff` EEG (`CineBrain_EEG_Raw`: 6 subjects, ~5.86–5.99 GB/subject) and raw BIDS volumetric fMRI (`sub-0001`/`sub-0005` on HF at 20.69/21.28 GB; `sub-0002`/`0003`/`0004`/`0006` on ModelScope `CineBrain_fMRI_Raw` at 17.76–19.19 GB) exist. Smallest selective unit is **one full subject TAR pair (~24.6–26.6 GB compressed; ~80–90 GB peak with extraction and fMRIPrep)**, plus raw `.mff` MR-artifact removal and `fMRIPrep` MNI registration.
4. **Reserve comparison (OpenNeuro CC0):** `ds002725` (v1.0.0, 21 subjects, music listening, all 19 canonical CBraMod 10-20 channels verified in `sub-01` `channels.tsv`, selective per-run download, but 3–4 volume/pulse offset) and `ds003768` (v1.0.13, 33 subjects, rest/sleep, `R128` volume triggers, selective per-run download, raw EEG/fMRI needing artifact/MNI processing).
