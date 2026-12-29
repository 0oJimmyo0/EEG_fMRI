# P4 — Source Map and Provenance Plan

Status: P4-A preparation only. No external data or code was executed. All
existing P3/T1/P0/P1/P2 sources remain unchanged; P3 closeout audited base
commit `64ac489568fe40ee58287077c9ac0e78bfb64454`.

## 1. Pinned external sources (public documentation/code inspected)

| Source | Pinned identity / URL | Role in P4 plan |
|---|---|---|
| NATVIEW data paper | Telesford et al., *Sci Data* **10**, 554 (2023), DOI [10.1038/s41597-023-02458-8](https://doi.org/10.1038/s41597-023-02458-8) | 22 adults, two scan sessions, 3T Siemens Trio, BOLD TR 2.1 s, 38 slices, 64-ch BrainCap MR 5 kHz, rest scan 10 min eyes-open; paper preprocessing/5-volume discard/citation and license |
| NATVIEW provider portal / download instructions | [FCP/INDI NATVIEW page](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html); provider S3 object manifests and row-filtered CSV instructions | Official data access, NITRC registration/noncommercial terms, per-run processed EEG/BOLD/sidecar allowlist; no download in P4-A |
| NATVIEW preprocessing source | [NathanKlineInstitute/NATVIEW_EEGFMRI](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/tree/a7ac63d526e13817e1031e8a910cc58b46a18ae7), commit `a7ac63d526e13817e1031e8a910cc58b46a18ae7` | Reference for author-preprocessed `.set` lineage: `eeg/natview_eeg_preprocess_pipeline.m` (FASTR gradient `R128`, QRS/median pulse, 250 Hz, remove ECG/EOG, 0.3–50 Hz, bad-channel/ASR, average reference, ICA/ICLabel), `eeg/BC-MR-64-X52.bvef`, `fmri/preprocessing/*` CCS scripts; read-only reference, not re-run in P4 |
| NATVIEW NEMAR mirror (separate release) | [nemar nm000254](https://www.nemar.org/dataset/nm000254), DOI `10.82901/nemar.nm000254.v1.0.0`, API metadata 22 subjects / 8,696 files / 274,868,366,536 bytes / raw 5000 Hz FCz; `license: null` | Metadata cross-check only; not silently equated with original NITRC provider release; do not use mirror license to override provider terms |
| Alternative 1 | [OpenNeuroDatasets/ds003768](https://github.com/OpenNeuroDatasets/ds003768), commit `665a8082e79926822e2fc81622ed35ccb902b388`, DOI `10.18112/openneuro.ds003768.v1.0.0`, CC0 | Screened metadata: 33 participants, 32-ch raw BrainVision, R128 triggers, 10-min rest/15-min sleep, raw BOLD, TR 2.1 s; not selected |
| Alternative 2 | [OpenNeuroDatasets/ds006040](https://github.com/OpenNeuroDatasets/ds006040), snapshot commit `fcba697fd4225ffbd735d593d1b7946663e178b4`; DOI in description `10.18112/openneuro.ds006040.v1.0.1`; local ACM MM registry cites v1.0.2/`70db5b1…` | Screened metadata: 28 adults, rest EO/EC, 5000 Hz 63 EEG + ECG, FCz, TR 2.0 s, ~190 volumes fMRIPrep BOLD, CC0; fallback only, pin version before any use |
| Official NeuroBOLT target extraction | [soupeeli/NeuroBOLT](https://github.com/soupeeli/NeuroBOLT/tree/b51b966516a9b0c0a87e6ee6a7b997101a443394), commit `b51b966516a9b0c0a87e6ee6a7b997101a443394`; local read-only clone `.work/upstream/NeuroBOLT` | `making_difumo.py`: nilearn `fetch_difumo(dimension=64, resolution_mm=2)`, `NiftiMapsMasker(... detrend=True, standardize=True, standardize_confounds=True)`, motion confounds, global-signal columns dropped; `dataset_maker/get_datasets.py`/`preproc.py` release loader contracts |
| Official CBraMod | [wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a), commit `b9e961003214326972c567eff390e75b0287e32a`; checkpoint SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` | Official `models/cbramod.py` architecture; pretraining code lineage (`preprocessing_tueg_for_pretraining.py`, `tueg`/`tuev` dataset code); frozen pooled readout feature mapping |
| Official LaBraM | [935963004/LaBraM](https://github.com/935963004/LaBraM) verified source commit `c431221e6cfd23dbfa9950e0180682fb322b0548`; checkpoint SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` | Official LaBraM-base checkpoint/forward contract; secondary cross-backbone control; pretraining data lineage TUEG/TUAB/TUEV |
| Read-only ACM MM documentation | `.work/acmmm-mm11/acmmm/planning/NATVIEW_PRODUCT_AUDIT.md`, `NATVIEW_ACQUISITION_CONTRACT.md`, `NATIVE_RECORDING_INSPECTION.md`, `RECORDING_TIMING_CONTRACT.md`, `DATASET_REGISTRY.md`, `MM_1_1_DATASET_QUALIFICATION.md`, related audits | Metadata/timing/bytes only; no ACM MM files modified and no reserved evaluation data accessed |
| Existing verified project sources | `pilot/transfer/p3/*` (P3 audit baseline), `pilot/transfer/t1/core.py`, `pilot/transfer/t1/data.py`, `pilot/transfer/d1/common.py`, `pilot/transfer/d1/cache.py`, `pilot/transfer/d1/classical.py`, `pilot/extract.py`, `pilot/stage_d/tokens.py`, `pilot/cbramod/model.py` | Frozen fold/metric/Ridge/DF primitives and feature definitions to reuse unchanged or with versioned minimal adaptation |

## 2. Mapping to the proposed external pipeline

| Stage | Original verified implementation / contract | Proposed P4-B implementation | Required parity / verification |
|---|---|---|---|
| EEG input | Wellcome/NeuroBOLT release processed `.set` at 250 Hz; trigger `R149` in original release | NATVIEW author-preprocessed `.set` at 250 Hz; scanner trigger `R128`; read-only use of provider derivative | MNE `.set` read, 60/61 channels metadata, 250 Hz, no boundary concatenation; record raw `.set` hash and trigger count; verify V→µV once against BIDS sidecar |
| EEG resampling/windowing | `pilot/extract.py`: FS=200, HISTORY=16, TR=2.1, `read_run` trigger samples/resample, 3200-sample inclusive endpoint; boundary-free valid frames | Reuse exact 200 Hz resample, 16-s trigger-anchored windows, crop 3200; map 26 standard channels in `pilot/transfer/d1/common.py`; boundary-aware retained-volume map | Synthetic resampling/window unit tests; real metadata/trigger integration test before outcome; verify channel order/hash and finite samples; no boundary crossing in allocated/eval support |
| Target extraction | Official NeuroBOLT `making_difumo.py` (DiFuMo64, 2 mm maps, nilearn masker, motion confounds); local `t1/data.py` validates ordered DiFuMo-64 | Same official code path adapted only for NATVIEW BOLD path/motion file; verify atlas resampling to MNI152 3-mm grid and label order digest; no extra target filter/normalization | Compare label list/order/digest; synthetic affine/resampling test; point-wise finite ROI arrays; confirm dummy/volume alignment; target common variance only from training-universe participants |
| Band power feature | `pilot/extract.py` FS=200, BANDS=(0.5–4,4–8,8–13,13–30,30–45); `pilot/stage_d/tokens.py` 4×4-s Welch `nperseg=400`, log max 1e-12, 26 channels = 520 | Reuse exact function on NATVIEW windows; deterministic CPU | Synthetic feature parity vs reference implementation; finite/dimension checks; independent replay on cache |
| CBraMod/LaBraM pooled features | Official encoders; verified local extraction (`pilot/cbramod/model.py` pooled tokens `mean(1).reshape(4,4,200).mean(2).flatten→800`, `stage_d/tokens.py` temporal pooling 800; checkpoints above) | Frozen inference on authorized NATVIEW windows with exact pinned source/checkpoints; no training, no token normalization changes | State-hash/tensor loading check, actual output shape/finite check, batch-one parity against independent forward; random CBraMod seed `12345` state hash; no checkpoint download |
| Ridge readout | `pilot/transfer/t1/core.py` train-only scaling, sklearn equivalent / SVD prediction, `alpha_actual = alpha_norm * n_fit`; P3 effective df `Σ s²/(s²+t)` and bisection | Reuse exact primitives; B_ext=360, inner 2B/3/B/3 budgets; arms A and C-fixed rho=0.01 | Independent numerical parity (SVD prediction vs sklearn Ridge, DF trace identity, bisection target error), unit tests on synthetic matrices |
| Roles/caches | P3 reader enforces training role and hashes; `d1/cache.py` checks source/waveform/token cache hashes | New isolated P4 private tree; immutable role manifest assignment before outcomes; fail-closed loader refuses eval participant in any fit/selection/normalization; cache SHA-256 per scan/family | Negative tests wrong role/duplicate/stale hash; verify evaluation target statistics never enter training scale; archive prediction hashes |
| Fitting/aggregation | P3 participant-set-only inner partitions, shared-SVD arms, exact budget checks, public anonymized aggregation, independent postverify | Implement bounded P4-B runner only after approval; 960 unique units; 12 eval subjects (or 10–11); no 32-cell sweep | Readiness receipt binds code/config/source/checkpoint/allowlist; independent postverify refits predictions, selections, DF maps, budgets, metrics, role isolation |

## 3. Documented deviations and open source questions

1. NATVIEW is an external author-preprocessed derivative with a different
   acquisition/preprocessing history (BrainCap 64/60 ch, 250 Hz, 0.3–50 Hz
   repo pipeline vs NeuroBOLT release path); the external protocol uses it
   as-is and must not silently re-run or hand-tune filters. This is a
   transportability test, not preprocessing-identical replication.
2. NATVIEW TR matches 2.1 s but rest duration (10 min) makes exact B1440/N3
   impossible; P4 changes the budget explicitly to B_ext=360 and labels the
   changed estimand. No concatenation.
3. nilearn is **not installed** in the verified P3 interpreter
   (`numpy 2.4.2`, `scipy 1.17.0`, `scikit-learn 1.8.0`, `mne 1.12.1`,
   `torch 2.12.1`); target extraction requires a pinned, approved isolated
   environment/Apptainer or package addition with fresh dependency receipt.
   No environment change was made in P4-A.
4. Per-run NATVIEW dummy-volume/`ndvols` provenance, rest-run BOLD volume
   counts, full-channel availability after ASR/ICA cleanup, and exact NITRC
   provider version/allowlist remain open P4-B pre-outcome blockers.
5. CBraMod/LaBraM pretraining corpus overlap: official code lineages use
   TUEG/TUAB/TUEV-style clinical corpora; NATVIEW NKI research data has no
   documented overlap, but exact sample-level pretraining manifests are not
   public. Record this residual limitation and do not frame secondary controls
   as causal pretraining proof.
