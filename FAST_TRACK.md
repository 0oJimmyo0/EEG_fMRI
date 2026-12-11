# Fast-track pilot — 7–10 working days

**Priority:** test the scientific hypothesis before building a full multimodal foundation model. This pilot supersedes the original calendar until the go/no-go review. Dates and GPU-hours are planning targets, not measured runtimes.

## 0. Reuse code, not pipelines from scratch (day 1)

Clone into a sibling directory outside the public project; pin each upstream commit and respect licenses (NeuroBOLT is GPL-3.0; keep it as a separate dependency unless compatible redistribution is intended).

```bash
mkdir -p ../eegfmri_upstream
cd ../eegfmri_upstream
git clone --depth 1 https://github.com/soupeeli/NeuroBOLT.git
git clone --depth 1 https://github.com/facebookresearch/universal-brain.git
git clone --depth 1 https://github.com/galilai-group/platonic-reasoning.git
git clone --depth 1 https://github.com/neurdylab/FewShotKDVigilance.git
git clone --depth 1 https://github.com/935963004/LaBraM.git
```

| Repo | Reuse | When |
|---|---|---|
| NeuroBOLT | dataset_maker/, fetcher.py, making_difumo.py, scan_split_example.xlsx, model inference | Immediately |
| UBM | tutorials/eeg_meg_decoding.ipynb, load_processor/load_encoder; later fmri_volumetric.ipynb | Immediately, EEG first |
| Platonic Reasoning | docs/REPRODUCE.md, train.py, platonic/, platonic_reasoning/, tests/; study calibration, view selection and anti-collapse objective | Immediately, inspect before porting; do not install full text stack |
| FewShotKDVigilance | data_preprocessing/, vigilance_datasets/, cohort splits and few-shot transfer code | Audit existing local exports |
| LaBraM | Existing EEG encoder code/checkpoints | Reuse existing environment if available |

Keep each upstream in its native environment (NeuroBOLT Python 3.9, UBM Python >=3.12). Export arrays instead of forcing dependencies together. Do not copy licensed code blindly.

Optional later: [NATVIEW preprocessing](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI), [NeuralBench](https://github.com/facebookresearch/neuroai), [UnEBOLT](https://github.com/neurdylab/UnEBOLT), [MARBLE](https://github.com/emeelkaa/marble). The latter two links are author/paper references; direct code availability still needs confirmation. NeuroSync-Bench is a protocol reference; do not wait for its implementation.

## 1. Data now (days 1–2)

- [ ] Run existing audit script against approved local data. Verify whether native cleaned EEG signals, timestamps and ROI data are accessible; derived indices alone are not raw EEG input.
- [ ] Download [NeuroBOLT public dataset](https://huggingface.co/datasets/NeurdyLab/NeuroBOLT) if equivalent authorized local data are not available. 22 participants, 29 scans; 26-channel preprocessed 200 Hz EEG, aligned DiFuMo-64 ROI time series plus two global signals. Approximately 1.36 GB EEG + 4.47 MB ROI directory. This may overlap local Vanderbilt data: verify identity before counting as independent.
- [ ] Use first 2–3 public scans for smoke test, then all eligible participants for grouped evaluation.
- [ ] Review original dataset license/consent and pin the HF revision. Store outside repository. Files include .set/.fdt and .pkl; only load trusted publisher files in isolated environment and convert to non-executable arrays.
- [ ] Inspect sampling rates, units, EEG trigger markers, fMRI TR=2.1 s, ROI column order, alignment and filtering. Verify no lag is applied twice. Retain both EEG sidecar files.
- [ ] Freeze group splits before scaling or fitting: e.g. 12 train/5 dev/5 test participants if all 22 eligible; keep all repeated scans together. Treat the pilot as exploratory; final test protocol and independent cohort must remain untouched by tuning.

Download examples (run with Hugging Face CLI installed, outside repo):
```bash
hf download NeurdyLab/NeuroBOLT --repo-type dataset \
  --include "EEG_set/sub01-scan01*" "fMRI_difumo64/sub01-scan01*" \
  --local-dir "$DATA_DIR/neurobolt"
# After QC:
hf download NeurdyLab/NeuroBOLT --repo-type dataset \
  --include "EEG_set/*" "fMRI_difumo64/*" \
  --local-dir "$DATA_DIR/neurobolt"
```

For the pilot, **use fixed ROI targets rather than UBM-fMRI**. These ROI data cannot be fed into UBM's fsLR tokenizer. A 64-ROI anchor is a valid test of view-induced predictability but not evidence of two-foundation-model alignment.

Unpaired EEG: reuse already prepared eligible train-only EEG from existing projects, ideally 5–20 hours initially. Use compatible montages and exclude all paired dev/test participants and recordings; if no independent corpus is ready, use training-subject EEG with fMRI ignored as a smoke test only, then add independent EEG before claiming unpaired-data benefits.

## 2. Frozen feature cache and baseline (days 2–4)

- [ ] Use existing LaBraM-base first; UBM-Tiny or Small EEG second if compatible. Keep weights frozen. Cache temporal token pools (8-s native EEG windows, aligned physical time indices). Use original 200 Hz EEG and correct encoder normalization.
- [ ] Establish conventional log-band-power features. Use author-defined 16-s EEG preceding BOLD TR for translation as a starting point; verify exact timing. For retrieval use fixed non-overlapping lag-aware segments (e.g. 32 s) and same-run candidates with an exclusion zone based on effective receptive fields and filter support.
- [ ] Fit on train participants only: band-power ridge, frozen embedding ridge, reduced-rank regression/CCA, capacity-matched MLP; add paired contrastive baseline.
- [ ] Evaluate same-run retrieval (AUROC, Recall@1, fixed candidate count), fixed-target ROI prediction (per-ROI Pearson r and R²), and paired temporal shuffle/far-lag controls. Add nuisance controls when confounds available; absence of confounds limits claims.
- [ ] Record peak VRAM, throughput and cached storage. No distributed training.

Gate 1: meaningful above-control performance on held-out participants; if not, debug synchronization, artifacts, window support and targets rather than adding architecture.

## 3. Minimal Platonic-inspired test (days 4–7)

Use fixed fMRI anchor targets, fixed dimensions, same encoder/adapter capacity and same calibration data.

- [ ] V0 no extra training: direct frozen mapping.
- [ ] V1 generic: random token/time masking with predictive or consistency objective.
- [ ] V2 physiological: matched temporal-context views preserving slow spectral-envelope information; verify on raw features before using cached token proxies.
- [ ] V3 physiological: multi-timescale/HRF-scale temporal views; compare fixed filtering without training.
- [ ] Train small (<1M target) adapters on unpaired EEG only, with identical optimizer, steps, objective and anti-collapse checks; reuse upstream JEPA loss where applicable. Do not claim exact reproduction of text PVS.
- [ ] Select views on paired dev data; fit ridge/low-rank map on 2/4/8/all eligible calibration participants using nested subsets; count paired selection/tuning overhead equally for all methods.
- [ ] Compare to direct ridge, MLP, paired contrastive, generic-view and fixed-filter baselines on same held-out subjects and fixed target.
- [ ] Repeat 3 seeds/calibration draws for finalists; report subject-level paired uncertainty, not window-independent p values.

Gate 2: physiological view learning must outperform generic view learning and direct alignment at matched budget, with no obvious collapse/shortcut. If no gain, test whether fixed filtering explains any benefit; avoid stacking modules.

## 4. Decision and extension (days 8–10)

- [ ] Produce a compact baseline table, paired-efficiency curve and ROI prediction summary, with per-subject results and caveats.
- [ ] If gains persist, replicate on UBM EEG and add a compatible fMRI foundation anchor.
- [ ] For UBM-fMRI smoke test, use [CineBrain EEG](https://huggingface.co/datasets/Fudan-fMRI/CineBrain) and [CIFTI fMRI](https://www.modelscope.cn/datasets/Jianxionggao/CineBrain_fMRI_CIFTI), one participant first. Verify access, fsLR axes/order, TR and synchronization; six subjects are insufficient as sole validation.
- [ ] For independent evaluation use [NATVIEW](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) author-cleaned derivatives (22 subjects); download selected processed files, extract DiFuMo64 with NeuroBOLT code, verify same atlas/normalization/timing. Start with rest, then naturalistic conditions and stimulus controls.
- [ ] Alternative: [ds002739](https://openneuro.org/datasets/ds002739) preprocessed task EEG and fMRI; verify actual available derivatives and timing before downloading all files.
- [ ] Audit pretraining overlap for every checkpoint and dataset. Use independent external evaluation and avoid using the original NeuroBOLT fine-tuned checkpoints as an independent baseline if trained on test subjects.

**Pilot budget:** 30–60 aggregate GPU-hours as an initial allocation (not measured). One GPU for feature extraction and one for adapter runs; CPU for ridge/CCA. Defer additional modalities, large-scale LoRA, joint pretraining and full CIFTI conversion. After pilot success, revisit the detailed project plan for external validation and paper-quality evaluation.

**Unverified:** download execution, actual tensor compatibility, local data permissions and overlap, upstream environment installation, exact timing and performance. No tasks are marked completed.