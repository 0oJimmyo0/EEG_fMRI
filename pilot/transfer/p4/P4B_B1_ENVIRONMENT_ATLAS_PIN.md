# P4-B1 — Isolated Environment, Atlas and Checkpoint Pinning

Status: pinned before any NATVIEW object body download. Base research commit
`ea47437` (P4-B0 bridge complete). P4-A/P4-B0 frozen documents are unchanged.

## Isolated environment

- P4-B isolated overlay environment: `.work/env/p4-external/bin/python`
  (Python 3.11.5), created without modifying the verified P3 interpreter
  `.work/env/neurobolt-replication/`.
- nilearn installed and pinned in the isolated overlay:
  **`nilearn==0.12.1`**, path
  `.work/env/p4-external/lib/python3.11/site-packages/nilearn/__init__.py`.
  `nilearn==0.14.1` was evaluated and rejected because it removed the
  `nilearn.input_data` import used by official NeuroBOLT `making_difumo.py`;
  0.12.1 preserves `NiftiMapsMasker`, `NiftiLabelsMasker`,
  `nilearn.masking.compute_epi_mask` and the official `making_difumo.py`
  import surface while supporting the existing Python 3.11 stack.
- Pinned overlay packages: `nibabel 5.5.0`, `lxml 6.1.1`, `requests 2.34.2`,
  `packaging 26.4`, `idna 3.22`, `urllib3 2.8.1`, `certifi 2026.11.20`,
  `charset-normalizer 3.5.3`, `importlib-resources 7.1.0`.
- Read-only inherited base packages (unchanged): numpy 2.4.2, scipy 1.17.0,
  scikit-learn 1.8.0, mne 1.12.1, torch 2.12.1, pandas 3.0.0, joblib 1.5.3,
  jinja2 3.1.6. No package was installed into the verified P3 interpreter.
- Import/API checks: `from nilearn.input_data import NiftiMapsMasker,
  NiftiLabelsMasker` succeeds; `nilearn.masking.compute_epi_mask` exists;
  synthetic `NiftiMapsMasker` smoke parity is included in readiness checks.

## DiFuMo-64 atlas pinning

Fetched via isolated nilearn `fetch_atlas_difumo(dimension=64,
resolution_mm=2)` into
`.work/runs/p4-external-validation/assets/difumo/difumo_atlases/64/`.
The function downloads the same official OSF records as official NeuroBOLT
`fetcher.py` (`https://osf.io/pqu9r/download` atlas archive and
`https://osf.io/4k9bf/download` README). No atlas file is committed to Git.

| Asset | Bytes | SHA-256 |
|---|---:|---|
| `64/labels_64_dictionary.csv` | 6737 | `0e1d2822391f7916f72e118061fb108a98e3dd6f92e0d4a285a39a0d1e30cd3a` |
| `64/2mm/maps.nii.gz` | 2247088 | `c16cd4d84d648be1d6c09719def825fc0028d852b4302e2e4784739f3ee0f0f5` |
| `64/3mm/maps.nii.gz` (downloaded by archive, not used) | 1726795 | `5dfc063e7d50104cdb88585afe437c808dc3d90a32987b8837409badbc90c634` |
| `README.md` | 2773 | `49a79fa4ded27916716ffa13758fb8c2d56cd2d7f30dec652ced27f40118f26d` |

- Official `making_difumo.py` uses `resolution_mm=2` maps, `NiftiMapsMasker`
  with `detrend=True`, `standardize=True`, `standardize_confounds=True`,
  `high_variance_confounds=False`, motion confounds, then drops global-signal
  columns; the 2mm map shape is `(104, 123, 104, 64)` float32 with 2 mm
  affine; masker resampling target remains the official default (`data`).
- Ordered ROI labels from `labels_64_dictionary.csv` (`Difumo_names`, 64
  unique names) **exactly match** the verified NeuroBOLT release
  `roi_order`; canonical digest is
  `4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443`
  (sha256 of compact JSON list, matching T1 `validate_roi_order_digest`).
- NATVIEW target extraction will use the pinned 2mm atlas + official
  `NiftiMapsMasker` procedure on each provider-preprocessed MNI152 3-mm
  BOLD run and verify label digest; no Schaefer substitution and no extra
  target filter/normalization.

## Encoder/checkpoint pins (zero new checkpoints)

| Source | Revision / hash | Checkpoint |
|---|---|---|
| CBraMod | official revision `b9e961003214326972c567eff390e75b0287e32a`; local `.work/working/CBraMod` HEAD matches; `models/` tracked tree clean | `.work/weights/cbramod/pretrained_weights.pth`, 19,775,842 bytes, SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` |
| LaBraM | official revision `c431221e6cfd23dbfa9950e0180682fb322b0548`; local `LaBraM/` checkout HEAD matches and tree clean | `/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/LaBraM/checkpoints/labram-base.pth`, 96,612,769 bytes, SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` |
| Random CBraMod control | deterministic architecture-matched init seed `12345`; no pretrained weights | state hash recorded at extraction; 0 new checkpoint files |
| NeuroBOLT source | `b51b966516a9b0c0a87e6ee6a7b997101a443394`; local `.work/upstream/NeuroBOLT` HEAD matches | reference `making_difumo.py`/loader source only |

## Access and resource confirmation

- NATVIEW acquisition is authorized only within the existing P4-B caps:
  ≤6.5 GB decimal transfer, ≤25 GB decimal peak storage, ≤24 CPU-core-hours
  total (including completed bridge), ≤0.5 A6000 GPU-hour, 0 new checkpoints.
- Provider source: official NITRC/FCP-INDI NATVIEW processed/raw CSV
  manifests; NITRC/INDI registration and noncommercial academic use were
  confirmed by the researcher in the repository authorization record
  (P4-A source audit/ACM MM read-only records); no NEMAR license assumption.
- Provider allowlist: 436 objects / 40 rest sessions / 22 participants /
  4,808,204,848 decimal bytes; CSV SHA-256 pinned in the private allowlist
  manifest; refreshed HEAD metadata revalidation performed before readiness
  PASS. No object bodies have been requested yet.
- ACCRE storage quota/headroom checked before transfer; all writes will stay
  in isolated `.work/runs/p4-external-validation/`.
