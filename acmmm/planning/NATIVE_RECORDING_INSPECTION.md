# Native recording inspection — MM-2D

**Scope:** CPU-only inspection of the exact 17 previously approved NATVIEW files, without new signal/checkpoint/atlas acquisition, inference, preprocessing, atlas extraction, or alignment. Private identities, object paths, hashes, event rows, and signal values remain in owner-only records.

## Identity and inspection integrity

The current private MM-2D receipt records 17 file identities. A fresh local verification rehashed all 17 existing files against that receipt: 17/17 size and SHA-256 matches, 129,120,194 bytes total. The private receipt and row-level timeline are mode 0600; they are not tracked. The private timeline file is 89,908 bytes. No participant signals or checkpoints were newly downloaded, and no external reference, atlas, or spatial transform payload was acquired. The inspection remained CPU-only.

## EEG

MNE 1.12.1 reads the approved EEGLAB `.set`: 60 channels, 250 Hz, 159,867 stored samples (639.468 s), average reference per the dataset product history/metadata, and all stored samples finite. The BIDS channel table reports `uV`; MNE exposes the numerical signal in SI volts. The interpretation of magnitude as microvolts must therefore apply the V→µV factor once when a future model expects µV; do not rescale values already converted. Channel identity/order and coordinate metadata were available and matched for the inspected channel set. Ten EEGLAB `boundary` events carry removed-sample durations totalling 18.12 s. The data are discontinuous and must not be concatenated across those boundaries. The longest uninterrupted original-time segment is 358.168 s. Per-run preprocessing detail remains incomplete: the official pipeline describes 0.3–50 Hz filtering, 250-Hz resampling, scanner-trigger gradient correction, pulse/QRS handling and average reference, while the derivative itself does not preserve a full execution log proving every step for this recording.

The original EEGLAB `urevent` provenance is essential. It contains 288 scanner `R128` markers; 286 are linked to retained processed samples and two fall inside removed intervals (volume ordinals 0 and 201). For 1,906 linked events, processed latency plus all preceding removed-sample durations reproduces the original `urevent` time to <1e-9 s. The private mapping preserves gaps rather than treating the compacted `.set` as uninterrupted.

## fMRI and spatial provenance

The inspected BOLD product is a gzip-compressed NIfTI-1, 61×73×61×288 float32, voxel spacing 3 mm, TR 2.1 s. All 78,230,304 stored values are finite. It has 288 rows in the associated motion-confound file. Header qform and sform both use code 1 (scanner-anatomical) and carry matching matrices. The filename suffix identifies `mni152.3mm`; official CCS source at the pinned NATVIEW code revision applies the functional-to-anatomical and anatomical-to-standard warp using `MNI152_T1_${res_std}mm.nii.gz` as reference and writes the `.mni152.${res_std}mm.nii.gz` derivative. This materially supports MNI152 3-mm provenance, rather than merely inferring it from image dimensions. It does not establish the exact template vintage, run-specific warp execution, or visual anatomical overlay; the header semantic codes are inconsistent with the claimed standard-space output. NIfTI qform/sform codes must not be rewritten as a substitute for verification.

No template image, brain-mask payload, atlas volume, or additional transform product was acquired. No overlay, registration QA, or ROI extraction was performed. The available optional Schaefer product is a network summary, not a labeled Schaefer-400 time series and not Brain-JEPA's ordered 450-region input. Future Brain-JEPA use needs the exact Schaefer-400 and Tian-S3-50 maps, their ordered region definitions, and verified mapping into this exact standard-space grid. This requires an exact allowlist and separate approval for atlas/reference payloads or CPU extraction.

## Retained-volume timing reconstruction

The 288 original `R128` `urevent` times are regularly spaced at 2.1 s and correspond ordinally to the 288 output volume sequence under the official NATVIEW scanner-trigger convention. Two markers lie in removed EEG gaps, so their physical times are known but there are no corresponding EEG samples. The 286 retained EEG trigger events align after restoring boundary durations; the maximum reconstruction residual is <1e-9 s. This is a source-consistent retained-volume sequence map. Run-specific `ndvols` and scanner dummy-volume accounting remain unverified because the approved products do not include the exact preprocessing invocation/log or a per-volume onset schedule. The paper's general five-volume removal statement does not license subtracting five from the matched 288-event retained sequence.

The longest continuous EEG segment is 358.168 s. It can contain one Brain-JEPA 160-frame context at 2.1-s sampling (160 acquisition intervals = 336 s; first-to-last sample spacing = 333.9 s), assuming the retained-volume map and boundary margins are confirmed. It cannot contain two disjoint full contexts. A 20-frame SwiFT window at 2.1-s TR spans 42 s of frame-bin support (39.9 s between first and last volume onsets); at most eight nonoverlapping windows fit in that segment before additional filtering, lag, or edge margins. These are geometric upper bounds, not a retrieval dataset: exact spatial transformation, model-native preprocessing, candidate construction and independent participants remain unresolved.

## What this inspection establishes

- Dataset/run-level simultaneous acquisition: supported by official data organization and scanner-trigger provenance.
- Original scanner marker sequence: 288 regular triggers; processed EEG has 286 sample-linked events because two markers were removed with EEG gaps.
- Retained output volume ordinal map: source-consistent and reproducible, conditional on per-run dummy-volume provenance.
- Continuous EEG support: discontinuous; one longest 358.168-s interval.
- Spatial pipeline provenance: MNI152 3-mm registration path supported by the exact derivative naming and pinned official CCS transform source.
- Header coordinate semantics: unresolved/inconsistent because qform/sform codes are scanner-anatomical.
- Native foundation-model representation and inference: **not verified**. No model was loaded.

## Historical correction

The MM-2A.2 report [MM_2A_RECORDING_VERIFICATION.md](../audits/MM_2A_RECORDING_VERIFICATION.md) is retained as a contemporaneous record of its then-available `event` table and uncertainty. Its statements that the exact event map remained wholly unresolved and that the longest interval was 356.86 s are superseded by this MM-2D `urevent` reconstruction. The run-specific initial-volume uncertainty and spatial header inconsistency remain open.
