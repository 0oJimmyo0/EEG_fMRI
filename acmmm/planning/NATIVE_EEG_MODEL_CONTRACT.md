# Native EEG model contracts — source-level only

**Status: CONDITIONAL; no native forward pass or data inspection.** Revisions are public Git `HEAD` values observed 2026-12-13; checkpoint files were not downloaded.

| Model | Source and verified contract | Dataset implications / unresolved items |
|---|---|---|
| **CBraMod** | [Official repository](https://github.com/wjq-learning/CBraMod), `b9e961003214326972c567eff390e75b0287e32a`; inspected `README.md`, `models/cbramod.py`, preprocessing source. Input shape is `(batch, channels, temporal_patches, samples_per_patch)`; model default is 200 samples per patch and positional sequence length 30. The README’s 22-channel/4-patch example is a forward shape example, not proof of pretrained-context equivalence. Paper/source pretraining uses 200 Hz EEG and 30 one-second patches. | CineBrain 1 kHz or segmented 0.8-s data require a verified resampling and channel/ECG/EOG policy. The public preprocessed archive’s continuity, units, reference, montage and exact preprocessing are unknown. A shorter accepted tensor does not establish pretrained semantic compatibility. |
| **LaBraM** | [Official repository](https://github.com/935963004/LaBraM), `c431221e6cfd23dbfa9950e0180682fb322b0548`; inspected README and `modeling_pretrain.py`. README requires 0.1–75 Hz, 50 Hz notch, 200 Hz and µV; patch names encode 200-sample channel patches. Forward path accepts explicit `input_chans` for spatial/channel identities. | Channel-name/order mapping, physical units, artifact processing and context used for the selected checkpoint must be frozen from official configuration. Do not reuse historic caches. CineBrain’s 0.1–30 Hz paper recipe differs from LaBraM’s 0.1–75 Hz recipe; any bridge is an adaptation requiring review. |
| **UBM EEG** | [Official repository](https://github.com/facebookresearch/universal-brain), `8bb91c7dfe6336eb3839436aee4568d4b9bad0ed`; README/config source: 200 Hz, 0.1–75 Hz, 50/60 Hz notches, robust per-channel scaling, 8-s windows, MNI305 position per channel. Released checkpoint sizes are xtiny/tiny/small/base; large is not released. Code MIT; weights CC BY-NC 4.0. | Requires continuous 8-s signal, trusted electrode positions/frame and a clear neural-channel versus ECG/EOG rule. CineBrain clip-level segment metadata do not establish this path. |

## Status by source dataset

- CineBrain: **CONDITIONAL NATIVE PATH** for CBraMod/LaBraM/UBM only if one contiguous run and the official sampling/channel contracts are verified from actual archive metadata. Current paper/card disagreement on channel/ECG description is unresolved.
- NATVIEW: **CONDITIONAL NATIVE PATH** for LaBraM/CBraMod after verified raw/derivative continuity, unit/reference, channel map and scanner-artifact processing. The 5000 Hz public catalog metadata is not a preprocessing recipe.
- No model is **NATIVE VERIFIED**. Tensor-shape compatibility is not methodological verification.
