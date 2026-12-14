# MM-2B native-inference proposal — blocked preflight

**Status: PROPOSAL BLOCKED.** No data or weights were acquired; no model inference was run. This document is not an authorization.

## Candidate pair

| Role | Candidate source | Source revision inspected | Checkpoint status |
|---|---|---|---|
| EEG | [CBraMod](https://github.com/wjq-learning/CBraMod) | `b9e961003214326972c567eff390e75b0287e32a` | Public checkpoint identity, exact file size, hash and license were not pinned in this MM-2A pass. No weight downloaded. |
| fMRI | [Brain-JEPA](https://github.com/Eric-LRL/Brain-JEPA) | `b1dfa93eb331d1e70476446b06fc8a1ac3c92345` | README links weights through Google Drive; exact file, size, hash and weight license remain unresolved. No weight downloaded. |

This pair is a candidate only. CBraMod's documented 200-Hz one-second patches and Brain-JEPA's 450-ROI, 160-sample example do not by themselves establish a valid CineBrain/NATVIEW input route. The dataset acquisition and spatial/timing gates failed or remain unresolved before model selection.

## Required before a runnable proposal

1. Researcher/repository-policy resolution for the explicit conflict with `AGENTS.md` and the baseline fidelity gate.
2. Select a dataset and development run in a written preflight before inspecting any recording signals.
3. Verify license, exact product manifest, transfer host approval, and project quota.
4. Establish continuous EEG timing and the corresponding fMRI spatial product, TR, atlas/order and release-level lag convention.
5. Pin checkpoint file identities and license terms; verify source-native preprocessing and exact temporal support.
6. Obtain separate MM-2B authorization for model weights, isolated environment and a bounded CPU/GPU inference smoke.

## Future minimal test contract (not executable yet)

After those gates, the smallest test should use one authorized matched interval, one valid native context per modality, and source-provided processors without padding or stitching unrelated segments. It should record exact input values/provenance, source/checkpoint hashes, tensor semantics, physical time support, output shape, finite values, variance, peak memory and runtime. It must not compute cross-modal similarity or select a lag; those belong to a separately approved diagnostic protocol.

An exact command, input shapes, checkpoint paths, GPU estimate and stop thresholds cannot be specified honestly until the dataset product and checkpoint identities are verified. Do not infer these from dimensions in paper examples.

## Stop conditions

Stop if either native processor cannot consume the acquired product without an unreviewed scientific conversion; timing/lag provenance is ambiguous; exact checkpoint identity/license is unavailable; source/guard permissions conflict; or the test would exceed its separately approved resource cap. Do not substitute arbitrary ROI vectors or task betas for a native fMRI representation.
