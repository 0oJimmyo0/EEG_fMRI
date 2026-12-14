# MM-2B final verification

**Date:** 2026-12-14. **Overall: PARTIAL.** The independent CBraMod EEG qualification passed as a technical frozen forward with project-specific input adaptation. The fMRI route is source-qualified but blocked before acquisition/inference. Synchronized Gate B remains blocked.

## Scope and repository

- Nested worktree: `codex/acmmm-mm11`; starting verified commit `8b73a3b7c826028a9486fbb26a6ab3807662f611`; no unrelated changes were present at start.
- Read `AGENTS.md`, the baseline-fidelity and self-audit policies, the approved additive MM-2B scope, existing MM-2D evidence, model/timing contracts, tracker, decision log and handoff. The repository-local source-driven-development, verification-before-completion, and systematic-debugging instructions were read and applied manually. Automatic activation and independent-agent review are not claimed.
- The private receipt verified the existing exact 17-file package (129,120,194 bytes) and was renewed for MM-2B. No additional participant/run/data was accessed or downloaded. The pre-existing CBraMod checkpoint actual SHA-256 matched the authorized hash.
- The additive MM-2B amendment allowed the described CBraMod independent forward. No executable guard was weakened. No ICME/ICML artifact or permission and no locked test data were accessed.

## EEG result and verification

The source-pinned CBraMod model was loaded strictly from official revision `b9e961003214326972c567eff390e75b0287e32a`; the 19,775,842-byte checkpoint hash was verified and every loaded tensor compared equal to the checkpoint tensor. A single 30-second `[19,30,200]` float32 input from the already processed NATVIEW recording was passed as one `[1,19,30,200]` batch. All output values were finite; population variance was positive (`0.0844214931`); two repeated forward calls had max absolute difference `0.0` against predeclared `rtol=1e-5, atol=1e-6`.

Measured A6000 run: two forwards took 1.086104 seconds; peak allocated memory 34,654,208 bytes. Measured forward GPU time was 0.000302 hours. Including a failed 2-second allocation that stopped before model loading, conservatively allocated GPU time was about 0.00361 hours, under the authorized 0.25-hour ceiling. The failure root cause was an absolute-script import path omission; a minimal fix and external-working-directory synthetic test passed before successful execution. No model training or crossmodal computation.

The 250→200-Hz anti-aliased resampling and unit handling are explicit. T7/T8/P7/P8 were mapped only to positional aliases T3/T4/T5/T6. No additional filtering or rereferencing was done. This is **released-code inference with a project-specific preprocessing adaptation**, because exact NATVIEW filter/reference equivalence to the TUEG pretraining data is unknown. It is not evidence of downstream task performance or a native-pipeline reproduction.

## fMRI and temporal findings

- Original Brain-JEPA source pin: `b1dfa93eb331d1e70476446b06fc8a1ac3c92345`. Source input after the dataset channel axis is `[B,1,450,T]`; ROI order is Tian-S3-50 then Schaefer-400. The original 160-frame configuration has ten 16-frame temporal patches and global attention. At NATVIEW TR 2.1 s, 160 frames have 336-s frame-bin support and no more than one disjoint context fits in the longest 358.168-s EEG segment.
- Meta NeuralBench adapter pin: `feb4a95409e7e3510bfc09f9be607d40a1662d40`. It mean-pads temporal inputs to patch multiples and adapts temporal-position handling. The 16-frame setting has 33.6-s frame-bin support, but remains adapted and globally context-dependent. There is room for multiple disjoint windows by duration alone (at most ten in the longest segment before margins); this is not a valid synchronized retrieval count.
- Brain-JEPA repository has no declared GitHub license and no root `LICENSE`. Meta loader identifies author checkpoint Drive ID `1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR` and checks 1,513,861,285 bytes, but no checkpoint cryptographic digest or explicit weight license was verified. The 450-row gradient mapping is a 344,558-byte Git object; exact atlas label assets, versions/licenses/order, MNI reference vintage and run-specific warp are unresolved. No fMRI files/checkpoint/atlas/template were acquired.
- Gate B remains blocked by the unresolved run-specific initial-volume/dummy history. The marker/volume ordinal mapping remains conditional. No representation similarity, alignment, retrieval or lag choice was computed.

## Test and policy outcomes

Fresh verification commands:

```text
python3 -m unittest acmmm.tests.test_cbramod_input acmmm.tests.test_recording_contract -v
Ran 24 tests — OK

python3 -m py_compile acmmm/qa/cbramod_input.py acmmm/qa/prepare_cbramod_recording.py acmmm/qa/run_cbramod_smoke.py
passed

git diff --check
passed
```

The repository's Lmod startup continues to print the known `StdEnvACCRE/2023.lua` `check_vm` warning; it did not prevent these commands or the authorized Slurm run. The official upstream CBraMod source checkout was used read-only; a Python import created only untracked `__pycache__` files there, which were removed without modifying tracked source.

During earlier CPU sidecar discovery, an exploratory parser briefly printed the first row of a headerless numeric file from the already approved package. This was unnecessary, was not used, and did not expose another recording or data package; no values are copied into Git. The minimization lapse is disclosed in the EEG audit.

## Final statuses and stopping point

| Work package | Status |
|---|---|
| MM-2B-E independent CBraMod EEG | **TECHNICAL PASS with documented preprocessing adaptation** |
| MM-2B-S Brain-JEPA source comparison | **VERIFIED at source level only** |
| MM-2B-F fMRI spatial/atlas/checkpoint path | **PARTIAL / BLOCKED** |
| MM-2B-T synchronized timing | **BLOCKED** |
| MM-2B-P fMRI execution package | **PARTIAL; proposal only** |
| Overall MM-2B | **PARTIAL** |

Next action: obtain authoritative exact identities and use terms for the Brain-JEPA gradient object, Schaefer-400 and Tian-S3-50 assets, the MNI152 3-mm reference, and the author checkpoint. Consolidate them into one exact allowlist and request separate approval. Do not run fMRI inference or paired evaluation before these gates pass.

The successful EEG result is development feasibility evidence, not a publication-grade finding. If future verified results are promising, propose the additional participants, datasets, backbones, repeated calibration, and multimedia/functional evidence needed for ACM Multimedia claims, with costs and separate authorization.
