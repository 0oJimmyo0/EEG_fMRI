# MM-2B-E — CBraMod independent EEG qualification

**Status: TECHNICAL PASS for one frozen, project-adapted input; not a native-pretraining-protocol reproduction.**

## Scope and identity

- Authorization: additive ACM MM-only MM-2B exception in `AGENTS.md`; fresh private scope, CPU-input and inference receipts were used. Existing 17-file NATVIEW package only; no new signal or checkpoint acquisition.
- Repository revision bound to the successful run: `8b73a3b7c826028a9486fbb26a6ab3807662f611`.
- Official CBraMod checkout: `b9e961003214326972c567eff390e75b0287e32a`; relevant source hashes and clean tracked checkout were receipt-verified.
- Checkpoint: pre-existing approved official `pretrained_weights.pth`, 19,775,842 bytes, SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`; provider model card identifies Apache-2.0. No checkpoint was downloaded in this stage.
- Official model construction used the source configuration (`in_dim=200`, `out_dim=200`, `d_model=200`, 12 layers, 8 heads, sequence length 30). `torch.load(..., weights_only=True)` was used. State keys/shapes matched and loading was strict; every loaded tensor was compared exactly with the hash-bound state dictionary.

## Input contract and adaptation

The approved recording is 60-channel, 250-Hz processed EEG with average reference and ten removed intervals. The source TUEG pretraining recipe specifies 19 channels in a fixed order, 200 Hz, 200 samples per patch, 30 one-second patches, and additional filtering/notch processing on its source corpora. For this smoke, the verified source-name order was selected from the already processed NATVIEW signal. T7/T8/P7/P8 were canonicalized to the positional aliases T3/T4/T5/T6 without interpolation. MNE values were read in microvolts once; anti-aliased polyphase 4/5 resampling was performed only after isolating a continuous interval. No second filter or rereference was applied because run-specific NATVIEW filter provenance and exact reference equivalence to the CBraMod training subsets are not established.

One deterministic 30-second interval, beginning two seconds inside the earliest longest continuous segment with one-second resampling margins, produced `[19,30,200]` float32 patches (456,128 bytes), all finite. The actual model batch was `[1,19,30,200]`.

## Forward result

The official model returned `[1,19,30,200]` token embeddings (channel × temporal patch × embedding width). All values were finite; population variance was `0.0844214931`. Two forwards on the identical input had maximum absolute difference `0.0`, within the predeclared `rtol=1e-5`, `atol=1e-6` repeatability criterion.

On one NVIDIA RTX A6000, two forwards took `1.086104` seconds and used a peak of `34,654,208` allocated bytes (about 33.0 MiB). Measured forward time was `0.000302` A6000 GPU-hours. One earlier 2-second allocation failed before model loading because an absolute-path script invocation did not include the repository on `sys.path`; root cause was fixed and a synthetic external-working-directory import regression check passed before the successful run. Counting both short allocations conservatively gives approximately `0.00361` allocated GPU-hours. No training, fMRI inference, cross-modal calculation, retrieval, alignment, or lag selection occurred.

The result verifies a frozen official-code CBraMod forward under the documented NATVIEW input adaptation. It does not establish equivalence to the original TUEG pretraining distribution, validate a downstream task, or verify synchronized EEG–fMRI representation alignment.

## Verification

Fresh final CPU checks: `python3 -m unittest acmmm.tests.test_cbramod_input acmmm.tests.test_recording_contract -v` (24 tests, pass) and `python3 -m py_compile acmmm/qa/cbramod_input.py acmmm/qa/prepare_cbramod_recording.py acmmm/qa/run_cbramod_smoke.py` (pass). Synthetic failures cover incorrect rate/unit/channel/order, insufficient or cross-boundary context, checkpoint identity, encoder dispatch, temporal gaps and invalid volume correspondence. Private result and receipt hashes remain outside Git. No independent review agent was used.

## Data minimization note

During CPU sidecar discovery, an exploratory parser briefly printed the first row of one headerless numeric file in the already approved 17-file package. It did not access another recording or file outside the package and was not used for preprocessing, selection, inference, or analysis. No values are reproduced in this report; this minimization lapse is retained in the private audit log. Subsequent inspection used header/shape-only handling.
