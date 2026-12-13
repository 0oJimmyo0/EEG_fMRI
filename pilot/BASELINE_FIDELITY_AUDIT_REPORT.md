Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
# F0 baseline-fidelity audit

**Date:** 2026-12-13
**Overall baseline status:** **partial; further stages blocked pending review.**
**P0 correction status:** **verified for the stated frozen-feature/readout protocol.**

## Scope and outcome

F0 audited the authorized NeuroBOLT-release cohort and repaired the P0 random-CBraMod feature dispatch error. It did not access the five locked participants/eight scans, train another neural network, or process a new dataset. The existing release contains 12 training participants/15 scans and five development participants/six scans; each scan contributes 567 aligned windows. All six development scans were evaluated only after the grouped calibration selection and all-participant refit.

The feature-cache defect is corrected. An official CBraMod pretrained encoder and a separately initialized random encoder were replayed on all 21 permitted scans. Both historical and newly extracted feature arrays matched the same official encoder outputs exactly (`max absolute error = 0`, `relative L2 error = 0`); the pretrained and random state fingerprints differ. The corrected random ridge score is materially different from the invalid P0 v1 score. The other P0 baseline scores reproduce the v1 aggregates to floating-point precision.

This verifies P0's project-matched frozen feature comparison. It does **not** establish exact paper reproduction for NeuroBOLT, UnEBOLT, CBraMod, or LaBraM. The complete local script inventory and detailed model contracts are [here](audit/SCRIPT_AUDIT_INVENTORY.md) and [here](audit/model_contracts.json). Private machine-readable manifests and receipts remain under `.work/audit/` and `.work/runs/`.

## P0 corrected results

The protocol uses release-direct 64-ROI targets, the same 567 EEG windows per scan, participant-grouped four-fold calibration validation, participant-macro complete-scan MSE for ridge-alpha selection, then refits on all 12 training participants. No development outcome selected a model or hyperparameter. Metrics are means of complete-scan metrics, with scans first averaged within participant for the participant column.

| Model | Pearson r participant / scan | R² eval participant | R² train participant | MSE participant | RMSE participant | Prediction variance | Bias | FC edge r participant | FC edge MSE participant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Training mean | 0.0000 / 0.0000 | -0.0002 | 0.0000 | 0.9940 | 0.9969 | 0.000003 | -0.0083 | 0.0000 | 0.3217 |
| Band power + ridge | 0.2816 / 0.2889 | 0.0680 | 0.0681 | 0.9264 | 0.9619 | 0.0560 | -0.0888 | 0.3633 | 0.1661 |
| Frozen LaBraM + ridge | 0.2763 / 0.2906 | 0.0703 | 0.0704 | 0.9241 | 0.9610 | 0.0326 | +0.0267 | **0.4210** | **0.1328** |
| Frozen pretrained CBraMod + ridge | **0.2991 / 0.3069** | **0.0884** | **0.0885** | **0.9063** | **0.9515** | 0.0532 | -0.0282 | 0.3754 | 0.1569 |
| Frozen random CBraMod + ridge (corrected) | 0.2599 / 0.2697 | 0.0672 | 0.0673 | 0.9272 | 0.9625 | 0.0328 | -0.0193 | 0.3748 | 0.1412 |

Ridge α was 10 for all four feature models. The selected-alpha participant-macro validation MSE means were 0.9195 (band power), 0.9400 (LaBraM), 0.9332 (pretrained CBraMod), and 0.9602 (random CBraMod); the training-mean fold baseline averaged 1.0030. All four fold curves are in [the corrected aggregate JSON](p0/results/primary-cohort-corrected-v2.json).

The v1 random-CBraMod row (`r = -0.0300` participant, `-0.0356` scan) is invalid and must not be used. It dispatched pretrained features for the ten historical scans and random features for only eleven new training scans. The corrected values are `r = 0.2599` participant and `0.2697` scan. These values replace the v1 random row; the change is a correction to feature identity, not a scientific gain estimate. Band-power, LaBraM, pretrained-CBraMod, and training-mean rows match v1 within `1.2e-16` in participant Pearson r.

### Corrected alignment and connectivity controls

The independent scorer reports per-ROI temporal prediction variance for all 64 ROIs in the aggregate JSON. The fixed-lag controls use the same predictions and six development scans, compare non-wrapping windows of 447 frames at offsets of ±120 frames (252 seconds), and report both scan- and participant-averaged Pearson/MSE. Participant-averaged shifted-target Pearson r was:

| Model | -120 frames | +120 frames |
|---|---:|---:|
| Band power + ridge | -0.0522 | 0.0054 |
| Frozen LaBraM + ridge | -0.0551 | 0.0040 |
| Frozen pretrained CBraMod + ridge | -0.0830 | 0.0274 |
| Frozen random CBraMod + ridge | -0.0571 | 0.0072 |

The static reference is the mean of scan-wise Pearson connectivity matrices from the 15 training scans. Against development target FC it has scan-averaged edge r `0.6966` and edge MSE `0.02466`; participant-averaged values are `0.6975` and `0.02606`. Dynamic predicted FC metrics are reported separately above. These controls are descriptive and do not establish physiological specificity.

The corrected random result was independently refit with `StandardScaler` plus scikit-learn `Ridge(solver="svd")`, scaling the penalty by training sample count. Grouped alpha selection agreed at 10; the maximum absolute difference between the independent development predictions and saved predictions was `3.55e-15`. Independent full-scan metric recomputation had maximum absolute difference `1.67e-16` from the primary scorer. Public JSON contains participant pseudonyms and cohort aggregates only; scan-keyed intermediate controls were preserved privately and are not committed.

## Dataset and source provenance

The dataset QA passed for all 21 permitted scans. Publisher checksums matched for all 63 source files; participant roles are disjoint; channels, ROI labels, frame indices and triggers align; targets have shape `(567, 64)`; and the upstream EEG preprocessing replay differed by at most `0.000601 µV`. The data contain a brief high-amplitude excursion in one training scan and boundary annotations overlapping windows; neither was used for post-hoc exclusion. Release-direct BOLD targets are already processed and were not filtered or normalized again. Full cohort details and limitations are in [DATASET_QA_REPORT.md](DATASET_QA_REPORT.md).

| Model | Paper-linked source / revision | README executable reference | Paper protocol / reported task | Actual F0 status |
|---|---|---|---|---|
| NeuroBOLT | [Official repo](https://github.com/soupeeli/NeuroBOLT), `b51b966516a9b0c0a87e6ee6a7b997101a443394`; GPL-3.0 code, Apache-2.0 dataset release | Python 3.9, PyTorch 2.0, CUDA 11.8; `main.py`, original engine and dataset loader; README examples use batch 16 intra-scan and 64 inter-scan | Paper reports inter-subject 18/5/6 scan split and 7-signal results; 30 epochs, batch 64, AdamW, 5 warmup epochs, layer decay 0.65. Appendix describes no extra EEG high-pass for the main protocol; released loader applies 0.5 Hz | P0 used frozen LaBraM features as a matched probe, not NeuroBOLT. Prior official-code bridge is a separate partial reproduction on the authorized split; exact paper split is blocked by the test lock |
| UnEBOLT | [Official repo](https://github.com/neurdylab/UnEBOLT), `09a382897b85820854ddd4e47a1f851fa43d32d9`; GPL-3.0 | Python 3.9, PyTorch 2.0, CUDA 11.8; README command uses 20 epochs, batch 64, inter-scan, full 64 ROI. Default loader can download/cache data; inference defaults to test | MIDL paper's native task predicts joint 64-ROI BOLD and evaluates temporal and connectivity metrics; its split is not the authorized split | No UnEBOLT run in F0. Earlier four-person work is a project-matched bridge and remains partial; no claim of exact paper reproduction |
| CBraMod | [Official repo](https://github.com/wjq-learning/CBraMod), `b9e961003214326972c567eff390e75b0287e32a`; MIT; checkpoint SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` | README installs `requirements.txt`, points to `pretrain_main.py` and `finetune_main.py`, and links the authors' checkpoint | ICLR paper evaluates EEG decoding/classification tasks, not EEG-to-fMRI | Official raw encoder loaded the checkpoint strictly and was replayed on all 21 permitted scans. Frozen ridge to BOLD is our matched-task adaptation, not original downstream reproduction |
| LaBraM | [Official repo](https://github.com/935963004/LaBraM), local pristine revision `c431221e6cfd23dbfa9950e0180682fb322b0548`; MIT; generic checkpoint SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c` | README setup uses Python 3.11, PyTorch 2.0.1 and CUDA 11.8; native downstream path includes channel mapping, tokenization and task-specific fine-tuning | ICLR paper and README address EEG representation learning/classification; frozen ridge to BOLD is an internal probe | F0.1 verified exact checkpoint-tensor equality and default-path CPU FP32 output parity with historical fork on eight matched calibration windows. Historical autocast/FP16 cache parity remains unresolved; see F0.1 supplement |

The **executed P0 environment** was the existing project-local Python 3.11.5 environment with PyTorch 2.12.1, CUDA 13.2 runtime, NumPy 2.4.2, SciPy 1.17.0, scikit-learn 1.8.0, MNE 1.12.1, pandas 2.3.3, and timm 0.4.12. This differs from the README environments for NeuroBOLT/UnEBOLT and LaBraM. The frozen-feature regression used no GPU; the two A6000 feature jobs and the official consistency replay consumed 123 seconds total, `0.0342` aggregate A6000 GPU-hours. The CPU full-cohort fit took 31.1 seconds; independent scikit-learn verification took about 5.5 minutes.

README blob IDs at the pinned upstream revisions are NeuroBOLT `6fd7b592e93060f6fd19acdbf11be9be27e0ae07`, UnEBOLT `da6cf132e8ce969ce7312f5cf1c8fc979210b3aa`, CBraMod `de815f724772ff4c8fb4c7f8b0b93cefbd5c8258`, and LaBraM `9ba0d1a4602ffb6fefa68c203650fc40e2a0314a`. The generic LaBraM checkpoint used in prior NeuroBOLT/UnEBOLT paths has SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`.

## Audit coverage and model fidelity

- The script inventory includes 362 project code/config/dependency files and 122 tracked files from the five local upstream clones. Static checks compiled 337 Python files and ran `bash -n` on 83 shell/Slurm files; no syntax failures were found. These counts include scripts that are archived or historical.
- The P0 suite passed 27 synthetic/regression tests; the audit receipt suite passed four tests for missing, stale, failed, and valid receipts. The synthetic checks cover model-first cache dispatch, duplicate/missing/wrong-hash rejection, role/scan guards, complete-scan metrics, feature shapes, static FC, shifted windows, and participant-macro ridge selection. The public-safe [test log](audit/F0_TEST_LOG.txt) records commands and counts; raw execution logs stay private.
- The fresh private `p0-correction-v2` receipt binds the current script/config/model/data-manifest hashes to the executed checks (closure SHA-256 `1426fe726271df67f464d5a5184b865fbfbaf98a0586b2b33d8a1fdef2c1fdd8`). The correction-v2 v9 seal binds the source, features, input manifests, baseline predictions, corrected public aggregates and prior fit receipt. A receipt becomes stale when any listed input changes; both P0 entry points fail closed.
- CBraMod's production feature path used the official repository and strict checkpoint loading. The checkpoint digest and complete `state_dict` fingerprint were recorded; pretrained and scratch fingerprints differ. The historical feature cache from a fork and all newly extracted features matched the same official encoder exactly on 11,907 windows per encoder. The model was frozen for P0, so optimizer updates and training gradients are not applicable.
- NeuroBOLT and UnEBOLT prior training reports include successful authorized training, checkpoint mapping coverage and parameter-update checks, but historical artifacts do not contain a complete per-block tensor fingerprint for every production run. UnEBOLT recorded 219 required LaBraM backbone tensors and a full-cohort model preflight; this is not retroactive equality proof for every checkpoint. LaBraM fork-to-official numerical parity remains blocked. These models are therefore **partial**, not fully verified native replications.
- Remaining project scripts were inventoried and syntax-checked but not all received semantic review or runtime execution. Archived launchers that could access test/default data are not run. The report does not mark these paths passed.

## Repairs and affected artifacts

The repair ledger is [pilot/p0/REPAIR_LEDGER.md](p0/REPAIR_LEDGER.md). The blocking correction is the model-specific feature registry: v1's random-CBraMod row and its selected alpha, prediction, FC, and ranking are invalid. The original v1 JSON is preserved as a historical artifact. The corrected row, its CV curve, complete-scan predictions, per-ROI variance and connectivity controls are in the versioned correction-v2 result. All other P0 rows reproduce within numerical tolerance. The first independent sklearn verifier attempt exposed an aggregate-level indexing mistake; a regression test was added, the lookup was corrected, and the independent reference then passed. Scan-keyed draft control output remains private.

## Remaining blockers and decision

1. Exact paper-native split reproduction conflicts with the five locked test participants. Do not weaken the lock.
2. NeuroBOLT paper and released EEG filtering differ; published target preprocessing includes run-level operations that cannot be assumed to match release-direct arrays. Keep those protocols distinct.
3. LaBraM's prior cache was produced from a different source revision and precision path than the pristine official clone. F0.1 verifies default-path CPU parity on eight windows, but historical CUDA-autocast/FP16 cache parity across all cached scans remains unresolved.
4. Full tensor-level production-load verification is now complete for the current NeuroBOLT production initializer. This does not retroactively verify historical NeuroBOLT or UnEBOLT run checkpoints; preserve those historical runs' `partial` status.
5. P0 is a matched frozen-feature/readout benchmark, not a neural baseline training comparison. No architecture innovation or next-stage model is authorized by this report.

**Recommendation:** accept the corrected P0 readout results with the stated model-fidelity limitations. Keep the overall fidelity gate open and stop at F0 for review. Do not start F1, UnEBOLT follow-up, another baseline, or an innovation until approval.

## F0.2 closeout supplement

F0.2 supersedes the LaBraM-cache portion of blocker 3 above for the Stage D temporal features consumed by P0. The actual P0 feature family was replayed using the pinned official LaBraM implementation and checkpoint on all 21 authorized training/development scans; every cached temporal feature matched exactly. No P0 feature, prediction, fit or metric was changed. Historical cache families not consumed by P0 remain outside this verification. Details, aggregate evidence and the final registry are in [F0.2 report](F0_2_LABRAM_CACHE_REPORT.md), [aggregate replay evidence](audit/evidence/F0_2_LABRAM_REPLAY_EVIDENCE.json), and [verified P0 registry](p0/results/verified-baseline-registry.json).

## F0.1 closeout supplement

**Scope:** audit-infrastructure and provenance fixes only. The user accepted corrected P0; no P0 fit, baseline or metric was rerun. No supervised training was launched. Two sequential A6000 parity diagnostics were explicitly approved and completed (80 seconds aggregate; approximately 0.022 GPU-hours); neither accessed development/test targets or regenerated a feature family.

The F0.1 implementation was initially verified against `main` at `348673435e4799d351d0dfbbd5a18291c3466771`, then updated and synced through the subsequent F0.1 commits. Latest `main` adds the F0.2 targeted-verification plan; that plan is linked here for context and has not been executed.

### Audit inventory and receipts

The scanner now traverses only the project tree outside `.work`, the named pristine model checkouts under `.work/upstream/`, the three patched checkouts under `.work/working/{NeuroBOLT,UnEBOLT,CBraMod}`, the historical LaBraM fork under `.work/working/LaBraM`, and NeuroBOLT's explicit local dependency directory. It prunes data, checkpoint, cache, run and VCS directories before traversal. The latest private inventory contains 843 source/documentation/configuration/dependency files, including 12 files from patched NeuroBOLT and 186 Python modules statically resolved as imports by an inventoried source module. The three patched working trees are represented at their pinned upstream HEADs with tracked-diff hashes recorded; the LaBraM official/fork trees are likewise revision-pinned. `.work/data`, `.work/cache` and `.work/runs` are excluded.

The inventory includes READMEs, dependency manifests, `.patch` files, pristine source snapshots, the LaBraM historical fork used by prior features, and actual Python modules resolved from import statements. The private inventory is written to `.work/audit/script-inventory-private.json`; it contains no signal arrays, scan IDs or checkpoint values.

Receipt schema v2 records the command, authorization label, evidence log path and hash, and input hashes both before and after the check. Receipt validation rehashes inputs, verifies command/configuration/evidence, requires a nonempty intact log, and checks inputs again after validation. A changed input during the command produces a FAIL receipt. Synthetic regression tests cover stale code/dependencies, changed inputs during an audit, wrong commands, missing/changed logs, absent evidence, unauthorized configuration and rejection of old-schema receipts.

### NeuroBOLT production path

Both official-code training launchers now call the receipt gate before creating an output directory or invoking `main.py`. The gate binds the exact launcher family, target protocol and fold/refit command to the guarded participant manifest, scan-verification record, fold sheet, selected epoch, generic checkpoint verification, official/pristine and patched source, upstream patch, local executable dependencies, environment snapshot, and controlling fidelity documents. It requires evidence for scan allowlisting, production weight loading, A6000 preflight and calibration-only selection. No training receipt was minted in this pass.

The official NeuroBOLT README specifies Python 3.9, PyTorch 2.0.0 and CUDA 11.8. The existing project-local environment is Python 3.11.5, PyTorch 2.12.1 and CUDA 13.2. The new launcher gate rejects this mismatch and dependency-snapshot drift. The training launchers therefore remain blocked pending an approved README-compatible environment and fresh evidence; no dependency installation or shared-environment change was made. [Pinned NeuroBOLT README](https://github.com/soupeeli/NeuroBOLT/blob/b51b966516a9b0c0a87e6ee6a7b997101a443394/README.md).

The production `main.py` checkpoint-loading block is now factored into `initialize_finetune_weights`; the production path and `preflight.py` call that same function. It preserves the existing checkpoint mapping and task-head initialization, then compares each loaded tensor with its checkpoint tensor and records whole-state and per-block SHA-256 fingerprints. A CPU audit through `get_models` and this production initializer loaded 219 LaBraM tensors from checkpoint SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`; the values matched exactly. Sixteen block/group fingerprints were recorded privately. This verifies loading values, not GPU execution, gradients or parameter updates.

### Official LaBraM versus project fork

The official repository is `935963004/LaBraM` at `c431221e6cfd23dbfa9950e0180682fb322b0548`; the historical project fork is `0oJimmyo0/labram_rep` at `72023b7cad5e864442441855e3e3a1195d7e532c`. Both used the same generic checkpoint SHA above, same release-checked EEG source, same event-preserving 250-to-200 Hz resampling, the same locked 26-channel order, the same eight 16-second calibration windows, µV units, and identical `/100` encoder scaling. The official `standard_1020` vocabulary was read from its source file without importing unrelated optional metrics.

On CPU FP32, both implementations loaded 221 matching checkpoint tensors with equal loaded-state fingerprints. Their default frozen-feature path returned identical `(8, 16, 200)` features (`max absolute difference = 0`, `RMSE = 0`, tolerances `atol=1e-6`, `rtol=1e-5`). The fork is **not source-equivalent**: `modeling_finetune.py` adds adapter/LoRA support and changes other code; the tested default model had adapters disabled and no LoRA modules. This is a numerical parity check of that default feature path, not a claim that the fork is an unmodified official implementation. The [official README](https://github.com/935963004/LaBraM/blob/c431221e6cfd23dbfa9950e0180682fb322b0548/README.md) requires Python 3.11, PyTorch 2.0.1 and CUDA 11.8; the local environment differs.

The old cache was produced as FP16 after CUDA autocast, so CPU FP32 replay does not directly validate it. With approval for an A6000 diagnostic, the original extraction precision was reproduced on one A6000 using the project’s exact `pilot.extract.embed_context` path on 16 authorized windows from one calibration scan. The replay used the same local checkpoint file (SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`), which predates the cache job, the same 250-to-200 Hz event-preserving preprocessing, the same 16-window batch shape, CUDA autocast, and FP16 cache storage ([PyTorch AMP reference](https://docs.pytorch.org/docs/2.12/amp.html)). Official-versus-fork output remained exact (`max abs = 0`, `RMSE = 0`; 221 matched tensors and equal state fingerprints), but replay-versus-cache did not meet the predeclared `atol=rtol=1e-3`: `max abs = 0.0302734`, `RMSE = 0.00590273`, relative L2 `0.00251484`. A second direct-model GPU replay produced the same discrepancy, and the project-extractor CPU replay had `max abs = 0.0742188`, `RMSE = 0.0153105`. The two A6000 jobs used one GPU sequentially (80 seconds aggregate wall time; approximately 0.022 A6000 GPU-hours), well within the 0.25 GPU-hour diagnostic cap. Neither run trained a model or accessed development/test targets.

The discrepancy remains **unresolved**. The historical extraction log records the device, parameter count, batch-derived outputs and scan processing, but does not record the loaded checkpoint hash, source-tree status/hash, or per-cache input provenance. The checkpoint file currently configured for replay has the expected SHA-256 and an mtime before the cache job, which supports but does not prove that the job loaded those exact bytes. The extractor was committed shortly after the cache job; its pre-commit working-tree contents are not preserved as a hash. The old cache therefore cannot be bound conclusively to the replayed weights and exact code. Do not treat parity of the current model implementations as validation of historical cache values, and do not silently replace features or recompute P0 results on this evidence alone. A cache-family regeneration would change inputs to historical results and requires an explicit scientific decision after review.

**P0 feature distinction:** This diagnostic compared the historical ROUND2 `ctx16` contextual cache against the current extractor. The P0 LaBraM ridge consumes Stage D's separate upstream pooled temporal features, generated by `pilot/stage_d/tokens.py` with a different preprocessing, batch size and pooling path. The `ctx16` discrepancy alone does not establish a mismatch in P0's consumed temporal feature arrays. Those Stage D arrays still lack a full checkpoint/source fingerprint; the targeted verification proposal is [F0.2](F0_2_LABRAM_CACHE_PLAN.md). No P0 feature family or metric was changed in F0.1.

### Repairs and verification status

During F0.1, two diagnostic assumptions were corrected: the EEG source is 250 Hz and must use the existing event-preserving resampling path before 200 Hz windowing; cached triggers already exclude windows before the 16-second boundary. Regression tests now exercise both rules. A first LaBraM invocation pointed both labels at the historical fork; that invalid artifact is preserved privately and the comparator now checks exact repository remotes and revisions before running. A second attempt exposed the official `utils.py` import's absent `pyhealth` optional metrics dependency; the check now reads the literal upstream channel vocabulary without importing that unrelated module. The official model implementation itself is imported unchanged. Audit-suite wiring errors were also fixed before the passing full run.

The refreshed audit suite passes 25 tests. The integrated audit initially exposed a missing P0 test import path; the runner now requires the pinned pristine CBraMod checkout and tests that path explicitly. After resumed changes, the integrated audit compiled 386 Python files, checked 50 shell/Slurm files, passed both P0 and audit regression suites, and inventoried 843 files with no active-scope failures. Applying the regenerated NeuroBOLT patch to pristine upstream and both NeuroBOLT launcher syntax checks pass. The working-copy patch retains the approved architecture and training engine; this supplement changes only how the existing generic checkpoint is loaded/verified and how launch authorization is enforced. Full command output and repairs are in [F0.1 test log](audit/F0_1_TEST_LOG.md) and [repair ledger](audit/F0_1_REPAIR_LEDGER.md). Hashing uses Python's standard `hashlib` streaming API, `subprocess.run`, and pruned `os.walk` traversal ([hashlib](https://docs.python.org/3.11/library/hashlib.html), [subprocess](https://docs.python.org/3.11/library/subprocess.html), [os.walk](https://docs.python.org/3.11/library/os.html#os.walk)).

**F0.1 classification: partial.** Scanner, receipt, launcher and CPU source/weight checks are implemented and verified. Current official/fork LaBraM forward parity is verified on CPU and A6000 under their tested default frozen-feature paths. Historical cache parity remains unresolved because the cache’s checkpoint and source provenance were not recorded; the A6000 replay narrowed but did not resolve the discrepancy. The NeuroBOLT README-compatible GPU preflight and all supervised training remain unrun. Do not start training or another baseline from this closeout.
