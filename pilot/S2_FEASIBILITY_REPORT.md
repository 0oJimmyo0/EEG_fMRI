# S2 — Bounded Downstream Feasibility

**Status: PARTIAL FEASIBILITY; no downstream baseline was trained. Scientific decision: PAUSE before S3.** The pinned CBraMod checkpoint and synthetic execution path pass. ISRUC has a large, checksummed derived cache and a participant-disjoint historical split, but source-to-derivative provenance and signal semantics remain unresolved. Lee2019 is a technically promising transient-task candidate with subject-selective retrieval, but no download or task preprocessing was authorized or performed. This report does not claim that fMRI supervision improves EEG-only downstream performance.

## Scope and permissions used

This pass followed the metadata/source-first boundary. It inspected source scripts, repository metadata, local filenames and file sizes; hashed the local derived ISRUC files without decoding the arrays; loaded the pinned CBraMod checkpoint on CPU; and ran synthetic forward/adapter checks. It did not download data, allocate a GPU, read signal or label values, fit downstream baselines, train an adapter, use BOLD values, or access any NeuroBOLT development/test data. Earlier verified S1 results and thresholds were accepted unchanged; S1 was not repeated.

The installed `source-driven-development`, `systematic-debugging`, and `verification-before-completion` skill instructions were read from `.agents/skills/` and applied manually. They were not reported as automatically activated.

## Dataset qualification

### ISRUC-Sleep Group I

The official ISRUC description identifies a group of 100 participants with one recording per person and states that recordings were visually scored by two experts ([official dataset page](https://sleeptight.isr.uc.pt/)). The local derived cache has 100 group folders and 4,462 sequence files plus 4,462 label files. Directory metadata confirms matching group-folder sets and matching filenames within every group. Sequence files are each 5,760,128 bytes and label files are each 288 bytes. The sequence cache occupies 25,701,691,136 bytes; the label cache occupies 1,285,056 bytes.

All 8,924 derived files were SHA-256 hashed as opaque bytes, without opening them as NumPy arrays. The private file-to-hash inventory is retained locally; its SHA-256 is `9c75b5b7009f25734e6f0a6899a44267536f8fc0e9be52ac35ebc67ec3e6b609`. Hashing verifies the current derived-file bytes, not their origin, scientific correctness, or content alignment.

The local preprocessing script is byte-identical to the pinned CBraMod `preprocessing/ISRUC/prepare_ISRUC_1.py` (SHA-256 `938f0228de8c222e3c860f546ad49e39acf6cecf8bbaad88c3488df34f8ec466`). It filters at 0.3–35 Hz and 50-Hz notch, leaves its resampling call commented out, selects positional dataframe columns 2–7 without retaining channel names, truncates to complete assumed 30-second epochs at 200 Hz, groups epochs into sequences of 20, and maps label IDs 0/1/2/3/5 to five contiguous classes. The official CBraMod ISRUC loader divides participant folders by group number and pairs `os.listdir` results with `zip`; it does not sort the filenames before pairing. Although the present directory names match as sets, the official loader's positional pairing has not been validated against the actual arrays. A future loader must pair by exact filename and validate epoch/label counts before training.

The source script points to raw ISRUC files that are not available at the recorded source location in this environment. No original EDF/REC files, expert annotation files, raw checksums, or reliable source-version manifest were found. The six selected channels, derivations/reference, physical units and actual sampling frequency therefore cannot be established from the derived arrays alone. Labels were not decoded; actual label support, epoch truncation alignment, and class mapping remain unverified. An unrelated `Recording_info.csv` was not treated as linked provenance.

An existing project manifest assigns all sequence containers by participant to 70 train, 15 validation and 15 test participants; metadata-derived role overlap is zero. Its SHA-256 is `253008f042c7698b17e5e9110c62c776d97238ba09ad6ffe82d75ad7b5839c79`; generation metadata SHA-256 is `eef82843028fad4e06d78eea757573def214aed96e90ab4c38599ac647c547f9`. The split was not used for S2 fitting or evaluation. ISRUC was previously exposed in EEGxPlore projects and is a development benchmark, not untouched confirmation. Its historical test role must not be represented as an independent blind test.

**Decision:** ISRUC is available for a bounded development-task feasibility run only after explicit execution approval and a signal/label integrity audit of authorized train/validation participants. Its current lineage and channel semantics do not support a publication-grade independent confirmation claim.

### Lee2019 ERP/OpenBMI

MOABB documents 54 participants, two sessions, 62 EEG channels plus four EMG channels, 1,000-Hz sampling, 1-second Target/NonTarget trials, subject-selective loading, and a CC0 label in its dataset metadata ([MOABB Lee2019 ERP documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Lee2019_ERP.html)). MOABB exposes subject selection in `get_data(subjects=[...])` and `download(subject_list=[...])`; no dataset files were requested or downloaded. GigaDB's listed ERP file example is 889.24 MB, while the NEMAR v1.0.5 catalog reports 131.7 GB for its release. The exact two-session subject subset size was not established from a complete source manifest; therefore the full resource is not treated as necessary or downloaded.

There is a source-specific rights discrepancy: MOABB labels its original dataset metadata CC0, while the NEMAR mirror labels its v1.0.5 distribution GPL-3.0 ([NEMAR record](https://ww2.nemar.org/dataset/nm000323?v=v1.0.5)). The candidate path is the original GigaDB release via a subject-selective loader, not the NEMAR mirror. The applicable GigaDB reuse terms must be confirmed before retrieval. This is a blocker to download approval, not a reason to use an unverified mirror.

The pinned CBraMod model accepts synthetic `[batch, 62, 1, 200]` input. A task-specific route would need a frozen, documented 1,000-to-200-Hz resampling and signal-unit convention to produce the official model's 200-sample patch; no ERP signal was loaded, so channel order, reference and event timing have not been checked. The official one-second Target/NonTarget task is a good transient classification target, and both sessions can remain grouped by participant. The MOABB xDAWN plus shrinkage-LDA reference can be adapted to a participant-disjoint split with all fitted transforms confined to training participants.

### Conditional ERP CORE P3 fallback

The official ERP CORE site reports 40 participants, six paradigms including P3b, and CC BY-SA 4.0 terms ([ERP CORE](https://erpinfo.org/erp-core)). It has clearer stated reuse terms, but its P3b task is a different oddball protocol, and this pass did not qualify its exact data payload, event mapping, channel montage, or CBraMod preprocessing. It was not selected over Lee2019 based on outcomes; neither dataset has been evaluated. It remains a predeclared alternative only if the original Lee2019 license or selective retrieval cannot be resolved, and any change requires protocol review before data are accessed.

## Official CBraMod verification

The pristine local upstream checkout is pinned to `b9e961003214326972c567eff390e75b0287e32a`. Its README describes `CBraMod()` followed by loading the released state dictionary and demonstrates four-second, 200-sample patches; the official downstream ISRUC model uses 30 patches per 30-second epoch and removes `proj_out` before its task head. The task-specific classifier adaptation is therefore not presented as an exact reproduction of the authors' downstream training result.

The local checkpoint is 19,775,842 bytes with SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`. Through the actual upstream import path and strict `load_state_dict`, all 211 checkpoint state tensors (4,924,000 tensor elements) loaded with zero missing or unexpected keys; every loaded tensor was independently equal to the checkpoint tensor. The actual import resolved to `models/cbramod.py` in the pinned upstream checkout. CPU synthetic forwards were finite and shape-preserving for ISRUC-shaped `[1,6,30,200]` and ERP-shaped `[1,62,1,200]` inputs. This verifies these input shapes only; it does not prove correct real-data channel, unit, sampling, or preprocessing conventions.

The residual adapter check used width 200 and bottleneck 64 (25,864 trainable parameters). Its zero output projection produced exact initial identity. An auxiliary synthetic head yielded finite adapter gradients and an optimizer update; backbone parameters remained bitwise unchanged. Removing the auxiliary head left a finite EEG-token-only forward path. No fMRI data or model adaptation was used.

The first synthetic adapter attempt failed because frozen features were created with `torch.inference_mode()` and then used by an autograd-tracked adapter; PyTorch documents that inference tensors cannot be used in operations recorded by autograd ([inference mode](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html)). A minimal correction uses `torch.no_grad()` for frozen feature computation, which returns non-gradient features that can be consumed by the trainable adapter ([no_grad](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html)). The adapter and metadata regression suite has five passing tests. The environment lacks `pytest`; tests use Python's standard `unittest` instead, without installing packages.

Machine-readable evidence: [`S2_CONFIG.json`](icml_privileged/s2/S2_CONFIG.json), [`S2_DATASET_MANIFEST.json`](icml_privileged/s2/S2_DATASET_MANIFEST.json), [`S2_BASELINE_REGISTRY.json`](icml_privileged/s2/S2_BASELINE_REGISTRY.json), [`S3_MATCHED_PROTOCOL_CANDIDATE.json`](icml_privileged/s2/S3_MATCHED_PROTOCOL_CANDIDATE.json), [synthetic verification script](icml_privileged/s2/verify_cbramod.py), and [adapter tests](icml_privileged/s2/test_s2_adapter.py). The full repair history is in [`S2_REPAIR_LEDGER.md`](icml_privileged/S2_REPAIR_LEDGER.md), and the fresh receipt is [`S2_AUDIT_RECEIPT.json`](icml_privileged/S2_AUDIT_RECEIPT.json).

## Downstream baseline registry

The registry is planned, not executed:

| ID | Baseline | Sleep | ERP |
|---|---|---|---|
| B0 | Frozen pretrained official CBraMod + shared task readout | Pending authorization | Pending rights/data qualification |
| B1 | Frozen randomly initialized CBraMod + identical readout | Pending authorization | Pending rights/data qualification |
| B2 | Band power + covariance + regularized classifier | Pending authorization | Not applicable |
| B3 | xDAWN + shrinkage LDA | Not applicable | Pending rights/data qualification |

Primary metric is participant-macro balanced accuracy; secondary metrics are macro-F1 and Cohen's kappa for sleep, and AUROC/AUPRC for ERP. Normalization, feature fitting, hyperparameter selection, and readout fitting must remain within participant-disjoint training/validation roles. No score, baseline, or checkpoint was selected from downstream outcomes in this pass.

## Proposed S3 comparison (not executed)

The draft machine-readable protocol specifies A0 untouched pretrained CBraMod; A1 equally exposed EEG-only adaptation; A2 EEG-derived pseudo-BOLD with band power alone included as a candidate cross-fitted teacher; A3 static training-run BOLD; A4 within-run nonwrapping ±60-TR shifted BOLD; and A5 synchronized BOLD. A2 paired-BOLD teacher fitting must be counted as paired supervision. A1 must not use BOLD or BOLD-derived statistics. A1–A5 must match paired EEG exposure, encoder/adapter/head parameter counts, data order, updates, optimization, target scaling, loss budget, and downstream labeled examples/readout. All auxiliary BOLD heads must be removed before EEG-only inference. The controlling plan's candidate optimization settings remain proposals, and require a separately sealed configuration and execution approval. See [`S3_MATCHED_PROTOCOL_CANDIDATE.json`](icml_privileged/s2/S3_MATCHED_PROTOCOL_CANDIDATE.json).

## Repair ledger

| Finding | Cause | Correction | Verification | Effect |
|---|---|---|---|---|
| Synthetic adapter backward failed on cached tokens | PyTorch inference-mode tensors cannot enter autograd-recorded adapter operations | Use `torch.no_grad()` for the frozen encoder forward; leave the official model unchanged | `test_s2_adapter` checks non-inference frozen tokens, adapter gradient/update, exact identity, readout removal, and bitwise frozen-backbone invariance; full upstream synthetic verification rerun | Initial failed smoke preserved in local logs; no model/data result invalidated |
| `pytest` test command unavailable | The existing project-local Python 3.11 environment does not include pytest | Use standard-library `unittest`; do not install or alter the environment | Complete five-test suite run via `python -m unittest` | No scientific artifact affected |

## Decision summary

1. **Technical verification:** PASS for pinned official CBraMod checkpoint loading, tensor equality, two synthetic input shapes, and the zero-init adapter checks. PARTIAL for dataset correctness because arrays/labels were not decoded and raw ISRUC provenance is missing.
2. **Model and dataset availability:** CBraMod source/checkpoint available and verified. ISRUC derived files available and checksummed, but not source/semantic qualified. Lee2019 not local; subject-specific retrieval is documented, rights and exact selected payload remain unresolved. ERP CORE is metadata-only.
3. **Scientific motivation:** S1's prespecified incremental-predictability screen failed and remains accepted. S1 did not test downstream transfer; the downstream question remains open, but this pass supplies no positive evidence for it.
4. **Novelty risk:** High. Generic multimodal distillation, EEG decoding aided by fMRI, and time-shuffled controls are not novel claims. A defensible claim would require a carefully matched incremental downstream benefit specific to synchronized BOLD over EEG-only, pseudo-BOLD, static BOLD, and time-shifted controls, then independent confirmation.
5. **Publication overlap:** ICML's EEG-only downstream endpoint remains distinct from ACM MM's cross-modal geometry/alignment/retrieval endpoint, with adjacent methods risk. Pause if the empirical contribution converges across projects.
6. **Recommended next action:** PAUSE for review. If approved, run signal/label QA only on authorized ISRUC train/validation participants first, preserving test-role data unread. Separately resolve GigaDB license and exact subject subset payload before authorizing any Lee2019 download. After those checks, request a distinct approval for downstream baseline fitting. No S3 or GPU run is authorized by this report.

## Reproducibility and limits

- CPU only; no GPU-hours, data downloads, downstream training, or test-participant access.
- Synthetic verification used Python 3.11.5, PyTorch 2.12.1, and NumPy 2.4.2 from the existing project-local NeuroBOLT environment; no dependency was installed or changed. ACCRE's module startup emitted its known `check_vm` Lua warning, but the Python verification commands completed.
- Pinned source revision and checkpoint hashes, script/test hashes, exact commands, environment versions, runtime output, and audit receipt are stored in the S2 artifacts and private `.work/runs/s2-feasibility/` evidence.
- This verification covers synthetic input shape compatibility, not model accuracy, channel equivalence, signal scaling, preprocessing parity, classifier quality, or scientific efficacy.
- Historical ISRUC exposure prevents an untouched confirmation claim.
- S1 results and artifacts remain unchanged. The negative S1 criterion is not being retried or reinterpreted.
