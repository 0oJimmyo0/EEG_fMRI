# S2B — Final Downstream Dataset Qualification and Baseline Feasibility

**Status: PARTIAL; synthetic model-path verification passed, while dataset signal QA and downstream baseline fitting remain blocked on explicit data-access approvals and an ERP CORE rights discrepancy. Scientific decision: PAUSE before baseline fitting or S3.** S1's negative screening result is accepted unchanged. S2B produced no downstream task metrics and no evidence for or against the fMRI-supervision hypothesis.

## Scope and access

This pass preserved S0–S2, P0 and S1 artifacts. It used CPU-only synthetic model inputs and public/source metadata. It did not read ISRUC arrays or label values, download any participant EEG, inspect participant event files, fit downstream baselines, allocate a GPU, run paired adaptation, or access locked NeuroBOLT or downstream test data. The ERP CORE public file inventory was read as metadata; private train/validation role and file manifests remain under `.work` and contain no locked-test file entries. The proposed dataset storage limits were not treated as authorization to retrieve signals.

The installed `source-driven-development`, `systematic-debugging`, and `verification-before-completion` instructions were read and applied manually (not automatically activated). Systematic debugging was used for a numerical test failure described below. The full verification suite and official synthetic production-path check were rerun after the implementation changes.

## Official CBraMod downstream path

The pinned official CBraMod repository is `b9e961003214326972c567eff390e75b0287e32a`; the checkpoint revision is `500543c7e30bda1b22bfd51a49301b238dee21fd`, SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178` (19,775,842 bytes). The [official README](https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a) shows strict checkpoint loading followed by setting `proj_out` to `nn.Identity()` for downstream use.

Following that sequence, the production import constructed the original model, strictly loaded the checkpoint, replaced `proj_out`, set evaluation mode and froze the backbone. All 211 checkpoint tensors (4,924,000 elements) matched exactly; no keys were missing or unexpected. Removing the reconstruction projection left all other model state unchanged. On synthetic batch-size-two sleep input `[2,6,30,200]` and ERP CORE candidate input `[2,30,1,200]`, downstream tokens were exactly equal to the direct `encoder(patch_embedding(x))` output and had the expected shapes. These synthetic shapes do not validate real channel order, reference, units, sampling or preprocessing.

With the frozen encoder run under `torch.no_grad()`, the zero-output residual token adapter began as an exact identity. It had 25,864 trainable parameters; gradients and two optimizer updates were finite, the frozen backbone stayed bitwise unchanged, and an auxiliary head returned one `[64]` prediction per example with batch dimension preserved. Removing the head left a finite EEG-only inference path.

### Numerical repair record

An exact-equality assertion comparing an example's batched prediction with its batch-size-one prediction failed. Minimal reproduction showed a maximum absolute difference of `1.19e-7` from batch-size-dependent floating-point kernel rounding. The check now uses the prespecified test tolerance `rtol=1e-5`, `atol=1e-6`; the actual maximum difference was `5.96e-8`. Tests also assert output shape and that predictions are not averaged across examples. This was a verification-tolerance correction, not a model or scientific-method change. The earlier S2 checkpoint-load evidence remains valid and is preserved; this S2B result adds the missing README downstream-path check.

Evidence: [`verify_cbramod_downstream.py`](icml_privileged/s2/verify_cbramod_downstream.py), [`test_s2b.py`](icml_privileged/s2/test_s2b.py), private run output `.work/runs/s2b-feasibility/cbramod-downstream-verification.json` (SHA-256 `a0c2c894cf71bca204389ba55d27260121b7757ccd354c673532e8de470ee95d`), and [`S2B_AUDIT_RECEIPT.json`](icml_privileged/S2B_AUDIT_RECEIPT.json).

## ISRUC-Sleep: retain as a development benchmark, not yet qualified for fitting

ISRUC remains the slow-state task because it is already present locally and its historical split is participant-disjoint: 70 train, 15 validation and 15 previously exposed test participants. The official source describes Cohort I as 100 recordings with expert labels from two scorers ([official ISRUC download page](https://sleeptight.isr.uc.pt/index.html@page_id=48.html)). Existing derived files and their historical split were inventoried in S2, but this S2B pass did not read any sequence or label arrays. The original raw recordings and annotations could not be mapped to the historical derived files from the recorded local source path. The existing preprocessing also retained positional channels rather than names.

Accordingly, sequence/label counts and matching filenames are still only metadata-level evidence. Channel identities and derivations, reference, units, sampling frequency, class mapping, epoch-to-label alignment, and source checksums remain unverified. The proposed exact-name pairing, dimensions, finiteness, dtype and value-alignment checks require separate authorization to inspect only train/validation arrays. Raw-source reconstruction requires another explicit selective-download approval after an exact file manifest and storage estimate; no raw request was made. Test-role files remain unread.

**Decision:** no ISRUC downstream baseline fitting until train/validation signal-label QA passes. Because the benchmark was previously exposed, it can support development feasibility only, not untouched confirmation.

## ERP CORE P3: metadata-qualified candidate; rights and signal checks remain open

The dataset-level inventory identifies 40 participants and P3 files for each participant. A deterministic participant split was frozen from metadata before signal access: 24 train, eight validation and eight locked test (seed `20261214`). Only train/validation file names and sizes appear in the private retrieval manifest; its locked-test-file count is zero. The train/validation P3 `.set`/`.fdt` payload is estimated at 1,698,377,437 bytes (about 1.58 GiB), and all listed P3 participant files including sidecars total 1,698,910,050 bytes. This is below the proposed 5-GiB per-dataset raw-data ceiling, but storage availability and processed-output needs must still be checked before retrieval. The complete six-paradigm archive is not needed and was not downloaded.

The [ERP CORE information page](https://erpinfo.org/erp-core) describes 40 participants, the active visual oddball P3b paradigm, and CC BY-SA 4.0 terms. The author [ERP_CORE repository](https://github.com/lucklab/ERP_CORE) is pinned locally at `c18b43d70d791ca914d90410afe4ff06d6f7f429` and its top-level/P3 license files also state CC BY-SA 4.0. The NEMAR v1.1.1 dataset record instead states CC-BY-4.0 ([NEMAR record](https://www.nemar.org/dataset/nm000132)). The source-distribution rights are therefore unresolved. No participant files were downloaded; request clarification from the data distributor/authors before retrieval or redistribution.

The author P3 scripts establish several protocol details: raw acquisition at 1024 Hz is resampled with EEGLAB to 256 Hz (which applies an anti-alias filter), the event codes are shifted 26 ms to compensate for measured display delay, the reference is the average of P9/P10, and the ERP epoch is −200 to +800 ms with a −200 to 0 ms baseline. `BDF_P3.txt` defines target codes 11, 22, 33, 44, 55 and unequal-digit non-target codes; it also uses a correct-response condition. These findings come from the author's pinned [processing scripts](https://github.com/lucklab/ERP_CORE/tree/c18b43d70d791ca914d90410afe4ff06d6f7f429/P3/EEG_ERP_Processing). The repository's original processing includes additional ICA, artifact rejection and baseline steps; the proposed CBraMod pilot adaptation is not an exact reproduction of the full ERP CORE analysis.

The NEMAR catalog reports 30 channels in a 10-10 montage, but exact BIDS channel names, per-participant event intervals, the reference-channel mapping, data units, and whether every one-second window avoids the next stimulus have not been inspected. The author reference script derives 28 scalp channels after excluding P9/P10 and also creates ocular channels; therefore the project must explicitly resolve the EEG-only channel list and ordered mapping before model input. The proposed −200/+800 ms window matches the author epoch definition, but the no-next-stimulus condition is not yet verified on permitted event files. A 256-to-200 Hz conversion for CBraMod should use a documented anti-alias resampler; the official preprocessing uses 1024-to-256, so a direct 1024-to-200 change would not be source-equivalent.

The candidate split/metadata artifacts are [`S2_DATASET_MANIFEST.json`](icml_privileged/s2/S2_DATASET_MANIFEST.json), [`audit_erp_core_manifest.py`](icml_privileged/s2/audit_erp_core_manifest.py), and private manifests under `.work/runs/s2b-feasibility/`. The metadata-manifest SHA-256 is `0d8f05e49bef1c31f0103725a64c42fe38d664327fb449228a34fc5394e4e7`. A metadata-only role assignment is not signal QA or authorization to access the locked roles.

## Downstream baseline feasibility

No baseline fitting was authorized or performed. The planned sleep comparison remains frozen pretrained CBraMod, random CBraMod, band power, covariance and combined band power/covariance. The transient-task comparison remains frozen pretrained and random CBraMod plus xDAWN/shrinkage LDA, but it is contingent on ERP CORE rights and channel/event qualification. Primary scoring is participant-macro balanced accuracy; sleep secondary metrics are macro-F1 and Cohen's kappa, and ERP secondary metrics are AUROC and AUPRC. Missing-class handling, training-only normalization, model selection and independent metric replay must be fixed before baseline fitting. No arbitrary score cutoff is proposed.

The verified downstream feature path addresses model execution only. It does not establish that either dataset is currently ready for baseline fitting. No adaptation or S3 arm ran.

## Revised S3 candidate contract (not executed)

The draft now fixes the NeuroBOLT paired-training support to frames `[60,507)` (frames 60–506 inclusive), or 447 windows per scan and 6,705 windows across 15 scans. A1–A5 use this identical EEG support. A4 uses nonwrapping −60 TR and +60 TR target shifts; shifted targets are read only where both indices exist. A3/A4/A5 share a BOLD target-scaling convention fit on each training fold only. Band power alone remains an A2 pseudo-teacher candidate. No downstream result may be used to alter this protocol. The machine-readable proposal remains explicitly unauthorized: [`S3_MATCHED_PROTOCOL_CANDIDATE.json`](icml_privileged/s2/S3_MATCHED_PROTOCOL_CANDIDATE.json).

## Decision summary

1. **Technical verification:** PASS for official CBraMod strict checkpoint loading, README projection removal, exact direct-token parity, synthetic shape checks, adapter identity/gradients/updates, frozen-backbone invariance, per-example head outputs and EEG-only inference. Dataset-array correctness has not been tested.
2. **Dataset availability:** ISRUC-derived files are local, but train/validation arrays and labels were not inspected; source lineage and channel semantics remain unresolved. ERP CORE has a metadata-only P3 cohort and bounded train/validation payload, but license terms conflict and participant channel/event QA is incomplete.
3. **Scientific feasibility:** the intended sleep and transient task families are plausible, but neither has a qualified signal path or measured downstream baseline. S1 remains negative and unchanged; it does not answer downstream transfer.
4. **Scientific decision:** **PAUSE** baseline fitting and S3. ERP CORE is the provisional transient-task candidate based on task and access characteristics, not outcomes. Resolve its rights discrepancy; authorize only train/validation metadata/signal QA; decide whether selective raw ISRUC recovery is warranted; then separately authorize baseline fitting after QA.
5. **Locked data:** no ISRUC test arrays, ERP CORE locked-test files, or NeuroBOLT development/test data were accessed.

## Reproducibility and resource use

- CPU only; GPU-hours 0; participant-signal downloads 0; downstream fits 0; S3 updates 0.
- CBraMod ran in the existing project-local Python 3.11.5 / PyTorch 2.12.1 environment, two CPU threads; no packages were installed or modified.
- ERP CORE author-code clone is 677 MiB, contains the analysis scripts and bundled per-participant analysis/plot artifacts, and contains no tracked raw EEG `.bdf`, `.set`, `.fdt`, `.edf`, or BrainVision files. This source checkout is local under `.work/upstream/ERP_CORE`, not committed.
- ERP CORE metadata manifest size is 491,926 bytes. Train/validation `.set`/`.fdt` estimate is 1.58 GiB; neither those files nor test files were downloaded.
- ACCRE module startup emitted the existing `check_vm` warning; Python checks completed successfully.
- Full fresh test log and receipt are recorded as [`S2B_TEST_LOG.txt`](icml_privileged/s2/S2B_TEST_LOG.txt) and [`S2B_AUDIT_RECEIPT.json`](icml_privileged/S2B_AUDIT_RECEIPT.json). Repair details are in [`S2B_REPAIR_LEDGER.md`](icml_privileged/S2B_REPAIR_LEDGER.md).
