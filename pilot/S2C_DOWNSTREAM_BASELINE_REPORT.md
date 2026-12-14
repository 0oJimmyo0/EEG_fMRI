# S2C — Final downstream dataset qualification and baseline feasibility

**Status: PARTIAL; PAUSE before downstream model fitting.** S1 remains negative and unchanged. No downstream baseline was fitted, no CBraMod features were extracted, and S3 was not started. We completed authorized train/validation ISRUC cache value QA and an ERP CORE P3 train-only source/data smoke audit. Both datasets still have a provenance or method gate that prevents a defensible baseline comparison.

## Decisions

| Area | Status | Evidence and limit |
|---|---|---|
| Technical verification | Partial | Exact allowlist and acquisition checks pass; ISRUC train/validation arrays and labels pass structural/numerical checks; one ERP CORE train-only P3 smoke file set passes pinned checksums and event/channel metadata checks. The complete author P3 artifact path cannot be replayed because original ICA weights are absent and the pinned author code warns that recomputing ICA invalidates its manually selected component IDs. |
| Dataset availability | Partial | ISRUC derived files are present, but approved selective raw reconstruction could not be verified. ERP CORE P3 rights support local research under the more restrictive author CC BY-SA 4.0 conditions; only one train participant was retrieved for smoke QA. No other train/validation participant files or any test files were retrieved. |
| Scientific feasibility | Not established | No frozen pretrained/random CBraMod features, band/covariance sleep baselines, xDAWN, classifier fits, validation selection, or task metrics were run. Existing S1 BOLD-predictability results do not answer this downstream question. |
| Resource use | Within limits | One 8-core CPU Slurm job ran for 61 seconds (8 allocated CPU-minutes; 2m21.760s recorded CPU time), about 0.136 aggregate allocated CPU-hours. GPU: 0 hours. S2C local output tree: approximately 63 MiB, including 49,023,342 bytes of newly acquired ERP CORE smoke files. |
| Recommended decision | **PAUSE** | Do not fit either task baseline until the ISRUC raw lineage and ERP CORE artifact-processing route are resolved or explicitly revised. No dataset substitution is proposed. |

The research question remains the same: whether synchronized fMRI supervision improves independent EEG-only downstream utility. S2C provides no evidence for or against it.

## ISRUC-Sleep: cache values passed; source reconstruction blocked

We verified the frozen split manifest SHA-256 (`253008f0…b5839c79`) before loading data. The loader constructed paths only from the `train` and `val` split entries, required exact sequence/label filename pairs, used `np.load(..., allow_pickle=False)`, and never formed or opened a locked-test path. A regression test placed an invalid object array at a synthetic test path and confirmed that the audit never read it.

All 3,017 training and 738 validation sequence containers and their labels passed shape, numeric-dtype, finiteness, integer-label and allowed-label checks. Sequences were `[20, 6, 6000]`, labels `[20]`, and every sequence container used `float64`. This covered 60,340 training and 14,760 validation epochs. Aggregate label IDs were within the expected five classes. The private per-file SHA-256 manifest covers only train/validation files; its digest and aggregate counts are in the local receipt. No historical test array or label was opened.

The arrays do not store channel names, derivations, reference, sampling frequency or physical units. Thus these value checks do not establish that the selected channels are EEG, that the six channel positions match the pinned preprocessing source, or that label epochs align to the raw recordings. We selected two training and one validation participant deterministically from split metadata before viewing signal/label values, then checked the documented official-source retrieval route. The official [ISRUC download page](https://sleeptight.isr.uc.pt/index.html@page_id=48.html) offers a 14.12-GB Cohort I archive, above the 5-GiB per-dataset limit. The [PyHealth ISRUC source documentation](https://pyhealth.readthedocs.io/en/latest/_modules/pyhealth/datasets/isruc.html) describes a per-subject legacy endpoint, but all three bounded HEAD requests timed out, and the browser fetch could not access it. No raw source or annotations were retrieved. We did not switch to the NEMAR BIDS derivative because that would not prove lineage to these cached files.

The upstream CBraMod ISRUC script is positional: it selects columns 2–7 from a data frame, applies 0.3–35-Hz filtering and a 50-Hz notch, truncates/group epochs, and maps source labels 0/1/2/3/5 to 0/1/2/3/4. It comments out resampling. The derived cache does not retain enough metadata to confirm these semantics. **ISRUC baseline fitting is therefore blocked** by the S2B closeout rule. The cache QA is diagnostic only, not dataset qualification for publication.

## ERP CORE P3: pinned train-only smoke passed; full author artifact route blocked

### Source, rights and allowlist

The split remains the pre-existing 24 train / eight validation / eight locked-test partition (seed `20261214`). The local NEMAR v1.1.1 metadata manifest, role manifest and train/validation file manifest match their sealed private hashes. The private train/validation manifest contains no locked-test file path. We added a fail-closed acquisition utility that accepts only exact v1.1.1 `data.nemar.org` URLs and pinned file rows; it rejects a stale source or role hash, mismatched file metadata, locked-test rows, path traversal, unapproved host, unsupported checksum, and raw/total storage overruns.

One deterministically selected training participant’s five P3 files were retrieved. All five matched the pinned NEMAR sizes and checksums, for a total payload of 49,023,342 bytes. The files and private acquisition receipt remain under `.work`. No validation or test participant file was downloaded. The rights record follows the more restrictive author-stated [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) terms for local research, with attribution and a change record. Original recordings, adapted data and weights are not redistributed. The NEMAR source metadata’s different CC BY declaration is recorded as a provenance discrepancy; it did not change the conservative local-use policy. This is not a legal opinion.

### Signal, channel and event metadata

The authorized smoke file’s BIDS metadata and EEGLAB header agree on 1024-Hz original sampling. The sidecar says the acquisition reference is CMS and the channels file reports microvolts. It contains 30 EEG plus three EOG channels. The ordered 28-channel scalp candidate is the EEG channel sequence after excluding P9/P10, which the author pipeline uses as its average reference; EOG channels are not model inputs. The official CBraMod spatial embedding is convolutional over the channel axis and is not hard-coded to 30 channels, but this architecture observation does not substitute for an actual 28-channel production forward pass. We did not allocate a GPU or load the checkpoint on real signals.

The selected `.set` history identifies the source recording and contains the initial external/channel operations, but no author event-delay correction, resampling, P9/P10 rereference, high-pass filtering or ICA weights. The recorded `icaweights`, `icasphere` and `icawinv` arrays are empty. This is consistent with the NEMAR sidecar’s acquisition reference, sampling and unfiltered metadata; no correction was applied twice.

The pinned author P3 [processing code](https://github.com/lucklab/ERP_CORE/tree/c18b43d70d791ca914d90410afe4ff06d6f7f429/P3/EEG_ERP_Processing) defines stimulus events 11–55, target as equal digits, non-target as unequal digits, and a correct response as event 201 between 200 and 1000 ms after stimulus. It corrects a measured 26-ms display delay, resamples 1024 to 256 Hz with antialiasing, averages P9/P10 as reference, applies a 0.1-Hz order-2 high-pass, epochs −200 to +800 ms, and baseline-corrects −200 to 0 ms. The smoke event table’s sample/onset fields agree within one sample and the 1-second candidate window ends before the next stimulus.

The author pipeline also uses manually selected ICA components and per-subject artifact thresholds for blinks, eye movements, channel interpolation and residual artifacts. Those selection tables are present in the pinned repository, but the author’s `3_Run_ICA.m` explicitly warns that recomputing ICA changes component ordering and invalidates its supplied component selections. The downloaded `.set` is pre-ICA and has no ICA weights; this environment has no MATLAB/EEGLAB/ERPLAB runtime or author-generated ICA-weighted derivative. Recomputing ICA in another implementation and applying the author’s component numbers would be methodologically invalid. The source-faithful artifact exclusions therefore cannot be applied to this acquisition.

The official task pipeline’s channel history resolves the 30-versus-28 discrepancy: reference with P9/P10, then use the 28 remaining scalp EEG channels; do not feed EOG or fabricate channels. The planned 200-Hz model input would be a task-specific adaptation from the author’s 256-Hz processing, with direct antialiased 1024-to-200-Hz resampling. This adaptation is not sealed because the author artifact/ICA path is unavailable. We did not acquire the other 31 authorized train/validation participants, process full-cohort labels, or fit a baseline.

## Model path, baselines and metrics

The verified S2B downstream implementation remains the intended path: official CBraMod revision `b9e961003214326972c567eff390e75b0287e32a`, checkpoint SHA-256 `0792cb80…8157178`, strict loading, `proj_out=nn.Identity`, evaluation mode, frozen backbone and `torch.no_grad()` feature extraction. The installed runtime still matches the S2B audit (Python 3.11.5 / PyTorch 2.12.1), and the checkpoint hash was rechecked. The model path was not re-run on participant signals because the dataset processing gate did not pass. This report does not claim new model verification or feature-cache identity.

| Planned baseline | Execution | Result |
|---|---|---|
| ISRUC pretrained/random CBraMod, band power, covariance, band power + covariance | Not started | No metrics |
| ERP CORE pretrained/random CBraMod, xDAWN + shrinkage LDA | Not started | No metrics |

There are no participant-macro balanced accuracy, macro-F1, kappa, AUROC or AUPRC results, selected readouts, feature caches, or validation curves to report. No classifier hyperparameters or thresholds were chosen from validation data.

## Integrity, budget and audit record

- The old public S2B report/config copied a misspelled NEMAR metadata-manifest hash. The private S2B audit receipt and frozen file manifest had the correct hash. S2C uses and revalidated the exact source-manifest SHA-256 `0d8f05e4…5394e4e7`; no historical report or result was rewritten, and the verified smoke files match the correct source rows.
- Regression tests: seven ERP acquisition-gate tests and six ISRUC allowlist/array tests pass. They cover locked-path denial, stale hashes, manifest/file mismatch, external URLs, path traversal, storage caps, missing pairs, object-array rejection through `allow_pickle=False`, shape/value failures and test-path non-access. See [the test log](icml_privileged/s2/S2C_TEST_LOG.txt).
- Static checks: Python compilation, JSON parsing, Slurm shell syntax, pinned upstream CBraMod commit/README/model hashes and checkpoint SHA passed. The actual production model was not executed for S2C real signals.
- The NEMAR smoke files and participant-keyed manifests remain local. Public Git contains no raw signal, participant ID, private path or weights.
- `pan_quota` returned no user/group quota record for the PanFS path; `df` showed 1.9 PiB free on the shared filesystem. We enforced the S2C-specific 10-GiB cap with an output-tree check. Current S2C output is about 63 MiB.
- Skills were applied manually: `source-driven-development`, `verification-before-completion`, and `systematic-debugging`. The installed skill instructions and `skills-lock.json` were inspected; activation was not automatic.
- The public aggregate verification receipt is [S2C_AUDIT_RECEIPT.json](icml_privileged/s2/S2C_AUDIT_RECEIPT.json); participant-keyed inputs and file hashes remain in the private `.work` execution receipt.
- No S3 changes were made. The existing 447 common-support windows/scan, 6,705 total, nonwrapping ±60-TR shifts, matched EEG exposure, and six-arm plan remain unchanged.

## Review required

Please decide whether to provide the original ERP CORE ICA-weighted derivatives/weights and a compatible EEGLAB/ERPLAB runtime, or explicitly authorize a clearly labeled task-specific P3 adaptation that does not claim the complete author artifact-rejection pipeline. Separately, ISRUC needs either reachable, size-bounded official per-subject raw files for the frozen three-person reconstruction sample or explicit authorization to treat its existing derived cache as exploratory despite unresolved provenance. Until these decisions are made, no downstream baseline fitting should proceed. No S3 or dataset substitution is requested.

