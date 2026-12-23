# ICME-R11B Task 1 — Gallego-Rudolf Screening Closeout

**Stage:** ICME-R11B (Task 1 closed before any signal-level pilot payload access)
**Decision:** **`TECHNICAL_NO_GO_SCREENING_BLOCKERS`**
**Dataset:** Gallego-Rudolf et al., Mendeley Data `crhybxpdy6` **version 2**, DOI `10.17632/crhybxpdy6.2`
**Primary publication:** Gallego-Rudolf J. et al., *Data in Brief* 51, 109661 (2023), DOI `10.1016/j.dib.2023.109661`, open-access full text PMC10585622.

## 1. Scope of inspection
Only public release metadata, BIDS JSON/TSV sidecars, Mendeley file manifest, 352-byte NIfTI headers and EEGLAB `.set` headers (chanlocs, events, urevents, sampling/reference metadata) were inspected in private storage. No voxel/EEG time-series payload was acquired or analysed; no prediction, feature extraction, outcome inspection, author contact or restricted-access application occurred.

## 2. Verified public-release facts
- **Release inventory:** Mendeley v2 exposes **859 files**, uncompressed payload **9,256,685,596 B**, zip archive **8,382,532,948 B**; nominal cohort **20 male participants**.
- **Identity/licence conflict:** current Mendeley metadata labels the repository **CC BY 4.0**, while both embedded BIDS `dataset_description.json` files state **PDDL v1.0** and DOI `10.17632/crhybxpdy6.1` (version 1) despite the v2 release pin. This unresolved metadata/licence conflict is recorded.
- **Embedded EEGLAB headers:** **160** full `.set` files were inspected (**100 raw**, **60 gradient-corrected derivative**). Every file has **33 channels**, **1000 Hz**, header `ref='common'`, identical generic labels `E1..E32` + `ECG`, embedded chaninfo location file `GSN-HydroCel-32.sfp` (36 loc lines: 3 fiducials, `E1..E32`, and `Cz`), and `nodatchans` label **`Cz` only**.
- **Triggers/events:** every one of the 160 `.set` files contains **0 event rows and 0 urevent rows**. The paper states Net Station used internal scanner TR pulses for gradient-template construction, but **no exported trigger labels or trigger timing files exist** in the release (no EEG `events.tsv` sidecar; source trigger alignment cannot be verified from the released files).
- **EEG/MRI pairing:** the primary paper states session 1 was acquired concurrently with EEG (EC rest + EO-EC task) and session 2 without the EEG cap. Header metadata confirm **59 BOLD runs**: **19 session-1 rest** (concurrent with EEG), **20 session-2 rest** (without EEG), and **20 session-1 EO-EC**. Rest runs have **300 volumes at TR 2.0 s**; EO-EC runs have **120 volumes**. **40 T1w series** exist (2 sessions × 20), shape 176×256×256 at ~1 mm.
- **Derivative/raw availability:** gradient-corrected derivative `.fdt` is complete **20/20** for each of the three simultaneous tasks (`fmrirestingec`, `fmrirestingeo`, `fmrieoec`). Raw resting-EC `.fdt` is present for only **15/20** participants (other raw tasks 18–20/20). Resting-EC EEG durations range **614.790–639.319 s** (median 623.458 s).

## 3. Classification against frozen qualification requirements
| Requirement | Result | Evidence |
|---|---|---|
| Exact standard-19 EEG preservation | **FAIL** | BIDS sidecars use generic labels; embedded `chanlocs` are `E1..E32 + ECG`; embedded GSN-HydroCel-32 location file contains only EGI labels/fiducials plus reference-only `Cz`. There is no recorded `Cz` data channel and no exact standard-19 named electrode set; standard-19 cannot be preserved without silent renaming/interpolation or relaxing the channel contract. |
| Trigger-to-volume alignment and dummy-volume verification | **FAIL** | 0 events and 0 urevents across all 160 `.set` files; no trigger/events sidecar; cannot verify first-volume alignment, TR pulse mapping, or dummy-volume policy from released data. |
| ≥20 eligible simultaneous participants | **FAIL** | Only **19/20** participants have session-1 resting BOLD concurrent with EEG; session-2 resting BOLD is explicitly without EEG. The maximum simultaneous resting cohort is 19, below the frozen ≥20 target (and below 10 training-core + ≥10 untouched evaluation if pilots are excluded from evaluation). |
| Licence/release consistency | **FAIL** | Current repository metadata CC BY 4.0 vs embedded BIDS PDDL v1.0 and v1 DOI vs v2 release. |
| Raw/derivative completeness | **PARTIAL** | Derivative `.fdt` complete for all three simultaneous tasks; raw resting-EC `.fdt` incomplete (15/20). |

## 4. Decision and disposition
Gallego-Rudolf v2 is classified **`TECHNICAL_NO_GO_SCREENING_BLOCKERS`** against the existing ICME qualification contract. No Gallego signal-level pilot payload will be acquired or processed unless authoritative public evidence directly resolves these mandatory blockers; no author contact or clarification request will be made.

**Next candidate:** OpenNeuro **ds002725** (task-conditioned external extension, `ClassicalMusic` priority) as instructed.

## 5. Public/private separation
This report and `R11B_GALLEGO_SCREENING_SUMMARY.json` contain only public release identifiers and aggregate counts. Private `.set` headers, extracted metadata, manifests and any future participant-level outputs remain under the private R11B run root and outside Git.
