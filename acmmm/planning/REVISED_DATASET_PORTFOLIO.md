# Revised dataset portfolio — v2 physiological priority

> **Historical MM-2A status (2026-12-13):** The source-only audit had not yet established an acquisition-eligible recording or native fMRI route, and the then-current repository policy stopped signal access. The subsequent MM-2R update below supersedes the acquisition-priority status only; the portfolio remains provisional and no final paper dataset is selected.

This document supersedes the semantic-first ranking in the previous version for future direction selection. The former content is preserved as `REVISED_DATASET_PORTFOLIO_MM11R_HISTORICAL.md` and the detailed BrainFLORA qualification remains in its source contracts. The older ranking remains valid only for the semantic task it studied. A one-run NATVIEW technical acquisition is approved at repository scope, conditional on external access requirements; no dataset is approved as the final experimental benchmark.

## Candidate roles

| Role | Candidate | Pairing regime / known information | Critical unresolved gates |
|---|---|---|---|
| Primary development candidate | CineBrain | Simultaneous EEG-fMRI during naturalistic audiovisual presentation; paper reports 6 participants, fMRI TR 0.8 s, and fixed 4-s EEG/fMRI correspondence in later work. | Exact released participant/run manifests, continuous EEG availability, clock and marker provenance, whether lag already applied, CIFTI axes/order, license, participant/clip splits, native foundation input path and subject-level statistical adequacy. Six independent people preclude broad population claims. |
| Independent confirmation candidate | NATVIEW | Simultaneous naturalistic EEG-fMRI; Scientific Data paper and NKI portal/preprocessing code; physiological and eye-tracking measures. | Exact eligible sharing cohort/runs (22 reported participants does not imply all runs usable), marker-volume agreement, EEG cleanup provenance, fMRI representation, licenses, model-native pathway, run/participant overlap with other releases. Cross-cohort differences confound scanner, stimuli, processing and TR. |
| Complementary semantic benchmark | BrainFLORA / THINGS-EEG2 + THINGS-fMRI + THINGS-Images | Shared image identities across separate participants/acquisitions; semantic pairing, not simultaneous physiology. | The F1 audit established benchmark retrieval preflight but fMRI released representation is selected visual beta-response vectors, not continuous native FM input. Any foundation-alignment use needs original signals and a valid stimulus/split bridge. Preserve old manifests and claims. |
| Conditional participant-level task | LEMON | EEG and fMRI are nonsimultaneous sessions; possible participant identity/age transfer. | Not a temporal physiological pair; Brain-OF pretraining overlap known. Supporting only, not a substitute. |
| Historical OpenNeuro shortlist | ds006040, ds007216, ds003768, ds002739, ds002725 and related accessions | Initially ranked due to NeuroSync-Bench documentation. | Old rationale is superseded; no automatic promotion. Requalify individual accession for exact timing, continuous data, native inputs, independent evaluation and source-backed task. |

## Portfolio recommendation

One simultaneous primary candidate (CineBrain) plus one independent simultaneous confirmation candidate (NATVIEW) is the smallest portfolio aligned with the current scientific question. This recommendation is **conditional**, not a pass of dataset eligibility. BrainFLORA remains an optional semantic side benchmark only if it answers a distinct claim and native fMRI foundation compatibility is addressed. Avoid running simultaneous and semantic projects as equal primary studies.

If CineBrain fails native compatibility or synchronization, qualify NATVIEW before substituting another cohort. If no selected simultaneous cohort supports native representations for both modalities, stop/revise the foundation-alignment claim; do not substitute arbitrary ROIs, task betas, or concatenated EEG trials. Participant-level LEMON does not repair this failure.

## Model/data bridge and pretraining overlap

LaBraM/CBraMod require their source-documented EEG preprocessing, channel, sampling and native context contracts. Brain-JEPA requires its documented ROI ordering/temporal input, not arbitrary voxel or CIFTI vectors. Brain-OF and UBM require exact processors, checkpoint variant and pretraining membership; shared backbone is a comparator, not evidence of common geometry. CineBrain's advertised fs_LR products are not accepted as compatible until grayordinate axis/order and model processor are verified. NATVIEW requires an independently qualified fMRI derivative. LEMON inclusion in Brain-OF pretraining is known; exposure for specific other model/dataset combinations is unknown unless listed by source.

Do not use dataset overlap or public availability to assume independence. Record known/unknown pretraining exposure explicitly. No participant-level data were acquired in MM-0/MM-1.

## Statistical and storage limits

CineBrain's six participants limit participant-level uncertainty and external validity. Thousands of windows do not increase independent participant count. NATVIEW's reported cohort is larger but actual eligible runs must be reconstructed from source manifests before a power or split claim. Full dataset sizes are not budgeted here because a verified exact acquisition subset/file manifest has not been established. No invented disk/RAM estimate is used.

## MM-2A candidate comparison outcome

CineBrain currently has the clearer public license tag and exact provider-listed participant archive sizes; its preprocessed EEG+fMRI archive pair is 16,072,488,960 bytes compressed, but the source exposes participant TARs rather than a verified run-level product. The archive can include unneeded runs, and extracted size/safe selection are unknown. Its advertised ModelScope CIFTI product is not header-, license-, or revision-verified. NATVIEW's NEMAR listing supports subset selection, but `license` is null and catalog availability fields are inconsistent; no exact paired run/file size is qualified. Neither candidate passes the hard acquisition/native-input gate. Thus the recommendation remains **resolve the permission conflict and the native fMRI product question before selecting an acquisition**; no dataset is selected in this stage.
CineBrain's six participants limit participant-level uncertainty and external validity. Thousands of windows do not increase independent participant count. NATVIEW's reported cohort is larger but actual eligible runs must be reconstructed from source manifests before a power or split claim. Full dataset sizes are not budgeted here because a verified exact acquisition subset/file manifest has not been established. No invented disk/RAM estimate is used.

## MM-2R update (2026-12-14): technical acquisition priority

The preceding MM-2A candidate comparison remains the historical portfolio decision. MM-2R preferred an original-provider NATVIEW Inscapes run for the first *technical* recording acquisition. At that point registration, ACCRE destination, current metadata and fresh receipt were pending. The following MM-2A.2 outcome supersedes those pending conditions: registration/use was confirmed, the existing exact 17-object acquisition was completed, and the resulting spatial/timing limitations are documented below. This does not select NATVIEW as the final primary dataset or displace CineBrain as a major multimedia candidate.

## MM-2A.2 outcome (2026-12-14): one-run CPU feasibility inspection

The researcher confirmed NITRC/INDI registration and noncommercial academic research use. The approved scope remained the existing one-recording, 17-object allowlist; no multi-dataset amendment was prepared or applied. All 17 provider objects were transferred by exact-object HTTPS (129,120,194 bytes total) to approved persistent project storage outside Git and verified against expected byte counts. Private local SHA-256 values establish local artifact identity; the provider did not offer a SHA-256 for these objects. No other data, checkpoint, or stimulus archive was acquired.

MM-2D refined the recording evidence. The original EEGLAB `urevent` table contains 288 regularly spaced R128 events at the same 2.1-s TR as the 288 retained BOLD volumes; 286 remain linked to processed EEG samples because two lie inside removed intervals. Boundary-aware reconstruction establishes the original timing of retained EEG events, and the longest continuous interval is 358.168 s. This supports an ordinal retained-volume event map, while the run-specific `ndvols`/dummy-volume invocation remains unverified. The `.mni152.3mm` derivative plus pinned CCS `applywarp` source support MNI152 3-mm registration lineage. qform/sform codes still say scanner-anatomical and exact template overlay/atlas mapping remains unresolved. This is a conditional fMRI pathway, not a native foundation-model input. See `NATIVE_RECORDING_INSPECTION.md`.

Accordingly, NATVIEW is a successful bounded **technical-development acquisition**, not yet a qualified native EEG–fMRI foundation-model benchmark and not the final primary dataset. The inspected participant cannot be described as untouched for later confirmation. See `MM_2A_RECORDING_VERIFICATION.md` for exact public-safe findings. No inference, atlas extraction, alignment, retrieval, training, GPU or Slurm run occurred.

## Standing publication-quality expansion principle

The initial one-dataset/one-model-pair strategy is a development sequence, not a permanent limit on ACM MM evidence. After each verified experimental milestone, consider whether more independent participants, datasets, acquisition conditions, backbones, calibration draws, unpaired data, or functional tasks are needed to support a specific claim or address a reviewer concern. State the evidence sought, expected cost and scope, then request bounded authorization. Provisional resource envelopes guide efficient iteration but do not justify omitting scientifically necessary publication-grade validation. This principle does not expand the completed MM-2A.2 permission or authorize any acquisition now.
