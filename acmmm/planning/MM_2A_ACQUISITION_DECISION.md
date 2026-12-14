# MM-2A acquisition decision — NATVIEW technical smoke

**Date:** 2026-12-14. **Decision type:** technical-acquisition priority only; the repository scope is approved, while actual transfer is conditional on external access gates and a fresh receipt. This is not final primary-dataset selection.

## Decision

Prefer the original-provider NATVIEW Inscapes 600-second matched EEG–fMRI recording for the first bounded technical acquisition. The narrow repository amendment is now approved and in `AGENTS.md`. Transfer remains **conditional on** NITRC/INDI registration and noncommercial research-use basis, applicable institutional HRPP/IRB status, use of the verified ACCRE gateway and writable group PanFS storage, current provider metadata, and a fresh exact-file audit receipt.

The metadata-qualified candidate is selected deterministically by the rule in `NATVIEW_ACQUISITION_CONTRACT.md`; its participant identifier and exact S3 keys are in the owner-only private allowlist outside Git. The candidate is assigned technical-development status and is not an untouched confirmation participant. No signal payload, archive member or signal header has been accessed. Public manifest metadata and per-object HTTP HEAD properties only were inspected.

## Why NATVIEW precedes CineBrain for this narrow purpose

| Criterion | NATVIEW | CineBrain |
|---|---|---|
| Individual products | Official NITRC CSV can be row-filtered to individual S3 objects. | Previously inspected release exposes participant-level TAR archives; a documented one-run retrieval route is still unresolved. |
| Smallest metadata-listed pair | 10 core objects total 128,150,648 bytes; 17 including optional QC total 129,120,194 bytes. | Example participant preprocessed EEG+fMRI TAR pair totals 16,072,488,960 bytes. |
| Recording task | Inscapes is provider-described as simultaneous EEG–fMRI, 600 seconds, TR 2.1 seconds. | Naturalistic audiovisual, simultaneous; separate CIFTI advertised but axis/order/license unresolved. |
| Current hard gaps | NITRC registration/terms, applicable institutional status, actual timing/continuity, Tian-S3 450 ROI path, exact-object transfer route verification. | Archive member/granularity, continuity, CIFTI axes/order/license, release lag convention. |

NATVIEW is smaller and has a clearer file-level acquisition path. That is not evidence that it is a better final scientific cohort. CineBrain remains a major later multimedia candidate and may be more suitable to a task-specific audiovisual claim after its products pass qualification.

## Foundation-model implication

CBraMod/LaBraM have a conditional continuous-EEG route only after channel/unit/sampling/continuity verification. Brain-JEPA is the preferred conditional independent fMRI anchor because its source training path downsamples to approximately 2.205-second samples, near NATVIEW's 2.1-second TR. However, NATVIEW does not provide the required 450 Tian-S3 + Schaefer-400 tensor directly in the current allowlist, and one 600-second run supports only one nonoverlapping full 160-frame Brain-JEPA context. Therefore the proposed acquisition can qualify input and timing feasibility but cannot support the planned full-context multi-candidate diagnostic by itself.

BrainLM is not a drop-in rescue: its released checkpoint contract is 424 AAL-424 regions ordered by Y-coordinate by 200 frames; its pretraining temporal interval is materially faster than NATVIEW, and the official model route also needs unprovided AAL extraction/coordinates. See `NATIVE_FMRI_TEMPORAL_CONTRACT.md`.

## Historical correction

The earlier MM-2A decision held both datasets because licensing and run-level products were unresolved. This source-only follow-up found the original NATVIEW provider explicitly states CC BY 4.0 for data/code and describes consent for open-science sharing, while the central FCP/INDI site separately requires NITRC registration and restricts its stated usage right to noncommercial use. It also revealed an official row-filtered file-list acquisition path and exact object-size metadata. Registration and institutional interpretation remain unresolved, and native fMRI compatibility is unverified. Repository scope is now authorized by the additive exception. The old “no run manifest” finding is superseded only as to file selection/size; actual signals remain uninspected.

## Status

- Repository authorization: APPROVED and applied additively in root `AGENTS.md` for MM-2A.2 only; executable guards unchanged.
- Dataset/file metadata qualification: PARTIAL; exact private allowlist exists; public summary is in `MM_2A_ACQUISITION_MANIFEST.md`.
- Data-use basis: PARTIAL; registration required; resolve use terms for intended institutional work before transfer.
- Transfer infrastructure/quota: ACCRE gateway and group PanFS capacity verified; quota 25.5/25.9 TiB. `curl`/`wget` are available. AWS CLI module load fails under the site's module error; exact-object HTTPS fallback still requires a post-registration HEAD preflight.
- MM-2A.2: NOT RUN. No participant signal or signal header access.
- MM-2B: NOT AUTHORIZED. No checkpoints or inference.
