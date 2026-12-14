# MM-2A acquisition decision

**Decision: BLOCK acquisition and signal inspection pending resolution of repository permission conflict.** Date: 2026-12-13.

## Governing conflict

The MM-2A prompt conditionally authorizes one participant’s signal acquisition after source gates pass, and also says to stop if the authorization conflicts with repository guards. Current `AGENTS.md` limits the authorized scope to F0/P0, prohibits new cohort processing, and says existing permissions remain unchanged. `pilot/SELF_AUDIT_PROTOCOL.md` states “Current batch F0 only,” and `pilot/BASELINE_FIDELITY_GATE.md` blocks new data access. No applicable guard was modified or bypassed. Therefore no signal payload, header from a signal file, or archive member was accessed.

## Candidate comparison from public metadata only

| Gate | CineBrain | NATVIEW / NEMAR |
|---|---|---|
| Official source and public product | Yes; provider-listed HF release, Apache-2.0 tag, exact example archive sizes. Separate CIFTI product is advertised. | Yes; NITRC/INDI portal, official preprocessing code, NEMAR v1.0.0 derived release. |
| Subset acquisition path | HF exposes participant-level TARs, not a documented run-level list. Two preprocessed example archives total 16,072,488,960 bytes. | NITRC file-list method and NEMAR filters support choosing subsets; exact paired run manifest/bytes not established. |
| Native EEG route | Plausible only if continuous run is present and units/channels are verified. Current card/model loader describe clip/segment samples. | Plausible from continuous/raw BIDS products, but release/derivative continuity and marker provenance must be checked. |
| Native fMRI route | Advertised CIFTI could support UBM if standard axes/order/TR are verified; not verified. | No standard-order fs_LR 91k product established; ROI conversion and license remain unknown. |
| Timing | Simultaneous acquisition reported; paper notes 4-s fMRI lag, exact released convention unresolved. | Simultaneous acquisition and scanner markers reported; release manifest is inconsistent about available converted recordings. |
| License | Dataset card’s Apache-2.0 tag is present; per-product CIFTI terms not verified. | NEMAR API reports `license: null`; use terms unresolved. |

## Decision

No participant/run is selected and no internal preflight receipt is signed off. If the permission conflict is formally resolved, CineBrain is the first *candidate* for minimal acquisition because the provider lists a paired preprocessed archive total below the transfer cap and advertises CIFTI. Selection remains conditional on (1) permitted source-level authorization, (2) fMRI CIFTI manifest/terms/axes and timing support, (3) safe one-run extraction feasibility, (4) quota confirmation, and (5) tool support. NATVIEW is not selected until license and actual paired-run availability are resolved. Do not use model scores to select a participant.

MM-2A.1 remains PARTIAL. MM-2A.2 is BLOCKED before acquisition. This decision is not permission to download if the governing guard changes; obtain a separately reviewed scope decision first.
