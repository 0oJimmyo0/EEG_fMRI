# P7-A0 — Exposure, Independence and Pretraining-Overlap Audit

Status: **public-metadata/source-disclosure audit only, 2026-12-19. No development/exposed-test/external payload was accessed, no ACM MM sealed partition was touched, no private payload manifest was opened, and no participant-level overlap computation was performed.** Overlap labels describe documented public disclosures, not proof of absence of subject-, recording- or site-level overlap.

## 1. Preserved exposure boundaries

| Cohort / partition | Required classification | P7-A0 status |
|---|---|---|
| **NeuroBOLT / VU development partition** | `CLOSED` | Payloads remain closed and were not accessed. No new model selection, feature extraction, random controls or scientific evaluation authorized. |
| **NeuroBOLT / VU former locked-test partition** | `EXPOSED` (5 participants / 8 scans) | Preserved as exposed by prior P5-B1 target access; unavailable for new model selection, 19-channel extraction, random controls or scientific evaluation; must not be described as untouched. |
| **OpenNeuro ds003768** | `NO_DOCUMENTED_ACM_MM_EXPOSURE` | Preserved exactly; external eligibility unverified; absence of documented exposure is not proof of absence. No payload accessed in project history. |
| **OpenNeuro ds007216** | `NO_DOCUMENTED_ACM_MM_EXPOSURE` | Preserved exactly; external eligibility unverified; absence of documented exposure is not proof of absence. |
| **ds002739, ds002725, ds002158, Gallego-Rudolf/Mendeley, NIMH Figshare, 7T Zenodo** | `NO_DOCUMENTED_ACM_MM_EXPOSURE` | Metadata-only screening found no committed project exposure document; external eligibility unverified. This is not an absence-of-exposure guarantee. |
| **NATVIEW** | Prior P4-R protection / `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY` | Prior P4-B1 blocked verdict and frozen eligibility infeasibility preserved; no NATVIEW rerun, acquisition or extraction authorized. |
| **OpenNeuro ds006040** | `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION` | Prior ACM MM audit established **16/28** participants previously exposed and **12** nominal participants sealed/unavailable; P4-S0 NO-GO preserved. Sealed splits must not be reopened; ds006040 does not inherit NATVIEW caps/roles or vice versa. |
| **ACM MM sealed/reserved data** | Closed project boundary | Not accessed, not modified, not used to infer candidate outcomes. Cross-project evaluation isolation remains mandatory. |

## 2. Why absence of documented exposure is not a clearance

1. Project history records only payloads actually accessed in this ICME/ICML track; it cannot prove that no other project, collaborator or historical branch ever saw a public dataset.
2. Public datasets can contain participants who also participated in other studies or releases under different identifiers.
3. Therefore `NO_DOCUMENTED_ACM_MM_EXPOSURE` is an exposure-status label only; a future payload gate must verify role/exposure governance before acquisition or any scientific use.

## 3. Qualified-representation inventory and overlap matrix

Only the independently accepted P6-A1 representations are evaluated: **C1** band power 380-d ordered (supporting global 95-d); **C2** band power + log-Euclidean Ledoit-Wolf covariance 1140-d ordered (supporting 285-d); **F1** CBraMod 800-d ordered (supporting 200-d); **F2** LaBraM Base 800-d ordered (supporting 200-d); **M1** UBM Base 1536-d ordered two 8-s halves (supporting 768-d; Track A official Processor only); **M2** Brain-OF Base 256-d native. **F3 EEGPT** (`CONDITIONAL_TECHNICAL_GATE_FAILED`) and **F4 REVE** (`CONDITIONAL_TECHNICAL_GATE_FAILED`, `BLOCKED_PENDING_LICENSE_ACCEPTANCE`) are excluded and were not reopened.

| Model / checkpoint | Inspected public pretraining disclosure (P6-A0, carried forward) | Target external candidates (ds003768, ds007216, Gallego, NIMH, 7T, ds002739, ds002725, ds002158) | NATVIEW caution |
|---|---|---|---|
| **CBraMod** | Temple University Hospital EEG Corpus (TUEG) clinical recordings; no target cohort/alias in official paper/source. | `NO_DOCUMENTED_OVERLAP` for all listed candidates. | `NO_DOCUMENTED_OVERLAP` (prior P4 status preserved). |
| **LaBraM Base** | ~2,500 h from ~20 public/self-collected EEG datasets; Appendix D lists datasets; none is a simultaneous EEG-fMRI target cohort. | `NO_DOCUMENTED_OVERLAP` for all listed candidates. | `NO_DOCUMENTED_OVERLAP` (prior P4 status preserved). |
| **Brain-OF Base** | 51 dataset-name entries in pretraining config (README/arXiv counts vary 37/around 40/51); no target dataset ID/name appears. | `NO_DOCUMENTED_OVERLAP` for all listed candidates (not guaranteed absence; config/record-level manifests not public). | **`NO_DOCUMENTED_OVERLAP` with explicit NKI study/site caution:** config lists `NKI_RS` and `Narratives`; NATVIEW is an NKI naturalistic/rest cohort, so same-institution/sample-pool overlap is plausible and cannot be ruled out from public study names alone. Do not make a strong unaffected-pretraining claim for NATVIEW. |
| **UBM Base** | Released v0.1 checkpoint is a subset (model card reports ~61k h) of a 526-study/113k-h multi-device corpus; exact training subset/records not publicly itemized. | **`UNKNOWN_INSUFFICIENT_DISCLOSURE`** for all listed candidates; preserved from P6-A0/P6-A1 unless primary disclosure changes. | **`UNKNOWN_INSUFFICIENT_DISCLOSURE`**. |

**Aggregate finding:** No `CONFIRMED_OVERLAP` was established for any qualified model with any P7-A0 candidate. CBraMod/LaBraM/Brain-OF remain `NO_DOCUMENTED_OVERLAP` subject to the explicit NATVIEW/NKI caution for Brain-OF; UBM remains `UNKNOWN_INSUFFICIENT_DISCLOSURE` for every candidate. `NO_DOCUMENTED_OVERLAP` is not a proof of overlap-free pretraining or independent participants.

## 4. Candidate-to-candidate and cross-cohort independence

- **ds003768, ds007216, Gallego-Rudolf, NIMH ME-REST, 7T Zenodo, ds002739, ds002725 and ds002158** are distinct acquisitions/sites/task protocols from NeuroBOLT/VU (Netherlands) and from one another; no shared participant identifiers across these releases are documented.
- **NIMH ME-REST** supports a paper that also analyzes NATVIEW-REST as a separate dataset, but ME-REST is a separate NIH/Vanderbilt acquisition; this does not make it ACM MM-exposed or a re-release of NATVIEW. It remains ineligible for insufficient participant count.
- **ds002739** is an OpenNeuro re-upload of a prior accession for privacy; it is still a distinct task-only release and is not qualified for resting-state replication.
- **ds002158** and **NATVIEW** are both Geneva/EPFL-adjacent or NKI-linked candidate families only in the broad sense; no shared participant claim is made and both are excluded/frozen.
- Heterogeneous cohorts must not be pooled as independent replication units without a justified cohort-level analysis. P7-A0 does **not** propose pooling cohorts to manufacture ≥20 participants or 480 frames.

## 5. Relative/absolute data-use restrictions carried forward

- Noncommercial weight restrictions for M1 UBM Base and M2 Brain-OF Base remain qualification/use constraints; no new license acceptance or checkpoint download occurred.
- F4 REVE requires explicit researcher license acceptance before any checkpoint/environment work; not accepted here.
- 7T Zenodo cohort license is **CC BY-NC-SA 4.0** (noncommercial share-alike), adding a use restriction distinct from CC0/CC-BY candidates.
- Gallego/Mendeley has a license/DOI text conflict (provider CC BY 4.0 vs embedded PDDL v1.0/DOI v1) to resolve if ever pursued.
- NIMH Figshare displays CC BY 4.0 on the provider page but returns null license fields in its public API; confirm before use.
- No credentials, raw signals, participant identifiers, private manifests/hashes or private storage paths are committed in P7-A0 artifacts.

## 6. Governance conclusion

`ds003768` is the only P7-A0 candidate with clean `NO_DOCUMENTED_ACM_MM_EXPOSURE` and sufficient metadata for a reduced-budget payload gate; even there, exposure status is not a clearance and future payload access requires fresh separate authorization and a role/exposure receipt. `ds006040` remains restricted; NATVIEW remains frozen-infeasible; NeuroBOLT development remains closed and the former locked-test partition remains exposed and unavailable.
