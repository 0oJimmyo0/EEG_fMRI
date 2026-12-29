# ICME-R8 Dataset Identity Audit

**Scope:** Reuse existing authorized private R2A/R7 technical pilots and public release metadata only; no new participants beyond the already exposed three per dataset. Public aliases are `ds002739_pilot_A/B/C` and `multiclarid_pilot_A/B/C`; actual accession labels and raw paths remain in private private-only maps outside Git. No NeuroBOLT or ACM MM access.

## Release and participant inventory

| Dataset | Release | Nominal participants | Exposed technical pilots (permanently excluded) | Untouched nominal remaining | Identity/independence verification |
|---|---|---|---|---|---|
| NeuroBOLT | existing verified primary cohort | 12 discovery participants / 15 scans | 0 new in R8 (prior roles preserved) | 0 accessible untouched (development CLOSED; locked test EXPOSED/unavailable) | existing verified cohort; no new access |
| ds002739 | OpenNeuro 1.0.0, commit `f71dbc400bbbfb803e5330ec8673ef77e5909fb7`, CC0 | 24 (48 sessions) | 3 aliases ×2 sessions | 21 nominal untouched | pilot_A unique EEG signal; pilot_B/C complete decoded EEG signals identical (quarantined); exact channel identity unresolved; cohort-wide decoded-dedup audit not yet performed |
| MULTI-CLARID ds005795 | OpenNeuro 1.0.0, CC0 | 34 (rest tree; 5 also learning) | 3 aliases from R2A | 31 nominal untouched | 34 unique rest EEG object ETags and 34 unique rest BOLD ETags; three pilot EEG/BOLD/T1/PDW files distinct; 34 rest scanner-event tables expected identical trigger pattern |

## ds002739 identity defect and quarantine

- Official git-annex/tree metadata: all 48 EEG_data objects have distinct MD5 checksums; exactly two pairs share byte size, corresponding to `pilot_B`/`pilot_C` run-01 and run-02. MD5 distinctness is explained by a 5-byte MATLAB header timestamp difference (header offsets 64,66,67,69,70); complete files are byte-identical after byte 128 and have identical decoded `Y` arrays for both sessions.

- Complete decoded `Y` hashes (column-major double) are identical between `pilot_B` and `pilot_C` for run-01 and run-02; dimensions 64×1,600,000 and 64×1,600,780 respectively. Behavioral event files differ, and BOLD headers differ across those aliases, so EEG signal identity cannot be explained by shared events and constitutes a source-level duplication/unresolved participant mapping.

- **Decision:** quarantine `ds002739_pilot_B` and `ds002739_pilot_C` as non-independent duplicate EEG recordings; `pilot_A` is the only verified unique EEG recording among the three exposed pilots (63×1,601,780 and 63×1,619,740; excludedchannels [57] 1-based candidate). Do not substitute participants. Do not count duplicate pilots as independent. No untouched ds002739 participant is enrolled until full-cohort decoded-signal identity audit is performed.

- Behavioral event/clock pairing remains internally valid per session but cannot rescue participant independence. No EEG-based registration or prediction was used to diagnose identity.

## MULTI-CLARID identity

- 34 rest-state participant records exist in the pinned release; all 34 rest EEG `.eeg` objects have unique MD5/ETag and all 34 rest BOLD objects have unique MD5/ETag. The three R2A pilot aliases map to distinct acquisition labels and their raw files match their frozen checksums. Shared scanner trigger tables across subjects are expected acquisition markers, not duplicate signals.

## Eligibility arithmetic (computed separately per dataset; not pooled)

- ds002739: 24 nominal − 3 exposed pilots = 21 nominal untouched; **0 currently eligible** because exact channel/units mapping and cohort dedup plus full qualification are unresolved; 1 unique exposed technical pilot signal quarantined with 2 duplicate aliases.
- MULTI-CLARID: 34 nominal − 3 exposed pilots = 31 nominal untouched; **0 currently eligible** for simultaneous EEG–BOLD modeling because physical dummy-volume timing remains unresolved (although spatial BOLD/EEG spatial work is qualified if registration passes).
- NeuroBOLT: existing verified primary cohort only; 0 new untouched external evaluation participants.

