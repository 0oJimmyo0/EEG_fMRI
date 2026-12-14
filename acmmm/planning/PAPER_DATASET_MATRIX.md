# Paper-to-dataset usage matrix

Legend: **P** = pretraining; **A** = adaptation/fine-tuning; **C** = paired calibration/training; **E** = benchmark or downstream evaluation; **M** = mentioned or used only as comparison context; **—** = not used in the inspected source; **?** = unresolved. A paper's use of a dataset does not make its protocol directly comparable to another paper's result.

| Dataset | NeuroSync-Bench (2026 preprint) | NeuroBOLT (NeurIPS 2024) | UnEBOLT (MIDL 2026) | MARBLE (MICCAI 2026) | Bridging EEG→fMRI (MICCAI 2026) | NVCode (2026 preprint) | CineBrain/CineSync (2025 preprint) | Model pretraining evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ds002158 | E | — | — | — | ? | — | — | Unknown overlap |
| ds002336 / XP1 | E | — | — | — | ? | E | — | Unknown overlap |
| ds002725 affective music | E | — | — | — | ? | E | — | Unknown overlap |
| ds002739 / ds001512 release | E | — | — | — | ? | — | — | Unknown overlap |
| ds003768 sleep/rest | E | — | — | — | E (multi-source aggregate) | E | — | Unknown overlap |
| ds006033 inner speech | E | — | — | — | ? | — | — | Unknown overlap |
| ds006040 gradCPT/imagery/rest | E | — | — | — | ? | E (gradCPT) | — | Unknown overlap |
| ds007216 experience sampling | E | — | — | — | ? | E | — | Unknown overlap |
| NeuroBOLT author resting cohort, 22 people/29 scans | — | C/E | C/E | C/E | ? | E | — | NeuroBOLT task weights are same-cohort; generic foundation overlap unknown |
| NeuroBOLT auditory task cohort, 10 people/16 scans | — | C/E (task extension) | E or A per paper | ? | ? | ? | — | Unknown; exact accession not resolved |
| NATVIEW / NKI naturalistic viewing | — in OpenNeuro-focused corpus | — | ? | ? | E (22-person multi-source table) | E (2 retained runs in its table) | — | Unknown overlap |
| CineBrain | — | — | — | — | — | — | C/E | Unknown overlap |
| THINGS-EEG / ds003825 | — | — | — | — | — | — | — | Brain-OF overlap not identified in inspected public corpus summary; UBM/other weights unknown |
| LEMON EEG | — | — | — | — | — | — | — | Listed in Brain-OF pretraining corpus (LEMON-EEG); avoid as independent evaluation of Brain-OF features |

## Evidence and interpretation

- NeuroSync-Bench Table 1 and Appendix A (Tables 6–9) directly establish its eight processed simultaneous accessions, processed versions, counts and timing classes. The paper also distinguishes eight weakly paired datasets that are not retrieval-pair sources. It does not say every raw scan in an accession was included.
- NeuroBOLT Appendix D identifies the authors’ eyes-closed cohort (22 participants) and a separate auditory task cohort (10 participants); the released dataset card explicitly exposes the resting ROI dataset. The official model paper and Hugging Face card associate the resting source with NeuroBOLT. UnEBOLT states that it reuses the 22-person/29-scan resting cohort and reports a task-cohort transfer. MARBLE links its code and dataset to NeuroBOLT. These three are reuse of one acquisition source, not three independent datasets.
- “Bridging EEG to fMRI” MICCAI 2026 camera-ready page reports in author feedback a Stage-II aggregate of 115 participants and 831 sessions across six named cohorts; exact accession-to-count mapping was not established from the paper page. The table uses `?` rather than projecting the aggregate onto every provisional dataset.
- NVCode arXiv:2611.31194 Table 1 explicitly lists Sleep EEG-fMRI, MULTI-CLARID, gradCPT, NeuroBOLT, XP1, Affective Music, Experience Sampling, and NatView. It distinguishes source cohort size, retained scans and paired volumes. Its exact code repository and source revision were not verified.
- CineBrain paper reports training/evaluation using its own six-person naturalistic dataset. The reported performance table is internal to that protocol; it is not a same-run retrieval result and must not be compared numerically with NeuroSync AUROC or NeuroBOLT scan-level correlations.

## Independent acquisition and duplication rules

1. NeuroSync OpenNeuro and NEMAR mirrors are alternate access routes for the same source, not additional cohorts.
2. ds002739 is described by the official OpenNeuro dataset README as a privacy re-upload of ds001512; count it once.
3. NeuroBOLT, UnEBOLT and MARBLE all use the author resting acquisition. Their table rows must remain one acquisition group in a paper count.
4. ds006040 and ds007216 are separate accessions and institutions, but both include attention/gradCPT-like tasks. They are candidates for cross-dataset replication, not guaranteed disjoint from every model’s training corpus until manifests and pretraining records are compared.
5. NATVIEW and NeuroBOLT are distinct listed sources (NKI vs Vanderbilt author cohort); no duplicated acquisition was found in the inspected records. That is not a participant-level overlap guarantee.
6. No foundation model’s full participant-level pretraining roster was independently compared against all candidate test participants. Maintain **UNKNOWN PRETRAINING OVERLAP**.
