# Excluded and conditional reference registry

| Work | Current disposition | Reason and reconsideration condition |
|---|---|---|
| NeuroSync-Bench, arXiv 2612.10634 | Related-work/novelty threat only; excluded from mandatory experiment | Standing decision removes it from implementation and does not wait for code. It is newly public and says code will be released. Findings remain valid context; any reintroduction needs separate scientific decision. |
| “Bridging EEG to fMRI: Semi-Supervised Functional Connectivity Translation via Latent Alignment,” MICCAI 2026 | Novelty threat, no required reproduction | Paper describes fMRI-teacher/EEG-student FC latent alignment and multi-dataset cohorts; public author-linked implementation was not verified during bounded review. Reconsider only if relevant repo/source exists and estimand matches. |
| BrainFLORA | Conditional semantic benchmark, not primary physiological benchmark | Current THINGS fMRI beta-response representation does not itself support native continuous fMRI FM inputs; separate cohort/stimulus semantics. Retain all completed preflight docs. |
| CineSync generation pipeline | Data/task reference, not exact retrieval baseline | Official code and dataset exist, but reviewed source is generation-oriented, uses large video generation stack and no standalone published retrieval evaluator was verified. A project-matched encoder retrieval adaptation must be labeled as such. |
| CVPR 2026 Neural Frames | Direct novelty threat; not mandatory implementation yet | Peer-reviewed EEG-conditioned dynamic fMRI reconstruction on CineBrain with fixed lag; no relevant author-linked source repo was verified in this pass. It is materially relevant even without code. |
| LEMON multimodal Brain-OF age task | Supporting participant-level task only | Nonsimultaneous session pairing and known Brain-OF pretraining inclusion do not support simultaneous physiology or clean external transfer. |
| CBrain, UMBRAE/BrainHub, other optional model projects | Deferred | Promote only if they directly resolve a scientific or data feasibility question and meet code/data/evaluation gates. Avoid scope expansion. |
| ds006040, ds007216, ds003768, other former NeuroSync-ranked OpenNeuro candidates | Historical shortlist, not automatically selected | Original ranking was benchmark-dependent. Requalify only with independent task rationale, synchronization, native paths, split and code/evaluation support. |

“No code verified” means bounded inspection did not establish an author-owned implementation; it is not a finding that code does not exist.
