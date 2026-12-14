# Provisional ACM MM comparator registry

This is a qualification registry, not a frozen experiment protocol. No model has been run for ACM MM.

| Role | Candidate | Status | What it can establish | Main gates / exclusions |
|---|---|---|---|---|
| Task-native semantic parent | BrainFLORA ACM MM 2025 | Candidate; source/evaluator VERIFIED, exact reproduction PARTIAL | Published THINGS brain-to-image retrieval as a task parent | Map proceedings recipe to current code/checkpoints/splits; resolve EEG data source, gallery, sampled-k metric and file licenses. Not independent pretrained EEG/fMRI alignment. |
| Conditional physiological parent | CineBrain/CineSync CVPR 2026 | Conditional; code and dataset route PARTIAL | Simultaneous audiovisual data and published brain-conditioned video generation | No native standalone retrieval metric located; six participants; synchronization, CIFTI ordering, checkpoints/licenses and generation stack remain open. |
| Joint multimodal foundation | Brain-OF Base, NeurIPS 2026 | Conditional encoder | Jointly pretrained EEG/fMRI representations and multimodal downstream adaptation | LEMON example is participant-level age classification, not simultaneous alignment; LEMON appears in pretraining; native transforms and checkpoint-specific exposure. |
| Universal multimodal foundation | Universal Brain Model | Conditional encoder | Cross-device representation/prediction under official native processors | Verify released variant vs paper model, exact checkpoint/corpus, source transforms, 91,282 grayordinate order and selected data compatibility. |
| EEG independent foundation | LaBraM | Deferred | Independent EEG representation baseline | Re-audit official source/checkpoint, channels/sampling/context/layer and cache provenance on each new dataset. Historical cache is not portable evidence. |
| EEG independent foundation | CBraMod | Deferred | Independent EEG representation baseline | Re-audit native channel/window/patch contract and provenance; do not reuse invalid mixed random/pretrained cache. |
| fMRI independent foundation | Brain-JEPA | Deferred | Independent fMRI anchor, if native input supports selected data | Resolve atlas/ROI requirements, sequence length, TR and checkpoint corpus before promoting. |
| Predictive method reference | Platonic Reasoning; JEPA paper; LeJEPA | Related-method sources, no implementation selected | Motivate predictive view learning and assumptions | Verify official paper/code relation and exact reference objective before MM-3.9/3.10. Do not claim novel method or superiority now. |
| Related task comparator | CBrain | Optional/deferred | EEG-fMRI vigilance transfer | Official training data route reports planned release; checkpoint-selection and split issue. Not mandatory. |
| Historical benchmark | NeuroSync-Bench | Related work only | Published simultaneous same-run retrieval findings and controls | No official runnable implementation/evaluation artifact verified in MM-1.1; no mandatory reproduction. Findings remain valid context. |

All comparators must be qualified for publication, author-owned source, relevant implementation, environment, dataset, weights/training route, split, evaluation, compute, native compatibility and scientific relevance before an experiment is frozen. See `REPRODUCIBILITY_MATRIX.md` for the current evidence classification.
