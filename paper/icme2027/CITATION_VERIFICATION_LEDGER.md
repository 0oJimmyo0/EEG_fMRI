# Citation-to-Claim Verification Ledger (ICME-R19C, 2026-12-27)

All bibliography entries were checked against primary-source metadata; the three R19C additions were independently fetched and verified on 2026-12-27.

| BibTeX key | Verified primary source | Claim supported in manuscript | Status |
|---|---|---|---|
| `li2024neurobolt` | Li et al., *NeuroBOLT*, NeurIPS 37 (2024), arXiv:2410.05341 | EEG-to-fMRI translation and ROI-specific resting BOLD prediction | **VERIFIED** (project record; metadata) |
| `li2026unebolt` | Li et al., *UnEBOLT*, MIDL, PMLR 315:2338–2351 (2026) | Unified multi-region prediction and connectivity reconstruction | **VERIFIED** (project record) |
| `bomatter2025limited` | Bomatter & Gouk, *Is Limited Participant Diversity Impeding EEG-based Machine Learning?*, NeurIPS 2025 | Recording segmentation inflates apparent EEG sample size and masks limited participant diversity | **VERIFIED** (project record) |
| `deoliveira2026scaling` | Nunes de Oliveira et al., *Scaling Laws for EEG Decoding*, arXiv:2609.35056 (2026) | Cross-subject EEG scaling laws across architectures | **VERIFIED** (project record) |
| `kim2026neurosync` | Kim et al., *NeuroSync-Bench*, arXiv:2612.10634 (2026) | Leakage-aware cross-modal retrieval benchmark | **VERIFIED** (project record) |
| `cong2026nest` | Cong et al., *NEST*, arXiv:2612.18127 (2026) | Native-anatomy EEG/MRI prediction benchmark | **VERIFIED** (project record) |
| `wang2025cbramod` | Wang et al., *CBraMod*, ICLR 2025, arXiv:2412.07236 | Frozen CBraMod encoder ($F_1$) | **VERIFIED** (project record) |
| `jiang2024labram` | Jiang, Zhao & Lu, *LaBraM*, ICLR 2024, arXiv:2405.18765 | LaBraM encoder / multi-scale spectral feature context | **VERIFIED** (project record) |
| `ooi2025longer` | Ooi et al., *Nature* 644(8077):731–740 (2025), DOI 10.1038/s41586-025-09250-1 | Total scan duration governs brain-wide phenotypic prediction | **VERIFIED** (project record) |
| `dadi2020difumo` | Dadi et al., *NeuroImage* 221:117126 (2020) | DiFuMo-64 functional ROI atlas | **VERIFIED** (project record) |
| `hoerl1970ridge` | Hoerl & Kennard, *Technometrics* 12(1):55–67 (1970) | Ridge bias–variance regularization | **VERIFIED** (project record) |
| `holm1979simple` | Holm, *Scandinavian Journal of Statistics* 6(2):65–70 (1979) | Holm step-down multiple testing | **VERIFIED** (project record) |
| `pedregosa2011scikit` | Pedregosa et al., *JMLR* 12:2825–2830 (2011) | SVD Ridge / standardization reference implementation | **VERIFIED** (project record) |
| `bouthillier2021accounting` | Bouthillier et al., *Accounting for Variance in Machine Learning Benchmarks*, MLSys 2021, arXiv:2103.03098; https://mlsys.org/2021/papers/fc888c06-2fc8-5821-a02c-7ecb2dc6732d | Benchmarking variance from data sampling, initialization, and hyperparameter choice; conclusions depend on resampled variation sources | **VERIFIED PRIMARY** (official MLSys page + proceedings PDF + arXiv abstract) |
| `hewitt2019designing` | Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks*, EMNLP-IJCNLP 2019, pp. 2733–2743, DOI 10.18653/v1/D19-1275; https://aclanthology.org/D19-1275/ | Control tasks and probe selectivity separate representation content from probe capacity; regularization affects interpretation | **VERIFIED PRIMARY** (ACL Anthology page + arXiv:1909.03368) |
| `gauran2024exhaustive` | Gauran, Ombao & Yu, *Predictive Performance Test based on the Exhaustive Nested Cross-Validation for High-dimensional data*, arXiv:2408.03138 (v1 2024; v2 2025); https://arxiv.org/abs/2408.03138 | $K$-fold CV risk estimates depend on data partitioning; exhaustive nested CV predictive-performance test | **VERIFIED PRIMARY** (arXiv abstract/history v1/v2; full PDF indexed) |

## Attribution and scope checks

- No citation is used to support a claim outside its verified scope. The new related-work paragraph states our distinct allocation-decision contribution (fixed-budget participant-versus-depth recommendation, design sensitivity, and abstention) and explicitly disclaims a new CV estimator or probe-selectivity metric.
- The R19C abstract and introduction no longer claim field-wide adoption of frozen Ridge probes; Ridge is described only as the probe family used in this study.
- Citation keys in `main.tex` and `supplement.tex` all resolve in `references.bib`; the clean build produces 16 bibliography items with 0 undefined citations.
