# A2-S7C Official Source and Data Provenance

- **EMAP:** https://github.com/jmhessel/EMAP_EMNLP2020 commit `b14bed3dbb4b2bba417fa4974f113506e596483c`, `emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`. Reused from local pinned reference after hash verification; zero new transfer. Product-marginal EMAP definition and official parity control match this source.

- **MultiBench:** https://github.com/pliang279/MultiBench/tree/49f9be224f342de005b7f001281f33df4301eb22, `fusions/common_fusions.py` SHA-256 `f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb`. Classes `LowRankTensorFusion` and `MultiplicativeInteractions2Modal` are adapted without changing equations; the adapted public module and reference file share the pinned SHA-256. LRTF/MIF forward/gradient parity and manual equation checks are recorded in the controls and independent verification receipts.

- **CoMM:** https://github.com/Duplums/CoMM commit `f1fc87f889892ac6d61ee31659e0f1c46c249d58`. A2-S7C uses only existing qualified A2-S4 synthetic Trifeatures cached ResNet-18 pooled 512-d features and official development metadata; no new feature extraction or backbone training. Share/synergy conditions, 10 generation seeds, source-combo-disjoint inner folds and evaluation pair rules reuse A2-S4 exactly.

- **A2-S5 development data:** reused qualified prepared MOSI/Enrico/HAR features and split manifest hashes pinned in preflight and config; no new datasets or downloads.
