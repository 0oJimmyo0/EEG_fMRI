# A2-M MUStARD Benchmark Qualification — Official Baseline and Model-Selection Fidelity Report

**Date:** 2026-12-20  
**Base HEAD:** `ae771b4f8f48213ba91904127bd4f80a761dcf24`  
**Public Receipt:** `acmmm/paper_a/receipts/A2M_BASELINE_FIDELITY_RECEIPT.json` SHA-256 `79c1b8945b3106e1121bdba0b97a969af0151502d74eb95b6dbe19d058cf57c3`  
**Status:** **`A2M_BASELINE_FIDELITY_AUDIT_COMPLETED_PROTOCOL_AUDIT_ONLY_WITH_BLOCKERS`**; classification **`PARTIALLY_READY`**  
**Execution:** **none** — static source/artifact audit only; no real-data fitting/scoring/GPU/notebook execution.

## 1. Official NeurIPS-2023 MUStARD Modality Grouping (PID/MultiBench)

- Official processed cache: MultiBench `sarcasm.pkl` (official provider size 207,565,218 B; local SHA `dc92424f...c95d5`) has **690 rows** (`414/138/138`), modalities in `Affectdataset.__getitem__` order **`0=vision (371-D)`, `1=audio (81-D)`, `2=text (300-D)`**, `tmp=[vision, audio, text, ind, label]`, `T=50`, `float64`. Official label convention: `sarcasm` raw `+1/-1` (sarcastic/non-sarcastic); `data_type='sarcasm'` with default task None yields `±1`, classification `flag>0 -> [[1]] else [[0]]`; official loader `drop_entry` drops only text-sum-zero rows (`3` rows), optional `z_norm=False` default, and aligns by trimming from first nonzero text timestep (`start=text.nonzero()[0][0]`). No extreme-vision filter in official MultiBench.
- **Published PID pairwise grouping:** official `PID/synthetic/model_selection/results.csv` includes `sarcasm01`, `sarcasm02`, `sarcasm12` (three modality pairs) plus synthetic datasets. Frozen A2-M convention (code-derived, explicit caveat): **`sarcasm01 = vision+audio` (indices 0,1), `sarcasm02 = vision+text` (0,2), `sarcasm12 = audio+text` (1,2)**. The PID repository does **not** include an explicit named `01/02/12` mapping table; this convention follows MultiBench `Affectdataset` modality order and PID `bounds_real.ipynb` named pairs (`vision_text`, `vision_audio`, `audio_text`) and must be labeled as code-derived in every future result.
- **Feature-lineage blocker:** MultiBench does not document the exact extractor lineage for `371/81/300-D` arrays; official MUStARD repo own feature spaces differ (`audio_features.p` librosa 283-D; BERT 768-D; ResNet-152 pool5 2048-D) and exceed the 500 MB feature transfer cap (and raw video is prohibited). They are not interchangeable; no exact raw-feature reproduction claim is made.

## 2. Published PID Model-Selection Procedure and Recorded MUStARD Outputs

Static audit of `PID/synthetic/model_selection/model_selection.ipynb` (SHA `9b54da54...`), `analysis.ipynb` (`304f1df7...`), and `results.csv` (`14b9b427...`), commit `a4d9eef8...`:
- Parse published `results.csv` rows: dataset PID estimates and per-method test accuracies. MUStARD pair dataset rows: `sarcasm01`: `R=0.1389779827, U1=0.0118777628, U2=0.0148744114, S=0.2034366562`; `sarcasm02`: `R=0.1386746555, U1=0.0107346276, U2=0.0151802036, S=0.3358682702`; `sarcasm12`: `R=0.1430384704, U1=0.0063667685, U2=0.0078140595, S=0.3671213343`. Eight method rows present per MUStARD pair (`additive, agree, align, early_fusion, elem, lower, mi, outer`; no `mfm`/`mult` rows for these three in `results.csv`). Oracle-best test accuracies from recorded cell output: `sarcasm01=0.615942028985507` (`align`), `sarcasm02=0.695652173913043` (`align`), `sarcasm12=0.702898550724637` (`align`/`additive` tie reported).
- **Selection workflow (as coded):** normalize each dataset/method PID profile `[R,U1,U2,S]` by the sum of its four components; match each real dataset's normalized profile to old synthetic reference datasets (`synthetic/experiments2/datasets.pickle`, `results.pickle`) by L1 distance over the four normalized measures; take the closest old dataset's **top-3 methods by accuracy** (`measures[-3:]`); map `recon -> mfm`; score chosen methods' best test accuracy divided by oracle-best accuracy *100.
- **Recorded MUStARD notebook output:** `sarcasm01` selected `recon/agree/align` -> `100.0%`; `sarcasm02` selected `align/agree/recon` -> `100.0%`; `sarcasm12` selected `early_fusion/recon/agree` -> `96.90721649484544%`.
- **Baseline fidelity blocker:** pinned PID repo does **not** contain `synthetic/experiments2/datasets.pickle` or `results.pickle`; the model-selection notebook/analysis notebook cannot execute end-to-end from the pinned repo alone. Preserved published `results.csv`/recorded outputs were audited/parsed but **not executed**; exact reproduction requires obtaining/providing those external official synthetic artifacts or freezing an explicit provider extract with checksums.

## 3. Official PID BATCH Estimator Configuration (Literal Notebook Audit)

`PID/estimators/batch_estimates.ipynb` SHA `2dd53935...` + `estimators/ce_alignment_information.py` (`5b66e55d...`): CE-alignment learned-discriminator BATCH estimator `CEAlignmentInformation`/`CEAlignment`/`critic_ce_alignment` with literal configuration: `batch_size=256`; `Discrim` MLP hidden_dim `32`, layers argument `3`, activation `relu`, Adam `lr=1e-3`; alignment `hidden_dim=32, embed_dim=10, layers=3, activation='relu'`, Adam `lr=1e-3`; `discrim_epochs` default `40`; `ce_epochs` default `10`, notebook example call uses `discrim_epochs=40, ce_epochs=8`; Sinkhorn max `500` iterations with `atol=0.01, rtol=0`; example `num_labels=2`, modalities `[0,2]`, dataset `mosei`.
- **Gaps/risks:** notebook is a **MOSEI example** (`mosei_raw.pkl`, `mosei_*_ce_dataset.pkl`) with **no MUStARD path/results**; external MOSEI pickles are absent from pinned repo; code hard-codes `.cuda()` (A2-M CPU-only/zero-GPU, not executed); `critic_ce_alignment` test loader sets `drop_last=True` — on MUStARD split size `138 < 256` this yields zero test batches and breaks `torch.stack`, so unmodified BATCH execution requires an explicit audited adaptation/parity proof; no seed/init state serialization for discriminators/alignment in notebook. Official `results.csv` rows were produced by an external multi-method pipeline not reproduced by this notebook.

## 4. Official MUStARD Repository SVM Baseline (Audit Only)

Official `MUStARD/train_svm.py`, `config.py`, `data_loader.py` at `b34b5134...`: SVM RBF (`SVC(C=config.svm_c, gamma="scale", kernel="rbf")`, optional StandardScaler), weighted F1/classification report; `StratifiedKFold(n_splits=5, shuffle=True)` from saved `data/split_indices.p`; speaker-dependent and speaker-independent configs. Speaker-independent implementation tests `show == "FRIENDS"` vs rest while docstring claims test TBBT (see leakage report). Official repo's external BERT/visual features are >cap/prohibited raw footage and were not acquired; `audio_features.p`/`glove_full_dict.p`/`sarcasm_data.json`/`split_indices.p` are present in the clone for audit only. Exact SVM/raw-feature reproduction is **not executed/blocked** and is not silently substituted by MultiBench processed features.

## 5. SynIB MUStARD V+T Adapted Reference (Distinct from NeurIPS-2023 Baseline)

Pinned SynIB (`3f3d3b86...`, 2026 reference): MUStARD uses **frozen MultiBench V+T only** (`vision 371-D` modality `c` + `text 300-D` modality `g`; audio excluded), `d_model=40`, `fc_inner=64`, `dropout=0.1`, `cls_type=linear`, `n_features` 371/300, seed `109`, batch `32`, optimizer Adam lr `0.0001` wd `0.0001`, cosine anneal `max_lr=0.03`, `warm_up_steps=780`, max_epoch `100`, `n_steps_stop=30`; `FactorCL_MustardFiltered_Dataloader` with `z_norm=true` and corrupt-video filter threshold `1e6` (`38` vision-extreme rows + `3` text-empty rows dropped -> `649` rows); expects missing prepared `mustard_synergy3.pkl` kfold and CEU artifacts; folds `0/1/2` documented. SynIB is an **adapted V+T/corrupt-filter reference**, not the NeurIPS-2023 3-modality pairwise PID baseline; no SynIB caches built or executions performed.

## 6. Exact vs Adapted Separation and Blockers

| Track | Classification | Status |
|---|---|---|
| Official MUStARD SVM 5-fold/show split | source-audited, not executed | blocked by missing external pre-extracted features + split docstring conflict |
| Official MultiBench PID `results.csv`/model-selection notebook | published artifacts audited/parsed | exact end-to-end blocked by missing `experiments2` pickles; no execution |
| Official PID BATCH estimator | source config audited, not executed | MOSEI-only example external artifacts, CUDA, `drop_last=True` split-138 mismatch; no execution |
| SynIB MUStARD V+T adapted reference | source audited, not executed | V+T-only, z_norm, corrupt-vision filter; distinct adapted reference |
| Paper A role-isolated evaluation | **BLOCKED / ABSTAIN** | missing episode/group identities, strict roles not feasible; no fitting/scoring/confirmation |

No real-data fitting, scoring, notebook execution, GPU work, or positive-control claim; A2-L `NOT_QUALIFIED` and Gate I/D preserved.
