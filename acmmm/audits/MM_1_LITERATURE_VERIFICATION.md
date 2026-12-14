# MM-1 literature and novelty verification report

**Status:** PARTIAL (bounded review complete; novelty and native feasibility remain unresolved). **Date:** 2026-12-13.

## Source work performed

1. Confirmed current repository/worktree and preserved historical documents before editing.
2. Resolved immutable public Git refs for the methods and encoders in `LITERATURE_REGISTRY.md`; separately checked papers/proceedings and author-linked repositories. Distinguish peer-reviewed ICML/ICLR/CVPR/NeurIPS/Nature/MIDL/MICCAI work from 2026 arXiv preprints.
3. Inspected Platonic Reasoning v1 and the pinned official source at `214d2d8e9025b4cea17d89783381f972a8bfdb9d`. A filtered, no-checkout clone was used; inspected `platonic/discover.py`, `platonic/certify.py`, `platonic_reasoning/anchors.py`, `train.py`, README and `runs.csv` without checking out model/data blobs. The source performs unpaired PCA whitening and paired CCA-certified direction construction used to rank candidate views; it then fits one paired linear map, while JEPA training is unimodal. Thus the title phrase “without training on paired data” must not be paraphrased as zero paired exposure.
4. Inspected MADI EMNLP 2026 ACL metadata and pinned official source `bc228164fab9a74903453f2451a042df99a16795` in a filtered no-checkout clone; verified actual model/training/evaluation files and README resource/data claims. It uses a Qwen2.5-VL MLLM for time-series/plot/text question answering, not neural foundation retrieval; full training is documented at 4×A800.
5. Inspected TVL's pinned `src/main/losses.py` and source/evaluation path in inherited source audit; it uses normalized projected frozen representations with symmetric pairwise contrastive alignment. Inspected official paper/repo descriptions for Aristotelian calibrated geometry, Multi-Way alignment, CAV-MAE Sync, SoftCLT, FOCAL, CEBRA and partial-observation MVCRL. Their exact code/paper pins are separately recorded; no native experiment reproduction is claimed.
6. Checked the JEPA Platonic theory paper assumptions and LeJEPA code/paper status. The former is a preprint, and LeJEPA peer-reviewed status remains unverified.
7. Added direct task threats: CVPR 2026 Neural Frames, the MICCAI FC latent alignment paper, CineSync, NeuroBOLT, MARBLE, UnEBOLT and NeuroSync-Bench. Targeted search added IJCAI 2026 FACL and EMNLP 2026 MADI. No author-linked runnable code was verified for Neural Frames, the MICCAI FC paper or FACL in this bounded pass; they remain threats, not mandatory implementation baselines. NeuroSync remains excluded from required reproduction by prior decision.
8. Reclassified CineBrain/NATVIEW as conditional simultaneous dataset candidates and BrainFLORA as complementary semantic alignment. Native EEG/fMRI input compatibility and exact run timing remain unverified.

## Independent acceptance checks

| Check | Result | Evidence and qualification |
|---|---|---|
| Papers and venue status distinguished | PASS | Literature rows identify official proceedings versus arXiv preprints/unverified venue. Final camera-ready citation checks remain future work. |
| Author-linked repositories contain relevant implementation | PARTIAL | Actual PVS and TVL implementation paths inspected; source repos/pins and code README paths recorded for others. This was a bounded source audit, not exhaustive file-by-file audits of every reference. |
| Novelty threats reflected in mechanism matrix | PASS (provisional) | Generic pair alignment, PVS/JEPA, soft positives, calibrated geometry, partial observability, shared/private factorization and EEG-fMRI prediction all have precedent. |
| Four RQs have falsifiers and claim evidence | PASS as proposal | `RESEARCH_QUESTIONS.md`, `CLAIM_EVIDENCE_MATRIX.md`; no result or metric is frozen. |
| Dataset-induced mismatch separated from physiological mismatch | PASS | Positioning and dataset files define the three mechanisms and semantic vs simultaneous pairing. |
| Native compatibility not overstated | PASS | CineBrain/NATVIEW inputs remain unverified; BrainFLORA beta vectors are explicitly not accepted as native continuous fMRI input. |
| ICME/ICML overlap addressed | PARTIAL | Claim ownership documented; proposed ICML alignment overlap remains unresolved for researcher review. |
| No unauthorized experiment/data access | PASS by action record | No signal/checkpoint downloads, preprocessing, install, inference, training, GPU/Slurm or locked data. |

## Novelty conclusion

The broad concept is not novel. A narrow empirical question may survive: whether calibration-budgeted predictive temporal views improve held-out retrieval between independently pretrained **simultaneous neural** representations beyond conventional temporal support, lag, smoothing, generic PVS and paired alignment. The evidence does not yet establish that the gap is novel, feasible, or distinct from the proposed ICML paper. A negative diagnosis may stop the method proposal.

## Corrections and residual uncertainty

- Source path claims were corrected to reflect the actual PVS source: paired canonical directions are fit after unpaired PCA whitening; do not describe the code as optimizing a paired cross-covariance loss over every candidate view.
- The current BrainFLORA compatibility table was updated with an explicit v2 screen; historical THINGS table remains for context.
- Newest arXiv/paper code-release state may change; recheck before any later reproduction decision.
- Exact CineBrain/NATVIEW released files, licenses, run-level synchronization, CIFTI axes and foundation model states were not inspected in this stage.
- No independent review agent was used. Verification was a separate self-review pass.

## Final status

MM-1 literature documentation is complete for the bounded review, but qualification remains **PARTIAL** pending researcher review, native data/model feasibility, and ICML overlap decision. Stop here; MM-2 and all experiments remain unauthorized.
