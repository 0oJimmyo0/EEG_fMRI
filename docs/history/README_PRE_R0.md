# EEG–fMRI Representation Learning

**Active priority: ICME 2027.** Understand when unimodal EEG foundation model pretraining reduces paired supervision for cross-modal BOLD prediction, and how input compatibility conditions that benefit. **Deferred track: ACM MM 2027** — independently learned EEG–fMRI foundation representation alignment, a distinct research question.

**Status:** ICME pilot completed at four calibration participants per draw. CBraMod reached development ROI r = 0.275 vs spectral 0.249, with consistent benefit over frozen random features, but no cross-backbone preprocessing-by-pretraining interaction. These are exploratory results, not faithful supervised baseline reproductions. Five test participants remain locked. See [ICME pilot report](../../pilot/ICME_PILOT_REPORT.md).

### Start here — motivation and baseline reproduction before innovation

**Active execution order:** [BASELINE_FIRST_WORKFLOW.md](../../pilot/BASELINE_FIRST_WORKFLOW.md). Reproduce and freeze direct competitors one by one before any model-side changes. Next batch: official NeuroBOLT only.

- [ICME paper positioning and claim-to-evidence gates](../../pilot/ICME_POSITIONING.md) — **first read; active priority**
- [ICME experimental execution specification](../../pilot/ICME_EXPERIMENT_PLAN.md)
- [Baseline fidelity gate](../../pilot/BASELINE_FIDELITY.md)
- [Two-track publication calendar](../../pilot/PUBLICATION_ROADMAP.md)
- [ACM MM positioning](../../pilot/ACMMM_POSITIONING.md) — deferred, separate contribution

This repository investigates whether independently trained or shared-backbone brain encoders can learn transferable representations of simultaneously measured neural activity using primarily unpaired data and limited paired calibration.

- [Fast-track pilot checklist and downloads](../../FAST_TRACK.md) — **start here; scale only after the pilot decision**
- [Project plan and milestone tracker](../../PROJECT_PLAN.md)
- [Existing paired-export audit](../../audit_paired_npz.py)

## Long-term scientific motivation (ACM MM track)

EEG observes electrical activity with high temporal resolution; fMRI measures delayed hemodynamic responses with complementary spatial specificity. Both reflect aspects of neural activity, but neither is an invertible measurement of the other. Simultaneous acquisitions are more costly and less abundant than unimodal datasets. A model that requires extensive synchronized data or tries to reconstruct all missing-modality information may therefore be unnecessarily expensive or scientifically ill-posed.

Meta's [Universal Brain Model (UBM)](https://github.com/facebookresearch/universal-brain) demonstrates architectural unification across five devices. Its technical report (Appendix B.5, Figure S10) explicitly notes that simultaneous-device representation agreement is not a pretraining objective. It reports successful cross-device signal prediction but a fusion benefit on only one of three tested datasets. Thus, signal translation and fusion are not unexplored, and a shared encoder is not evidence of complete cross-modal representational agreement.

[Platonic Reasoning](https://arxiv.org/abs/2611.41696) suggests that selecting informative within-modality positive views can induce geometry compatible with a frozen anchor, followed by small paired calibration. Its approach still uses paired observations for view selection and map fitting. We extend this motivation to two physical measurement systems with different temporal and spatial observability, not to another language-decoding model.

**Research question:** Can physiologically informed unimodal view learning improve the sample efficiency and functional utility of EEG–fMRI alignment beyond direct paired alignment and conventional signal features?

## Problems and intended outcomes

| Problem | Proposed response | Measurable evidence |
|---|---|---|
| Scarce simultaneous data | Frozen encoders, unpaired view learning, small paired calibration | Performance vs total paired participants/minutes |
| Shared encoder may not imply shared neural geometry | Audit direct and learned cross-modal correspondence | Same-run retrieval, cross-validated geometry and held-out prediction |
| Temporal and physical mismatch | Match receptive fields; compare fixed lag, HRF and generic temporal views | Controlled lag and view ablations |
| Limited observability | Predict a constrained transferable target rather than the entire missing modality | Held-out prediction of a fixed target, uncertainty and residual error |
| Limited utility of geometry alone | Evaluate downstream prediction or cross-device transfer | Improvement over EEG-only and simple paired baselines |
| Computational cost | Cache frozen representations; train small adapters | Trainable parameters, GPU-hours and storage |

Potential applications include EEG-based estimation of observable fMRI-derived network features and transfer of brain-state information from expensive to accessible measurements. These are research hypotheses, not demonstrated clinical capabilities. The project does not claim to reconstruct arbitrary brain activity, infer individual mental states, establish causal mechanisms, or replace MRI.

## Long-term proposed contribution and boundaries (ACM MM track)

1. A leakage-aware audit of alignment across shared and independent pretrained brain encoders.
2. Physiology-aware Platonic view selection with an explicitly accounted paired-data budget.
3. Optional predictability-aware anchor selection, evaluated against CCA and reduced-rank regression on fixed held-out targets.
4. Evidence of downstream utility and independent-cohort generalization.

The main methodological hypothesis is view-induced alignment, not the use of UBM, JEPA, HRF correction, or multimodal fusion in isolation. If a conventional linear or spectral baseline matches the proposed method, report that outcome and narrow the claims.

Initial scope: EEG + fMRI, two A6000 GPUs, frozen backbones, cached features. No new foundation model pretraining, voxel-level generation, language modeling, or extra modality until the primary experiments pass their gates. The current ICME priority is controlled continuous prediction, not the long-term alignment method. ACM MM 2027 is provisional, subject to distinct results and official deadlines.

## Closest literature

- [Platonic Reasoning (2026)](https://arxiv.org/abs/2611.41696): view-induced cross-modal compatibility and calibration.
- [Universal Brain Model (2026)](https://github.com/facebookresearch/universal-brain): shared multi-device backbone; Appendix B.5 and Table S6 are particularly relevant.
- [NeuroSync-Bench (2026)](https://arxiv.org/abs/2612.10634): leakage-aware simultaneous EEG–fMRI retrieval and nuisance controls.
- [Bridging EEG to fMRI (MICCAI 2026)](https://papers.miccai.org/miccai-2026/0130-Paper0924.html): semi-supervised connectivity translation via latent alignment.
- [MARBLE (MICCAI 2026)](https://papers.miccai.org/miccai-2026/0612-Paper4437.html): lightweight ROI-conditioned BOLD translation.
- [UnEBOLT (MIDL 2026)](https://proceedings.mlr.press/v315/li26g.html): EEG-to-BOLD translation and connectivity reconstruction.
- [BrainFLORA (ACM MM 2025)](https://arxiv.org/abs/2507.09747): multimodal neural embeddings for visual decoding.

Novelty relative to these studies remains provisional until a method-by-method review is completed.

## Data governance

No participant identifiers, raw clinical or neuroimaging data, individual-level predictions, credentials, local audit logs, or private storage locations should be committed. Use approved local storage and confirm dataset-specific research permissions, data-use agreements, and model licenses before processing or publishing. UBM code is MIT; released weights are CC BY-NC 4.0.
