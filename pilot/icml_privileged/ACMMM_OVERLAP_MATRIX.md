# ACM MM / ICML publication separation — S0R review

**ACM MM source inspected:** local `codex/acmmm-mm11`, commit `feabb11d94665df8903b36aebc08f31af36dd19a`; handoff and positioning documents read read-only. The handoff says MM-2A.1 is partial and MM-2A.2 is blocked/not run.

| Dimension | ACM MM current scope | ICML current candidate | Assessment |
|---|---|---|---|
| Research question | Effects of temporal observability/effective-support mismatch on independently pretrained EEG/fMRI representation geometry, predictive temporal views, pair efficiency, retrieval and functional transfer. | Incremental downstream learning value of precise EEG-fMRI temporal correspondence during training, beyond EEG-only adaptation/proxy targets and fMRI supervision without time-locking. | Distinct primary estimands, with shared paired-modality and temporal-correspondence vocabulary.
| Training objective | Cross-modal representation alignment and predictive-view learning; no method or novelty claim approved. | Training-only fMRI teacher/supervision, then EEG-only downstream learning. | Related methodological tools could converge; current proposed outcomes differ.
| Primary evidence | Same-run neural representation geometry/retrieval/functional transfer; independent pretrained encoders. | Participant-disjoint EEG-only task scores after matched adaptation; slow-state and transient-task validation. | Separate evaluation targets and inference setting.
| Dataset/data role | NATVIEW candidate and potentially other simultaneous paired recordings; no approved final dataset. | NeuroBOLT training pairs plus independent EEG-only downstream tasks; no locked NeuroBOLT test. | Dataset overlap must be audited before any shared subject use.
| Shared prior work | Pair-efficient alignment, latent geometry, temporal views and retrieval. | Synchronized fMRI as training-only privileged supervision, proxy/sham controls and EEG-only downstream utility. | Do not reuse primary figures/tables or reframe the same method/evidence for two papers.

## Boundary and stop condition

The distinction remains credible **at the question and endpoint level**, but is not yet a final publication clearance. If the ICML method becomes predictive-view alignment, cross-modal latent geometry, or a pair-efficiency mechanism that supplies ACM MM's core contribution—or ACM MM adopts privileged fMRI supervision with the same EEG-only task estimand—pause both tracks and request a publication-scope decision. No experiment or claim from ACM MM is imported into ICML.
