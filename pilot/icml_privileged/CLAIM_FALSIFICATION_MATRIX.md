# Claim-to-prior-work and falsification matrix — S0R

**Candidate research question:** Does precise temporal correspondence between EEG and fMRI provide additional downstream learning value beyond matched EEG-only adaptation, EEG-derived proxy targets and fMRI supervision without temporal correspondence?

This is a candidate estimand, not a novelty claim. The comparison must hold participant exposure, paired-example count, encoder/adaptation capacity, optimization steps, target scaling, and downstream label budget fixed. Separately acquired same-subject/condition supervision is not equivalent to random temporal shuffling: it retains state-level association while removing within-recording time-locking.

| Prior work | What it has already established | What the proposed comparison could still add | What would falsify or limit the claim |
|---|---|---|---|
| **CMD-AD (MICCAI 2026)** | Fused EEG/fMRI teacher distills into unimodal encoders; EEG-only diagnosis improves across multiple cohorts. | Tests whether exact synchronized temporal correspondence adds value over equally exposed proxy and asynchronous fMRI supervision in independent EEG-only tasks. | If aligned supervision does not outperform matched alternatives, the proposed correspondence-specific contribution fails.
| **MCSP (Neural Networks 2025)** | Cross-modal and cross-domain self-supervision/distillation for EEG/fMRI representations, with downstream clinical tasks. | An explicit time-locked versus state-matched supervision estimand and matched task-independent EEG-only downstream protocol, if absent from detailed prior methods. | If MCSP or another source already compares these conditions with matched optimization and independent EEG-only tasks, novelty closes; needs final full-method check before submission.
| **FRIST (arXiv 2026)** | Simultaneous EEG-fMRI informs projections and fMRI-derived class geometry for EEG-only motor/imagery finger decoding; transfers across recordings through shared labels without paired trials. | Could differ by task-independent adaptation and cross-task EEG-only transfer rather than label-specific finger-class geometry. | Any broad claim that fMRI helps EEG-only fast decoding or that paired trials are unnecessary is precluded. No gain beyond matched controls or only task-specific effects limits the incremental claim.
| **Band2Net (arXiv 2026)** | Non-simultaneous same-subject/condition EEG-fMRI trains an EEG-only session-condition decoder with frequency-specific transported fMRI targets. It includes condition-matched and unrestricted teacher shuffles, a random teacher, and distillation/descriptor controls. | Contrasts state-matched asynchronous privileged targets with within-recording aligned targets across independent downstream tasks and matched EEG-only/proxy arms. | It already rules out “first asynchronous fMRI teacher,” “first structured fMRI target,” and “first correspondence control.” If its matched shuffle/optimization results answer the exact incremental question, stop.
| **When Is Simultaneous Recording Necessary? (2021)** | Prior methodological rationale: simultaneity can matter for spontaneous/trial-varying correspondence; stable condition-level effects may be studied in separate sessions. | Quantifies downstream learning value of temporal correspondence under modern matched training controls. | The rationale itself is not novel. The claim is weak if temporal shifts only change target difficulty or if cross-dataset task differences confound correspondence.
| **UniEFS (ICML 2026)** | EEG-to-fMRI synthesis with a pretrained fMRI decoder and temporal whole-brain reconstruction. | Different direction and endpoint: fMRI training supervision for later EEG-only task utility. | Do not claim general EEG-fMRI learning or cross-modal synthesis novelty.
| **Proposed study** | Not yet run. | A narrowly controlled estimate of incremental downstream value attributable to within-recording temporal correspondence, with task-independent transfer and matched EEG-only / EEG-proxy / state-matched fMRI teachers. | No reproducible gain over strongest controls; gain explained by static/state-level or label-specific signal; absent independent task validation; unequal supervision/optimization; or prior work directly resolving this contrast.

## Distinctions that must survive in the paper

- **Simultaneous acquisition** reduces session/state mismatch; **precise temporal correspondence** additionally binds EEG windows to fMRI targets in the same run. Neither alone proves neural specificity.
- **Task-specific supervision** (e.g., class geometry for finger labels) differs from a task-independent adaptation objective. Shared-label transfer is not the same as no paired supervision.
- **Downstream transfer** must be evaluated with EEG alone on participant-disjoint independent tasks; EEG-to-BOLD reconstruction is not that endpoint.
- **Negative transfer / retention:** none of these comparisons supports a novelty claim for a new retention module. First measure whether useful gains coexist with native EEG task degradation; ordinary controls remain required.
- **Budget matching:** report participant groups, exposures, optimizer steps, teacher data, label count, and selection use. A shuffled teacher that also destroys condition labels is not a clean correspondence-only control.

## Claim status

**High-risk but still testable gap; not established as novel.** The cited papers establish broad fMRI-assisted EEG learning, both simultaneous and separately acquired supervision, structured teacher targets, and correspondence shuffles. The reviewed papers do not on their face establish the exact matched, task-independent, independent-EEG-only downstream estimand above. A full methods-level audit is still necessary. If that audit finds a direct precedent, recommend **STOP** or **REDIRECT** rather than changing architecture.


## S1 evidence update (Dec 14, 2026)

| Claim | S1 observation | Decision |
|---|---|---|
| Frozen pretrained EEG features add practically useful held-out BOLD prediction beyond strong conventional features. | Adding pretrained CBraMod to band power plus log-covariance reduced participant-macro MSE by 0.75%; 7/12 participant wins; bootstrap 95% interval for the mean paired MSE difference crossed zero. Band power alone also outperformed the prespecified band+covariance comparator. | Prespecified practical screen failed. This does not establish whether fMRI privileged supervision benefits downstream EEG-only tasks. |
| The incremental pretrained-feature effect depends on within-run timing correspondence. | Both conventional and augmented models performed worse after ±30-TR evaluation shifts. The aligned augmented model beat each shifted condition on all 12 participants, but timing sensitivity was not unique to pretrained features. | Evidence for timing-sensitive predictability in this cohort, not neural specificity or a pretrained-specific effect. |
| S1 justifies the proposed downstream-transfer stage. | S1 is a BOLD prediction diagnostic and found no practically meaningful increment over the chosen feature fusion. No EEG-only downstream task was run. | PAUSE before S2; seek scientific review rather than infer transfer value. |

Aggregate source: `S1_RESULTS_SUMMARY.json`; technical evidence and limitations: `S1_RQ1_REPORT.md`.
