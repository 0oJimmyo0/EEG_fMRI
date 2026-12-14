Lmod has detected the following error: Unable to load module because of error
when evaluating modulefile:
     /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua:
[string "add_property( "lmod", "sticky")..."]:35: attempt to call a nil value
(global 'check_vm')
     Please check the modulefile and especially if there is a line number
specified in the above message 
While processing the following module(s):
    Module fullname   Module Filename
    ---------------   ---------------
    StdEnvACCRE/2023  /panfs/accrepfs.vampire/accre/software/custom/StdEnvACCRE/2023.lua
# Publication overlap matrix

Reviewed sources: latest local ACM MM worktree (`codex/acmmm-mm11`, `98645cc`), public-safe ACM MM positioning/scope/claim documents, this ICML project plan, and local ICASSP/TMLR public README scopes. ACM MM content is still planning-stage in the inspected documents; no completed result or primary figure was identified for reuse.

| Dimension | ICML: Learning from fMRI Without Losing EEG | ACM MM latest worktree | ICASSP prior work | TMLR prior work |
|---|---|---|---|---|
| Research question | Whether synchronized fMRI used only during training improves independent EEG-only downstream utility and whether slow/fast task effects differ. | Cross-modal representation geometry, temporal observability, predictive temporal views, retrieval/functional transfer. | Dataset-dependent effect of cross-depth aggregation and soft-routed experts in EEG foundation-model fine-tuning. | Backbone-informed, capacity-controlled adaptation after EEG pretraining. |
| Central hypothesis | Paired, time-aligned BOLD may provide additional supervision beyond EEG-only or sham alternatives, but may trade slow-state and transient EEG utility. | Geometry and temporal-view structure may support cross-modal matching/transfer. | Adapter/architecture choices interact with EEG dataset. | Backbone-informed adaptation may improve EEG tasks under capacity control. |
| Training method | No method approved. Proposed matched adaptation arms are experimental controls, not an innovation. | Proposed latent alignment / view search; exact method remains pending. | Cross-depth aggregation and soft-routed experts. | Native-axis attention adapter versus parameter-matched tokenwise MLP and no-adapter control. |
| Data | NeuroBOLT paired train cohort; candidate independent EEG task datasets; NATVIEW conditional. | CineBrain/NATVIEW candidate paired cohorts; exact eligibility pending. | FACED, ISRUC, SEED-V, PhysioNet-MI. | FACED, ISRUC, TUEV and secondary EEG benchmarks. |
| Primary endpoint | Participant-disjoint downstream EEG task performance after training-only fMRI supervision. | Retrieval / functional transfer / cross-modal geometry. | EEG classification performance across datasets. | EEG classification performance under adaptation baselines. |
| Results / figures | None yet; S0 only. | No primary completed result in inspected planning docs. | Existing publication results are separate and will not be reused. | Existing publication results are separate and will not be reused. |
| Claimed novelty boundary | Possible controlled empirical result on incremental aligned fMRI supervision. No claim to LUPI, distillation, alignment, adapter or feature retention novelty. | Cross-modal geometry and temporal-view objective. | Dataset-dependent EEG adaptation. | Capacity-controlled EEG adaptation. |
| Shared elements | EEG foundation models, paired EEG/fMRI data and potential common public datasets. | Same modalities and possibly data/backbones. | Same EEG backbone family and ISRUC domain. | Same EEG backbone family and ISRUC domain. |
| Separation risk | Material if the work collapses to “multimodal teacher improves EEG” or recycles adapter/benchmark results. | Low-to-moderate at question/endpoint level; nonzero data/backbone overlap. | Moderate at task and encoder level; contribution factor differs. | Moderate at task and encoder level; contribution factor differs. |

## Publication boundary rules

1. Keep ICML's estimand as downstream EEG-only utility; do not turn it into retrieval, latent alignment, semantic decoding or EEG-to-BOLD prediction.
2. Do not reuse primary figures, tables, statistical claims or outcome-tuned data splits from ACM MM, ICASSP or TMLR.
3. Shared public data or pretrained backbones require citation and separate role manifests; shared data are not evidence of an independent replication.
4. Re-audit the boundary against the latest ACM MM worktree before any submission, since its current proposal may change.
5. The direct fMRI-teacher EEG-student MICCAI literature is a separate novelty threat; non-overlap with ACM MM does not establish ICML novelty.
