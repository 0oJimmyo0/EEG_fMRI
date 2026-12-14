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
# Claim-to-evidence and falsification matrix (S0 draft)

| Candidate claim | Required evidence | Falsifying / limiting outcome | S0 status |
|---|---|---|---|
| Aligned fMRI contains incremental training signal beyond cheap EEG summaries. | Participant-grouped held-out evaluation; nested preprocessing/readout selection; best bandpower/covariance baseline; static and timing-shift controls; complete-scan scoring. | No reliable macro-MSE gain over strongest cheap control, or shifts/static references perform similarly. | Not tested; S1 not authorized. |
| Aligned BOLD supervision improves EEG-only downstream performance. | Matched EEG exposure, architecture, updates, paired budget, downstream label budget; EEG-only, pseudo-BOLD, static, shifted and aligned targets; independent participant split. | Aligned arm fails to beat best matched controls, or effect does not repeat across participants/seeds. | Not tested; requires RQ2 stage. |
| The effect is specific to training-time temporal correspondence. | Aligned vs prespecified within-run shifted target and static run-target arms, same optimizer and data exposure. | Shifted/static arm matches aligned arm. | Not tested. |
| Benefits vary between slow-state and transient tasks. | Prespecified sleep and ERP task families with task-native time windows; independent grouped evaluation; no outcome-based cohort substitution. | No task interaction / effects do not replicate; or apparent difference is explained by input incompatibility or unequal label budget. | Hypothesis only; task cohorts not qualified. |
| A retention mechanism is needed. | Replicated RQ2 gain plus reproducible EEG-native degradation under aligned supervision; standard retention controls. | No degradation, or standard regularization/distillation resolves it equally. | Conditional RQ3; no method may start now. |
| A new retention method is superior. | Pre-registered objective and strongest matched standard controls; independently verified implementation; replicated task-level gains and bounded non-degradation. | No improvement over ordinary KD/fixed penalties/residual tuning, or only one task/seed benefits. | No method defined or tested; do not claim novelty. |
| ICML novelty is defensible. | Full prior-art audit including CMD-AD, EEG-to-fMRI FC teacher/student, MCSP, LUPI, downstream exact protocols and temporal/task retention prior art. | Existing work already reports the same aligned-vs-sham training comparison and EEG-only downstream endpoints; or available evidence cannot support a distinct claim. | High risk / unresolved. |
| Contribution is independent from ACM MM and prior EEG papers. | Final scope diff and figure/table provenance. | Same primary estimand, method or reused outcome-selected analysis. | S0 scope comparison indicates distinct questions, but ACM MM worktree is evolving and final audit is required. |

**Interpretation:** an RQ1 predictive signal does not prove RQ2 transfer; RQ2 transfer does not prove an fMRI-specific mechanism; neither demonstrates causal neural information recovery. Negative results remain publishable evidence only if the protocol and uncertainty support the stated scope.
