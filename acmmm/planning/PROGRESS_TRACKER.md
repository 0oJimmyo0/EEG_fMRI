# ACM MM 2027 progress tracker

Updated 2026-12-13. GPU allocation for the current stage: 0 hours.

| Stage | Objective / dependencies | Authorized scope | Status | Completed deliverables | Source revision / verification | Open issues / next authorized action | Resource use |
|---|---|---|---|---|---|---|---|
| MM-1.0 | Recover prior work, establish repository/skills and persistent handoff | Read-only recovery and isolated planning docs | VERIFIED (recovery scope) | Recovery ledger; skill report; handoff; decision log; plan/tracker | Worktree `codex/acmmm-mm11` at `1b7f4653ca6fad117757b3a4f809affd3dfac753`; three local skill files and lock entries inspected | No prior MM-1.1 commit; local docs remain uncommitted. Review public-safe change set before any commit. | No data; 0 GPUh; no jobs |
| MM-1.1 | Initial dataset qualification | Historical record only | PARTIAL (preserved) | Original MM-1.1 report, registries, selection decision and verification report retained | Claims derived from prior source audit; NeuroSync-driven cohort ranking superseded by MM-1.1R | Do not overwrite historical rationale; verify an individual claim only if needed for later decision. | As reported in recovered notes: no participant data/checkpoints, no compute |
| MM-1.1R | Replace mandatory parent and qualify direction/datasets | Public source, paper, metadata and documentation review only | PARTIAL | BrainFLORA, CineSync, Brain-OF/UBM audits; revised portfolio; direction comparison; reproducibility matrix; proposal; verification report | Audited source revisions are recorded in source registry; fresh web check confirmed BrainFLORA current entry point/args and CineBrain/Brain-OF source paths | Paper-to-current-code and exact checkpoint/split mapping; data licenses/manifests; native fMRI inference pathway; no retrieval run yet | No data/checkpoint downloads; 0 GPUh; no preprocessing/inference/training/Slurm |
| MM-1.2 | Literature novelty matrix | Requires MM-1.1R review | NOT STARTED | None | None | Do not start in this task. | 0 |
| MM-1.3 | Native foundation-model input contracts | Requires selected direction | NOT STARTED | None | None | Specify EEG/fMRI native tensors, preprocessing, context, output and checkpoint lineage. | 0 |
| MM-1.4–1.5 | Freeze question and experiment protocol | Requires MM-1.2 and MM-1.3 | NOT STARTED | None | None | Requires team decision and separate stage authorization. | 0 |
| MM-2.x | Data/environment pipeline | Requires approved MM-1.5 | NOT STARTED | None | None | No acquisition or processing currently authorized. | 0 |
| MM-3.x | Baseline reproduction | Requires G0 and approved experiment | NOT STARTED | Proposal only in `FIRST_REPRODUCTION_PROPOSAL.md` | No reproduction executed | Await approval; preserve BrainFLORA paper/code boundary. | 0 |
| MM-4.x–7.x | Diagnosis through publication | Requires earlier gates | NOT STARTED | Roadmap only | No implementation/results | Stop until explicit future approvals. | 0 |

Status definitions: NOT STARTED, IN PROGRESS, PARTIAL, BLOCKED, VERIFIED, FROZEN, SUPERSEDED. `VERIFIED` here applies only to the bounded recovery deliverable, not experimental feasibility or scientific claims.
