# EEG–fMRI Research Repository — Current Scope and Navigation

**Current ICME/ICML working title:** *More Subjects or More Samples?
Representation-Dependent Supervision Allocation for EEG-to-fMRI Prediction*.

**Primary question:** At a fixed total paired-supervision budget, how does
distributing supervision across more participants versus more observations per
participant change the relative predictive utility of conventional EEG
features and pretrained EEG foundation-model representations?

**Primary contribution:** representation-dependent supervision allocation;
participant diversity versus within-participant supervision; interaction with
downstream readout regularization and effective complexity; controlled
independent-cohort validation, if technically feasible. **Primary evaluation:**
common-reference normalized MSE and the prespecified representation-by-
allocation interaction. **Primary evidence:** P1–P3 and the P4-B0 B360 bridge.

> **Start here (in order):**
> 1. [CURRENT_STAGE.md](CURRENT_STAGE.md) — single authoritative stage and
>    authorization record; stop on any conflict.
> 2. [PROJECT_SCOPE.md](PROJECT_SCOPE.md) — working scope, contributions,
>    limitations, excluded directions.
> 3. [docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md) — strict
>    separation from the read-only ACM MM track.
> 4. [docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md) — classified
>    hypotheses/experiments/artifacts and verification links.
> 5. [docs/RESEARCH_HISTORY.md](docs/RESEARCH_HISTORY.md) — chronological
>    record including negative results, failed gates and repairs.
> 6. [docs/SCRIPT_REGISTRY.md](docs/SCRIPT_REGISTRY.md) and
>    [docs/LEGACY_INDEX.md](docs/LEGACY_INDEX.md) — script/config/test
>    dependency inventory and legacy disposition.
> 7. [AGENTS.md](AGENTS.md), [pilot/SELF_AUDIT_PROTOCOL.md](pilot/SELF_AUDIT_PROTOCOL.md),
>    [pilot/BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md) —
>    mandatory skills, source fidelity, audit gates and privacy rules.
> 8. [MEMORY.md](MEMORY.md) — concise current working memory;
>    [pilot/transfer/TRANSFER_PROGRESS.md](pilot/transfer/TRANSFER_PROGRESS.md)
>    — chronological project recovery log.

## Current stage

- **P1–P3 complete** (verified same-cohort discovery evidence); **P4-B0
  complete** (verified B360 bridge).
- **P4-B1 blocked** at eligibility gate; original
  `BLOCKED_ELIGIBILITY_GATE` preserved.
- **P4-R complete**; independent audit confirmed NATVIEW infeasible under
  tested gates (`INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`).
- **P4-S0 proposed, not authorized** for execution during R0.
- **No independent external validation result exists.**
- **No locked/development NeuroBOLT data access is authorized.**

R0 is documentation/indexing/instruction cleanup only. Do not execute P4-S0 or
any experiment automatically; await explicit reviewer authorization. See
[CURRENT_STAGE.md](CURRENT_STAGE.md).

## Accepted primary evidence (same-cohort discovery only)

| Evidence | Verified outcome | Public artifacts |
|---|---|---|
| **P1** paired-supervision allocation pilot | B=1440 `I=-0.024388`, 10/12 negative, 3/3 draws negative (pilot practical screen PASS); B=720 `I=-0.035036`, 10/12 negative, one draw positive; independent replay PASS | `pilot/transfer/p1/` (frozen protocol/config, results, receipts, verification, repair ledger) |
| **P2** selection-controlled robustness | P2-A audit PASS; P2-B matched selection PASS both budgets; P2-C B=720 PASS but primary B=1440 **FAIL** consistency (8/12 vs 9/12; `I=-0.01749`); selection-robust but sampling-sensitive | `pilot/transfer/p2/` |
| **P3** allocation/sampling/readout-complexity decomposition | 960 unique fit units/1,536 labels, postverify PASS 960/960; negative `I` in 32/32 cells (`-0.07283..-0.02664`), 9–12/12 negative participants, 128/128 cell-folds negative; effective-DF/fixed-complexity arms remain negative; absolute N=9 benefit positive both families at B1440 | `pilot/transfer/p3/` (+ reporting corrections in `pilot/transfer/p4/P4_P3_CLOSEOUT_AUDIT.md`) |
| **P4-B0** B360 bridge | 192/192 units, postverify PASS; arm A `I=-0.03875` (10/12 negative, screen pass); C-fixed `I=-0.00516` (8/12, screen fail); ranking reversal only selected-alpha; 36/192 upper-boundary alpha; fixed complexity absolute effective df 14.4@B1440→3.6@B360 | `pilot/transfer/p4/P4B_BRIDGE_*`, amendment/source/statistical docs |

Shared verified provenance/contracts (P0 correction-v2, F0.1/F0.2 LaBraM
replay, P0 role manifest, T1 core/data/archive, P3 config/sampling) are indexed
in [docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md). The P0 v1 mixed
pretrained/random dispatch result is invalidated historical evidence and must
not be reused.

## Limitations and technical stop

- Same-cohort discovery evidence is **not** independent confirmation; 12
  participants/15 scans, shared outer folds/draws/segments are not independent
  replicates.
- The **B360 fixed-complexity screen failed**; C-fixed `rho=0.01` changes
  absolute effective df across budgets, so the bridge is descriptive
  transport, **not** causal isolation of supervision budget.
- **Pretraining-specific causal advantage is not established.**
- **NATVIEW qualification failure is technical, not scientific
  falsification.** P4-B1 (original blocked) and P4-R: standard 10–20
  19-channel single-run participants 12/22, corrected strict timing 3/22,
  joint 1/22; contiguous 120-frame joint 0/22 vs required ≥20 eligible/≥10
  untouched evaluation. No external outcome exists.
- **No external validation result exists.** P4-S0 is a proposed, separately
  authorized alternative-cohort pre-outcome qualification protocol only.

## Excluded as primary ICME contributions

Platonic representation alignment, modality complementarity, cross-modal
dependence intervention, multimodal fusion architecture, and multimodal domain
generalization are **not** primary ICME contributions of this track. The
separate ACM MM track (`codex/acmmm-mm11`, read-only here) currently pursues
Transportable Interaction Learning (TIL) multimodal interaction/dependence
observability and transport; see
[docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md). Shared
datasets/utilities/foundation models do not imply identical contributions or
shared evaluation permission.

## Repository navigation and historical material

- `PROJECT_SCOPE.md`, `CURRENT_STAGE.md`, `docs/` — current authoritative
  scope/stage/boundary/history/evidence/script/legacy registry and R0 report.
- `pilot/transfer/p1,p2,p3,p4/` — active primary evidence and closed P4
  technical qualification artifacts; `pilot/transfer/t1/` shared core/data/
  archive contracts plus retired T1-E evidence; `pilot/transfer/d1/`,
  `d0_diagnosis/` historical/deferred.
- `pilot/{audit,cbramod,icme,neurobolt,p0,stage_c,stage_d,unebolt}/` — mixed
  P0/sealed-contract/historical scripts, configs, receipts and evidence; see
  `docs/SCRIPT_REGISTRY.md` and `docs/LEGACY_INDEX.md`. **Historical scripts
  and `.sbatch` launchers must not be launched without separate authorization.**
- `FAST_TRACK.md`, `PROJECT_PLAN.md`, `pilot/ICME_*`, `pilot/ICML_*`,
  `pilot/ACMMM_POSITIONING.md`, old pilot reports/plans are historical
  instructions/evidence; they do not authorize execution. Pre-R0 README text
  is preserved at [docs/history/README_PRE_R0.md](docs/history/README_PRE_R0.md).

## Data governance

No participant identifiers, raw neuroimaging/EEG data, individual-level
predictions, private manifests, credentials, local audit logs or private
storage locations may be committed. Use approved local storage and confirm
dataset-specific permissions/licenses before any future authorized processing.
Five NeuroBOLT locked-test participants/eight scans remain locked; ACM MM
sealed/reserved data remain outside this branch.
