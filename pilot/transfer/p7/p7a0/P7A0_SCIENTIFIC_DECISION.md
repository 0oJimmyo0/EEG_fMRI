# P7-A0 — Scientific Decision

Status: **metadata-only scientific feasibility decision, 2026-12-19. COMPLETE for P7-A0 only. No payload acquisition, preprocessing, feature extraction, model execution, Ridge fitting/scoring, BOLD target decoding, GPU job or Slurm job occurred; no later stage is authorized.** STOP after verified P7-A0 closeout.

## 1. Decision summary

1. **Exact historical B1440/N3 independent resting-state external replication is metadata-infeasible across all audited independent cohorts with nominal ≥20 participants.** Under the frozen no-concatenation rule, 480 contiguous target frames per participant per B1440/N3 arm (1008 s at historical TR 2.1 s) are not available in any qualifying resting-state candidate:
   - ds003768 rest max **286** R128 triggers (283–286 valid after 16-s history; sleep max 429 but non-rest and still <480);
   - ds007216 max **398** valid frames per participant and only probe-fragmented/quasi-rest ExperienceSampling (plus active GradCPT task);
   - Gallego-Rudolf **300** volumes/run and metadata insufficient;
   - NATVIEW prior ~286 nominal / ~163 longest continuous valid frames and frozen eligibility failure;
   - ds006040 **190** volumes plus exposure/sealed restriction;
   - NIMH ME-REST **700** volumes fits frame arithmetic but has only ~11 unique rest participants (provider list 10), far below ≥20/10+10 role design;
   - 7T **458** volumes at TR 1.05 s and **136** at TR 3.52 s, only 8 participants, preprocessed-only, noncommercial license;
   - task-only ds002739/ds002725/ds002158 do not satisfy resting-state simultaneous EEG-fMRI.
2. **ds003768 v1.0.13 is the sole candidate qualified for a future payload gate**, and only within an explicit **reduced-budget** scope: **B720** (N3=240 vs N9=80; N6=120 sensitivity) and **B360** supporting bridge (N3=120 vs N9=40; N6=60) at historical TR 2.1 s, with all 33 nominal participants providing 13 attrition slots above ≥20 eligible. Exact B1440/N3 remains impossible; N6/N9 B1440 arms fit arithmetically (240/160 frames) but cannot restore the missing N3=480 arm and must not be silently substituted.
3. **ds007216** is **conditional** (`CONDITIONAL_METADATA_QUALIFICATION`) only as a fragmented/quasi-rest ExperienceSampling extension if a future protocol explicitly accepts intermittent thought probes and resolves trigger/report anomalies; it is not primary and also fails exact B1440/N3.
4. **Gallego-Rudolf 2023** is **`INSUFFICIENT_METADATA`** (generic channel labels, no trigger sidecar, raw `.fdt` 15/20, zero attrition tolerance, license conflict) despite arithmetically feasible reduced-budget volume counts.
5. **NIMH ME-REST, 7T Zenodo, NATVIEW, ds002739, ds002725, ds002158** are **`INFEASIBLE_UNDER_PROPOSED_PROTOCOL`** for distinct hard reasons recorded in the matrix. **ds006040** remains **`RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION`**; P4-S0 NO-GO, NATVIEW frozen eligibility, NeuroBOLT development CLOSED/former locked-test EXPOSED, and ACM MM isolation are preserved.

## 2. Required status assignment

| Status | Datasets |
|---|---|
| `METADATA_QUALIFIED_FOR_PAYLOAD_GATE` | **ds003768** (reduced-budget B720/B360 + N6/N9 sensitivity only; exact B1440/N3 infeasible) |
| `CONDITIONAL_METADATA_QUALIFICATION` | **ds007216** (fragmented ES quasi-rest extension only, pending anomaly resolution) |
| `INSUFFICIENT_METADATA` | **Gallego-Rudolf/Mendeley crhybxpdy6 v2** |
| `INFEASIBLE_UNDER_PROPOSED_PROTOCOL` | **NIMH ME-REST**, **7T Zenodo 15781280**, **NATVIEW** (prior frozen status preserved), **ds002739**, **ds002725**, **ds002158**, screened ds002336/ds002338/ds006033 |
| `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION` | **ds006040**; restricted reference partitions NeuroBOLT development/former locked test |

## 3. Scientific interpretation and guardrails

- **Do not silently weaken the estimand.** Reduced-budget B720/B360 and N6 sensitivity are different estimands from exact B1440/N3. Any future protocol using ds003768 must explicitly label the changed budget/participant allocation and require a new pre-outcome protocol freeze and separate authorization. A B360 bridge retains the P4-B0 fixed-complexity attenuation/effective-df caveat and cannot replace B1440 confirmation.
- **Metadata qualification is not payload or scientific eligibility.** ds003768 still requires a separately authorized P7-A1 payload/timing gate to verify actual channel names/units/finite signals, 286 R128↔NIfTI volume parity, dummy/edge/boundary attrition, artifact-correction pipeline behavior, DiFuMo-64 target extractability and at least 20 eligible participants with ≥240 valid frames. If attrition drops below required support, stop/review rather than shrink or concatenate.
- **No participant selection or dataset selection by outcomes.** Roles must be metadata-only/deterministic before outcomes; no cohort pooling as independent replication without justified cohort-level analysis; no individual payload/outcome inspection in P7-A0.
- **No absence-of-exposure proof.** ds003768 retains `NO_DOCUMENTED_ACM_MM_EXPOSURE` with external eligibility unverified. Future authorization must verify exposure/roles separately.
- **Model/pretraining conclusions remain bounded.** Qualified P6-A1 inventory unchanged (C1/C2/F1/F2/M1 Track A/M2); F3/F4 blocked/excluded. CBraMod/LaBraM/Brain-OF `NO_DOCUMENTED_OVERLAP` (with explicit NATVIEW/NKI study-site caution for Brain-OF); UBM remains `UNKNOWN_INSUFFICIENT_DISCLOSURE`.
- **Task-conditioned or fragmented extensions remain separate.** ds002739, ds002725, ds007216 ES and any other non-rest/task/fragmented data cannot be presented as pure resting-state replication.

## 4. Recommended next action

1. **Accept P7-A0 and STOP.** No P7-A1/P7-B/P6-B0/B1/C/D or other stage is authorized by this report.
2. If the researcher requires exact B1440/N3 replication, **do not acquire ds003768 or any substitute cohort under the current contract**; instead seek a new ≥20-participant continuous resting-state simultaneous EEG-fMRI cohort/authorized collaboration with ≥480 contiguous volumes at acceptable TR, exact 19-channel names, documented triggers/dummy policy and untested independence.
3. If the researcher accepts a prospectively declared **reduced-budget external transport** protocol, consider a separate explicit authorization for the proposed **P7-A1 ds003768 payload/timing gate** (minimal rest allowlist 436 objects / 18,292,039,434 B; P7A0_NEXT_STAGE_PROPOSAL.md), followed—only if that gate passes and only under a newly frozen scientific protocol—by a later replication stage. Do not start automatically.

## 5. Final stop statement

P7-A0 is complete at metadata/source-only level with all required public-safe deliverables, independent verifier and receipt. Stop after verified closeout; do not begin P7-A1 or any scientific execution.
