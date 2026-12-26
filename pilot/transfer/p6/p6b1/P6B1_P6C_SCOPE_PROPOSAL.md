# P6-B1 — Proposed P6-C Scope (NOT EXECUTED, NOT AUTHORIZED)

Status: **proposal only; P6-C is NOT authorized and was not executed.** P6-B1 closeout stops after full P6-B1. This proposal requires separate researcher review and explicit authorization plus fresh technical qualification/pre-access/readiness receipts before any execution.

## Rationale from P6-B1 closeout (context only; not execution authorization)

Full P6-B1 amended A1 primary Arm A analyses labeled all five non-reference representations `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`, with F1/F2 showing negative interactions at B1440/B720 and low-to-moderate boundary saturation, Arm H and PCA64/128 preserving the patterns, and Arm C supporting F1/F2 strongly. Those primary contrasts bundle architecture/pretraining/pooling/readout effects and cannot attribute the F1/F2 interactions to pretraining. Architecture-matched random controls for F1 CBraMod and F2 LaBraM are therefore the bounded next scientific question proposed here. M1 UBM showed readout-complexity sensitivity under Arm C and high alpha-boundary saturation, and M2 Brain-OF had absolute NMSE >1 with high boundary saturation; no M1/M2 random-control pretraining claim is proposed. F3/F4 remain blocked, so no four-architecture random-control claim is possible.

## Proposed scope

- **Question:** Under the same frozen discovery-cohort design and bundled pipeline contracts, do architecture-matched fully random downstream encoders reproduce or deviate from the qualified pretrained F1 CBraMod and F2 LaBraM representation-family allocation interactions? This is restricted to F1/F2 architecture-matched controls; no pretraining-specific claim is proposed for M1 UBM or M2 Brain-OF, and no four-architecture random-control claim is possible while F3 EEGPT and F4 REVE remain blocked.
- **Cohort/splits:** unchanged 12-participant/15-training-scan NeuroBOLT discovery cohort and unchanged 432 allocations/100 inner partitions; development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolated.
- **Predictors:** architecture-matched fully random downstream encoders for F1 CBraMod and F2 LaBraM using prespecified seeds `[11,23,47,89,137]` (10 random encoders total); all seeds reported, no seed selection.
- **Readout/scope:** primary ordered 19ch Arm A extended 13-point grid and Arm C fixed effective df rho=0.01 at primary budgets B1440/B720, N3/N9, 12 draws × 4 folds; same frozen preprocessing, support frames, participant-disjoint nested splits, train-only transformations and evaluator-only common-reference denominator contracts; any exploratory extended variants require separate predeclaration and cannot replace primary.
- **Aggregation/uncertainty:** participant-level aggregation first; for each participant average over the five seeds; report per-seed values/range/SD/leave-one-seed-out descriptively; seeds are not biological replicates and never yield inflated n=60 significance or FWER claims; assumption-conditional diagnostics only if prespecified.
- **Decision/reporting:** compare pretrained-vs-random at participant level descriptively with all seeds/negative results retained; no claim of pretraining advantage assumed; no post-hoc tuning/rescue; preserve F3/F4, UBM/Brain-OF, preprocessing, licensing, exposure and external-validation limitations.
- **Proposed resource envelope (for separate authorization only):** 3,840 outer fit configurations / 5,760 inner partitions / 78,720 Ridge solves-or-equivalent; 300,600,000 B random feature cache + 1,846,886,400 B predictions + 1,693,409,280 B refined fit artifacts = refined raw 3,840,895,680 B; proposed storage cap 10,000,000,000 B, proposed CPU 12 core-h / A6000 GPU 4 h / max 1 concurrent GPU / zero downloads or new checkpoints — all proposed only, requiring fresh verification and explicit separate authorization; no automatic launch.

## Required gates before any future execution

1. Separate explicit researcher authorization/amended protocol if any scope differs from frozen P6-B0-A P6-C proposal.
2. Fresh technical qualification/source-checkpoint/environment/random-seed contracts and pre-access freeze binding all code/config/role guards/private evidence and cumulative resource caps.
3. Complete target-free extraction/independent validation of random-encoder features for all 15 authorized training-role scans; no development/exposed-test/ACM MM access.
4. Representative pre-scaling verification and full independent replay before scientific interpretation; stop after P6-C; P6-D/P7 remain separately unauthorized.

