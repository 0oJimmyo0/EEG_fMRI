# ACM MM resource budget (planning only)

Hardware provisionally available: two RTX A6000 GPUs with 48 GB each, plus Slurm/cluster infrastructure. Availability is not continuous. Planning envelopes below do not permanently cap publication-quality scope or authorize jobs.

| Future phase | Provisional aggregate A6000 GPU hours | Purpose/limit |
|---|---:|---|
| MM-0/MM-1 literature and recovery | 0 | Source and documentation work. |
| MM-2 native compatibility | 10 | Bounded one-run/one-person input and embedding smoke after approval. |
| MM-3 data pipeline | CPU primarily | Any GPU use must be separately budgeted within approved cap. |
| MM-4 baseline reproduction | 35 | Frozen representations/lightweight alignment; no foundation pretraining. |
| MM-5 diagnosis | 25 | One controlled diagnostic series, not broad sweep. |
| MM-6 method | 50 | Adapter/predictive-view pilots only after G3. |
| MM-7 final experiments | 80 | Claim-directed experiments only after G4/G5 gates. |
| Contingency | 40 | Reserved; use requires resource review. |
| **Total ceiling** | **240** | Planning envelope only, not allocation or authorization. |

Prefer frozen pretrained encoders, cached embeddings with full provenance, CPU linear/geometry baselines, and single-GPU jobs. Avoid full foundation pretraining, large generative/video diffusion replication, large joint multimodal pretraining, and combinatorial searches. Storage cannot be credibly estimated until exact approved source manifests, sample counts, embedding dimensions/layers and precision are known; do not infer subset sizes from repository card totals.

## Publication-quality expansion rule

Begin with one technically qualified dataset, one independent EEG/fMRI foundation pair, frozen representations, strong conventional baselines and lightweight learning. This is an iteration strategy, not a permanent limit on the final paper. After each verified milestone, assess whether more participants, datasets, acquisition conditions, backbones, calibration draws, unpaired data or functional tasks are needed for a named claim or likely reviewer concern. Estimate cost, explain the evidence gained, and seek bounded additional authorization where appropriate. Do not reject scientifically necessary evidence solely because it exceeds this provisional envelope. Keep smoke tests distinct from publication-grade evidence and do not claim generalization beyond independent samples actually tested. All data and compute expansion still requires stage-specific authorization.

Before publication, verify contribution differentiation, multimedia relevance, strong matched comparators, necessary ablations, paired-supervision efficiency, appropriate independent generalization, participant-level analysis, reproducibility and overlap policies.

**Current MM-2A.2 consumption:** 129,120,194 bytes transferred from the exact approved NATVIEW allowlist; 17 files stored outside Git, with no archive expansion; 0 checkpoints, 0 dependency installs, 0 GPU-hours and 0 Slurm jobs. The downloaded recording was CPU-inspected. No model experiment occurred.

**MM-2G actual consumption (2026-12-14):** 52,998,337-byte SwiFT checkpoint plus 1,268,736-byte MONAI 1.2.0 wheel and 42,232-byte einops 0.6.1 wheel; total new payload 54,309,305 bytes. No signal, atlas, mask or reference asset was newly transferred. The private stage workspace measured 279,333,758 bytes. CPU preprocessing used 218 aggregate allocated job seconds. Slurm reports 95 seconds for the failed strict-load attempt and 55 seconds for the completed job (150 elapsed allocated seconds, 0.0417 GPU-hours). The fresh conservative cap receipt accounts 0.25 GPU-hours for the completed job’s 15-minute limit plus 95 seconds for the prior attempt, totaling 0.2764/0.5 GPU-hours. Measured model-body time in the successful run was 2.708 seconds. The actual use is under the task's 500,000,000-byte transfer, 5,000,000,000-byte working-storage and 0.5 GPU-hour caps. These are stage totals, not future allocations or final-paper budget limits. Batch two remains unqualified at the frozen numerical tolerance.


### MM-3A approved stage cap (2026-12-14)

This is a separate authorized stage envelope, not a general future allocation: <=2,000,000,000 total transfer bytes; <=5,000,000,000 additional working-storage bytes; <=0.5 aggregate A6000 GPU-hours; <=8 CPU cores, <=4 aggregate elapsed CPU-job hours and <=32 allocated CPU-core-hours. Count failed and canceled allocations. The exact five-person manifest has 85 objects/636,217,505 bytes, but the first transfer is only the 51 development-role objects/382,041,187 bytes. The 34 reserved-role objects/254,176,318 bytes stay unacquired pending a frozen protocol and progression gate. No checkpoints or additional datasets.

### MM-3A actual consumption (2026-12-15)

The approved 51-object development allowlist transferred 382,041,187 bytes; no reserved objects, new checkpoint, or additional dataset were acquired. Measured working storage was approximately 1.92 GB, below the 5 GB cap. Aggregate A6000 Slurm allocation was 58 seconds (0.0161 GPU-hours), including four failed/guard-stopped attempts and one duplicate-output collision; the successful batch-one extraction used 31 seconds, with 686,583,808 B peak allocated and 1,063,258,624 B peak reserved memory. Allocated CPU use was 1,376 core-seconds (0.382 core-hours), with 422 elapsed job-seconds (0.117 hours), including failures and independent verification. A duplicate job stopped at the output-exists guard and did not alter data/cache. No resource cap was exceeded. These figures are actual pilot consumption, not a final-paper ceiling; evidence-driven expansion still requires claim-specific justification and new stage authorization.
