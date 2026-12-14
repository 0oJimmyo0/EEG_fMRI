# ACM MM resource budget (planning only)

Hardware provisionally available: two RTX A6000 GPUs with 48 GB each, plus Slurm/cluster infrastructure. Availability is not continuous. No MM-0/MM-1 GPU allocation is authorized or used.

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

**Current consumption:** zero signal/checkpoint bytes, zero dependency installs, zero GPU-hours and zero Slurm jobs in MM-0/MM-1. Read-only Git metadata and public paper/source pages only.
