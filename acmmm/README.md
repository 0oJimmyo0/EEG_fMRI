# ACM MM 2027 planning workspace

This isolated research track covers MM-1.0 recovery, historical MM-1.1 preservation, MM-1.1R benchmark replacement and the MM-1.1F BrainFLORA reproduction preflight. It contains planning/source audits only; no ACM MM experiment or architecture is authorized.

## Current status

- MM-1.0/F0: PASS. Recovery and persistent handoff are preserved in local commit `559201cea08b5d3ee702a57b6a096a22ee384770`; not pushed.
- MM-1.1: original dataset qualification preserved as PARTIAL.
- MM-1.1R: PARTIAL. NeuroSync-Bench is related work only. BrainFLORA is a provisional semantic-retrieval parent; CineBrain is a conditional simultaneous-data candidate.
- MM-1.1F/F1: PARTIAL. BrainFLORA code, version, metric, split, exact public asset metadata, environment and foundation-model compatibility contracts are documented. No data/checkpoint payloads were downloaded; no evaluator was run.

## Start here

1. [Handoff](planning/HANDOFF.md)
2. [Progress tracker](planning/PROGRESS_TRACKER.md)
3. [Master plan](planning/MASTER_RESEARCH_PLAN.md)
4. [Decision log](planning/DECISION_LOG.md)
5. [Recovery ledger](planning/RECOVERY_LEDGER.md)
6. [MM-1.1R qualification](planning/MM_1_1R_BENCHMARK_REPLACEMENT.md)
7. [First reproduction proposal](planning/FIRST_REPRODUCTION_PROPOSAL.md)
8. [BrainFLORA version contract](planning/BRAINFLORA_VERSION_CONTRACT.md)
9. [Metric contract](planning/BRAINFLORA_METRIC_CONTRACT.md)
10. [Acquisition manifest](planning/BRAINFLORA_ACQUISITION_MANIFEST.md)

Audit reports are under `audits/`. Dataset/model/source matrices and paper-specific source audits are under `planning/`. Historical MM-1.1 rationale is retained in its original documents and marked superseded where appropriate.

The ICME five-participant test lock remains in force. F2a/F2b are proposals requiring explicit approval. This documentation does not authorize participant-signal or checkpoint downloads, environment installation, preprocessing, inference, training, GPU/Slurm jobs, locked evaluation, or changes to ICME artifacts.
