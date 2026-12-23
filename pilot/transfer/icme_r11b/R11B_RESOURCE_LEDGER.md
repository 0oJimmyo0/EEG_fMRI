# ICME-R11B Resource Ledger (private/public-safe aggregate)

**Limits:** additional payload ≤25 GB; incremental private storage ≤60 GB; CPU ≤100 core-hours; ≤8 workers; RAM ≤48 GB; GPU 0.

## Final status (ICME-R11B complete, no additional dataset qualified)
- **Additional payload:** ~0.82 GB conservative (public metadata/header inspections ~0.02–0.09 GB + task-local MNE 1.13.2 wheel/install ~0.008 GB download/0.082 GB install + selective ds002725 pilot payload **714,095,428 B** = 2 pilots ×8 verified files). No ds002725 cohort payload and no ds002338 signal payload acquired. Well below 25 GB.
- **Incremental private storage:** **1,660,503,185 B** (~1.66 GB) measured under private R11B root (metadata, payloads, EEG/spatial caches, receipts/attempts); below 60 GB.
- **CPU:** ~0.5 core-hours conservative (Task1/2 metadata parsing <0.05 h; synthetic qualification <0.02 h; EEG pilot A+B ~0.05 CPU-h measured user time plus wall; spatial pilot A ~276 s wall/~0.08 CPU-h; verification/replay <0.02 h); below 100 core-hours.
- **Workers:** metadata fetch up to 6 network threads; EEG/spatial/verifier stages ≤2 CPU workers while R11 concurrently ran its independent 8 workers; no R11 worktree/jobs/cache modified.
- **RAM:** max observed <4 GB (spatial BOLD 930×64×64×37 float32 + caches), below 48 GB.
- **GPU:** 0.
- **Failed attempts preserved:** Task1 verifier substring mismatch (corrected); Task3 frozen V1 alignment envelope failed on pilot A (preserved public failure + Amendment V2); spatial reporting variable overwrite repaired with record; no gate threshold or methodology was relaxed after failures. No pilot replacement was performed.
- **Public artifacts:** aggregate/alias/source identifiers only; no participant identifiers, raw signals, private paths, caches or credentials committed. Raw payload/caches remain in private R11B root outside Git.
- **Stop:** NO ADDITIONAL DATASET QUALIFIED under frozen primary contract; explicit STOP after ICME-R11B; no R12 execution.
