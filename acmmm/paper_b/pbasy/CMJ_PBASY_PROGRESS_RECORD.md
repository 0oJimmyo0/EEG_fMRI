# PB-ASY0/PB-ASY1 Progress Record

- Protocol frozen before scoring: SHA `8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5`, commit `0374cdf`; base HEAD `746c447d09f8c399f467fab255603631665c5117`.
- Official references resolved: S5 `3c18fdb6b06414da35e77b94b9cd855f6a95ef17`; Mamba `e9594ce1c732d97440f0332fdc43170a2294dbfa`; MiniROAD `8307131c1304952d786116ed477c267320ad58f1`; WEAR `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`; source correspondence recorded.
- PB-ASY0 complete VERIFIED: chronological equivalence float64 max abs 1.34e-13, float32 4.08e-7, violations 0; edge cases passed; gradient parity max abs 4.16e-17 violations 0; corruption invariance 0; runtime correction speedup ~23–26x vs replay; independent no-production-import verifier VERIFIED (float64 1.34e-13, float32 2.21e-7, violations 0).
- PB-ASY1 prechecks PASSED 5/5 (arrival/correctable gradients ~1e-16, chunk truncation and transport semantics checked); A6000 profile job 15533380 completed 16s, conservative total 1.42 GPU-hours < 10h cap.
- PB-ASY1 training array 15533395 (20 tasks = 4 rotations x 5 seeds x 5 methods =100 checkpoints) running with max 2 concurrent A6000; resumable per checkpoint.
