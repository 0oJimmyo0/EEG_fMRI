# ICME-R10 Resource Ledger

Updated UTC 2026-12-23T00:16:19Z. Cumulative R10 caps preserved.

| Resource | Cap | Measured usage | Status |
|---|---|---|---|
| Additional participant payload | 0 B allowed | **0 B** (R9B caches reused read-only; no acquisition, no new checkpoints) | PASS |
| Incremental R10 private storage | ≤30 GB | **10,365,665,229 B** (10.366 GB decimal) | PASS |
| GPU (A6000) | ≤12 GPU-h, ≤2 concurrent | logged workload events **0.0513 GPU-h**; all smoke/synthetic/debug/verifier GPU job wall total conservative <0.30 GPU-h; max concurrency 2 | PASS |
| CPU | ≤150 core-h | conservative **2.720 CPU-h** (measured worker sum + wall×workers upper estimate) | PASS |
| RAM | ≤64 GB | max recorded RSS **2.183 GB**; 8-worker shard RSS observed well below cap | PASS |
| Concurrent CPU workers | ≤8 | max **8** | PASS |
| Failed/debug attempts | preserved/counted | **5** private records (`attempts/001–004`): verifier loading order, float32 centering, LaBraM autocast, debug pooling helper; no estimand/method change | PASS |
| Downloads/installs/shared env edits | 0 | **0** new installs/downloads/checkpoints; existing local pinned deps/checkpoints only | PASS |

- Main matrix: 140 shards / 15,120 records, wall 276.4 s, 8 workers; shift30: 140 shards / 5,040 records, wall 246.4 s; shift60: 140 shards / 5,040 records, wall 253.0 s; analysis 108.1 s; independent verifier 118.7 s (GPU feature replay).
- All 322 feature caches verified; independent feature reconstruction exact (0.0 max diff) for C1/C2 representatives and all 14 neural representations on sealed evaluation representative; 42 readout replay cases max prediction diff 3e-8.
- Versioned repair 005 corrected bootstrap percentile indexing only (`x[boot_idx].mean`); frozen originals preserved, point estimates/t/sign-flip/Holm/classifications unchanged; see `R10_REPAIR_RECORD.md`; old public commit 556e0c9… preserved.
- No new participant payload; prior roots read-only; pre-outcome freeze commit `168fb8edad33afd6e9383396147d912bba546a4d` remains ancestor of final HEAD.
