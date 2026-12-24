# ICME-R13B Resource Ledger

| Resource | Limit | Actual Used | Status |
|---|---|---|---|
| CPU core-hours | `<= 180.0` | `~2.04` core-h (Slurm job `15500247`: `01:59:42` = `1.995` core-h + preflight/verifier `~0.04` core-h) | **PASS** (`1.1%` of cap) |
| Max concurrent workers | `<= 8` | `8` (`ProcessPoolExecutor(max_workers=8)`) | **PASS** |
| Peak RAM | `<= 48 GB` | `~0.60 GB` (`MaxRSS = 601,452 K`) | **PASS** (`1.3%` of cap) |
| GPU usage | `0` | `0` (CPU only, existing R13A frozen feature caches) | **PASS** |
| Incremental private storage | `<= 25 GB` | `3,158,547 B` (`~3.16 MB`) | **PASS** (`0.01%` of cap) |
| New participant/checkpoint downloads | `0` | `0` | **PASS** |
