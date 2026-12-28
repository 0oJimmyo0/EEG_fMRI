# PB-R1B-R Source Matrix

- **Frozen protocol/code pins:** `acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_FROZEN.json`; production `pbr1br_common.py`, `pbr1br_solver.py`, `pbr1br_worker.py`, `pbr1br_aggregate.py`, `pbr1br_task1_audit.py` pinned at freeze commit.
- **Reused verified inputs:** PB-R1A/PB-R1B protocols, splits, 85 manifests, PB-R1A preprocessing/teacher maps, verified PB-R1A/PB-R1B supervised references and old iteration-limited diagonal cells; all reused cells parity-checked from stored maps/predictions (62 cells / 60 unique fits per rotation).
- **Historical preservation:** all PB-R1B public outputs hashed in protocol and verified byte-identical; PB-R1A/B historical files untouched.
- **Information guards:** unpaired-pool-only preprocessing; teacher maps only from 5 labeled video-only participants; student fits receive only standardized selected IMU rows and teacher soft targets; anchor labels never used in soft fitting; matched supervised IMU references privileged and separated; eval labels only after predictions; no target-label tuning.
- **Private storage:** rotation JSON/predictions/models, logs, failed attempts and private participant means only under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1br`. Public files are public-safe aggregate results/code/report/receipts only.
