# PB-B0 Audit Specification (Frozen Before Closeout)

- **Stage:** PB-B0 — Direction A archival closeout and Direction B procedural-transfer feasibility
- **Repo / branch:** `0oJimmyo0/EEG_FMRI` (`codex/acmmm-robust-fusion`)
- **Base HEAD:** `f4605c2f45bc2ba674d1a1f644ccf153cbe0a1a3`
- **Scope:**
  1. Archive Direction A (preserve all PB-R1A–R2D-R2 outputs, failed receipts, and 3 unresolved 3m projection gaps; fix R2D-R2 manifest digest verification using exact binary `_rows_digest` without production imports; inventory established findings, prior-art dependencies, limitations, and reusable infrastructure; mark vanilla barycentric method as `PAUSED`).
  2. Audit Direction B (procedural structure transfer from independently collected visual demonstrations to IMU-only operation recognition, task-progress estimation, and next-operation prediction with scarce synchronized anchors and zero target training labels) using pinned official OpenPack, MM-Fit, and WEAR documentation/metadata.
  3. Inventory reusable R1/R2 and historical components, storage/compute estimates, unresolved dependencies, and minimum viable pilot (MVP) design.
- **Hard constraints:**
  - No model implementation, experiments, outcome scoring, dataset acquisition, installs, external applications, or research redesign.
  - No further Direction A projection refinement or scoring.
  - CPU `<= 3` core-hours, GPU `0`, public `<= 3 MB`, private `<= 512 MiB`, no sealed data or `sbj_0`.
  - Official public documentation inspection permitted; all claims tied to pinned commits/SHAs or explicitly flagged `UNVERIFIED`.
- **STOP after PB-B0.**
