# P7-A0 — Minimal Acquisition Plan (Proposal Only; No Download Authorized)

Status: **planning only, 2026-12-19. No payload object was transferred or opened in P7-A0; all payload acquisition remains unauthorized.** This plan defines the smallest public-safe, per-object allowlist a future separately authorized P7-A1 payload gate would need for the only metadata-qualified reduced-budget candidate, **ds003768 v1.0.13**. Do not acquire full snapshots, derivatives/sourcedata directories or unrelated tasks.

## 1. Primary candidate allowlist: ds003768 v1.0.13 rest subset

Pinned identity: OpenNeuro ds003768 v1.0.13, snapshot commit `a3b1ccbc491ab764618bda8611311eb710ebbe38`, DOI `10.18112/openneuro.ds003768.v1.0.13`, CC0. Exact object paths must be enumerated from a fresh public manifest and checksummed before transfer; patterns below are aggregate descriptors only.

| Component | Objects | Bytes (decimal) | Purpose / inclusion rationale |
|---|---:|---:|---|
| Rest BOLD NIfTI (66 rest runs = 33 participants ×2) | 66 | 4,233,126,886 | Required BOLD targets after pinned fMRI preprocessing |
| Rest BOLD BIDS JSON (66) | 66 | 155,182 | TR 2.1 s/slice timing/geometry metadata |
| Rest raw BrainVision `.eeg` (66) | 66 | 13,686,489,600 | Raw EEG signal needed for 19-channel preprocessing |
| Rest `.vhdr` headers (66) | 66 | 434,688 | Channel names/5000 Hz sampling/amplifier metadata |
| Rest `.vmrk` markers (66) | 66 | 1,452,941 | R128 volume trigger positions; timing audit |
| Root dataset metadata (`README`, `CHANGES`, `dataset_description.json`, `.bidsignore`, `.gitattributes`, root EEG sidecars) | 7 | 6,136 | License/citation/sidecars; tiny |
| T1w NIfTI (33) | 33 | 355,518,383 | Structural registration for fMRI preprocessing |
| T1w BIDS JSON (33) | 33 | 60,002 | Structural metadata |
| Fieldmap NIfTI from `sourcedata/fMRI_field_map` (33) | 33 | 14,795,616 | Optional susceptibility/distortion correction support if protocol requires; small and bounded |
| **Total minimal rest allowlist** | **436** | **18,292,039,434** | ~17.04 GiB (~18.29 GB decimal); covers all 33 nominal participants ×2 rest runs to retain attrition headroom |

**Explicitly excluded from this allowlist:**
- `sourcedata/fMRI_processed_file_1/` — 242 files, **217,104,455,395 B**, out of scope; do not acquire.
- Eye-tracker `sourcedata/EyeTracker_data/` — 26 text files, **3,170,874,552 B**; not needed for EEG–BOLD replication.
- Sleep-stage TSVs (`sourcedata/*-sleep-stage.tsv`) and all 189 sleep EEG/BOLD runs — sleep state is not resting-state and max 429 trigger frames <480; not needed.
- Fieldmap JSONs if not needed; current allowance includes only 33 NIfTI fieldmaps (tiny). No raw fMRI processed derivatives or unrelated stimuli.

**Why acquire all 33 participants rather than only 20:** 33 nominal participants provide 13 attrition slots above the ≥20 eligible requirement (10 training-core + ≥10 untouched evaluation). Selecting a smaller subset before payload QC would risk dropping below 20 after artifact/bad-channel/edge exclusions and would reduce pre-outcome eligibility headroom. No outcome-based selection is allowed.

**Transfer verification requirements (future stage):** fresh scoped audit receipt binding pinned snapshot commit, exact 436-path allowlist, per-object sizes/checksums, byte budget `18,292,039,434 B` plus small metadata/atlas reserve (proposed transfer cap ≤20,000,000,000 B decimal; peak storage ≤30,000,000,000 B decimal, planning only), no credentials/private manifests/participant identifiers in public artifacts, and post-transfer checksum reconciliation. No download occurred in P7-A0.

## 2. Conditional backup envelope: ds007216 v1.2.0 (not recommended now)

If the researcher later explicitly accepts a fragmented/quasi-rest extension and resolves marker anomalies, a P7-A1 payload gate would need a much larger envelope: ExperienceSampling raw subset across 47 sessions/140 ES runs includes 140 BOLD NIfTI (53,239,203,960 B) + 140 EEG `.eeg` (33,322,665,600 B) + sidecars/events ≈ **87.90 GB decimal** raw ES+root+anat/fmap; optional ES derivatives (`Bergen`/`Bergen_CWreg` `.set/.fdt`) add **8,461,511,434 B**, total ~96.36 GB decimal. It also carries 24 participants (only 4 attrition slots), 199 AppleDouble junk objects to filter, 45/47 session reports, and unresolved trigger anomalies. It is retained only as conditional information; not a proposed transfer now.

## 3. Non-recommended / restricted candidates (no allowlist proposed)

- **Gallego-Rudolf Mendeley**: metadata insufficient (generic channel names, trigger sidecar absent, raw `.fdt` only 15/20); full dataset 9.26 GB is not justified for a payload gate until provider/author clarification.
- **NIMH ME-REST Figshare**: 13.99 GB / 262 files, but <20 unique participants → ineligible; no acquisition.
- **7T Zenodo**: 77.70 GB / 8 participants, noncommercial CC BY-NC-SA, preprocessed-only → ineligible; no acquisition.
- **NATVIEW**: prior frozen-infeasible/protected; no rerun/acquisition.
- **ds006040**: restricted exposure/sealed participants/P4-S0 NO-GO; no acquisition or reopening.
- **ds002739/ds002725/ds002158**: task-only/no rest EEG; no acquisition for resting-state protocol.

## 4. Security/privacy/cleanup boundaries for any future transfer

- Acquire only into a fresh owner-only private run directory outside Git; never commit raw signals, participant identifiers, individual predictions, private manifests/hashes, credentials, private storage paths or checkpoints.
- Public receipts should bind public object allowlist hashes/counts and aggregate outcomes only; keep participant-level manifests private.
- No shared environment changes, no write to `.work/env/*`, no modification of ACM MM worktrees, no deletion of historical artifacts.
- P7-A0 performed zero payload transfer; its private metadata scratch remains outside Git and is accounted under resource caps.
