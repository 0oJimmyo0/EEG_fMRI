# A5-1C0 — GQA Role Manifests Freeze & Official Train Image Acquisition

- **Status:** `A5_1C0_MANIFESTS_FROZEN` / `A5_1C0_VERIFY_PASS`
- **Date:** 2027-01-01
- **Branch:** `codex/acmmm-audit` (starting HEAD `59e9919c3f72ade5e5d6ed36348fe9af5271a752`)
- **Pre-acquisition freeze commit:** `e7138ad85077514d4be6a621eef78f207779258c` ([A5_1C0_FROZEN_PROTOCOL.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1C0_FROZEN_PROTOCOL.json)).
- **Scope:** CPU-only (`batch/neurogroup`). Zero GPU, training, feature extraction, predictions, or val/test/testdev/challenge extraction. Historical A5-1B preserved unchanged.

## 1. Frozen Role Manifests & A5-1B Verification Addendum ([A5_1C0_ROLE_SUMMARY.csv](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/A5_1C0_ROLE_SUMMARY.csv))

- **3-way disjoint image partition (`72,140` balanced train images, `retention` seed `42`):**
  - `design_fit_probe_union`: **`1,841`** images (union of all fit + `UI/UC/WP` probe images across `d0/d1/d2`).
  - `retention_10pct`: **`7,030`** images, **`91,307`** questions.
  - `bg_pool`: **`63,269`** images:
    - **`bg_NATURAL`**: **`821,073`** questions.
    - **`bg_CONTROLLED`**: **`701,211`** questions (excluded: `eval_composition = 7,689`, `withheld_base_pred = 9,749`, `unresolved_rel_op = 102,424`; `236` eval compositions and `1` withheld base predicate `holding` excluded).
- **Computed overlaps:** `design_vs_bg = 0`, `design_vs_retention = 0`, `retention_vs_bg = 0` (`private_manifests_sha256 = bbb120b38a926b47b66fce658dedc760a6696b4e3a7f843a823ff731ceeb0ecf`).
- **A5-1B verification addendum (`a5_1b_addendum_verified = True`):** Independently verified all `K2/K4/K8` rotations, prefixes, quotas, polarity, wording, grounding, and probe membership (both endpoints) from raw metadata.
  - **Probe predicate distributions (factual disclosure):** `UC` (`128` pairs/draw) is `100%` `on|s`; `WP` (`128` pairs/draw) is `100%` `holding`; `UI` bank spans all 4 fit predicates (`d0: in|s=32, of|s=20, on|s=32, wearing|o=32`).

## 2. Official Image Acquisition & Selective Verification ([A5_1C0_VERIFY_RECEIPT.json](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit/acmmm/paper_a/receipts/A5_1C0_VERIFY_RECEIPT.json))

- **Official source:** `https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip` (CC BY 4.0, resumable `curl -C -`, `Accept-Ranges: bytes`).
- **Archive integrity:** **`21,817,965,542` bytes** (`100.0%` exact `Content-Length`), **`SHA-256 = 02ce5c49c793accd5305356de9c39a50f80a7aaac193b0203de30dbbc65bde62`**.
- **Selective extraction & full PIL decode (`a5_1c0_extract_and_verify.py`, SLURM `15604774`, `00:27:06`, empty stderr):**
  - **`72,140 / 72,140`** authorized balanced train images extracted (CRC verified via `zipfile.read`), decoded via `Image.open(...).load()`, and indexed (`private_image_index_sha256 = 235f59a124a06fdd62c15023144b8ec4859e34a55f7a9fb2f55e4ef963ba9e94`).
  - **`missing = 0`**, **`corrupt = 0`**, **`exact_byte_cross_role_dups = 0`** (`1` within-role exact-byte duplicate pair noted).
  - Zero val/test/testdev/challenge image members opened or decoded.
- **Single-entrypoint `validate_bundle` mutations:** **`7 / 7` exact intended rejections** (`MANIFEST_HASH_MISMATCH`, `ROLE_OVERLAP`, `MISSING_IMAGE`, `CORRUPT_IMAGE`, `CONTROLLED_EXCLUSION_VIOLATION`, `UNAUTHORIZED_EXTRACTION`, `ARCHIVE_SIZE_MISMATCH`).

## 3. Resources & Operational Notes

- **Compute:** `56.55s` manifests/addendum (`15603061`) + `1,623.99s` extract/verify (`15604774`) = **`<2.0 / 50.0` CPU-core-h**, zero GPU.
- **Storage:** `20.3 GiB` archive + `72,140` extracted train JPEGs (**`~41–55 GiB` << `130 GiB`** budget; `32G` observed at `20k/72.1k`).
- **Operational note:** Initial `curl` paused at `15,486,607,360` bytes (`70.98%`) due to a server restart; resumed cleanly via `curl -C -` to exact byte length `21,817,965,542`.
- **Discrepancies / Blockers:** None.

**STOP after A5-1C0.**
