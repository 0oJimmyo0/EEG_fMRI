# CMJ-0A Sealed-Access Verification Report

**Stage:** CMJ-0A Tasks 2–3 sealed-subject isolation verification  
**Rule:** the 21 subjects assigned to `sealed_final_test` must never be downloaded, opened, or processed in CMJ-0A. Only the 130 subjects in `source_train` (90), `validation` (20), and `dev_test` (20) are authorized, totaling 390 files (`.edf`, `_sleepscoring.edf`, `_sleepscoring.txt` per subject).

## 1. Frozen partition isolation basis

- Frozen manifest: `acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json` (`8,151 B`, SHA `d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07`; payload SHA `936543aa0c3e3d780c2cd7f1923d8ef5198ebf6f426970acc64ec2153a487b94`), committed/pushed at `791e68e151c9367b67c3aeccf1aad2732b055d36` **before any physiological acquisition**.
- Partition counts verified: `source_train=90`, `validation=20`, `dev_test=20`, `sealed_final_test=21`; union 151 unique canonical subject IDs, authorized/sealed intersection empty.
- Independent partition replay `replay_partition.py` (does not import split generation or guard modules) reproduced the exact 90/20/20/21 assignments and payload/file hashes: `HMC_PARTITION_REPLAY_RECEIPT.json`, `status=VERIFIED`, **17/17 checks**, failure_count 0.

## 2. Guard implementation and pre-acquisition tests

- `sealed_guard.py` (`SealedGuard`) validates the frozen manifest payload hash and partition counts; constructs only the 130-subject authorized set and 390-file allowlist; rejects any sealed subject, sealed path, unknown/case-variant subject, non-allowlisted file, absolute/path-traversal path, or tampered manifest with `SealedAccessError`/`ValueError`.
- Before acquisition, deterministic unit tests `test_sealed_guard.py` ran clean:
  - **Ran 6 tests in 0.036 s — OK / 6/6 pass.** Tests cover counts/partition uniqueness, every one of the 130 authorized subjects accepted with 3 allowlisted paths each, every one of the 21 sealed subjects rejected for direct subject and path requests, unknown/case-variant subjects rejected, path traversal/outside-directory/wrong suffix rejected, tampered manifest rejected.
  - Test receipt: private `.../paper-b/cmj0a/receipts/sealed_guard_unittest_v1.log`; no test failure/repair was needed.

## 3. Acquisition-time enforcement

- `acquire_hmc.py` loads the frozen manifest through `SealedGuard`, builds its 390-file allowlist solely from `guard.authorized_files()`, verifies every allowlisted path with `guard.assert_path_allowed()` before HEAD/download and destination writes, and asserts destination paths cannot escape the private raw root. It never iterates sealed subjects/paths and never requests the complete archive.
- Official HEAD/size check job `15456115` probed only the 390 allowlisted paths (390/390 content lengths, 0 errors; total `14,425,265,765 B`, within 20 GB caps) before body download.
- Acquisition job `15456125` downloaded and SHA-256-verified **390/390** allowlisted files (`14,425,265,765 B`); **0 failures**, **0 skipped**; no `.part`/`.hash_mismatch` files remain. Public manifest `HMC_ACQUISITION_AND_PROVENANCE_MANIFEST.json`: `sealed_subjects_accessed=0`, `sealed_files_accessed=0`, endpoint official PhysioNet/AWS S3 mirror, official `SHA256SUMS.txt` hash verified.
- Post-acquisition directory audit: raw private directory contains exactly **390 files** = exact 390-file allowlist (**0 missing, 0 extra, 0 partials**); no path contains any sealed subject ID; private root total apparent bytes `14,426,128,922 B` (<20 GB cap). No sealed subject recording, annotation, header, or content was accessed by acquisition/QA/format inspection; the single format-inspection sample (`SN052`) and annotation preflight samples were authorized nonsealed subjects.

## 4. Verification status

**Frozen-before-acquisition isolation and sealed-access guard: VERIFIED.** Sealed partition has zero downloads/opens/processing in CMJ-0A. Independent replay also confirms exact partition membership and absence of sealed files in the acquired raw tree (see `CMJ_0A_INDEPENDENT_VERIFICATION_REPORT.md`).
