# A2-M MUStARD Benchmark Qualification — M0 Provenance and Acquisition Report

**Date:** 2026-12-20  
**Branch / Base HEAD:** `codex/acmmm-audit` / `ae771b4f8f48213ba91904127bd4f80a761dcf24`  
**Public Receipt:** `acmmm/paper_a/receipts/A2M_PROVENANCE_RECEIPT.json` SHA-256 `6a5084aa513caf41c4d655429a18783cbc3bf0031211262156bc2dd214b05ace`  
**Scope Preflight / Acquisition Plan:** private `receipts/a2m_scope_preflight_v1.json` SHA `ffd87adb83b5c65de71cc9eb8c21389e0fd2334cc197fb38f4f71c07bd7587d1`; `receipts/a2m_acquisition_plan_v1.json` SHA `4fcbf06984ea2a195d21d7aea786b27019b6af1168dfb8bb42c73e9deae4486a`  
**Status:** **`A2M_PROVENANCE_AUDIT_COMPLETED_WITH_DOCUMENTED_LIMITATIONS`** — acquisition/license/checksum/allowlist gates pass for the acquired official assets; underlying MultiBench feature-extractor lineage and official metadata episode provenance limitations are preserved explicitly. **No fitting/scoring/confirmation access/GPU/packages/backbone training/raw television footage.**

## 1. Official Revisions, Licenses, and Use Basis

| Official reference | Pinned commit | License file (SHA-256) | License status / basis |
|---|---|---|---|
| `soujanyaporia/MUStARD` | `b34b5134beeec42a36cdac79330637de9cc9894e` | `LICENSE` `10e7bcb5d78f416ea866620581ec09f779094f4eaa08331c15b91a3b781439b7` | MIT License (MLUG 2019) verified; official data/features acquisition basis; HF dataset cardData `license: mit`, snapshot `c1f7c88cf6caa9beb67a5b8550436e20a911bace`; no raw footage acquired. |
| `pliang279/MultiBench` | `49f9be224f342de005b7f001281f33df4301eb22` | `LICENSE` `cb232c55f33ab8b9e789df8627c7adb637f62b0825349970e620e62986cdb833` | MIT License (Paul Liang 2021) verified; official processed MUStARD `sarcasm.pkl` hosted in official README Google Drive folder (`1JFcX-NF97zu9ZOZGALGU9kp8dwkP7aJ7`), file ID `1EMBUmUL5B0PTncGx3L-sBElGOmjFBR_h`; source/distribution basis preserved, no public license claimed for EMAP. |
| `pliang279/PID` | `a4d9eef88a389da8ac75bd6376c76404988332d0` | `LICENSE` `f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da` | MIT License (Paul Liang 2023) verified; static source/notebook/results audit only, no execution. |
| `kkontras/SynIB` | `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` | `LICENSE` `ba0e9cae79facc8854909e98760950df88962163fc94a517ff47446028c83e34` | MIT License (Konstantinos Kontras and SynIB authors 2026) verified; static adapted-reference audit only, no execution. |
| `jmhessel/EMAP_EMNLP2020` | `b14bed3dbb4b2bba417fa4974f113506e596483c` | none (`LICENSE` absent; `emap.py` `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`, `README.md` `e2553723062ac0c3e5ff64e5bb2dacd66d54f29183ddae2686c3c8fc3862f0a6`) | Research release with no GitHub license file; preserved A1-Q/A2-P reference-only provenance; not executed/redistributed in A2-M and **no public software license claimed**. |

Remote metadata snapshots were fetched and pinned at `acquisition/remote_metadata_snapshot_v1.json` SHA `8594e903775e4f6bdae1e658e4b2bc932f8766c5fa8dcc8e174f78e1732ae4cf` (GitHub MUStARD repo/commit metadata, HF dataset metadata/tree, MultiBench Google Drive `sarcasm.pkl` provider name/id/size/modified metadata).

## 2. Acquisition Allowlist and Transfer/Storage Accounting

**Acquired (official feature/metadata assets only):**

- `refs/MUStARD/` official repository snapshot at pinned commit `b34b5134...`: apparent bytes **`176,014,532`** (including `.git`; source scripts, `LICENSE`, README, `data/sarcasm_data.json`, `data/split_indices.p`, official `data/audio_features.p`, `data/glove_full_dict.p`, `data/bert-input.txt`, visual extraction scripts). No raw videos/frames acquired.
- `raw_features/mustard_multibench_sarcasm.pkl`: official MultiBench processed MUStARD/sarcasm artifact from provider file ID `1EMBUmUL5B0PTncGx3L-sBElGOmjFBR_h`; provider size **`207,565,218`** bytes; local size exact match; SHA-256 **`dc92424f98f1ac4adca3ec50291f442b08efbad0d741307ed06c50eec74c95d5`**.
- **Total official acquired apparent bytes:** **`383,579,750`** <= **`500,000,000`** feature-transfer cap (`116,420,250` bytes headroom). **Stage apparent storage at resource accounting:** `384,168,659 B` (~366.4 MiB) < `2 GiB` cap.

**Explicitly NOT acquired (allowlist/prohibitions):** `mmsd_raw_data.zip` (`1,403,183,019` bytes, prohibited raw television footage); HF `BERT_text_features.zip` (`565,821,676` bytes); HF `features/utterances_final/resnet_pool5.hdf5` (`730,215,544` bytes); HF `features/context_final/resnet_pool5.hdf5` (`1,928,098,936` bytes); `sarcasm_raw_text.pkl` (auxiliary language-only file not required for primary V/A/T qualification); any other dataset/recording/benchmark, checkpoint/pretrained weights, package installation, raw video frames, or confirmation payload. Script audits find zero prohibited file names and zero video/audio media extensions in the stage namespace. No new packages, GPU-hours (`0.0`), backbone training, real-data fitting/scoring, or confirmation modeling access occurred.

## 3. Official Processed Cache Schema and Verified Identities

Restricted unpickler schema check (numpy/builtins only; no fitting/scoring): three official splits with row counts `train 414`, `valid 138`, `test 138` (total `690`); each row modality shapes `(N, 50, D)` with `D` vision `371`, audio `81`, text `300`, dtype `float64`, all finite; labels list length `N`, raw values `{-1,+1}`; IDs list length `N`. The cache IDs exactly match all `690` official `data/sarcasm_data.json` keys and labels agree on all `690` rows (see M1 leakage report/private manifest for details). Row order differs from metadata order and requires explicit ID-based joining (recorded in M1 receipt; no implicit positional assumptions allowed).

## 4. Documented Provenance Limitations and Blockers

1. **MultiBench processed feature-extractor lineage undocumented:** pinned MultiBench repository documents MOSI raw extraction (`FACET_4.2`/`COVAREP`/GloVe) and BERT alternatives, but does not document the exact extractor lineage of the `371-D` vision / `81-D` audio / `300-D` text arrays in the released `sarcasm.pkl`. They are **not interchangeable** with the official MUStARD repository's own pre-extracted raw feature spaces: librosa audio features (`283-D` per frame, variable length), BERT-base 4-layer mean CLS (`768-D`, external `BERT_text_features.zip` 565,821,676 B), and ResNet-152 pool5 visual features (`2048-D`, external HDF5s 730,215,544 + 1,928,098,936 B). Any future use must label this as released-cache reproduction with explicit feature-lineage caveat, not exact raw-feature reproduction.
2. **Official MUStARD HF pre-extracted features exceed A2-M transfer cap:** each required official pre-extracted feature object is individually > remaining 500 MB cap and together exceed 2 GiB storage; raw videos are prohibited. They were **not** acquired; official repo audio/Glove/metadata snapshot alone was acquired.
3. **Official metadata lacks episode/source-video provenance:** `data/sarcasm_data.json` has only `utterance, speaker, context, context_speakers, sarcasm, show`; no episode/source-video identifier exists. This triggers the fail-closed role-isolation stop before scoring documented in the M1 leakage report.
4. **No public license claim for EMAP:** EMAP has no license file and remains reference-only; A2-M does not execute or redistribute EMAP code.

## 5. Historical Preservation

A2-L final receipt `A2L_FINAL_VERIFICATION_RECEIPT.json` SHA-256 `fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677` and L2/L3/resource receipts remain unchanged; final classification **`NOT_QUALIFIED`**, Gate I **`GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`**, Gate D **`gate_d_scientifically_established=false`** preserved. A1-E1C and A2-P final receipts unchanged. No LSMI refit; no P4 confirmation/P5 acquisition/additional benchmarks/TIL-2/A2-ME initiated.
