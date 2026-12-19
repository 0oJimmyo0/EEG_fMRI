# A1-E0 Acquisition Report — Bounded CREMA-D-Irony `alpha_1.0` Development Payload

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Status:** **ACQUIRED AND IDENTITY-VERIFIED within the exact E0b allowlist and cap.** Only the three authorized development parquet files were acquired; test parquet, all other alpha configs, all other datasets, Hateful Memes, confirmation payloads, and all checkpoints were excluded. No legal agreement or clickwrap was accepted by the agent.

## 1. Authorization and License Basis

- **Provider:** Hugging Face dataset `kkontras/crema-d-irony` (`https://huggingface.co/datasets/kkontras/crema-d-irony`), pinned provider revision `1d4499518665cca57f93483d33f288614e040fdd` (live revision rechecked at preflight and matched exactly).
- **Provider license tags:** `license:odbl`; README mentions ODbL v1.0 (Open Database License), public non-gated dataset. CREMA-D adaptation attribution/share-alike obligations remain with downstream use.
- **Researcher authorization basis:** the researcher-authored E0b task prompt authorizes acquisition only of the three `alpha_1.0` development parquet files subject to the license basis. No separate legal agreement was accepted on the researcher's behalf (`no_legal_agreement_accepted_by_agent=true`).
- **Destination:** `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0/crema_d_irony_alpha_1.0` (external persistent project storage outside Git worktrees; destination was empty at preflight).

## 2. Preflight and Exact Allowlist

Private preflight receipt `acmmm-data/paper_a-a1e0/receipts/e0b_acquisition_preflight_v1.json` SHA-256 `dd33c05d175c54babe5224ac596aa8772053dc6544bcbc5873b8080c21ec8324` bound current worktree `codex/acmmm-audit`, clean HEAD `7d40dd40c051d6340877fceed8a8f54533bffa8d`, contract SHA `0f5cb044...bf2cf`, manifest SHA `a6e15bb0...10bff7`, exact allowlist, excluded paths, budget, destination, and quota check. A draft preflight `v0` was preserved before the verified `v1` receipt.

| Path | Provider LFS SHA-256 (verified on download) | Bytes |
|---|---|---:|
| `alpha_1.0/train-00000-of-00002.parquet` | `bceadde2685db85ae7207c0ce2b8dda3633ead1a866001630f4a2487e986e332` | 360,843,140 |
| `alpha_1.0/train-00001-of-00002.parquet` | `325e605a6967b1d7a1557d73a944875b9fdf9dcd57d866ecc7026a8c4d8bc53e` | 360,528,608 |
| `alpha_1.0/validation-00000-of-00001.parquet` | `ee698b35aabc65647fb8d98201435b03e8cd41a0fd901e235e1a9d5a30a41c0f` | 162,546,448 |
| **Total acquired** | | **883,918,196** |

- **Payload cap:** `883,918,196 B`; downloaded/total acquired exactly `883,918,196 B` (at cap, no overshoot).
- **Explicit exclusions verified absent from destination:** `alpha_1.0/test-00000-of-00001.parquet` (present in provider tree, explicitly not downloaded), all `alpha_0.1/`, `alpha_0.5/`, `alpha_0/`, `alpha_2.0/`; Hateful Memes bytes `0`; confirmation payload bytes `0`; checkpoint bytes `0`.
- Post-download identity check verified exact byte sizes and SHA-256 of all three files; destination contains exactly the three files.
- Quota preflight: `accre_storage` returned success (log `e0b_accre_storage_preflight__v0002.log`, SHA-256 `40dc2ffaf1b51e65100377df4926c0fa75aa9b2dc5fea8576c2a80f3f6438556`); PANFS filesystem reported `1.9P` available at `df` preflight.

## 3. Execution and Resource Accounting

- Formal acquisition run log `e0b_acquisition_formal_run__v0001.log`; elapsed download/verification `11.37 s` (downloads: 3.18 s, 3.74 s, 1.86 s). No download failure occurred; probe/install/wheel failures elsewhere in E0 are preserved under `logs_v1/`.
- Public receipt: `acmmm/paper_a/receipts/A1E0_ACQUISITION_RECEIPT.json` SHA-256 `aab91181cb3f4eb8c97e7c18bc537654b00b4df316d521752385c7cc2d28e321` (status `ACQUIRED_AND_IDENTITY_VERIFIED`; includes preflight/private acquisition receipt hashes `dd33c05d...` and `4f7fd0d9...`).
- **Cumulative E0 storage (measured after all E0 runs):** external `paper_a-a1e0` root apparent `1,639,973,545 B` (`~1.527 GiB`), below the `20 GiB` working-storage ceiling; components: payload `883,918,196 B`, isolated environments `470,443,690 B`, downloaded wheels `263,027,005 B` (`263.0 MB < 500 MB` dependency-transfer ceiling), private/derived/receipt/log artifacts `<25 MB`. Zero GPU-hours; zero checkpoint bytes.

## 4. Consequence for E0c/E1

The acquired three-file subset corresponds exactly to official SynIB fold-1 train+validation (`4,043` train rows + `878` validation rows) as audited in `A1E0_DONOR_GRAPH_AUDIT.md`. Test parquet remains unacquired; no confirmation payload exists locally. Any further acquisition (test parquet, other alpha configs, other datasets, checkpoints) requires separate explicit researcher approval and fresh private scope/resource receipts.
