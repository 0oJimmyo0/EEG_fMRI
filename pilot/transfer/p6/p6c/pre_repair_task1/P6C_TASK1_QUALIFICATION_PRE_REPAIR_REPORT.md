# P6-C — Task-1 Synthetic Qualification Report

Status: **PASS — synthetic-only architecture/initialization qualification.** Checks: 90; failures: 0. Config SHA-256 `8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8`.

- Ten encoders (F1 CBraMod × seeds [11,23,47,89,137]; F2 LaBraM × same five seeds) built from official pinned source; exact pretrained/random key/shape/dtype parity; only fixed `patch_embedding.mask_encoding` zero tensor equal for F1, zero learned tensors equal pretrained for all ten; zero checkpoint loads/load_state_dict calls during random construction; all state fingerprints distinct and same-seed deterministic.
- Synthetic CUDA-autocast forward parity, repeat determinism, batch consistency, channel-permutation sensitivity, finite pooled output and state immutability all PASS for all ten encoders; initialization/source audit: `P6C_INITIALIZATION_SOURCE_AUDIT.md`. Public receipt: `P6C_TASK1_QUALIFICATION_RECEIPT.json`.
- No real participant/scan data or targets accessed. Next required gate: independent Task-1 verification before pre-access freeze and real extraction.

