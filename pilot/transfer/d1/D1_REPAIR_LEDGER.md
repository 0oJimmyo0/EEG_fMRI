# D1 Repair Ledger

Every entry records an observed technical failure/ambiguity, the root cause,
repair and verification. No technical failure was interpreted as a scientific
negative result. No retired T1/GCPRA method was modified.

| ID | Failure observed | Root cause | Repair | Verification |
|---|---|---|---|---|
| R1 | Classical D1 run failed `ImportError` on generic `config` | D1 file named `config.py` shadowed `pilot/icme/config.py` via shared worktree path inserts | Renamed D1 config module to `d1_config.py`; imports fixed | Classical B0/B1/B2 completed and matched T1 native endpoints |
| R2 | Token extraction job `15401351` failed `ModuleNotFoundError: models.cbramod` | UnEBOLT working tree's `models/` package shadowed CBraMod's `models/` on `sys.path` | `common._ensure_paths` prioritized CBraMod and stopped putting UnEBOLT on global path; U1 loads official UnEBOLT files via isolated import in `u1.py` | Token job `15401353` completed all three models (pretrained, random12345, random23456), hash/shape checks passed; U1 CPU/gpu fidelity passed |
| R3 | `run_neural.py` selection path mismatch (`arm_dir` vs `PRIVATE/results/neural/arm`) | Outer stage looked in wrong directory for inner-selection output | Unified `selection_path(arm, out)` and per-fold selection file layout; added regression test | `test_d1.py` per-fold selection test passed; selection covers every outer fold |
| R4 | Inner and outer LR schedule horizons differed | Outer refit used truncated epoch horizon while inner used recipe horizon | Fixed schedule horizon to recipe epoch horizon for C1–C4 and U1; outer refit truncates epochs only | `test_d1.py` schedule-horizon test passed; curves directly comparable |
| R5 | U1 fidelity `unebolt_optimizer_groups` failed on `mask_encoding` | Official CBraMod/LaBraM `mask_encoding` is deliberately `requires_grad=False` (buffer-like parameter) | Gate now explicitly permits only the documented official non-trainable mask/tensor and verifies all other trainable params are in optimizer groups | U1 CPU fidelity passed (427 trainable tensors, 28 groups; frozen only `mss_module.index`; mask_encoding allowed) |
| R6 | Pretrained/random CBraMod native-token scales differed ~60× | Official pretrained `proj_out` weights vs random init produce different token std (~0.08 vs ~5.55); `mask_encoding=0` is fixed | Investigated; not a cache bug. No non-official normalization added; documented limitation; shared candidate grid includes lower-LR CB-R2 for both | Token caches distinct/shape/finite checks; token-scale check recorded |
| R7 | Slurm GPU request errors (`gpu:1`, L40S) / root path ambiguity | ACCRE batch_gpu uses explicit GRES names; L40S disallowed by account QOS; `SLURM_SUBMIT_DIR` differs from worktree | Wait: requests use `batch_gpu --gres=gpu:nvidia_rtx_a6000:1` and account `neurogroup_acc`; scripts derive ROOT from `SLURM_SUBMIT_DIR` and WT from ROOT | Jobs 15401353 (tokens), 15401365 (fidelity) submitted/ran on A6000; queue limit documented (max 2 A6000) |
| R8 | Earlier U1 protocol wording described a frozen backbone | Misstatement while drafting; official `initialize_encoder` loads backbone but does not freeze it; full model is trained | Corrected `D1_FROZEN_PROTOCOL.md` U1 row to full official UnEBOLT model initialized from LaBraM checkpoint with all released trainable parameters | Protocol read-back + U1 fidelity trainable mask/optimizer group checks |
| R9 | Fidelity CPU partial skipped GPU-only checks | CPU-only invocation cannot load CUDA models / run GPU subset parity | Full GPU fidelity job `15401365` submitted after CPU partial gate; CPU partials retained as supplemental evidence | GPU fidelity log recorded in `D1_FIDELITY_REPORT.md` |
| R10 | GPU fidelity `cbra:cbramod_checks_exception RuntimeError('indices should be either on cpu or on the same device as the indexed tensor (cpu)')` during `real_subset_short_training` | `neural.train_model` indexed CPU `fit_rows` with `batch_positions.to(device)` (CUDA); CPU tensor cannot be indexed by a CUDA tensor | Index `fit_rows` with `batch_positions.cpu()`, then move selected rows to `device` | Repaired GPU job `15401374` passed all data and cbra-cuda checks, including C1/C2/C3/C4 real-subset updates |
| R11 | U1 GPU fidelity failed `AssertionError` at official `cosine_scheduler` length assert | Fidelity passed a truncated `epochs=2` recipe while `warmup_epochs=5` produced 35 warmup iterations > 14 total iterations | Keep full official schedule horizon (20 epochs) and run a 5-epoch/35-step subset check; expected optimizer updates 5*7=35 | Fixed `fidelity.py`; GPU fidelity job `15401380` submitted for extended gate |
| R12 | Replay per-seed comparison would fail for neural-vs-classical or neural-vs-neural pairs | Loop indexed `replayed[reference][seed]` while classical references are keyed `None`, and neural references have per-seed entries | Separate reference selection in per-seed loop: classical uses aggregate summary, neural uses matching seed record | `py_compile` plus classical replay passed; neural replay will be replayed after execution |

## Open technical limitations (documented, not silently repaired)

- U1 official working copy retains D0 guard/release-mode patches; D1 wrapper
  uses official model/loss/engine/optimizer modules and raw release targets.
- Historical UnEBOLT used 567-frame scans; D1 uses frozen 501-frame support
  for all arms (documented protocol deviation).
- CBraMod token standardization is absent by design; scale asymmetry between
  pretrained and random initializations is a confound of frozen comparisons
  and is reported as such.
| R13 | Public D1 test/fidelity placeholders used real-looking scan pseudonyms | Public-safe file audit found `sub01-scan01`/`sub02-scan01` as synthetic placeholders | Renamed placeholders to synthetic keys matching the scan-key parser (`sub90-scan01`/`sub91-scan01`); first rename exposed a synthetic-key format failure caught by unit tests, then fixed; 9 tests and py_compile rerun; readiness receipt hashes refreshed | Passed |
