# F0.1 verification log

**Base:** latest synced `main` tree at `e1b7351ef2827f3a54fb6baa64826d166bcf2e76`. **Scope:** F0.1 audit plus the user-approved, bounded LaBraM GPU precision diagnostic; no training, P0 refit, test-participant access or development-target access.

| Check | Result |
|---|---|
| `PYTHONPATH=pilot/audit python -m unittest discover -s pilot/audit -p 'test_*.py' -v` | 25 tests passed in the resumed verification (receipt integrity/races, stale dependencies, command/config/evidence validation, private-root scanner boundaries, launcher ordering/authorization, README environment contract, 250-to-200 Hz event handling, exact project extractor invocation, CUDA autocast/FP16 storage and bounded single-A6000 launcher) |
| `python -m compileall -q pilot/audit pilot/neurobolt` | Passed |
| Scanner over current project, allowlisted pristine/patched trees and historical LaBraM fork | 386 Python files compiled; 50 shell/Slurm files passed `bash -n`; zero failures |
| Current-source inventory | 843 files; 12 NeuroBOLT working-copy files; 186 statically resolved Python imports; READMEs, requirements, patches and runtime dependencies included; private data/cache/run roots excluded |
| Official NeuroBOLT patch | `git apply --check` passed against pristine `b51b966516a9b0c0a87e6ee6a7b997101a443394`; working-copy `git diff --check` passed |
| NeuroBOLT launchers | Both `train.sbatch` and `train_scaling.sbatch` pass `bash -n`; launcher test rejects unauthorized modes/configurations |
| NeuroBOLT production checkpoint loader | CPU `get_models` plus production `initialize_finetune_weights`: PASS; checkpoint SHA-256 `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`; 219 tensors compared exactly with checkpoint values; 16 state groups fingerprinted |
| LaBraM official versus historical fork | Official revision `c431221e6cfd23dbfa9950e0180682fb322b0548`; fork revision `72023b7cad5e864442441855e3e3a1195d7e532c`. CPU FP32 and A6000 CUDA-autocast FP16, same checkpoint and preprocessing: current official/fork outputs exactly match (`max abs=0`, `RMSE=0`), with 221 matched tensors and equal fingerprints. Fork remains source-divergent |
| Historical context-cache replay | Exact `pilot.extract.embed_context` CUDA-autocast/FP16 path on the first 16 authorized calibration windows: cache mismatch `max abs=0.0302734`, `RMSE=0.00590273`, relative L2 `0.00251484`, outside predeclared `atol=rtol=1e-3`. Direct-model replay matched this. CPU FP32 replay had a numerical difference (`max abs=0.0742188`, `RMSE=0.0153105`), but is classified `INCOMPARABLE` because its precision differs from the cached CUDA-autocast/FP16 features. Historical cache provenance omits checkpoint and source hashes, so root cause remains unresolved; P0 outputs were not changed |
| Result-status semantics | Regression-tested that overall `PASS` requires source and cache parity; a CPU FP32/cache FP16 comparison is labeled `INCOMPARABLE`, while CUDA-autocast/FP16 cache replay can be `MISMATCH`; original private diagnostics are preserved and corrected classifications are public |
| Public evidence export | Five JSON summaries and the compressed full source inventory validate; no absolute cluster paths, participant/scan IDs, or credential patterns were found; inventory snapshot contains 843 source entries and audit status is PASS |
| GPU allocation | Two sequential single-A6000 diagnostic jobs, 80 seconds aggregate wall time (about 0.022 A6000 GPU-hours); no simultaneous GPU use, training, development/test target access, or cache regeneration |
| Reverification after resumed edits | 25 tests passed; `compileall`, Slurm `bash -n`, and `git diff --check` passed |
| Integrated `python pilot/audit/execute_f0_audit.py` after resumed edits | PASS; P0 and audit regression suites passed, 386 Python files compiled, 50 shell/Slurm files checked, zero failures, 843 inventoried files |

The first integrated `execute_f0_audit.py` run failed the P0 test import because its test environment prepended a nonexistent project-root `CBraMod/` directory. The P0 extractor explicitly imports `models.cbramod` from the pristine pinned upstream checkout. The runner now requires and prepends `.work/upstream/CBraMod`; a regression test verifies this source path, and the full integrated audit was rerun successfully.

## Preserved diagnostic failures

The first LaBraM run used the historical fork for both arguments; its artifact is marked invalid under private `.work/audit/`. A second run found the official utility module's missing optional `pyhealth` dependency. Subsequent attempts corrected the source root and avoided importing unrelated metrics by reading the pinned official channel vocabulary as a literal. Two parity harness attempts also exposed the 250 Hz source-rate and pre-context trigger-boundary assumptions; both have regression tests. No failed run accessed development or locked test targets.

## Commands for the private signal/model checks

The private commands use local `LABRAM_CHECKPOINT`, `LABRAM_ROOT`, and `NEUROBOLT_DATA` values loaded from `.work/env/local.sh`; their resolved paths are intentionally not published. They ran `pilot/neurobolt/production_weight_audit.py` with the project NeuroBOLT venv, and `pilot/audit/labram_parity.py` with the pinned official and historical model roots. The two A6000 jobs were 15335332 (direct model replay) and 15335705 (exact `pilot.extract.embed_context` replay); both used one A6000 and only the first 16 windows of one existing calibration scan. Aggregate outputs and fingerprints remain in private `.work` artifacts; public files contain only counts and aggregate tolerances.
