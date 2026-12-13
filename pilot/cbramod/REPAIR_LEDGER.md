# CBraMod repair ledger

## Preflight import, attempt 1

- Failure: A6000 job 15308966 exited before accessing signals, with `ModuleNotFoundError: readouts`. GPU allocation: 4 seconds. The private log is retained in `.work/runs/cbramod-pilot`.
- Root cause: `pilot/stage_d` was absent from the batch `PYTHONPATH`; the existing frozen-feature helper imports `readouts` from that directory.
- Regression test: `pilot/cbramod/test_imports.py`, executed with the batch import path.
- Correction: add the missing project-local module directory to the batch path; no model, preprocessing, or scientific settings changed. Affected run produced no features or checkpoints.
- Verification: see the subsequent preflight and import test logs in the private run directory.

## Guard module collision, attempt 1

- Failure: the regression import test still failed, before GPU resubmission or signal access, because the new `guard.py` shadowed the existing NeuroBOLT access guard required by UnEBOLT.
- Root cause: two unrelated modules had the same top-level import name in `PYTHONPATH`.
- Regression test: the same batch-environment import smoke reproduced the failure in `import-after-fix.log`.
- Correction: rename the new module `cbramod_guard.py` and update its imports. No access policy changed. No experimental artifacts were created.
- Verification: batch-environment import and synthetic guard tests rerun after the rename.

## Frozen-feature comparison, investigation 1

- Failure: A6000 job 15308972 stopped at the preregistered cache tolerance; maximum absolute difference 0.000244588 with an eight-window extraction batch. No optimizer step or output model was produced. GPU allocation: 8 seconds.
- Root cause: the historical extraction used batches of 16 while the first preflight used 8. On the same A6000, batch 8 differs by up to 0.000244588 but batch 16 reproduces the cache exactly, consistent with batch-dependent floating-point kernels.
- Regression/diagnostic: preserve both eight-window and original 16-window official-model outputs with the historical cache in a private artifact, and compare both using the unchanged `atol=rtol=0.0002` acceptance rule. Continue only if the original extraction protocol reproduces the cache; otherwise stop and investigate.
- Verification: job 15309002 passes at the unmodified tolerance, maximum difference 0.0 for batch 16; tiny authorized subset MSE fell from 0.8601 to 0.3175, with finite gradients, actual backbone updates, and unchanged frozen parameters/buffers.

## Ridge-grid manifest omission

- Failure: the initial private manifest described the supervised search as `none` but did not separately record the existing 11-value ridge grid used by C1. This is a provenance documentation defect; it did not change the data or the ridge calculation.
- Root cause: one generic `hyperparameter_grid` field was used for two different procedures. The C1 selection script imported the established `c0.GRID` and was sealed before selection; selection completed before development extraction.
- Correction: an immutable private manifest addendum records the exact fixed grid and the sealed selection-script hash. The original manifest and all artifacts remain preserved. No result depends on the omitted metadata field, so the saved C1 predictions remain numerically valid; the independent replay was rerun against them.
- Verification: the addendum grid equals `c0.GRID`; the C1 selection output contains precisely that grid and was created before development features and predictions. The separate SciPy/scikit-learn replay agrees with the saved scores within 1e-7.
