# S2 repair ledger

| Event | Root cause | Minimal correction | Verification | Affected evidence |
|---|---|---|---|---|
| Initial CPU synthetic adapter check raised `Inference tensors cannot be saved for backward` | The backbone outputs had been created in `torch.inference_mode()` and then supplied to a trainable adapter. PyTorch documents inference tensors cannot enter autograd-recorded computations. | Added `frozen_forward()` using `torch.no_grad()` for fixed encoder tokens; official CBraMod implementation and scientific protocol were unchanged. | Re-ran full strict checkpoint/load/forward/gradient verification. Five tests cover adapter identity/gradient/update/frozen-backbone invariance/EEG-only inference and metadata/protocol consistency. | Initial failed private smoke retained; it generated no data/model results. Corrected CPU synthetic result is in `.work/runs/s2-feasibility/cbramod-synthetic-verification.json`. |
| Initial attempt to run regression suite via `python -m pytest` failed with `No module named pytest` | The existing isolated project environment does not provide pytest. | Rewrote the two small synthetic contract checks with Python standard-library `unittest`; no package was installed. | `python -m unittest -v test_s2_adapter test_s2_registry` ran five tests successfully. | No experimental artifact affected. |

No failed scientific comparison occurred. No data arrays or labels were opened during these repairs.
