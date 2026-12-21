# CMJ-0C3-H-E Protocol Amendment V2 (Researcher-Approved)

- **Status:** `APPROVED_AMENDMENT_V2_FROZEN_BEFORE_RERUN`
- **Stage:** CMJ-0C3-H-E — Intervention Headroom Diagnostic Execution
- **Recovery start HEAD:** `5dc10c9033e3d92ad67d4b1b5fbaaf844ab9e764`
- **Original frozen protocol (preserved unchanged):** `CMJ_0C3H_PROTOCOL_FROZEN.json`, SHA-256 `25a10688e4e66d4103407317422142c823bde17e0f814fca211e955807415b7d`
- **Original freeze verification (preserved unchanged):** `CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION.json`, SHA-256 `4781935427ac78dab35fbe8a99cbfadcafd36a951aec224230f694e0a77a4145`
- **Original parity blocker receipt (preserved unchanged):** `CMJ_0C3H_PARITY_BLOCKER_RECEIPT.json`, SHA-256 `40675374faed5b0e2a6c4fad25f751af12bce00868f85958146f3d88f39fc108`
- **Machine-readable amendment:** `CMJ_0C3H_PROTOCOL_AMENDMENT_V2.json`, SHA-256 `710bb7193f340efc033d22cad79afb11ed4cb5a59840d9151500040d2d5b5464`
- **Re-frozen protocol V2:** `CMJ_0C3H_PROTOCOL_FROZEN_V2.json`

## Amendment A — Historical numerical parity

Applies **exclusively** to historical CPU-vs-GPU logit comparisons. All other tolerances and verification requirements remain unchanged.

Replace the original historical CPU–GPU logit comparison criterion with all of:

```python
np.allclose(
    cpu_logits,
    historical_gpu_logits,
    atol=1e-5,
    rtol=1e-6,
    equal_nan=False,
)
```

Additionally require:

- Global maximum absolute difference ≤ `3e-5`.
- Exact argmax parity.
- Identical shapes and ordering.
- All logits finite.
- Per-group maximum, mean and percentile errors.
- Normalized tolerance violation counts.
- Independent numerical root-cause verification.

**Independent root-cause verification:** `CMJ_0C3H_PARITY_ROOT_CAUSE_VERIFICATION.json` (no production imports) verifies from frozen checkpoints/embeddings that the saved CMJ-0C2 GPU float32 logits differ from both independent CPU float32 and mathematically exact CPU float64 recomputation only by FP32 rounding: exact argmax parity, zero normalized tolerance violations, global max absolute error within `3e-5`, bounded relative error, small median/p99 ULP error, and grossly different wrong-seed/epoch-shift negative controls. Failed verification attempts V1 and V2 are preserved unchanged.

## Amendment B — Private storage

Increase cumulative additional private storage cap from `500,000,000 B` to `1,000,000,000 B`. The revised 80% profiling threshold is `800,000,000 B`. Preserve failed arrays, logs, original protocol hashes and receipts unchanged; no compression or deletion is required. Verify filesystem capacity, quota and cumulative peak storage, including temporary files. All other resource limits remain unchanged (CPU ≤ `0.25` core-hours, GPU `0`, public aggregate soft cap ≤ `2,000,000 B`, dataset acquisition `0 B`).

## Preserved failed evidence

- Private failed logs: `compute_action_logits_v1.log`, `compute_action_logits_v2.log`, `compute_action_logits_v3.log`.
- Private failed unfrozen action-logit array: `failed_parity_v1/action_logits_v1.npy` (`246,267,128 B`, SHA-256 `aba40ee7a64bb5a3610661c746edad10a93ea903b060017d0c47d8f87a794131`).
- Public failed root-cause verification attempts: `CMJ_0C3H_PARITY_ROOT_CAUSE_VERIFICATION_FAILED_V1.json`, `..._FAILED_V2.json`.
- Original protocol, original freeze verification, original workload profile, original core tests receipt and blocker report/receipt remain unchanged.

## Scope guardrails

All other approved scientific methodology — action space, masking, interpolation endpoints, oracles, selection procedures, scientific gates H1–H4, classification rule, seeds, streams and no-refitting/no-new-extraction constraints — is unchanged from the original frozen protocol.
