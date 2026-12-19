# P5-B0-Q — Real Feature Parity Report (Band-Power and Pretrained CBraMod)

Status: **PASS — exact numerical parity achieved on all frozen criteria; no
tolerance failures.** Fresh features were generated on one scheduler-compliant
isolated NVIDIA RTX A6000 job for the 3 metadata-frozen training scans using the
verified historical CUDA-autocast fp16 batch-16 configuration. Machine-readable
aggregate receipt: [P5B0Q_VERIFICATION_RECEIPT.json](P5B0Q_VERIFICATION_RECEIPT.json);
full per-dimension public metrics:
[P5B0Q_FEATURE_PARITY_PER_DIMENSION.json](P5B0Q_FEATURE_PARITY_PER_DIMENSION.json).

## 1. Historical configuration reproduced

- GPU/backend: **NVIDIA RTX A6000**, CUDA, exactly one device;
  `torch.cuda.is_available()=true`; runtime-probed `matmul.allow_tf32=false`,
  `cudnn.allow_tf32=true`, `cudnn.benchmark=false`, `cudnn.deterministic=false`
  (historical defaults left unchanged).
- Environment: Python 3.11.5; torch module `2.12.1` / distribution
  `2.12.1+computecanada`; CUDA runtime `13.2`; NumPy `2.4.2` /
  `2.4.2+computecanada`; SciPy `1.17.0` / `1.17.0+computecanada`; pandas
  `2.3.3` / `2.3.3+computecanada`; MNE `1.12.1`. All matched historical
  `package-versions.txt` and source environments.
- Official CBraMod: revision
  `b9e961003214326972c567eff390e75b0287e32a`; checkpoint SHA-256
  `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`;
  strict `weights_only=True` load, `proj_out=Identity`,
  `.cuda().eval().requires_grad_(False)`; loaded encoder state SHA-256
  `077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438`
  before and after extraction (unchanged).
- Inference: contiguous batches of 16 centered waveform frames; float32 NumPy
  `(b,26,3200) -> reshape(b,26,16,200) -> torch.from_numpy(...).cuda() / 100`
  (float32 CUDA division once); `with torch.inference_mode(),
  torch.autocast("cuda")` with actual runtime `torch.get_autocast_dtype("cuda")
  == torch.float16`; token shape checked `(b,26,16,200)`;
  `tokens.float().mean(1).reshape(b,4,4,200).mean(2).flatten(1)` to CPU
  NumPy float32; stored `(567,800)` float32.
- Band power: production CPU primitives under the same environment versions
  (full-scan 0.5-Hz MNE FIR high-pass, inclusive-endpoint centered 16-s epochs,
  four ordered 4-s Welch blocks `nperseg=400`, five bands,
  `log(max(sum,1e-12))`, raw `(567,26,4,5)` float32 flattened
  `[time_block,channel,band]` to 520).
- Freeze config SHA-256:
  `1ada13fa1db61e9f648ae75b8c9d09b4d11647bdc29f02c002be83ddc656afa8`.
  Fresh feature archive SHA-256:
  `43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140`
  (`9,013,176` bytes, private owner-only, 3 training scans only). Successful
  SLURM job `15449326` elapsed `00:01:06`; no CPU fallback occurred.

## 2. Frozen parity criteria and results

All tolerances/criteria were frozen before fresh extraction in
`P5B0Q_CONFIG.json` / `P5B0Q_PRE_EXECUTION_FREEZE.md`, derived from historical
Stage-D spectral replay (`atol=2e-5, rtol=0`) and historical official-CBraMod
replay (`atol=2e-5, rtol=2e-4`) plus float32/fp16 numerical-precision bounds;
none were loosened after seeing results.

Required exact/discrete checks: release/source checksums verified, real EEGLAB
parser, 26-channel order, 250→200 Hz event-preserving resampling, R149 events,
trigger spacing 420±2, contiguous frame indices 567, support 33–533 (501),
shapes `(567,520)` and `(567,800)`, historical and fresh raw dtypes both
`float32`, all values finite — **all PASS**.

| Family / frame set | Shape | Dtype (fresh/historical) | Max abs diff | Mean abs diff | RMSE | Relative RMSE | Cosine | Training-standardized max abs / mean abs / RMSE | Tolerance failures |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| band_power, all 567 frames ×3 scans | (1701, 520) | float32 / float32 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9999999999999035 | 0.0 / 0.0 / 0.0 | 0 |
| band_power, support 501 frames ×3 scans | (1503, 520) | float32 / float32 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9999999999999153 | 0.0 / 0.0 / 0.0 | 0 |
| pretrained_cbramod, all 567 frames ×3 scans | (1701, 800) | float32 / float32 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9999999999999170 | 0.0 / 0.0 / 0.0 | 0 |
| pretrained_cbramod, support 501 frames ×3 scans | (1503, 800) | float32 / float32 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9999999999999180 | 0.0 / 0.0 / 0.0 | 0 |

All criteria passed: elementwise `allclose` (`band_power atol=2e-5, rtol=0`;
`pretrained_cbramod atol=2e-5, rtol=2e-4`), max abs diff ≤ `2e-5`, relative
RMSE ≤ `2e-4`, cosine ≥ `0.999999`, training-standardized RMSE ≤ `2e-4`, and
all per-dimension checks. Cosine values below 1.0 by ~1e-13 are only floating
dot/norm summation rounding on identical arrays; elementwise/max-abs/RMSE are
exact zero and govern PASS. No criterion relies on cosine/correlation alone.

## 3. Per-dimension and training-standardized discrepancies

- Per-dimension metrics were computed for all **520 band-power** and **800
  CBraMod** dimensions over all 567 frames and 501 support frames and stored in
  [P5B0Q_FEATURE_PARITY_PER_DIMENSION.json](P5B0Q_FEATURE_PARITY_PER_DIMENSION.json)
  (SHA-256 `63ec16cd6ade982ad99568fdb43d020c3d1e1fb617f10922a22098df7f3496ec`):
  every dimension had max abs diff 0.0, mean abs diff 0.0, RMSE 0.0, relative
  RMSE 0.0, standardized RMSE 0.0, cosine ≈ 1.0 within floating rounding, and
  `elementwise_pass=true`; worst dimension values are all exactly 0.0.
- Training-standardized discrepancies used per-dimension training-role
  mean/SD (`ddof=0`) computed from accepted historical caches over all **15
  training scans × 501 support frames = 8,505 rows** (`support 33..533`); no
  locked-test/development data contributed. All standardized max/mean/RMSE
  values are exactly 0.0 for both families.

## 4. Historical cache provenance and conclusion

Historical references were verified against sealed P0 manifests: Stage-D
upstream manifest SHA-256
`a7b1558b969158b4268c4c72480e4a7449362b16742d6e051ad63773ce37f9ee` and
feature-verification SHA-256
`d41ff07750647614d33b4ff23dc52283b9249cb6c1c8706f50e0be5673b5ec84`;
each per-scan source-context hash, cached feature file hash, frame/trigger
alignment, shape/dtype and finiteness matched before comparison. All tolerance
failures: **0**. P5-B0-Q feature parity is **PASS**; production evaluation may
bind the verified historical CUDA-autocast configuration (see
`P5B0Q_FINAL_READINESS_DECISION.md`) while preserving the legacy CPU
implementation and historical receipts/configs.
