# P6-B1 — Resource Ledger for Tasks 0–2 Smoke Gate

Status: **Tasks 0–2 smoke-only resource accounting complete; cumulative P6-B1 caps apply to all phases including eventual full execution.** Full scientific P6-B1 execution, P6-C, P6-D and P7 remain **NOT AUTHORIZED**. All occupied job time, failed attempts, synthetic/independent verification and temporary storage count toward the cumulative ceilings; exact final values are recorded in `P6B1_SMOKE_GATE_RECEIPT.json` and the private task-local resource ledger.

## 1. Cumulative P6-B1 authorization ceilings (Tasks 0–2 only instrumented; full run not granted)

| Resource | Cumulative P6-B1 ceiling | Rule |
|---|---:|---|
| Allocated CPU core-hours | ≤24.0 | wall time × allocated cores for all CPU/GPU jobs plus conservative accounting of failed/superseded attempts, synthetic verification and interactive work |
| A6000 GPU-hours | ≤6.0 | GPU wall time ×1 GPU for all GPU jobs including failed/cancelled attempts; one concurrent A6000 maximum; ≤30 min per GPU job |
| Peak private storage | ≤40,000,000,000 B | task-local private namespace; public Git artifacts separate; all caches/arrays/receipts/temp counted |
| New payload/checkpoint/source/dependency downloads | 0 B | existing verified local environments/sources/checkpoints reused read-only |
| Neural training / fine-tuning | 0 | none |
| Shared-environment edits | 0 | none; existing isolated venvs untouched |
| ACM MM modification | 0 | isolated; no access |

## 2. Measured smoke allocation and storage (Tasks 0–2)

- **Measured job events incl. failed/superseded attempts:** extraction attempt 1 (invalidated by structural parity-key bug) and attempt 2 (valid) conventional/F1-F2/M1/M2 jobs; readout smoke attempt 3; independent smoke verifier attempts. Exact recorded event totals at receipt time: allocated CPU events ≈**0.221 core-h** (prior successful/failed events), allocated GPU events ≈**0.0966 A6000 GPU-h**; plus conservative estimate for pre-smoke synthetic tests/verifiers, crashed verifier attempts and interactive source/test preparation **<0.40 core-h CPU total**. All values far below 24 CPU-h / 6 GPU-h ceilings.
- **Measured extraction attempt 2 (valid):** conventional wall `118.83 s`, process CPU `106.56 s`, max RSS `3.14 GB`; F1/F2 wall `52.32 s`, process CPU `48.71 s`, max RSS `2.80 GB`, peak GPU `144,073,728 B`; M1 wall `57.86 s`, process CPU `52.78 s`, max RSS `2.47 GB`, peak GPU `583,493,120 B`; M2 wall `63.98 s`, process CPU `36.21 s`, max RSS `2.22 GB`, peak GPU `383,721,984 B`. Failed extraction attempt 1 costs (conventional `145.66 s`, F1/F2 `82.20 s`, M1 `91.48 s` wall) are preserved/counted; M2 was not run in attempt 1. Maximum one concurrent GPU respected.
- **Measured readout smoke attempt 3:** wall `75.62 s`, process CPU `70.62 s`, max RSS `419.5 MB`, GPU 0, feature-cache bytes read `63,212,856 B`, target source metadata bytes `1,697,124 B`; failed readout attempts 1–2 stopped before results and are preserved/counted.
- **Measured independent smoke verification:** CPU-only separate job(s); final successful verification elapsed/CPU recorded in private resource ledger; no GPU. Exact measured private storage at final receipt generation ≈**125.15 MB apparent** (valid smoke caches + archived failed attempt 1 caches/receipts + receipts/logs; no raw signals or target arrays persisted).
- **Failed/cancelled attempt accounting:** extraction attempt 1 invalidated by C1 historical-bridge parity key mismatch (archived privately; no result used); readout attempts 1–2 stopped before results on summary-key and PCA-scope bugs (logs preserved; no target arrays persisted); smoke verifier attempts 1–3 failed on verifier-script path/C2-slice/self-pattern bugs (no production result changed); one verifier job cancelled immediately to correct report wording and counted as a small failed event. All repairs were followed by fresh synthetic/independent implementation verification before rerun where applicable.

## 3. Conservative full-run projection (subsequent separate authorization required)

| Component | Conservative projection |
|---|---:|
| Full 15-scan extraction CPU | measured extraction CPU ×5 scans ×1.5 margin = **0.610 core-h** |
| Full 15-scan extraction GPU | measured extraction GPU ×5 scans ×1.5 margin = **0.363 A6000 GPU-h** |
| Full fit SVD-reuse profile CPU bound (P6-B0-A) | **2.562 core-h** |
| Independent replay CPU estimate (profile ×1.5) | **3.842 core-h** |
| Overhead / failed-attempt / verification reserve | **3.000 core-h** |
| **Projected full total CPU** | **≈10.014 core-h ≤ 24.0 cap** (headroom ≈13.99 core-h) |
| **Projected full total GPU** | **≈1.363 A6000 GPU-h ≤ 6.0 cap** (headroom ≈4.64 GPU-h) |
| Refined raw full-run storage (P6-B0-A verified) | 20,109,934,944 B |
| Metadata/temp/failed/verification margin (25%) + current smoke storage | ≈5,152,565,161 B |
| **Projected full peak private storage** | **≈25.26 GB ≤ 40,000,000,000 B cap** (headroom ≈14.74 GB) |

The full-run projection assumes reuse of existing isolated environments/sources/checkpoints read-only, zero downloads/training/shared-env edits, and no hidden cache duplication. If real full-run profiling or storage exceeds these conservative projections, stop and request new authorization rather than expanding caps silently. **Full scientific P6-B1 execution is NOT AUTHORIZED until separate researcher approval; P6-C/P6-D/P7 remain NOT AUTHORIZED. STOP after Task 2.**
