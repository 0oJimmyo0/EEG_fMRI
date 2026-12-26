# PB-ASY Official Reference Inspection and Source-to-Implementation Correspondence

**Scope:** descriptive reference inspection only; executor-only task-specific implementation; no competitor reproduction, no exact-equivalence claim, no methodology change. Existing frozen PB-N3B/C/D, PB-N5B and PB-L1 evidence is preserved read-only.

## Resolved official references

| Reference | Repository | Full commit hash | Inspected file | Bytes | SHA-256 |
|---|---|---|---:|---:|---|
| S5 | https://github.com/lindermanlab/S5 | `3c18fdb6b06414da35e77b94b9cd855f6a95ef17` | `s5/ssm.py` | 11,823 | `d893684e5fe6fa3a231fb4ff3fa2811b44a2a8a31e70fb1ac77808d7328fe183` |
| Mamba | https://github.com/state-spaces/mamba | `e9594ce1c732d97440f0332fdc43170a2294dbfa` | `mamba_ssm/modules/mamba_simple.py` | 11,710 | `a17e4c51b582dc0d4d690a649eba521cd0c1ee3dc8f0473a0967cdc9ec0874e3` |
| MiniROAD | https://github.com/jbistanbul/MiniROAD | `8307131c1304952d786116ed477c267320ad58f1` | `model/rnn/rnn.py` | 4,951 | `c69da29333d10836ebd8d45813162dae47b348e2259fa906b78323a3f03fde93` |
| WEAR | https://github.com/mariusbock/wear | `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba` | public repository (frozen PB-N3B/C caches reused) | — | — |

Reference source was fetched transiently over HTTPS for inspection only (28,484 bytes stored transiently under the approved cache; commit metadata resolved via GitHub API; no dataset or checkpoint downloads). Recorded reference source bytes remain far below the 50 MB allowance.

## Observed semantics and deliberate differences

- **S5 (`s5/ssm.py`, `S5SSM`, `discretize_bilinear`, `discretize_zoh`, `apply_ssm`, `binary_operator`):** diagonal linear state-space recurrences are discretized with bilinear/ZOH rules and evaluated with `jax.lax.associative_scan` over diagonal Lambda/B/C parameters and continuous-time inputs. **Deliberate difference:** PB-ASY uses a 128-d causal PyTorch GRU for `c_t` and a separate scalar sigmoid decay gate `a_t=0.01+0.98*sigmoid(W_a c_t)` with vector memory `m_t`, plus arrival-time exponential transport `exp(P_T-P_s)` using cached `c_s`,`P_s`; no S5 diagonal SSM, discretization parameterization, JAX scan or multi-input S5 blocks are reproduced.
- **Mamba (`mamba_ssm/modules/mamba_simple.py`, `Mamba`):** input-dependent `dt` projection initialized to a `dt_min..dt_max` range, causal 1-D convolution, selective-scan interface with prefill/step paths and CUDA kernels. **Deliberate difference:** PB-ASY uses plain `torch.nn.GRU` with bias and linear `W_a/W_b/W_o` layers; no selective scan, `softplus(dt)`, causal-conv1d, CUDA extension, state expansion or Mamba block reproduction.
- **MiniROAD (`model/rnn/rnn.py`, `MROAD`, `MROADA`):** task style of projection `Linear -> LayerNorm -> ReLU -> Dropout`, single/multi-layer GRU and classification head with anticipation outputs. **Deliberate difference:** PB-ASY uses task-specific projections `Linear -> ReLU -> LayerNorm` matching frozen PB-N3C style (no dropout), single-layer 128-d GRUs, explicit delayed-arrival/transport recurrence, and no anticipation/multi-layer actionness reproduction.
- **WEAR (`65cb6c4f...`):** official data/labels and cached I3D/inertial features govern authorized `sbj_1..17` development data; PB-ASY reuses frozen PB-N3C standardized caches and PB-N3B rotations/labels read-only. **Deliberate difference:** no raw video/feature reacquisition, no test/`sbj_0`, no WEAR TAL training; synthetic delivery delays are applied to cached visual rows and are explicitly distinguished from measured execution overhead.
- **Frozen PB-N3B/C/D and PB-N5B implementations:** PB-N3B defines groups/rotations/midpoint labels; PB-N3C defines standardized feature caches, projection style and 20-epoch training recipe (AdamW lr 1e-3 wd 1e-4 foreach=False, chunk 128 hidden detach, grad clip 1.0); PB-N5B/PB-L1 govern strict no-future/authorization semantics and verification receipts. PB-ASY adds the new correctable recurrence, matched asynchronous delivery semantics, methods 1–7, independent checks and benchmarks without modifying frozen evidence.

## Source-driven implementation notes

APIs were verified against installed `torch 2.12.1`, `numpy 2.4.2`, `scikit-learn 1.8.0`: `torch.nn.GRU`, `torch.nn.Linear`, `torch.nn.ReLU`, `torch.nn.LayerNorm`, `torch.optim.AdamW` (explicit `lr=1e-3, weight_decay=1e-4, foreach=False`), `torch.nn.functional.cross_entropy`, `torch.cumsum`, `torch.autograd` and `numpy.random.PCG64/Generator`. Official documentation URLs:
- https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
- https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
- https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- https://numpy.org/doc/stable/reference/random/generator.html
