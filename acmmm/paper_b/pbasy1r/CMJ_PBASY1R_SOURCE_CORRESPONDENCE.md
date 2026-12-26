# PB-ASY1R Official Reference Inspection and Source-to-Implementation Correspondence

This campaign is executor-only and performs no new reference-source fetch. It reuses the exact official pins already inspected and recorded in `acmmm/paper_b/pbasy/CMJ_PBASY_SOURCE_CORRESPONDENCE.md`:

- S5: `lindermanlab/S5` @ `3c18fdb6b06414da35e77b94b9cd855f6a95ef17`, `s5/ssm.py` (11,823 B, SHA-256 `d893684e5fe6fa3a231fb4ff3fa2811b44a2a8a31e70fb1ac77808d7328fe183`).
- Mamba: `state-spaces/mamba` @ `e9594ce1c732d97440f0332fdc43170a2294dbfa`, `mamba_ssm/modules/mamba_simple.py` (11,710 B, SHA-256 `a17e4c51b582dc0d4d690a649eba521cd0c1ee3dc8f0473a0967cdc9ec0874e3`).
- MiniROAD: `jbistanbul/MiniROAD` @ `8307131c1304952d786116ed477c267320ad58f1`, `model/rnn/rnn.py` (4,951 B, SHA-256 `c69da29333d10836ebd8d45813162dae47b348e2259fa906b78323a3f03fde93`).
- WEAR: `mariusbock/wear` @ `65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`.

## Deliberate task-specific correspondence and differences

- R1/R2 retain the frozen ASY1 M5 recurrent core verbatim: `c_t = GRU(c_{t-1}, inertial_proj(inertial_t))`, `a_t = 0.01 + 0.98*sigmoid(W_a c_t)`, `P_t = P_{t-1} + log a_t`, `b_s = tanh(W_b[c_s; visual_proj(visual_s)])`, `m_t = a_t m_{t-1} + sum_{arrivals at t} exp(P_t-P_s) b_s`, with pending origin c_s/P_s carried across chunks and detached at frozen chunk boundaries. Only the readout from `[c_t;m_t]` changes:
  - R1: `u=LayerNorm(c_t)`, `v=LayerNorm(m_t)`, `Linear(256,128)->GELU(approximate='none')->Linear(128,19)` on `[u;v]`.
  - R2: same normalization, `Linear(384,128)->GELU(approximate='none')->Linear(128,19)` on `[u;v;u*v]`.
- R3 retains the frozen ASY1 M4 arrival-time delay-conditioned GRU inputs (`[inertial_proj(inertial_t), sum arriving visual_proj(visual_s), arrival_count, mean_delay/8]`, zeros when no arrivals) and replaces only the classifier with `LayerNorm(hidden)->Linear(128,128)->GELU(approximate='none')->Linear(128,19)`.
- R4/R5/R6 are the original M5, R2 and M4 architectures trained with all-zero delay arrays (synchronous zero delay), evaluated only at fixed0.
- No expensive-modality feedback enters correctable recurrence c_t/a_t/P_t; readout parameters affect logits only.
- Bounded-suffix replay uses the same transport equation rewritten in origin-injection form `m_u = a_u m_{u-1} + b_u` over the affected suffix (zero for not-yet-delivered origins), which is algebraically equal at every emitted deadline to arrival-time injection `exp(P_t-P_s)b_s`. It caches state before the earliest affected origin, causal a scalars, delivered b vectors and pending c_s/P_s (max 8); visual payload is read only for origins arriving at the current deadline. No full-prefix recomputation is performed and no full-prefix-only speed claim is made.

## Framework API references (installed versions: torch 2.12.1, numpy 2.4.2)

- `torch.nn.GRU`: https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
- `torch.nn.Linear`: https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
- `torch.nn.LayerNorm` (`eps=1e-5`, affine): https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
- `torch.nn.GELU` (`approximate='none'`): https://pytorch.org/docs/stable/generated/torch.nn.GELU.html
- `torch.optim.AdamW`: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- `torch.use_deterministic_algorithms` / CUDA determinism: https://pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html
- NumPy `PCG64`, `Generator`, `SeedSequence`: https://numpy.org/doc/stable/reference/random/generator.html

The independent checker in `pbasy1r/indep_core_pbasy1r.py` / `independent_verify_pbasy1r.py` uses its own architecture, recurrence, bounded/literal replay, metric, bootstrap and timing implementations without importing production model/recurrence/metric modules.
