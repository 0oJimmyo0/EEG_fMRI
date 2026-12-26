# PB-ASY0 — Mathematical and Synthetic Verification

**Status:** `VERIFIED`; protocol SHA `8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5`.

Correctable recurrence: c_t=GRU(c_{t-1},x_t); a_t=0.01+0.98*sigmoid(W_a c_t); b_t=tanh(W_b[c_t;projected_visual_t]); m_t=a_t*m_{t-1}+b_t; logits=W_o[c_t;m_t]; P_t cumulative log a; arrival correction m_T += exp(P_T-P_s) b_s using cached c_s/P_s; canonical arrival order; no future/pending reads.

- Chronological equivalence every deadline lengths 16/128/1024/8192 (3 replicates each): float64 max abs `1.343e-13`, violations `0`; float32 max abs `4.076e-07`, violations `0`.

- Edge cases passed: `True` (arrival order, simultaneous arrivals, zero delay, permanent missingness, duplicate rejection, reset).

- Gradient parity 3 short sequences: max abs `4.163e-17`, violations `0`.

- Corruption invariance: future inertial `0.0`, pending visual `0.0`, missing visual `0.0`.

- Correction runtime/memory vs replay: d=1: speedup 25.18x, memory ratio 0.10, d=2: speedup 25.85x, memory ratio 0.10, d=4: speedup 26.18x, memory ratio 0.10, d=8: speedup 26.27x, memory ratio 0.10, d=16: speedup 26.11x, memory ratio 0.11, d=32: speedup 24.96x, memory ratio 0.11, d=64: speedup 23.81x, memory ratio 0.11, d=128: speedup 23.06x, memory ratio 0.13

- Independent checker (no production recurrence imports): `VERIFIED`; independent float64 max abs `1.343e-13`, float32 max abs `2.209e-07`, violations 0.

