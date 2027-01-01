# Additive Errata — A5-1A Feasibility Gating (`ok_k` Bug)

Preserves historical A5-1A (`7233aa1f612c49bba9f1ac885297f27de8cb4204`) untouched:

- In `acmmm/paper_a/a5_1a_construct.py`, `ok_k` was set to `False` whenever `len(got) < q256` (i.e., `N=256` shortfall), and then `arm_fits[(k_cnt, 128)]` checked `ok_k and all(len(v) == q128 for v in fit_128.values())`.
- As a result, **`N=128` cells erroneously inherited `N=256` greedy shortfalls**.
- A5-1A-R evaluates every `(K, N)` budget independently (`all(len(v) == q for v in fit.values())`) and reports every changed classification in `A5_1A_R_ORIGINAL_GRID_RECOMPUTED.csv`.
