# ICME-R14B2 Frozen Protocol V1 — Offset Identity, Analytical Invariance & Independent Verification

**Status:** `RETROSPECTIVE_FROZEN` (starting HEAD `3416a2281bb2444a7f63547d7c6bb006a0411d58`).  
**Prohibitions:** Zero R12H access, zero new datasets/architectures/downloads, zero manuscript drafting, zero modification of R13B–R14B artifacts.

## Task 1 — Analytical Reassignment Equations
For `fixed_eval_only` at $\gamma = 1$ with offset reassignment $\pi \in S_N$ ($P_e(\pi) = P_e(0) + b_{\pi(e)}$, $b_k = \Delta_k^\top \beta$, $a_e = \overline{Y}_{\text{train}} - \overline{Y}_e$):
$$D(\pi) = D_{\text{centered}} + \underbrace{E_{\text{offset,inv}}}_{\text{EXACT invariant }\forall\pi\in S_N} + \frac{1}{N}\sum_{e=1}^N M_{e,\pi(e)}$$
where $E_{\text{offset,inv}} = \frac{1}{N}\sum_e \mathbb{E}[b_e^2/V]$ (aggregated across `F1-C1`, `N3-N_high`, `A-C`) and $M_{e,k}$ is the aggregated cross term $2\mathbb{E}[b_k (\overline{Y}_{\text{train}} - \overline{Y}_e)/V]$.
- Uniform over all $S_N$: $\mathbb{E}_{\pi}[D(\pi)] = D_{\text{centered}} + E_{\text{offset,inv}} + \frac{1}{N^2}\sum_{e,k} M_{e,k}$.
- Uniform over derangements $\mathcal{D}_N$: $\mathbb{E}_{\pi\in\mathcal{D}_N}[D(\pi)] = D_{\text{centered}} + E_{\text{offset,inv}} + \frac{1}{N(N-1)}\left(\sum_{e,k} M_{e,k} - \sum_e M_{e,e}\right)$.
- Algebraic identity: R14B `D(1) - D(0) ≡ D_mean_error` from R13D (**NOT** independent confirmations).

## Task 2 — Permutation Sensitivity
- `ds003768 B270/B180`: `10,000` random permutations + `10,000` random derangements (seed `20261223`), identical $\pi$ across representations/readouts/draws/universes.
- `ds002725 B360/B180`: exact enumeration of all $5! = 120$ permutations and all $!5 = 44$ derangements.
- Exact reproduction of R14B deterministic cyclic derangement `e -> (e+1) mod N` and direct-prediction spot verification.
- Descriptive reporting only where exchangeability is unjustified; no equivalence claims from non-significance.

## Task 3 — Fixed vs Full-Refit & Inner-CV Centering Audit
- Compare selected `alpha_norm` and achieved `df` at $\gamma \in \{0, 1, 2\}$ for `ds003768 B270` and `ds002725 B360`.
- Verify zero validation-participant leakage into inner-training standardization when participant centering `X_p - mu_p` is applied (strictly per-participant self-centering).
- Verify `scipy.linalg.svd(..., lapack_driver="gesvd")` fallback parity against direct normal-equation / `sklearn` Ridge on a rank-deficient synthetic case.

## Task 4 — Synthetic Verification & Scientific Classifications
Verify exact analytical vs empirical permutation mean & offset-energy invariance on a planted `N = 4` fixture (all $4! = 24$ permutations and $!4 = 9$ derangements). Explicitly classify all 7 required dimensions.
