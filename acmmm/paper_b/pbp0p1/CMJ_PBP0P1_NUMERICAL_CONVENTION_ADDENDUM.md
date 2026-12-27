# PB-P0/P1 Numerical Convention Addendum: Rank-Deficient Orthogonal Procrustes Completion

**Recorded transparently after a development spot-check and before final checker sign-off.** The frozen protocol file `CMJ_PBP0P1_PROTOCOL_FROZEN.json` (SHA-256 `2659684b5d568ce8502bcb1e3a974bdc1e3eb499f20a73406c96fcaa4ce069d3`) is unchanged.

## Finding

For PB-P1 arm B, the orthogonal Procrustes objective maximizes $\operatorname{tr}(W^T S)$ with $S=Y_a^T X_a$ under $W^TW=I$. When $m<\dim$ (rank-deficient $S$), the action of $W$ on the orthogonal complement of the row/column span is unconstrained by the objective; a full SVD $U V^T$ includes an arbitrary LAPACK-dependent orthonormal completion of the nullspace, which changed retrieval/prediction metrics across BLAS/thread environments despite identical objective value. A development parity spot-check against the independent implementation detected this mismatch for arm B only (all other arms matched).

## Resolution (no tolerance relaxation, no production methodology change)

- Production and independent implementations now use the unique rank-space Procrustes factor $U_rV_r^T$ on nonzero singular components plus a deterministic canonical orthonormal basis for the orthogonal complement (two-pass Gram–Schmidt against fixed standard-basis order with positive-first-nonzero sign canonicalization).
- Every resulting $W$ is orthogonal ($W^TW=I$ to machine precision) and achieves the same Procrustes optimum; the choice is deterministic and independent of LAPACK nullspace basis.
- Only arm B metrics were deterministically recomputed from the same frozen synthetic systems; all other arms, hyperparameters, conditions, systems, metrics, tolerances and protocol are unchanged.
- Failed spot-check values are preserved in `CMJ_PBP0P1_NUMERICAL_CONVENTION_RECORD.json`; no tolerance was relaxed.
