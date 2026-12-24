# A2-S7C Mathematical Appendix

This appendix records standard risk/oracle inequalities, the softmax cross-entropy decomposition and estimator properties applied to the A2-S7 definitions. It is a direct application of established algebra, not a claim of novel theory.

## 1. Definitions

Let f be a frozen K-class logit predictor, p_f(x)=softmax(f(x)), q(x) the conditional label law, and R(g)=E[CE(g(x),Y)] the population cross-entropy risk. Let C_add be the additive comparator class (functions of the form a_1(z_1)+a_2(z_2)). Define A* = argmin_{a in C_add} R(a), U_oracle = R(A*) - R(f), and L_P = R(Pf) - R(f) for projection P.

## 2. Oracle additive bound

**Statement.** If Pf lies in C_add, then L_P >= U_oracle.

**Proof.** Since Pf in C_add and A* minimizes R over C_add, R(Pf) >= R(A*). Subtracting R(f) from both sides gives R(Pf)-R(f) >= R(A*)-R(f), i.e. L_P >= U_oracle.

**Projection membership.** D1/D2 product-marginal EMAP outputs t_1(z_1)+t_2(z_2)-const, additive by construction. D3 is a linear additive function of (z_1,z_2). D4 is an ADD-class logit-distillation network whose forward output is a sum of univariate modality branches. Thus all four population projections lie in C_add (D4 up to finite optimization error but in the architecture class).

**Finite-sample caveat.** A finite-sample fitted comparator ADD_hat is not the population oracle. Empirical U_hat = R_hat(ADD_hat)-R_hat(f) need not satisfy L_P >= U_hat: ADD_hat may have higher empirical risk than an additive projection on the evaluation sample. The empirical sample-oracle bound L_P >= min_{a in C_add} R_hat(a) - R_hat(f) still holds when Pf in C_add. Verification enumeration (math receipt): oracle max violation 0.000e+00 over 12 checks; finite-sample fitted-ADD draws with L_P < U_hat: 53 of 60; sample-oracle bound max violation 0.000e+00.

## 3. KL risk decomposition and unbiased one-hot estimator

For logits f,g and true conditional q, per observation CE(g)-CE(f) = KL(p_f||p_g) + (p_f-q)^T(g-f). Proof: KL(p_f||p_g) = p_f^T(f-g) + log Z_g - log Z_f, while CE(g)-CE(f) = q^T(f-g) + log Z_g - log Z_f; summing gives the identity.

Taking, for a realized held-out label y with one-hot e_y, q=e_y gives the exact per-observation decomposition; averaging within independent units and across units gives the group-level decomposition. The label-free KL term is predictive distortion (nonnegative, zero iff p_f=p_g); the alignment term mean (p_f-e_y)^T(g-f) is an unbiased estimator of E[(p_f-q)^T(g-f)] since E[e_y|x]=q(x). The terms can have opposite signs: positive distortion can coexist with negative alignment, producing a negative risk difference.

Verification: max per-observation identity residual 1.776e-15; minimum KL 1.475e-06; group identity residual 2.220e-16; one-hot estimator max |z| 1.581 over 4000 Monte Carlo draws.

## 4. EMAP additivity and official parity

With empirical marginal weights p_1,p_2, D1/D2 output is t_1(z_1)+t_2(z_2)-const, hence its mixed finite differences over the grid vanish. Weighted-unique evaluation is algebraically identical to exhaustive row-pair averaging and was verified against the full-row formula and the pinned official EMAP implementation.

Official emap.py SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`; official parity max abs 0.000e+00; EMAP grid mixed difference max abs 4.441e-16.

## 5. Limitations

The bound is a population statement. Finite-sample retrained comparators, finite optimization of D4, non-additive teacher misspecification and calibration/teacher-error alignment are distinct quantities; empirical L<0 or L<U_hat is possible without violating the theorem. No causal or real-sealed claims are made.
