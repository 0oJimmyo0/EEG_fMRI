#!/usr/bin/env python3
"""PB-R1B-R common v2 (solver settings updated after preserved v1 attempt failure).

All paths, information restrictions, metrics and statistical definitions are
unchanged from pbr1br_common.py.
"""
from pbr1br_common import *  # noqa: F401,F403

SOLVER_METHOD = "scipy_L-BFGS-B_300_stage_plus_exact_block_preconditioned_gauge_fixed_Newton-CG_polish"
SOLVER_GTOL = 1e-8
LBFGS_MAXITER = 300
LBFGS_MAXFUN = 50000
NEWTON_MAXITER = 20
CG_MAXITER = 120
CG_RTOL = 1e-5
SOFT_C = 1.0
