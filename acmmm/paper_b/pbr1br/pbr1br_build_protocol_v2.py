#!/usr/bin/env python3
"""Generate PB-R1B-R protocol v2 after preserved v1 scoring-attempt1 failure.

Changes only solver implementation/numerical conditioning: orthogonal feature
eigenbasis (regularization-invariant), exact feature-block diagonal
preconditioner, gauge-fixed bias b[last]=0 (softmax shift invariance), and
updated stage settings. Objective, regularization, stats, grid, tolerances and
history remain unchanged. v1 protocol/code/failed logs preserved.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1br_common as B  # noqa: E402

V1_PATH = os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1BR_PROTOCOL_V1_PRESERVED.json")
V1_SHA = "30e2c4cfc55c424d49454fd63f8fec85ef7ddc20e0cbe36ed387b35c3f8aab46"


def main():
    if B.sha256_file(V1_PATH) != V1_SHA:
        raise RuntimeError("PB-R1B-R protocol v1 preserved hash mismatch")
    proto1 = B.load_json(V1_PATH)
    code_files = [
        "acmmm/paper_b/pbr1br/pbr1br_common.py",
        "acmmm/paper_b/pbr1br/pbr1br_common_v2.py",
        "acmmm/paper_b/pbr1br/pbr1br_solver.py",
        "acmmm/paper_b/pbr1br/pbr1br_solver_v2.py",
        "acmmm/paper_b/pbr1br/pbr1br_worker.py",
        "acmmm/paper_b/pbr1br/pbr1br_worker_v2.py",
        "acmmm/paper_b/pbr1br/pbr1br_aggregate.py",
        "acmmm/paper_b/pbr1br/pbr1br_task1_audit.py",
    ]
    code_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in code_files}
    reused_hashes = proto1["prerequisites"]["pbr1a_reused_pinned_code_sha256"]
    historical_hashes = proto1["prerequisites"]["historical_pbr1b_public_outputs_sha256_preserved"]
    head = os.popen(f"git -C {B.REPO_ROOT} rev-parse HEAD").read().strip()
    proto = json.loads(json.dumps(proto1))
    proto["schema"] = "cmj-pbr1br-protocol-v2"
    proto["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    proto["base_head"] = proto1["base_head"]
    proto["freeze_head_before_v2_commit"] = head
    proto["status"] = "FROZEN_BEFORE_SCORING"
    proto["pinned_code_sha256"] = code_hashes
    proto["protocol_history"] = {
        "v1_preserved_path": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_V1_PRESERVED.json",
        "v1_sha256": V1_SHA,
        "v1_freeze_commit": "89bc58beba2a6a688e219423dcd9caa737146e6a",
        "v1_task1_outputs_preserved": True,
        "v1_scoring_attempt1_failure_preserved": True,
        "v2_reason": "scoring attempt1 failed on allpair native Newton polish gradient plateau/iteration limit; v2 changes only solver numerical conditioning/gauge implementation, not objective/regularization/grid/tolerances",
    }
    proto["prerequisites"]["task1_convergence_audit_sha256"] = B.sha256_file(
        os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1BR_TASK1_CONVERGENCE_AUDIT.json"))
    proto["prerequisites"]["task1_erratum_sha256"] = B.sha256_file(
        os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1BR_TASK1_ERRATUM.json"))
    proto["prerequisites"]["task1_outputs_created_under_protocol_v1_sha256"] = V1_SHA
    proto["scoring_attempt1_failure"] = {
        "jobs": {
            "rotation0_single": {"job_id": "15549433", "state": "FAILED",
                                 "failure": "Newton polish failed to reach gtol=1e-8: grad_inf=2.162e-08 (allpair native, first fit); no rotation output written"},
            "array_1_16": {"job_id": "15549513", "state": "CANCELLED/FAILED after same root cause; 12 logs recorded RuntimeError; no rotation outputs written"},
        },
        "preserved_private_path": "acmmm-data/paper-b/pbr1br/attempts/scoring_attempt1_failed/",
        "root_cause": "v1 solver lacked gauge fixing for the exact softmax-invariant bias shift (unregularized b+c1 degeneracy) and used only diagonal preconditioning/CG maxiter250/maxiter30; at objective ~1e4, ill-conditioned allpair native Newton-CG stagnated ~1e-8 floor/iteration limit.",
        "no_outputs_written": True,
        "no_tolerance_relaxation": True,
        "no_objective_or_regularization_change": True,
        "failure_counted_in_resources": True,
    }
    proto["solver"] = {
        "objective_unchanged": "0.5*||W||_F^2 + C*sum_rows_cross_entropy(P,softmax(XW+b))",
        "C": 1.0,
        "P": "normalized teacher softmax probabilities at T=1",
        "deterministic_init": "W=0; free biases log(mean target prior clipped 1e-12) for classes 0..17; class18 bias fixed 0 gauge",
        "orthogonal_feature_basis": "X = Z Q^T with orthogonal eigenvectors Q of X^T X; solve V with Z=XQ and W=Q V; ||W||_F=||V||_F so objective/regularization exactly invariant",
        "bias_gauge": "last class bias fixed to 0 using exact softmax(A+c1)=softmax(A) shift invariance; unique equivalent bias; W/objective/predictions unchanged",
        "method": "scipy L-BFGS-B stage (maxiter=300, maxfun=50000, ftol=0.0, gtol=1e-10, maxls=50, maxcor=30) followed by Newton-CG polish with exact feature-block diagonal preconditioner and gauge-fixed bias block",
        "newton_settings": {"maxiter": 20, "cg_maxiter": 120, "cg_rtol": 1e-5,
                            "line_search": "Armijo backtracking up to 50 halvings with 1e-13*max(1,|f|) rounding allowance",
                            "preconditioner": "exact per-feature KxK Hessian diagonal blocks in orthogonal eigenbasis + gauge-fixed bias principal block"},
        "acceptance_rule": "final full-gradient infinity norm over W and all 19 biases (including reconstructed last bias) <= 1e-8 and finite original-coordinate objective; non-convergence raises RuntimeError; never silently accept iteration-limit failure",
        "objective_gradient_checks": "gauge-free finite-difference central gradient and directional checks on deterministic synthetic problem at worker start; final original-coordinate objective/gradient recomputation after every fit; independent verifier finite-difference and gauge-fixed independent reference solver replay",
    }
    proto["independent_verification"]["stages"]["task2"] = (
        "frozen-before-scoring protocol v2 committed after preserved failed attempt1; solver objective/gradient finite-difference checks; "
        "independent gauge-fixed reference solver replay; strict full-gradient convergence on all 1632 fits"
    )
    out = B.PROTOCOL_PATH
    B.save_json_atomic(out, proto)
    print(json.dumps({
        "protocol_v2_path": out, "protocol_v2_sha256": B.sha256_file(out),
        "protocol_v1_preserved_sha256": V1_SHA,
        "pinned_code": code_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
