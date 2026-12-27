"""A3-8B implementation verification: logsumexp gradients, class probabilities, invariances, init parity."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C  # noqa: E402

OUT = os.path.join(C.R, "A3_8B_IMPLEMENTATION_VERIFY_RECEIPT.json")


def main():
    torch.set_num_threads(4)
    checks = {}; details = {}
    # 1. logsumexp collapse gradient and class probability equivalence
    torch.manual_seed(123)
    z = torch.randn(17, 7, dtype=torch.float64, requires_grad=True)
    s = z[:, 6] - torch.logsumexp(z[:, :6], dim=1)
    # analytic gradient: d s / d z6 = 1; d s / d z_k = -softmax(z_base)_k
    grad_s = torch.autograd.grad(s.sum(), z, retain_graph=True)[0]
    base = z[:, :6]
    analytic = torch.zeros_like(z)
    analytic[:, 6] = 1.0
    analytic[:, :6] = -torch.softmax(base, dim=1)
    grad_err = float(torch.max(torch.abs(grad_s - analytic)).item())
    # softmax class6 == sigmoid(s)
    p6_softmax = torch.softmax(z, dim=1)[:, 6]
    p6_sigmoid = torch.sigmoid(s)
    prob_err = float(torch.max(torch.abs(p6_softmax - p6_sigmoid)).item())
    checks["logsumexp_gradient_analytic_match"] = bool(grad_err <= 1e-12)
    checks["class_probability_equivalence"] = bool(prob_err <= 1e-15)
    details["grad_max_err"] = grad_err; details["prob_max_err"] = prob_err
    # 2. invariances of probability-sum collapse
    c = torch.tensor([2.3, -1.7, 0.5, 4.0, -3.0, 1.2, 7.0], dtype=torch.float64)
    def collapse(v):
        return v[6] - torch.logsumexp(v[:6], dim=0)
    s0 = collapse(c)
    s_shift = collapse(c + 1.234)
    perm = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.long)
    c_perm = c.clone(); c_perm[:6] = c[:6][perm]
    s_perm = collapse(c_perm)
    shift_err = abs(float(s0 - s_shift)); perm_err = abs(float(s0 - s_perm))
    # scale is NOT invariant (temperature-like); check monotonicity shift z6 only
    c_up = c.clone(); c_up[6] += 1.0
    s_up = collapse(c_up)
    checks["collapse_invariance"] = bool(shift_err <= 1e-15 and perm_err <= 1e-15 and abs(s_up - s0 - 1.0) <= 1e-15)
    details["shift_err"] = shift_err; details["perm_err"] = perm_err; details["z6_shift_delta"] = float(s_up - s0)
    # 3. loss sanity & gradient finite for all arms on random data
    torch.manual_seed(7)
    xv = torch.randn(64, 512); xa = torch.randn(64, 512)
    y7 = torch.randint(0, 7, (64,)); yb = (y7 == 6).long()
    arm_stats = {}
    for arm in C.ARMS:
        torch.manual_seed(11)
        m = C.ArmModel(arm)
        logits = m(xv, xa)
        loss = C.loss_for_arm(arm, logits, y7, yb)
        loss.backward()
        gn = sum(float(p.grad.norm().item()) for p in m.parameters() if p.grad is not None)
        # probability range and binary logit finite
        p = C.binary_probability(arm, logits)
        arm_stats[arm] = {"params": int(sum(p.numel() for p in m.parameters())),
                          "loss": float(loss.item()), "grad_norm": gn,
                          "p_min": float(p.min().item()), "p_max": float(p.max().item()),
                          "logits_shape": list(logits.shape)}
    checks["all_arm_losses_gradients_finite"] = bool(all(np.isfinite(v["grad_norm"]) and v["grad_norm"] > 0 and np.isfinite(v["loss"]) for v in arm_stats.values()))
    details["arm_stats"] = arm_stats
    # 4. encoder initialization parity across arms for each seed
    init_parity = True; init_hashes = {}
    for seed in C.SEEDS:
        hs = []
        for arm in C.ARMS:
            torch.manual_seed(seed)
            m = C.ArmModel(arm)
            sd = {k: v.detach().cpu().numpy().tobytes() for k, v in m.state_dict().items() if k.startswith(("e_v.", "e_a."))}
            h = hashlib.sha256(b"".join(sd[k] for k in sorted(sd))).hexdigest()
            hs.append((arm, h))
        init_hashes[str(seed)] = dict(hs)
        init_parity = init_parity and len(set(h for _, h in hs)) == 1
        # verify ordered keys/bytes identical too
    checks["encoder_init_parity_across_arms"] = bool(init_parity)
    details["init_hashes"] = init_hashes
    # 5. parameter counts match protocol declared values
    expected = {"ADD2": 74244, "ADD7": 74894, "ADD7_BIN": 74894, "FUSE2": 82370, "FUSE7": 82695}
    checks["parameter_counts_match_protocol"] = bool(all(arm_stats[a]["params"] == expected[a] for a in C.ARMS))
    details["expected_params"] = expected
    status = "A3_8B_IMPLEMENTATION_VERIFIED" if all(checks.values()) else "A3_8B_IMPLEMENTATION_FAILED"
    rec = {"schema_version": "paper_a_a3_8b_impl_verify_v1", "status": status,
           "checks": checks, "details": details}
    json.dump(rec, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "params": {a: arm_stats[a]["params"] for a in C.ARMS},
                      "grad_max_err": grad_err, "prob_max_err": prob_err}, indent=2))
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
