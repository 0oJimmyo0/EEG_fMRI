"""A3-11B5B Step 1 — Construct 3 joint nested k20 subset k200 subset k600=B600 assignments.

Strictly drawn from repaired v2 B600 blocks (nested_inventories_20fit_v2.json).
Prefers retaining k200=B200 where feasible.
Enforces exact speaker balance (1/10/30 per fit speaker), exact cmd/col incidence
(10/100/300 each), exact <=3/100 (0.03) 4-state categorical constraints, exact ln(2)
additive convexity certificates, and identical B600 background inventory.
Attempts 3 distinct assignments minimizing k20 block overlap with prior assignments.
Zero relaxation; reports exact HiGHS status & overlap matrix.
"""
from __future__ import annotations

import collections
from fractions import Fraction
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, lil_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11a_r3_build as r3
import a3_11b0_build_pilot_blocks as b1
import a3_11b4_build_inventories as b4inv
import a3_11b5a_build_full as b5f

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
B5B = os.path.join(DATA, "paper_a-a3_11b5b")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")

ATTRS = b1.ATTRS


def blk_sig(b: dict) -> tuple:
    return (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))


def solve_k20_from_pool(
    pool_blks: list[dict],
    raw_media: dict,
    fit_spks: list[str],
    overlap_cost: np.ndarray,
    time_limit: int = 60,
) -> tuple[list[int], dict]:
    m = len(pool_blks)
    cand_mc = np.stack([b1.block_match_counts(b, raw_media) for b in pool_blks], axis=0)
    bnds = b1.exact_integer_bounds(20)
    tgt_inc = 10  # (20 * 2) // 4

    rows_A, lb, ub = [], [], []
    def add(e, lo, hi):
        rows_A.append(e); lb.append(lo); ub.append(hi)

    by_spk = collections.defaultdict(list)
    for j, b in enumerate(pool_blks):
        by_spk[b["spk"]].append(j)
    for s in fit_spks:
        add([(j, 1.0) for j in by_spk[s]], 1.0, 1.0)
    for c in r3.COMMANDS:
        add([(j, 1.0) for j, b in enumerate(pool_blks) if c in b["cmd_pair"]], float(tgt_inc), float(tgt_inc))
    for k in r3.COLORS:
        add([(j, 1.0) for j, b in enumerate(pool_blks) if k in b["col_pair"]], float(tgt_inc), float(tgt_inc))
    for si in range(4):
        for ai, attr in enumerate(ATTRS):
            lo, hi = bnds[attr]
            col = cand_mc[:, si, ai]
            nz = np.nonzero(col)[0]
            add([(int(j), float(col[j])) for j in nz], float(lo), float(hi))

    A = lil_matrix((len(rows_A), m), dtype=np.float64)
    for ri, ents in enumerate(rows_A):
        for ci, val in ents:
            A[ri, ci] = val
    ts = time.time()
    res = milp(
        c=overlap_cost.astype(np.float64),
        integrality=np.ones(m, dtype=np.int64),
        bounds=Bounds(np.zeros(m), np.ones(m)),
        constraints=LinearConstraint(csc_matrix(A), lb, ub),
        options={"time_limit": time_limit, "presolve": True},
    )
    info = {
        "pool_size": m,
        "rows": len(rows_A),
        "success": bool(res.success),
        "status": int(res.status),
        "msg": str(res.message),
        "solve_time_s": round(time.time() - ts, 3),
        "overlap_obj_val": float(res.fun) if (res.success and res.fun is not None) else None,
    }
    if not res.success or res.x is None:
        return [], info
    picked = [j for j in range(m) if res.x[j] > 0.5]
    assert len(picked) == 20
    return picked, info


def main() -> None:
    t0 = time.time()
    os.makedirs(B5B, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_V2))
    fit20 = sorted(man["fit_speakers"], key=lambda x: int(x[1:]))
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}

    b200 = man["inventories"]["B200"]
    b600 = man["inventories"]["B600"]
    assert len(b200) == 200 and len(b600) == 600
    b200_sigs = {blk_sig(b) for b in b200}
    b600_sigs = {blk_sig(b) for b in b600}
    assert b200_sigs.issubset(b600_sigs)

    # First check: retain k200 = B200 strictly, draw 3 min-overlap k20 assignments from B200
    assignments = []
    used_in_k20 = np.zeros(len(b200), dtype=np.float64)
    all_b200_ok = True
    for a_idx in range(3):
        picked, info = solve_k20_from_pool(b200, raw_media, fit20, overlap_cost=used_in_k20.copy(), time_limit=60)
        if not info["success"]:
            all_b200_ok = False
            assignments.append({"assignment_id": a_idx, "source_k200": "B200", "feasible": False, "solve_info": info})
            print(f"  [assign {a_idx}] k20 inside B200: INFEASIBLE ({info['msg']})", flush=True)
            break
        k20_blks = [b200[j] for j in picked]
        k20_sigs = {blk_sig(b) for b in k20_blks}
        aud20 = b4inv.exact_audit_blocks(k20_blks, raw_media)
        cvx20 = b5f.verify_convexity_cert(k20_blks, raw_media)
        assert aud20["passes_03_exact"] is True and cvx20["exact_ln2_certified"] is True
        assert k20_sigs.issubset(b200_sigs) and b200_sigs.issubset(b600_sigs)
        for j in picked:
            used_in_k20[j] += 1.0
        assignments.append({
            "assignment_id": a_idx,
            "source_k200": "B200",
            "feasible": True,
            "k20_indices_in_B200": picked,
            "k20_blocks": k20_blks,
            "audit_k20": aud20,
            "convexity_k20": cvx20,
            "solve_info": info,
        })
        print(f"  [assign {a_idx}] k20 inside B200: OK (overlap_prev={info['overlap_obj_val']}, max_dev={aud20['max_abs_dev_float']:.5f}, t={info['solve_time_s']}s)", flush=True)

    # Pairwise block & recording overlap matrix across the 3 k20 assignments
    overlap_blks = {}
    overlap_recs = {}
    if all_b200_ok and len(assignments) == 3:
        for i in range(3):
            si = {blk_sig(b) for b in assignments[i]["k20_blocks"]}
            ri = {(b["spk"], rc["code"]) for b in assignments[i]["k20_blocks"] for cl in b["cells"].values() for rc in cl}
            for j in range(i + 1, 3):
                sj = {blk_sig(b) for b in assignments[j]["k20_blocks"]}
                rj = {(b["spk"], rc["code"]) for b in assignments[j]["k20_blocks"] for cl in b["cells"].values() for rc in cl}
                overlap_blks[f"a{i}_vs_a{j}"] = len(si & sj)
                overlap_recs[f"a{i}_vs_a{j}"] = len(ri & rj)

    # Audit k200=B200 and k600=B600 once
    aud200 = b4inv.exact_audit_blocks(b200, raw_media)
    cvx200 = b5f.verify_convexity_cert(b200, raw_media)
    aud600 = b4inv.exact_audit_blocks(b600, raw_media)
    cvx600 = b5f.verify_convexity_cert(b600, raw_media)

    # Save private full block assignment manifest
    priv_path = os.path.join(B5B, "nested_k_assignments_v1.json")
    json.dump({
        "schema_version": "paper_a_a3_11b5b_nested_k_v1",
        "date": "2026-12-29",
        "source_manifest_v2": MAN_V2,
        "k200_equals_B200": True,
        "k600_equals_B600": True,
        "assignments": [
            {
                "assignment_id": a["assignment_id"],
                "feasible": a["feasible"],
                "k20_indices_in_B200": a.get("k20_indices_in_B200", []),
                "k20_blocks": a.get("k20_blocks", []),
            }
            for a in assignments
        ],
    }, open(priv_path, "w"), indent=2, sort_keys=True)

    # Save public-safe summary receipt
    rcpt = {
        "schema_version": "paper_a_a3_11b5b_nested_k_receipt_v1",
        "status": "A3_11B5B_NESTED_K_3OF3_CERTIFIED" if (all_b200_ok and len(assignments) == 3) else "A3_11B5B_NESTED_K_PARTIAL_OR_INFEASIBLE",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "k200_equals_B200": True,
        "k600_equals_B600": True,
        "all_3_strictly_nested_in_v2_B200_B600": bool(all_b200_ok and len(assignments) == 3),
        "pairwise_k20_block_overlap": overlap_blks,
        "pairwise_k20_rec_overlap": overlap_recs,
        "k200_audit": {"n_blocks": aud200["n_blocks"], "max_abs_dev_exact": aud200["max_abs_dev_exact"], "passes_03_exact": aud200["passes_03_exact"], "exact_ln2_certified": cvx200["exact_ln2_certified"]},
        "k600_audit": {"n_blocks": aud600["n_blocks"], "max_abs_dev_exact": aud600["max_abs_dev_exact"], "passes_03_exact": aud600["passes_03_exact"], "exact_ln2_certified": cvx600["exact_ln2_certified"]},
        "assignments_summary": [
            {
                "assignment_id": a["assignment_id"],
                "feasible": a["feasible"],
                "solve_info": a["solve_info"],
                "k20_max_abs_dev_exact": a["audit_k20"]["max_abs_dev_exact"] if a["feasible"] else None,
                "k20_passes_03_exact": a["audit_k20"]["passes_03_exact"] if a["feasible"] else False,
                "k20_exact_ln2_certified": a["convexity_k20"]["exact_ln2_certified"] if a["feasible"] else False,
            }
            for a in assignments
        ],
        "private_manifest_path": priv_path,
    }
    out_r = os.path.join(R, "A3_11B5B_NESTED_K_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (status={rcpt['status']}, overlap_blks={overlap_blks})")


if __name__ == "__main__":
    main()
