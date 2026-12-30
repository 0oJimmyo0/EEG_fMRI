"""A3-11C0 Tasks 2–5 — Joint pairing MILP (A,B), 240 planned runs, and frozen confirmatory protocol.

CPU-only. ZERO downloads, ZERO extraction, ZERO training, ZERO model scoring, ZERO sealed access.
"""
from __future__ import annotations

import collections
from fractions import Fraction
import hashlib
import itertools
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

import a3_11b5b_r_pairing_feas as pf

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
B5B = os.path.join(DATA, "paper_a-a3_11b5b")
C0 = os.path.join(DATA, "paper_a-a3_11c0")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")

ATTRS = pf.ATTRS
CHANCE = pf.CHANCE
THRESH = pf.THRESH
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
ALPHAS = [0.01, 0.10]
DIST_LEVELS = ["k20_a0", "k20_a1", "k20_a2", "k200", "k600"]
SCHEDULES = ["AA", "BB", "AB", "BA"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def exact_bounds_for_denom(denom: int) -> dict[str, tuple[int, int]]:
    out = {}
    for attr in ATTRS:
        ch = CHANCE[attr]
        lo_f = (ch - THRESH) * denom
        hi_f = (ch + THRESH) * denom
        lo = int(np.ceil(lo_f.numerator / lo_f.denominator))
        while Fraction(lo, denom) < ch - THRESH:
            lo += 1
        hi = int(np.floor(hi_f.numerator / hi_f.denominator))
        while Fraction(hi, denom) > ch + THRESH:
            hi -= 1
        out[attr] = (lo, hi)
    return out


def solve_joint_ab(b600: list[dict], raw_media: dict) -> tuple[list[int], list[int], dict]:
    """Variables: [A_0..A_{n-1}, B_0..B_{n-1}, d_0..d_{n-1}] (3n binaries) + optional m scalar."""
    n = len(b600)
    assert n == 600
    mc0 = np.zeros((n, 2, 4), dtype=np.int64)
    mc1 = np.zeros((n, 2, 4), dtype=np.int64)
    for bi, blk in enumerate(b600):
        for r in pf.q1_matching_rows(blk, raw_media, "M0"):
            si = 0 if r["state"] == "01" else 1
            for ai, attr in enumerate(ATTRS):
                mc0[bi, si, ai] += int(r["a"][attr] == r["v"][attr])
        for r in pf.q1_matching_rows(blk, raw_media, "M1"):
            si = 0 if r["state"] == "01" else 1
            for ai, attr in enumerate(ATTRS):
                mc1[bi, si, ai] += int(r["a"][attr] == r["v"][attr])
    mc0 //= 2
    mc1 //= 2
    diff = mc1 - mc0
    base = mc0.sum(axis=0)  # (2, 4)
    bnds = exact_bounds_for_denom(4 * n)

    by_spk = collections.defaultdict(list)
    for bi, blk in enumerate(b600):
        by_spk[blk["spk"]].append(bi)
    spks = sorted(by_spk.keys(), key=lambda x: int(x[1:]))

    # Build base constraint matrix over 3n + 1 vars: A (0..n-1), B (n..2n-1), d (2n..3n-1), m (3n)
    n_vars = 3 * n + 1
    rows_A, lb, ub = [], [], []
    def add(ents, lo, hi):
        rows_A.append(ents); lb.append(lo); ub.append(hi)

    # Speaker balance: 15 M1 + 15 M0 per speaker for both A and B
    for sp in spks:
        idxs = by_spk[sp]
        add([(j, 1.0) for j in idxs], 15.0, 15.0)
        add([(n + j, 1.0) for j in idxs], 15.0, 15.0)

    # Exact <= 3/100 nuisance constraints for BOTH A and B independently
    for off in (0, n):
        for si in range(2):
            for ai, attr in enumerate(ATTRS):
                lo, hi = bnds[attr]
                nz = np.nonzero(diff[:, si, ai])[0]
                add([(off + int(j), float(diff[j, si, ai])) for j in nz], float(lo - int(base[si, ai])), float(hi - int(base[si, ai])))

    # Exact XOR linearization: d_b = XOR(A_b, B_b)
    for j in range(n):
        # d_j <= A_j + B_j  => d_j - A_j - B_j <= 0
        add([(2 * n + j, 1.0), (j, -1.0), (n + j, -1.0)], -np.inf, 0.0)
        # d_j <= 2 - A_j - B_j => d_j + A_j + B_j <= 2
        add([(2 * n + j, 1.0), (j, 1.0), (n + j, 1.0)], -np.inf, 2.0)
        # d_j >= A_j - B_j => d_j - A_j + B_j >= 0
        add([(2 * n + j, 1.0), (j, -1.0), (n + j, 1.0)], 0.0, np.inf)
        # d_j >= B_j - A_j => d_j + A_j - B_j >= 0
        add([(2 * n + j, 1.0), (j, 1.0), (n + j, -1.0)], 0.0, np.inf)

    # Stage 1: maximize D = sum_b d_b (minimize -sum d_b)
    A_mat = lil_matrix((len(rows_A), n_vars), dtype=np.float64)
    for ri, ents in enumerate(rows_A):
        for ci, val in ents:
            A_mat[ri, ci] = val
    integrality = np.ones(n_vars, dtype=np.int64)
    integrality[3 * n] = 0  # m continuous/integer bound
    var_lb = np.zeros(n_vars, dtype=np.float64)
    var_ub = np.ones(n_vars, dtype=np.float64)
    var_ub[3 * n] = 30.0
    c1 = np.zeros(n_vars, dtype=np.float64)
    c1[2 * n:3 * n] = -1.0

    ts1 = time.time()
    res1 = milp(
        c=c1,
        integrality=integrality,
        bounds=Bounds(var_lb, var_ub),
        constraints=LinearConstraint(csc_matrix(A_mat), lb, ub),
        options={"time_limit": 90, "presolve": True},
    )
    s1_time = round(time.time() - ts1, 3)
    s1_info = {
        "success": bool(res1.success),
        "status": int(res1.status),
        "msg": str(res1.message),
        "solve_time_s": s1_time,
        "D_opt": int(round(-res1.fun)) if (res1.success and res1.fun is not None) else None,
        "mip_gap": float(res1.mip_gap) if hasattr(res1, "mip_gap") and res1.mip_gap is not None else None,
    }
    if not res1.success or res1.x is None:
        return [], [], {"stage1": s1_info, "used_fallback": True}

    D_star = int(round(-res1.fun))

    # Stage 2: fix D = D_star, maximize m = min_s sum_{b in s} d_b
    rows2 = list(rows_A)
    lb2 = list(lb)
    ub2 = list(ub)
    rows2.append([(2 * n + j, 1.0) for j in range(n)])
    lb2.append(float(D_star))
    ub2.append(float(D_star))
    for sp in spks:
        idxs = by_spk[sp]
        rows2.append([(2 * n + j, 1.0) for j in idxs] + [(3 * n, -1.0)])
        lb2.append(0.0)
        ub2.append(np.inf)

    A_mat2 = lil_matrix((len(rows2), n_vars), dtype=np.float64)
    for ri, ents in enumerate(rows2):
        for ci, val in ents:
            A_mat2[ri, ci] = val
    c2 = np.zeros(n_vars, dtype=np.float64)
    c2[3 * n] = -1.0

    ts2 = time.time()
    res2 = milp(
        c=c2,
        integrality=integrality,
        bounds=Bounds(var_lb, var_ub),
        constraints=LinearConstraint(csc_matrix(A_mat2), lb2, ub2),
        options={"time_limit": 60, "presolve": True},
    )
    s2_time = round(time.time() - ts2, 3)
    use_res = res2 if (res2.success and res2.x is not None) else res1
    A_bin = [1 if use_res.x[j] > 0.5 else 0 for j in range(n)]
    B_bin = [1 if use_res.x[n + j] > 0.5 else 0 for j in range(n)]
    D_actual = sum(1 for a, b in zip(A_bin, B_bin) if a != b)
    per_spk_d = {sp: sum(1 for j in by_spk[sp] if A_bin[j] != B_bin[j]) for sp in spks}
    s2_info = {
        "success": bool(res2.success),
        "status": int(res2.status),
        "msg": str(res2.message),
        "solve_time_s": s2_time,
        "min_spk_disagreement": min(per_spk_d.values()),
        "max_spk_disagreement": max(per_spk_d.values()),
        "per_speaker_D": per_spk_d,
        "D_verified": D_actual,
    }
    return A_bin, B_bin, {"stage1": s1_info, "stage2": s2_info, "used_fallback": False}


def main() -> None:
    t0 = time.time()
    os.makedirs(C0, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_V2))
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    b600 = man["inventories"]["B600"]
    m0_rows = [pf.q1_matching_rows(b, raw_media, "M0") for b in b600]
    m1_rows = [pf.q1_matching_rows(b, raw_media, "M1") for b in b600]

    # Task 2: Joint pairing MILP for (A, B)
    A_bin, B_bin, milp_diag = solve_joint_ab(b600, raw_media)
    assert not milp_diag["used_fallback"], f"Joint MILP failed: {milp_diag}"
    D_star = milp_diag["stage2"]["D_verified"]
    print(f"JOINT MILP (A,B): D*={D_star}/600, min_spk_D={milp_diag['stage2']['min_spk_disagreement']}, max_spk_D={milp_diag['stage2']['max_spk_disagreement']}", flush=True)

    a_rows = [m1_rows[i] if A_bin[i] == 1 else m0_rows[i] for i in range(600)]
    b_rows = [m1_rows[i] if B_bin[i] == 1 else m0_rows[i] for i in range(600)]

    aud_AA = pf.audit_schedule("AA", [r + r for r in a_rows], b600, raw_media)
    aud_BB = pf.audit_schedule("BB", [r + r for r in b_rows], b600, raw_media)
    aud_AB = pf.audit_schedule("AB", [x + y for x, y in zip(a_rows, b_rows)], b600, raw_media)
    aud_BA = pf.audit_schedule("BA", [y + x for x, y in zip(a_rows, b_rows)], b600, raw_media)

    assert aud_AA["passes_03_exact"] and aud_BB["passes_03_exact"] and aud_AB["passes_03_exact"] and aud_BA["passes_03_exact"]
    assert aud_AA["unique_directed_pairs"] == 9600 and aud_BB["unique_directed_pairs"] == 9600
    assert aud_AB["unique_directed_pairs"] == 9600 + 16 * D_star
    assert aud_BA["unique_directed_pairs"] == 9600 + 16 * D_star
    for aud in (aud_AA, aud_BB, aud_AB, aud_BA):
        assert aud["total_presentations"] == 19200
        assert aud["audio_inc_per_rec_set"] == [4] and aud["video_inc_per_rec_set"] == [4]
        assert aud["zero_self_pairs"] and aud["q0_disjoint"] and aud["additive_ln2_certified"]

    pair_path = os.path.join(C0, "joint_pairing_ab_v1.json")
    json.dump({
        "schema_version": "paper_a_a3_11c0_joint_pairing_ab_v1",
        "date": "2026-12-29",
        "A_bin": A_bin,
        "B_bin": B_bin,
        "D_opt": D_star,
        "per_speaker_D": milp_diag["stage2"]["per_speaker_D"],
    }, open(pair_path, "w"), indent=2, sort_keys=True)
    pair_sha = sha256_file(pair_path)

    # Tasks 3 & 4: Enumerate exact 240 planned runs (200 primary + 40 mechanism)
    primary_runs = [
        {"run_id": f"pri__{dl}__{t}__{d}__a{a}_s{s}", "family": "primary", "dist_level": dl, "target": t, "direction": d, "alpha": a, "seed": s, "primary_updates": 80, "trajectory_updates": [40, 120], "bg_rows_per_upd": 960, "dist_rows_per_upd": 960}
        for dl in DIST_LEVELS for t in TARGETS for d in DIRECTIONS for a in ALPHAS for s in SEEDS
    ]
    assert len(primary_runs) == 200
    mech_runs = [
        {"run_id": f"mech__{sc}__{t}__a0.1_s{s}", "family": "mechanism", "schedule": sc, "target": t, "direction": "q0_bg_q1_dist", "alpha": 0.10, "seed": s, "primary_updates": 80, "visits_per_blk_at_u80": 8, "alt_counts_at_u80": "8+0" if sc in ("AA", "BB") else "4+4"}
        for sc in SCHEDULES for t in TARGETS for s in SEEDS
    ]
    assert len(mech_runs) == 40
    all_runs = primary_runs + mech_runs
    assert len(all_runs) == 240 and len({r["run_id"] for r in all_runs}) == 240

    runs_path = os.path.join(C0, "planned_runs_240_v1.json")
    json.dump({"n_primary": 200, "n_mechanism": 40, "n_total": 240, "runs": all_runs}, open(runs_path, "w"), indent=2, sort_keys=True)
    runs_sha = sha256_file(runs_path)

    # Task 5: Freeze final machine-readable confirmatory protocol
    proto_path = os.path.join(P, "A3_11C0_FROZEN_PROTOCOL.json")
    proto = {
        "schema_version": "paper_a_a3_11c0_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_11C_TRAINING",
        "date": "2026-12-29",
        "branch": "codex/acmmm-audit",
        "starting_head": "84c46138701b692feab2b8168775a46cf9f39dd2",
        "rules_freeze_commit": "94ddcbf7763a3eb4e9f668be2042e4dd135421b9",
        "seeds": SEEDS,
        "joint_pairing_ab": {
            "artifact": "paper_a-a3_11c0/joint_pairing_ab_v1.json",
            "sha256": pair_sha,
            "D_opt": D_star,
            "min_spk_disagreement": milp_diag["stage2"]["min_spk_disagreement"],
            "max_spk_disagreement": milp_diag["stage2"]["max_spk_disagreement"],
            "AA_max_abs_dev": aud_AA["max_abs_dev_exact"],
            "BB_max_abs_dev": aud_BB["max_abs_dev_exact"],
            "AB_max_abs_dev": aud_AB["max_abs_dev_exact"],
            "BA_max_abs_dev": aud_BA["max_abs_dev_exact"],
            "diverse_unique_directed_pairs": 9600 + 16 * D_star,
            "repeated_unique_directed_pairs": 9600,
        },
        "planned_runs": {
            "artifact": "paper_a-a3_11c0/planned_runs_240_v1.json",
            "sha256": runs_sha,
            "n_primary": 200,
            "n_mechanism": 40,
            "n_total": 240,
        },
        "primary_design": {
            "background": "B600 fixed",
            "dist_levels": DIST_LEVELS,
            "targets": TARGETS,
            "directions": DIRECTIONS,
            "alphas": ALPHAS,
            "model": "B5B frozen raw PCA128 + fit-only video std, make_asym_model(h=64), AdamW(lr=0.001, wd=1e-4)",
            "updates_primary": 80,
            "updates_secondary_trajectory": [40, 120],
            "stream_batch": "3 complete blocks/speaker/stream/update (60 blocks x 16 rows/stream = 960 rows/stream)",
            "loss": "(1 - alpha) * CE_bg + alpha * CE_dist (independent stream means)",
            "per_block_visits_at_u80": {"k20": 240, "k200": 24, "k600": 8},
            "within_update_k20_repetition_note": "Each k20 assignment has 1 block/speaker; sampling 3 complete blocks/speaker/update repeats each k20 block 3x within every update (240 total visits at update 80).",
        },
        "mechanism_design": {
            "background": "q0",
            "distinguishing": "q1",
            "inventory": "B600",
            "alpha": 0.10,
            "targets": TARGETS,
            "schedules": SCHEDULES,
            "per_block_visit_alternation": "AA all A, BB all B, AB alternating A/B, BA alternating B/A (8 visits/block at u80; 4+4 for AB/BA)",
        },
        "statistical_analysis": {
            "primary_metric": "speaker-macro distinguishing accuracy",
            "within_speaker_aggregation": "average seeds and k20 assignments within speaker first; equal target/direction averaging for primary",
            "hypotheses": {
                "H1": "k600 - k20 at alpha=0.10",
                "H2": "alpha=0.10 - alpha=0.01 at k20",
                "H3": "(k600 - k20 at alpha=0.10) - (k600 - k20 at alpha=0.01)",
                "H4": "(AB + BA - AA - BB) / 2 averaged across targets",
            },
            "family_wise_error": "Joint Holm-4 across H1..H4",
            "inference": "two-sided paired speaker t inference, 95% CIs, exact 1024 sign-flip sensitivity (n=10 eval speakers), LOSO, 5pp practical reference",
            "secondary_diagnostics": ["raw NLL", "raw U = ln(2) - NLL", "AUROC", "background performance", "train acquisition", "unselected-block transfer", "confidence", "trajectory u40/u80/u120"],
        },
        "sealed_evaluation_policy": {
            "sealed_eval_speakers_count": 10,
            "speaker_ids_not_accessed_during_c0": True,
            "mapping_rule": "Reconstruct exact 1,000/1,000 media->align bijection per speaker from raw archive filename inventories before any extraction; enforce unique injection and 6-char lexical code match.",
            "block_construction_rule": "Apply identical recording-disjoint 2x2x2 natural block packing + exact <=3/100 nuisance verification + additive ln(2) convexity certificate; no adaptive exclusions or threshold relaxation.",
            "failure_handling": "Exclude only physically truncated/unreadable source files (e.g. <200 KB header-truncated .mpg like fit speaker s8) prior to block construction using an outcome-blind pre-check receipt; stop and report if any speaker lacks feasible blocks.",
        },
    }
    json.dump(proto, open(proto_path, "w"), indent=2, sort_keys=True)
    proto_sha = sha256_file(proto_path)

    rcpt = {
        "schema_version": "paper_a_a3_11c0_build_receipt_v1",
        "status": "A3_11C0_CONSTRUCTION_AND_PROTOCOL_FROZEN",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "protocol_sha256": proto_sha,
        "joint_pairing_sha256": pair_sha,
        "planned_runs_sha256": runs_sha,
        "milp_diagnostics": milp_diag,
        "schedule_audits": {
            "AA": {k: aud_AA[k] for k in ("total_presentations", "unique_directed_pairs", "audio_inc_per_rec_set", "video_inc_per_rec_set", "zero_self_pairs", "q0_disjoint", "additive_ln2_certified", "max_abs_dev_exact", "max_abs_dev_float", "passes_03_exact", "worst_nuisance")},
            "BB": {k: aud_BB[k] for k in ("total_presentations", "unique_directed_pairs", "audio_inc_per_rec_set", "video_inc_per_rec_set", "zero_self_pairs", "q0_disjoint", "additive_ln2_certified", "max_abs_dev_exact", "max_abs_dev_float", "passes_03_exact", "worst_nuisance")},
            "AB": {k: aud_AB[k] for k in ("total_presentations", "unique_directed_pairs", "audio_inc_per_rec_set", "video_inc_per_rec_set", "zero_self_pairs", "q0_disjoint", "additive_ln2_certified", "max_abs_dev_exact", "max_abs_dev_float", "passes_03_exact", "worst_nuisance")},
            "BA": {k: aud_BA[k] for k in ("total_presentations", "unique_directed_pairs", "audio_inc_per_rec_set", "video_inc_per_rec_set", "zero_self_pairs", "q0_disjoint", "additive_ln2_certified", "max_abs_dev_exact", "max_abs_dev_float", "passes_03_exact", "worst_nuisance")},
        },
        "n_primary_runs": 200,
        "n_mechanism_runs": 40,
        "n_total_runs": 240,
    }
    out_r = os.path.join(R, "A3_11C0_BUILD_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {proto_path} (SHA={proto_sha})")
    print(f"Wrote {out_r} (D*={D_star}, elapsed={rcpt['elapsed_s']}s)")


if __name__ == "__main__":
    main()
