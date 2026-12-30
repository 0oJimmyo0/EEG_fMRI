"""A3-11B5B-R Task 3 — Outcome-blind q1 pairing feasibility (M0 same-index vs M1 opposite-index).

ZERO model training, ZERO outcomes, ZERO distinguishing-budget evaluation.
Operates strictly on repaired v2 B600 metadata (600 blocks, 20 fit speakers, 30 blks/spk).

For q1 states 01 and 10 (cell pairs (0,1),(2,3) and (0,2),(1,3)), both orientations:
  - M0: same-index matching (C[i][0]<->C[j][0], C[i][1]<->C[j][1]) -> 16 directed rows/blk
  - M1: opposite-index matching (C[i][0]<->C[j][1], C[i][1]<->C[j][0]) -> 16 directed rows/blk
Compares exposure-matched 32-row/block q1 schedules:
  - M0/M0 repeated (32 presentations/blk, 16 unique directed pairs/blk)
  - M1/M1 repeated (32 presentations/blk, 16 unique directed pairs/blk)
  - M0/M1 diverse  (32 presentations/blk, 32 unique directed pairs/blk)
Certifies identical per-recording audio/video incidence, label/state counts, abstract 16-rule
risks, additive ln(2), total presentations, zero self-pairs, q0 disjointness, and exact
<=3/100 (0.03) nuisance constraints using Fraction arithmetic.
If M1 or M0/M1 exceeds 3/100, runs HiGHS MILP for deterministic per-block counterbalanced
M0/M1 choices without relaxation. Documents q0 state 00 structural limitation separately.
"""
from __future__ import annotations

import collections
from fractions import Fraction
import json
import os
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, lil_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
MAN_V2 = os.path.join(DATA, "paper_a-a3_11b5a", "nested_inventories_20fit_v2.json")

ATTRS = ("prep", "let", "dig", "adv")
CHANCE = {"prep": Fraction(1, 4), "let": Fraction(1, 25), "dig": Fraction(1, 10), "adv": Fraction(1, 4)}
THRESH = Fraction(3, 100)


def block_cells(blk: dict, raw_media: dict) -> list[list[dict]]:
    c0, c1 = blk["cmd_pair"]
    k0, k1 = blk["col_pair"]
    return [[raw_media[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]


def q0_directed_pairs(C: list[list[dict]]) -> set[tuple[str, str]]:
    out = set()
    for ci in range(4):
        out.add((C[ci][0]["code"], C[ci][1]["code"]))
        out.add((C[ci][1]["code"], C[ci][0]["code"]))
    for (i, j) in ((0, 3), (1, 2)):
        for ri in (0, 1):
            out.add((C[i][ri]["code"], C[j][ri]["code"]))
            out.add((C[j][ri]["code"], C[i][ri]["code"]))
    return out


def q1_matching_rows(blk: dict, raw_media: dict, mode: str) -> list[dict]:
    """mode in ('M0', 'M1'); returns 16 directed rows (8 for state 01, 8 for state 10)."""
    C = block_cells(blk, raw_media)
    rows = []
    for st, pairs in (("01", ((0, 1), (2, 3))), ("10", ((0, 2), (1, 3)))):
        for (i, j) in pairs:
            idx_pairs = ((0, 0), (1, 1)) if mode == "M0" else ((0, 1), (1, 0))
            for ri, rj in idx_pairs:
                ra, rv = C[i][ri], C[j][rj]
                for xa, xv in ((ra, rv), (rv, ra)):
                    yc, yk = int(xa["cmd"] != xv["cmd"]), int(xa["col"] != xv["col"])
                    assert f"{yc}{yk}" == st and xa["code"] != xv["code"]
                    rows.append({"spk": blk["spk"], "a": xa, "v": xv, "state": st, "yC": yc, "yK": yk})
    return rows


def audit_schedule(name: str, per_blk_rows: list[list[dict]], b600_blks: list[dict], raw_media: dict) -> dict:
    total_pres = 0
    uniq_dir = set()
    n_self = 0
    n_q0_overlap = 0
    st_cnt = collections.Counter()
    lbl_cnt = {"yC": collections.Counter(), "yK": collections.Counter()}
    a_inc = collections.Counter()
    v_inc = collections.Counter()
    mc = collections.Counter()

    for blk, rows in zip(b600_blks, per_blk_rows):
        q0_set = q0_directed_pairs(block_cells(blk, raw_media))
        for r in rows:
            total_pres += 1
            ac, vc = r["a"]["code"], r["v"]["code"]
            if ac == vc:
                n_self += 1
            if (ac, vc) in q0_set:
                n_q0_overlap += 1
            uniq_dir.add((r["spk"], ac, vc))
            st_cnt[r["state"]] += 1
            lbl_cnt["yC"][r["yC"]] += 1
            lbl_cnt["yK"][r["yK"]] += 1
            a_inc[(r["spk"], ac)] += 1
            v_inc[(r["spk"], vc)] += 1
            for attr in ATTRS:
                if r["a"][attr] == r["v"][attr]:
                    mc[(r["state"], attr)] += 1

    # Exact nuisance check on each state (01, 10)
    per_state_denom = total_pres // 2
    max_dev = Fraction(0)
    worst = None
    nuis_detail = {}
    for st in ("01", "10"):
        nuis_detail[st] = {}
        for attr in ATTRS:
            frac = Fraction(mc[(st, attr)], per_state_denom)
            dev = abs(frac - CHANCE[attr])
            nuis_detail[st][attr] = {"num": mc[(st, attr)], "den": per_state_denom, "abs_dev": float(dev), "passes_03": dev <= THRESH}
            if dev > max_dev:
                max_dev = dev
                worst = {"state": st, "attr": attr, "num": mc[(st, attr)], "den": per_state_denom, "abs_dev_exact": f"{dev.numerator}/{dev.denominator}", "abs_dev_float": float(dev)}

    # Check exact additive ln(2) convexity certificate (per-rec balanced label incidence in both slots)
    max_grad = 0.0
    for target in ("yC", "yK"):
        for slot in ("a", "v"):
            sums = collections.defaultdict(lambda: [0, 0])
            for rows in per_blk_rows:
                for r in rows:
                    sums[(r["spk"], r[slot]["code"])][r[target]] += 1
            for c0, c1 in sums.values():
                max_grad = max(max_grad, abs(c0 - c1) / (c0 + c1))

    return {
        "name": name,
        "total_presentations": total_pres,
        "unique_directed_pairs": len(uniq_dir),
        "zero_self_pairs": n_self == 0,
        "q0_disjoint": n_q0_overlap == 0,
        "state_counts": dict(st_cnt),
        "yC_counts": dict(lbl_cnt["yC"]),
        "yK_counts": dict(lbl_cnt["yK"]),
        "audio_inc_per_rec_set": sorted(set(a_inc.values())),
        "video_inc_per_rec_set": sorted(set(v_inc.values())),
        "n_unique_recs_a": len(a_inc),
        "n_unique_recs_v": len(v_inc),
        "additive_ln2_max_abs_grad": max_grad,
        "additive_ln2_certified": max_grad == 0.0,
        "abstract_16rule_risk_uniform_ln2": float(np.log(2.0)),
        "max_abs_dev_exact": f"{max_dev.numerator}/{max_dev.denominator}",
        "max_abs_dev_float": float(max_dev),
        "passes_03_exact": max_dev <= THRESH,
        "worst_nuisance": worst,
        "nuisance_detail": nuis_detail,
    }


def solve_counterbalanced_milp(b600_blks: list[dict], raw_media: dict) -> tuple[list[int], dict]:
    """Choose z_b in {0 (M0), 1 (M1)} per block so the 600-block alternative satisfies <=3/100 exact."""
    n = len(b600_blks)
    # Count unordered matches (dir // 2) per block, state, attr for M0 and M1
    mc0 = np.zeros((n, 2, 4), dtype=np.int64)
    mc1 = np.zeros((n, 2, 4), dtype=np.int64)
    for bi, blk in enumerate(b600_blks):
        for r in q1_matching_rows(blk, raw_media, "M0"):
            si = 0 if r["state"] == "01" else 1
            for ai, attr in enumerate(ATTRS):
                mc0[bi, si, ai] += int(r["a"][attr] == r["v"][attr])
        for r in q1_matching_rows(blk, raw_media, "M1"):
            si = 0 if r["state"] == "01" else 1
            for ai, attr in enumerate(ATTRS):
                mc1[bi, si, ai] += int(r["a"][attr] == r["v"][attr])
    mc0 //= 2
    mc1 //= 2

    # Each block gives 4 unordered pairs per state -> denom = 4 * n = 2400
    denom = 4 * n
    rows_A, lb, ub = [], [], []
    def add(ents, lo, hi):
        rows_A.append(ents); lb.append(lo); ub.append(hi)

    # Require exact 50/50 balance (300 M1 blocks, 300 M0 blocks) AND 15 M1 per speaker
    by_spk = collections.defaultdict(list)
    for bi, blk in enumerate(b600_blks):
        by_spk[blk["spk"]].append(bi)
    for sp, idxs in by_spk.items():
        add([(j, 1.0) for j in idxs], 15.0, 15.0)

    # Exact <= 3/100 for chosen schedule: sum_b (mc0[b] + z_b * (mc1[b] - mc0[b])) in [lo, hi]
    for si in range(2):
        for ai, attr in enumerate(ATTRS):
            ch = CHANCE[attr]
            lo_f = (ch - THRESH) * denom
            hi_f = (ch + THRESH) * denom
            lo = int(np.ceil(lo_f.numerator / lo_f.denominator))
            while Fraction(lo, denom) < ch - THRESH:
                lo += 1
            hi = int(np.floor(hi_f.numerator / hi_f.denominator))
            while Fraction(hi, denom) > ch + THRESH:
                hi -= 1
            base = int(mc0[:, si, ai].sum())
            diff = mc1[:, si, ai] - mc0[:, si, ai]
            nz = np.nonzero(diff)[0]
            add([(int(j), float(diff[j])) for j in nz], float(lo - base), float(hi - base))

    A = lil_matrix((len(rows_A), n), dtype=np.float64)
    for ri, ents in enumerate(rows_A):
        for ci, val in ents:
            A[ri, ci] = val
    ts = time.time()
    res = milp(
        c=np.zeros(n, dtype=np.float64),
        integrality=np.ones(n, dtype=np.int64),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(csc_matrix(A), lb, ub),
        options={"time_limit": 60, "presolve": True},
    )
    info = {
        "n_blocks": n,
        "success": bool(res.success),
        "status": int(res.status),
        "msg": str(res.message),
        "solve_time_s": round(time.time() - ts, 3),
    }
    if not res.success or res.x is None:
        return [], info
    z = [1 if res.x[j] > 0.5 else 0 for j in range(n)]
    info["n_m1_blocks"] = int(sum(z))
    info["n_m0_blocks"] = int(n - sum(z))
    return z, info


def main() -> None:
    t0 = time.time()
    os.makedirs(R, exist_ok=True)
    man = json.load(open(MAN_V2))
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    b600 = man["inventories"]["B600"]
    assert len(b600) == 600

    m0_rows = [q1_matching_rows(b, raw_media, "M0") for b in b600]
    m1_rows = [q1_matching_rows(b, raw_media, "M1") for b in b600]

    aud_m0_16 = audit_schedule("M0_single_16row", m0_rows, b600, raw_media)
    aud_m1_16 = audit_schedule("M1_single_16row", m1_rows, b600, raw_media)
    aud_m0m0 = audit_schedule("M0_M0_repeated_32row", [r + r for r in m0_rows], b600, raw_media)
    aud_m1m1 = audit_schedule("M1_M1_repeated_32row", [r + r for r in m1_rows], b600, raw_media)
    aud_m0m1 = audit_schedule("M0_M1_diverse_32row", [a + b for a, b in zip(m0_rows, m1_rows)], b600, raw_media)

    milp_info = None
    aud_cb_alt = None
    if not aud_m1_16["passes_03_exact"] or not aud_m0m1["passes_03_exact"]:
        z, milp_info = solve_counterbalanced_milp(b600, raw_media)
        if milp_info["success"]:
            cb_rows = [m1_rows[i] if z[i] == 1 else m0_rows[i] for i in range(len(b600))]
            aud_cb_alt = audit_schedule("MILP_counterbalanced_M0_M1_16row", cb_rows, b600, raw_media)

    # Document exact parity across the three 32-row schedules
    parity_ok = (
        aud_m0m0["total_presentations"] == aud_m1m1["total_presentations"] == aud_m0m1["total_presentations"] == 19200
        and aud_m0m0["unique_directed_pairs"] == aud_m1m1["unique_directed_pairs"] == 9600
        and aud_m0m1["unique_directed_pairs"] == 19200
        and aud_m0m0["state_counts"] == aud_m1m1["state_counts"] == aud_m0m1["state_counts"]
        and aud_m0m0["yC_counts"] == aud_m1m1["yC_counts"] == aud_m0m1["yC_counts"]
        and aud_m0m0["yK_counts"] == aud_m1m1["yK_counts"] == aud_m0m1["yK_counts"]
        and aud_m0m0["audio_inc_per_rec_set"] == aud_m1m1["audio_inc_per_rec_set"] == aud_m0m1["audio_inc_per_rec_set"] == [4]
        and aud_m0m0["video_inc_per_rec_set"] == aud_m1m1["video_inc_per_rec_set"] == aud_m0m1["video_inc_per_rec_set"] == [4]
        and aud_m0m0["additive_ln2_certified"] and aud_m1m1["additive_ln2_certified"] and aud_m0m1["additive_ln2_certified"]
        and aud_m0m0["zero_self_pairs"] and aud_m1m1["zero_self_pairs"] and aud_m0m1["zero_self_pairs"]
        and aud_m0m0["q0_disjoint"] and aud_m1m1["q0_disjoint"] and aud_m0m1["q0_disjoint"]
    )

    rcpt = {
        "schema_version": "paper_a_a3_11b5b_r_pairing_feas_receipt_v1",
        "status": "A3_11B5B_R_PAIRING_FEASIBILITY_VERIFIED" if parity_ok else "A3_11B5B_R_PAIRING_PARITY_FAILED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "exposure_matched_parity_verified": parity_ok,
        "schedules": {
            "M0_single_16row": aud_m0_16,
            "M1_single_16row": aud_m1_16,
            "M0_M0_repeated_32row": aud_m0m0,
            "M1_M1_repeated_32row": aud_m1m1,
            "M0_M1_diverse_32row": aud_m0m1,
        },
        "milp_counterbalanced_needed": milp_info is not None,
        "milp_counterbalanced_info": milp_info,
        "milp_counterbalanced_audit": aud_cb_alt,
        "q0_state_00_structural_limitation": (
            "In each 2x2x2 block, every (cmd, col) cell contains exactly 2 recordings {r0, r1}. "
            "Therefore q0 state 00 has only ONE unordered distinct pair {r0, r1} (two directed rows: "
            "(r0,r1) and (r1,r0)). No distinct alternative same-cell pairing exists without breaking "
            "recording disjointness or increasing cell cardinality above 2."
        ),
        "no_model_outcomes_computed": True,
    }
    out_r = os.path.join(R, "A3_11B5B_R_PAIRING_FEAS_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (parity={parity_ok})")
    for k in ("M0_single_16row", "M1_single_16row", "M0_M0_repeated_32row", "M1_M1_repeated_32row", "M0_M1_diverse_32row"):
        a = rcpt["schedules"][k]
        print(f"  {k:22s}: pres={a['total_presentations']} uniq={a['unique_directed_pairs']} max_dev={a['max_abs_dev_float']:.5f} pass_03={a['passes_03_exact']} ln2={a['additive_ln2_certified']}")
    if aud_cb_alt:
        print(f"  MILP_counterbalanced  : pass_03={aud_cb_alt['passes_03_exact']} max_dev={aud_cb_alt['max_abs_dev_float']:.5f}")


if __name__ == "__main__":
    main()
