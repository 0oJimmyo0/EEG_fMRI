"""A3-11B0 fully crossed pilot block construction and exact-rational nuisance audit.

Uses existing A3-11A-R3/R4 pairing principles:
  - Strictly speaker-disjoint roles: 6 fit speakers, 3 dev speakers, 10 eval speakers sealed.
  - Recording-disjoint 2x2x2 blocks (8 unique recordings/block -> 8 directed rows / 4 unordered pairs per state).
  - Exact command and color incidence balance within each role:
      * fit: 6 speakers x 10 blocks/spk = 60 blocks (30/cmd, 30/col, 480 unique recordings)
      * dev: 3 speakers x  6 blocks/spk = 18 blocks ( 9/cmd,  9/col, 144 unique recordings)
  - Joint binary MILP (scipy.optimize.milp / HiGHS) constraining exact integer unordered-pair
    match counts for prep/let/dig/adv across all 4 states at unrelaxed 0.03 threshold
    using exact Fraction arithmetic (correcting R4 IEEE-754 float boundary reporting
    without modifying any historical R4 artifacts).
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

import a3_11a_r3_build as r3  # reuse verified R3 helpers without modifying R3

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV = os.path.join(DATA, "paper_a-a3_11b0")
SPEC_PATH = os.path.join(P, "A3_11B0_FROZEN_SPEC.json")
R4_RECEIPT_PATH = os.path.join(R, "A3_11A_R4_BUILD_RECEIPT.json")

ATTRS = ["prep", "let", "dig", "adv"]
STATES = r3.STATE_ORDER
CHANCE_FRAC = {
    "prep": Fraction(1, 4),
    "let": Fraction(1, 25),
    "dig": Fraction(1, 10),
    "adv": Fraction(1, 4),
}
THRESHOLD_FRAC = Fraction(3, 100)


def exact_integer_bounds(n_blocks: int) -> dict[str, tuple[int, int]]:
    """Exact integer bounds on unordered match count across denom = 4 * n_blocks."""
    denom = 4 * n_blocks
    bounds = {}
    for attr in ATTRS:
        ch = CHANCE_FRAC[attr]
        lo_f = (ch - THRESHOLD_FRAC) * denom
        hi_f = (ch + THRESHOLD_FRAC) * denom
        # Smallest integer >= lo_f, largest integer <= hi_f
        lo = int(np.ceil(lo_f.numerator / lo_f.denominator))
        while Fraction(lo, denom) < ch - THRESHOLD_FRAC:
            lo += 1
        hi = int(np.floor(hi_f.numerator / hi_f.denominator))
        while Fraction(hi, denom) > ch + THRESHOLD_FRAC:
            hi -= 1
        bounds[attr] = (lo, hi)
    return bounds


def block_match_counts(blk: dict, raw: dict) -> np.ndarray:
    """Return integer (4_states, 4_attrs) unordered matching pair counts in {0..4}."""
    q0, q1 = r3.make_supports(blk, raw)
    rows = q0 + q1
    counts = np.zeros((4, 4), dtype=np.int64)
    for si, st in enumerate(STATES):
        sub = [x for x in rows if x["state"] == st]
        assert len(sub) == 8, f"Expected 8 directed rows per block/state, got {len(sub)}"
        for ai, attr in enumerate(ATTRS):
            dir_m = sum(int(x["audio"][attr] == x["video"][attr]) for x in sub)
            assert dir_m % 2 == 0, f"Expected even directed matches, got {dir_m}"
            counts[si, ai] = dir_m // 2
    return counts


def solve_role_blocks(
    role_name: str,
    spks: list[str],
    per_spk: int,
    raw: dict,
    seed: int,
    time_limit_s: int = 120,
) -> tuple[list[dict], dict]:
    n_blocks = len(spks) * per_spk
    assert (n_blocks * 2) % 4 == 0, "Command/color incidence balance requires (n_blocks*2) % 4 == 0"
    target_inc = (n_blocks * 2) // 4
    rng = np.random.default_rng(seed)
    pool = []
    for s in spks:
        s_recs = [v for v in raw.values() if v["spk"] == s]
        for _ in range(12):
            pool.extend(r3.pack_random_natural_blocks(s_recs, rng))
    seen_sig = set()
    uniq_pool = []
    for b in pool:
        sig = (b["spk"], tuple(b["cmd_pair"]), tuple(b["col_pair"]), tuple((ck, tuple(x["code"] for x in cl)) for ck, cl in sorted(b["cells"].items())))
        if sig not in seen_sig:
            seen_sig.add(sig)
            uniq_pool.append(b)
    pool = uniq_pool
    mcounts = np.stack([block_match_counts(b, raw) for b in pool], axis=0)
    bounds = exact_integer_bounds(n_blocks)
    n = len(pool)

    rows_A, lb_list, ub_list = [], [], []

    def add_row(ents: list[tuple[int, float]], lo: float, hi: float):
        rows_A.append(ents)
        lb_list.append(lo)
        ub_list.append(hi)

    by_spk = collections.defaultdict(list)
    for j, b in enumerate(pool):
        by_spk[b["spk"]].append(j)
    for s in spks:
        add_row([(j, 1.0) for j in by_spk[s]], float(per_spk), float(per_spk))
    # Strict recording disjointness across selected blocks
    by_rec = collections.defaultdict(list)
    for j, b in enumerate(pool):
        for cl in b["cells"].values():
            for rc in cl:
                by_rec[(b["spk"], rc["code"])].append(j)
    for rkey, idxs in by_rec.items():
        if len(idxs) > 1:
            add_row([(j, 1.0) for j in idxs], 0.0, 1.0)
    for c in r3.COMMANDS:
        add_row([(j, 1.0) for j, b in enumerate(pool) if c in b["cmd_pair"]], float(target_inc), float(target_inc))
    for k in r3.COLORS:
        add_row([(j, 1.0) for j, b in enumerate(pool) if k in b["col_pair"]], float(target_inc), float(target_inc))
    for si in range(4):
        for ai, attr in enumerate(ATTRS):
            lo, hi = bounds[attr]
            col = mcounts[:, si, ai]
            nz = np.nonzero(col)[0]
            add_row([(int(j), float(col[j])) for j in nz], float(lo), float(hi))

    A = lil_matrix((len(rows_A), n), dtype=np.float64)
    for ri, ents in enumerate(rows_A):
        for ci, val in ents:
            A[ri, ci] = val
    rng = np.random.default_rng(seed)
    c_obj = 1e-3 * rng.random(n)
    t0 = time.time()
    res = milp(
        c=c_obj,
        integrality=np.ones(n, dtype=np.int64),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(csc_matrix(A), lb_list, ub_list),
        options={"time_limit": time_limit_s, "presolve": True},
    )
    elapsed = time.time() - t0
    if not res.success or res.x is None:
        raise RuntimeError(f"MILP failed for {role_name}: status={res.status} msg={res.message}")
    sel_idx = [j for j in range(n) if res.x[j] > 0.5]
    selected = [pool[j] for j in sel_idx]

    # Exact rational audit of selected blocks
    denom_u = 4 * n_blocks
    denom_d = 8 * n_blocks
    rows = [r for b in selected for q in r3.make_supports(b, raw) for r in q]
    exact_audit = {"denom_unordered": denom_u, "denom_directed": denom_d, "per_attr": {}}
    max_dev_frac = Fraction(0, 1)
    for attr in ATTRS:
        ch = CHANCE_FRAC[attr]
        by_st = {}
        attr_max = Fraction(0, 1)
        for st in STATES:
            sub = [x for x in rows if x["state"] == st]
            dir_m = sum(int(x["audio"][attr] == x["video"][attr]) for x in sub)
            assert dir_m % 2 == 0 and len(sub) == denom_d
            u_m = dir_m // 2
            rate = Fraction(u_m, denom_u)
            dev = abs(rate - ch)
            attr_max = max(attr_max, dev)
            max_dev_frac = max(max_dev_frac, dev)
            by_st[st] = {
                "unordered_matches": u_m,
                "directed_matches": dir_m,
                "rate_exact": f"{rate.numerator}/{rate.denominator}",
                "rate_float": float(rate),
                "abs_dev_exact": f"{dev.numerator}/{dev.denominator}",
                "abs_dev_float": float(dev),
                "passes_03_exact": dev <= THRESHOLD_FRAC,
            }
        exact_audit["per_attr"][attr] = {
            "chance_exact": f"{ch.numerator}/{ch.denominator}",
            "bounds_unordered": list(bounds[attr]),
            "max_abs_dev_exact": f"{attr_max.numerator}/{attr_max.denominator}",
            "max_abs_dev_float": float(attr_max),
            "by_state": by_st,
        }

    # Recording coverage & command/color/speaker balance
    rec_keys = [(b["spk"], rc["code"]) for b in selected for cell_list in b["cells"].values() for rc in cell_list]
    assert len(rec_keys) == len(set(rec_keys)), "Duplicate recording detected!"
    spk_counts = collections.Counter(b["spk"] for b in selected)
    cmd_counts = collections.Counter(c for b in selected for c in b["cmd_pair"])
    col_counts = collections.Counter(k for b in selected for k in b["col_pair"])
    assert all(spk_counts[s] == per_spk for s in spks)
    assert all(cmd_counts[c] == target_inc for c in r3.COMMANDS)
    assert all(col_counts[k] == target_inc for k in r3.COLORS)

    # Ordered-pair integrity check
    directed_pairs = set()
    self_pairs = 0
    for b in selected:
        for q in r3.make_supports(b, raw):
            for row in q:
                a_code = row["audio"]["code"]
                v_code = row["video"]["code"]
                if a_code == v_code:
                    self_pairs += 1
                directed_pairs.add((a_code, v_code, row["state"]))
    assert self_pairs == 0, "Self-pair detected!"
    assert len(directed_pairs) == 4 * denom_d

    # Conditional label association on dist (matching R4 diagnostic)
    cond_assoc = {}
    for attr in ATTRS:
        # state 01 (y=1) vs 10 (y=0) on distinguishing support (q1)
        q1_rows = [x for b in selected for x in r3.make_supports(b, raw)[1]]
        m01 = [int(x["audio"][attr] == x["video"][attr]) for x in q1_rows if x["state"] == "01"]
        m10 = [int(x["audio"][attr] == x["video"][attr]) for x in q1_rows if x["state"] == "10"]
        diff = float(np.mean(m01) - np.mean(m10))
        cond_assoc[attr] = round(diff, 6)

    meta = {
        "role": role_name,
        "seed": seed,
        "n_speakers": len(spks),
        "speakers": spks,
        "per_speaker_blocks": per_spk,
        "n_blocks": n_blocks,
        "n_unique_recordings": len(rec_keys),
        "pool_size": n,
        "solver_status": int(res.status),
        "solver_message": str(res.message),
        "solve_time_s": round(elapsed, 3),
        "speaker_balance": dict(sorted(spk_counts.items(), key=lambda x: int(x[0][1:]))),
        "command_incidence": dict(sorted(cmd_counts.items())),
        "color_incidence": dict(sorted(col_counts.items())),
        "ordered_pairs_unique": len(directed_pairs),
        "self_pairs": self_pairs,
        "max_abs_dev_exact": f"{max_dev_frac.numerator}/{max_dev_frac.denominator}",
        "max_abs_dev_float": float(max_dev_frac),
        "passes_03_exact": max_dev_frac <= THRESHOLD_FRAC,
        "exact_nuisance_audit": exact_audit,
        "dist_state01_minus_10_match_diff": cond_assoc,
    }
    return selected, meta


def audit_r4_ieee754_correction() -> dict:
    """Report exact rational deviations for historical R4 without modifying any R4 file."""
    r4 = json.load(open(R4_RECEIPT_PATH))
    corrected = {}
    for aname, asumm in r4["assignments_summary"].items():
        k200 = asumm["k200_integer_counts"]
        denom = int(k200["denom_unordered"])
        let00 = k200["per_attr"]["let"]["by_state"]["00"]
        u_m = int(let00["unordered_matches"])
        exact_rate = Fraction(u_m, denom)
        exact_dev = abs(exact_rate - CHANCE_FRAC["let"])
        corrected[aname] = {
            "k200_let_00_unordered_matches": f"{u_m}/{denom}",
            "r4_reported_float_abs_dev": let00["abs_dev"],
            "r4_float_le_03_raw": let00["abs_dev"] <= 0.03,
            "exact_rational_rate": f"{exact_rate.numerator}/{exact_rate.denominator}",
            "exact_rational_abs_dev": f"{exact_dev.numerator}/{exact_dev.denominator}",
            "exact_decimal_abs_dev": float(exact_dev),
            "exact_le_03": exact_dev <= THRESHOLD_FRAC,
        }
    return corrected


def main() -> None:
    t0 = time.time()
    spec = json.load(open(SPEC_PATH))
    fit_spks = list(spec["pilot_speaker_selection"]["pilot_fit_speakers"])
    dev_spks = list(spec["pilot_speaker_selection"]["pilot_dev_speakers"])
    eval_spks = set(spec["pilot_speaker_selection"]["sealed_eval_speakers"])
    assert set(fit_spks).isdisjoint(dev_spks)
    assert set(fit_spks + dev_spks).isdisjoint(eval_spks)

    raw = r3.parse_raw()
    fit_blocks, fit_meta = solve_role_blocks("fit", fit_spks, per_spk=10, raw=raw, seed=42)
    dev_blocks, dev_meta = solve_role_blocks("dev", dev_spks, per_spk=6, raw=raw, seed=1027)

    # Verify zero cross-role speaker or recording overlap
    fit_recs = {(b["spk"], rc["code"]) for b in fit_blocks for cl in b["cells"].values() for rc in cl}
    dev_recs = {(b["spk"], rc["code"]) for b in dev_blocks for cl in b["cells"].values() for rc in cl}
    assert fit_recs.isdisjoint(dev_recs)

    # Collect unique recording metadata for extraction
    pilot_recs = {}
    for role, blks in [("fit", fit_blocks), ("dev", dev_blocks)]:
        for b in blks:
            for cell_key, cl in b["cells"].items():
                for rc in cl:
                    spk, code = b["spk"], rc["code"]
                    key = f"{spk}/{code}"
                    meta_r = raw[(spk, code)]
                    pilot_recs[key] = {
                        "key": key,
                        "role": role,
                        "spk": spk,
                        "code": code,
                        "cmd": meta_r["cmd"],
                        "col": meta_r["col"],
                        "prep": meta_r["prep"],
                        "let": meta_r["let"],
                        "dig": meta_r["dig"],
                        "adv": meta_r["adv"],
                        "cmd_start_s": meta_r["cmd_start_s"],
                        "col_start_s": meta_r["col_start_s"],
                        "cmd_col_end_s": meta_r["cmd_col_end_s"],
                        "prep_onset_s": meta_r["prep_onset_s"],
                        "cmd_col_dur_s": meta_r["cmd_col_dur_s"],
                        "gap_col_to_prep_s": meta_r["gap_col_to_prep_s"],
                        "end_sample_25k": meta_r["end_sample"],
                    }

    os.makedirs(PRIV, exist_ok=True)
    os.makedirs(R, exist_ok=True)
    manifest = {
        "schema_version": "paper_a_a3_11b0_pilot_blocks_v1",
        "date": "2026-12-29",
        "fit_speakers": fit_spks,
        "dev_speakers": dev_spks,
        "sealed_eval_speakers": sorted(eval_spks, key=lambda x: int(x[1:])),
        "fit_blocks": fit_blocks,
        "dev_blocks": dev_blocks,
        "pilot_recordings": pilot_recs,
    }
    out_manifest = os.path.join(PRIV, "grid_pilot_blocks_v1.json")
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    r4_corr = audit_r4_ieee754_correction()
    receipt = {
        "schema_version": "paper_a_a3_11b0_pilot_blocks_receipt_v1",
        "status": "A3_11B0_PILOT_BLOCKS_VERIFIED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 3),
        "speaker_disjoint_fit_dev_eval": True,
        "total_unique_pilot_recordings": len(pilot_recs),
        "fit": fit_meta,
        "dev": dev_meta,
        "r4_ieee754_exact_rational_correction": r4_corr,
        "private_manifest_path": "paper_a-a3_11b0/grid_pilot_blocks_v1.json",
    }
    out_rcpt = os.path.join(R, "A3_11B0_PILOT_BLOCKS_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)

    print(f"FIT: {fit_meta['n_blocks']} blocks / {fit_meta['n_unique_recordings']} recs / max_dev={fit_meta['max_abs_dev_exact']} ({fit_meta['max_abs_dev_float']:.5f}) pass03={fit_meta['passes_03_exact']} solve={fit_meta['solve_time_s']}s")
    print(f"DEV: {dev_meta['n_blocks']} blocks / {dev_meta['n_unique_recordings']} recs / max_dev={dev_meta['max_abs_dev_exact']} ({dev_meta['max_abs_dev_float']:.5f}) pass03={dev_meta['passes_03_exact']} solve={dev_meta['solve_time_s']}s")
    print(f"R4 IEEE-754 exact check: {json.dumps(r4_corr)}")
    print(f"Wrote {out_rcpt}")


if __name__ == "__main__":
    main()
