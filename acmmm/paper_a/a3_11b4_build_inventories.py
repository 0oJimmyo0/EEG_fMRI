"""A3-11B4 Step 2 — Construct nested fully crossed fit inventories (60 subset 120 subset 240 subset 480 blocks).

Preserves the exact B3/V2 60-block baseline (10 blocks/spk, 480 recs) as B60.
Selects strictly recording-disjoint additional blocks from the 6 fit speakers'
remaining 920 recordings/spk via exact nested binary MILP (scipy.optimize.milp / HiGHS):
  - B60:   10/spk =  60 blocks =   480 recs =  1,920 directed pairs (30/cmd, 30/col)
  - B120:  20/spk = 120 blocks =   960 recs =  3,840 directed pairs (60/cmd, 60/col)
  - B240:  40/spk = 240 blocks = 1,920 recs =  7,680 directed pairs (120/cmd, 120/col)
  - B480:  80/spk = 480 blocks = 3,840 recs = 15,360 directed pairs (240/cmd, 240/col)

Enforces exact rational nuisance bounds <= 3/100 (0.03) across ALL 4 attributes x 4 states x 3 new budgets.
Unchanged 18 dev blocks (144 recs) preserved from V2. Zero eval access.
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

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B4 = os.path.join(DATA, "paper_a-a3_11b4")
V2_PATH = os.path.join(B0, "grid_pilot_blocks_v2.json")

ATTRS = b1.ATTRS
STATES = b1.STATES
CHANCE_FRAC = b1.CHANCE_FRAC
THRESH = Fraction(3, 100)


def exact_audit_blocks(blks: list[dict], raw_media: dict) -> dict:
    n_blocks = len(blks)
    denom_u = 4 * n_blocks
    rows = [r for b in blks for q in r3.make_supports(b, raw_media) for r in q]
    max_dev = Fraction(0)
    per_attr = {}
    for attr in ATTRS:
        ch = CHANCE_FRAC[attr]
        by_st = {}
        for st in STATES:
            sub = [r for r in rows if r["state"] == st]
            dm = sum(int(r["audio"][attr] == r["video"][attr]) for r in sub)
            assert dm % 2 == 0
            um = dm // 2
            rate = Fraction(um, denom_u)
            ad = abs(rate - ch)
            max_dev = max(max_dev, ad)
            by_st[st] = {"um": um, "rate": f"{rate.numerator}/{rate.denominator}", "abs_dev": float(ad)}
        per_attr[attr] = by_st
    seen = set()
    for b in blks:
        for cl in b["cells"].values():
            for rc in cl:
                k = (b["spk"], rc["code"])
                assert k not in seen, f"Duplicate rec {k}"
                seen.add(k)
    spks_cnt = collections.Counter(b["spk"] for b in blks)
    cmd_cnt = collections.Counter(c for b in blks for c in b["cmd_pair"])
    col_cnt = collections.Counter(k for b in blks for k in b["col_pair"])
    return {
        "n_blocks": n_blocks,
        "n_unique_recs": len(seen),
        "n_directed_pairs": len(rows),
        "max_abs_dev_exact": f"{max_dev.numerator}/{max_dev.denominator}",
        "max_abs_dev_float": float(max_dev),
        "passes_03_exact": max_dev <= THRESH,
        "speaker_counts": dict(sorted(spks_cnt.items(), key=lambda x: int(x[0][1:]))),
        "cmd_incidence": dict(sorted(cmd_cnt.items())),
        "col_incidence": dict(sorted(col_cnt.items())),
        "per_attr": per_attr,
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(B4, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    v2 = json.load(open(V2_PATH))
    m2a = v2["media_to_align_map"]
    fit_spks = list(v2["fit_speakers"])
    dev_spks = list(v2["dev_speakers"])
    eval_spks = list(v2["sealed_eval_speakers"])
    b60_blks = list(v2["fit_blocks"])
    assert len(b60_blks) == 60

    raw_orig = r3.parse_raw()
    raw_media = {}
    for mspk in fit_spks + dev_spks:
        aspk = m2a[mspk]
        for (sp, c), rec in raw_orig.items():
            if sp == aspk:
                nr = dict(rec)
                nr["spk"] = mspk
                nr["align_spk"] = aspk
                raw_media[(mspk, c)] = nr

    # Identify exact B60 used recordings
    b60_used = {(b["spk"], rc["code"]) for b in b60_blks for cl in b["cells"].values() for rc in cl}
    assert len(b60_used) == 480
    b60_mcounts = sum(b1.block_match_counts(b, raw_media) for b in b60_blks)  # (4, 4)
    b60_cmd = collections.Counter(c for b in b60_blks for c in b["cmd_pair"])
    b60_col = collections.Counter(k for b in b60_blks for k in b["col_pair"])

    # Pack natural recording-disjoint candidate blocks from the REMAINING 920 recs/spk!
    rng = np.random.default_rng(42)
    pool = []
    for s in fit_spks:
        rem_recs = [v for (sp, c), v in raw_media.items() if sp == s and (sp, c) not in b60_used]
        assert len(rem_recs) == 920, f"Expected 920 remaining recs for {s}, got {len(rem_recs)}"
        # 2 independent disjoint packings give ~220 candidate blocks per speaker (plenty for MILP)
        for _ in range(2):
            pool.extend(r3.pack_random_natural_blocks(rem_recs, rng))
    mcounts = np.stack([b1.block_match_counts(b, raw_media) for b in pool], axis=0)  # (n, 4, 4)
    n = len(pool)
    print(f"Pool built: {n} candidate blocks from 920 unused recs/spk in {time.time()-t0:.2f}s", flush=True)

    # Solve nested step-by-step: B60 -> B120 -> B240 -> B480 (each is tiny & instant!)
    selected_so_far = list(b60_blks)
    used_recs = set(b60_used)
    base_mc = b60_mcounts.copy()
    base_cmd = dict(b60_cmd)
    base_col = dict(b60_col)
    inventories = {"B60": b60_blks}
    audits = {"B60": exact_audit_blocks(b60_blks, raw_media)}
    solve_info = {}

    for tgt_total, per_spk_add in ((120, 10), (240, 20), (480, 40)):
        ts = time.time()
        # Repack fresh candidate blocks strictly from currently unused recordings!
        cand_b = []
        n_reps = 3 if tgt_total < 480 else 4
        for s in fit_spks:
            rem_recs = [v for (sp, c), v in raw_media.items() if sp == s and (sp, c) not in used_recs]
            for _ in range(n_reps):
                cand_b.extend(r3.pack_random_natural_blocks(rem_recs, rng))
        m = len(cand_b)
        cand_mc = np.stack([b1.block_match_counts(b, raw_media) for b in cand_b], axis=0)
        tgt_inc = (tgt_total * 2) // 4
        bnds = b1.exact_integer_bounds(tgt_total)

        rows_A, lb, ub = [], [], []
        def add(e, lo, hi):
            rows_A.append(e); lb.append(lo); ub.append(hi)

        by_spk = collections.defaultdict(list)
        by_rec = collections.defaultdict(list)
        for j, b in enumerate(cand_b):
            by_spk[b["spk"]].append(j)
            for cl in b["cells"].values():
                for rc in cl:
                    by_rec[(b["spk"], rc["code"])].append(j)
        for s in fit_spks:
            add([(j, 1.0) for j in by_spk[s]], float(per_spk_add), float(per_spk_add))
        for idxs in by_rec.values():
            if len(idxs) > 1:
                add([(j, 1.0) for j in idxs], 0.0, 1.0)
        for c in r3.COMMANDS:
            need = tgt_inc - base_cmd.get(c, 0)
            add([(j, 1.0) for j, b in enumerate(cand_b) if c in b["cmd_pair"]], float(need), float(need))
        for k in r3.COLORS:
            need = tgt_inc - base_col.get(k, 0)
            add([(j, 1.0) for j, b in enumerate(cand_b) if k in b["col_pair"]], float(need), float(need))
        for si in range(4):
            for ai, attr in enumerate(ATTRS):
                lo, hi = bnds[attr]
                lo_r = lo - int(base_mc[si, ai])
                hi_r = hi - int(base_mc[si, ai])
                col = cand_mc[:, si, ai]
                nz = np.nonzero(col)[0]
                add([(int(j), float(col[j])) for j in nz], float(lo_r), float(hi_r))

        A = lil_matrix((len(rows_A), m), dtype=np.float64)
        for ri, ents in enumerate(rows_A):
            for ci, val in ents:
                A[ri, ci] = val
        res = milp(
            c=np.zeros(m, dtype=np.float64),
            integrality=np.ones(m, dtype=np.int64),
            bounds=Bounds(np.zeros(m), np.ones(m)),
            constraints=LinearConstraint(csc_matrix(A), lb, ub),
            options={"time_limit": 90, "presolve": True},
        )
        elapsed_s = round(time.time() - ts, 3)
        print(f"  B{tgt_total}: m={m} rows={len(rows_A)} ok={res.success} status={res.status} t={elapsed_s}s", flush=True)
        solve_info[f"B{tgt_total}"] = {"pool_size": m, "success": bool(res.success), "status": int(res.status), "msg": str(res.message), "solve_time_s": elapsed_s}
        if not res.success or res.x is None:
            raise RuntimeError(f"B{tgt_total} MILP failed: status={res.status} msg={res.message}")

        added = [cand_b[j] for j in range(m) if res.x[j] > 0.5]
        for b in added:
            selected_so_far.append(b)
            for cl in b["cells"].values():
                for rc in cl:
                    used_recs.add((b["spk"], rc["code"]))
            for c in b["cmd_pair"]:
                base_cmd[c] = base_cmd.get(c, 0) + 1
            for k in b["col_pair"]:
                base_col[k] = base_col.get(k, 0) + 1
        base_mc = base_mc + sum(b1.block_match_counts(b, raw_media) for b in added)
        inventories[f"B{tgt_total}"] = list(selected_so_far)
        audits[f"B{tgt_total}"] = exact_audit_blocks(inventories[f"B{tgt_total}"], raw_media)

    # Save private manifest with full metadata for all B480 unique fit recs + unchanged dev recs
    b480_recs = {}
    for b in inventories["B480"]:
        s = b["spk"]
        for cl in b["cells"].values():
            for rc in cl:
                c = rc["code"]
                mr = raw_media[(s, c)]
                b480_recs[f"{s}/{c}"] = {
                    "role": "fit", "spk": s, "align_spk": m2a[s], "code": c,
                    "cmd": mr["cmd"], "col": mr["col"], "prep": mr["prep"],
                    "let": mr["let"], "dig": mr["dig"], "adv": mr["adv"],
                    "cmd_start_s": mr["cmd_start_s"], "cmd_col_end_s": mr["cmd_col_end_s"],
                    "prep_onset_s": mr["prep_onset_s"], "cmd_col_dur_s": mr["cmd_col_dur_s"],
                    "gap_col_to_prep_s": mr["gap_col_to_prep_s"],
                }
    for k, rec in v2["pilot_recordings"].items():
        if rec["role"] == "dev":
            b480_recs[k] = rec

    man_path = os.path.join(B4, "nested_inventories_b4_v1.json")
    with open(man_path, "w") as f:
        json.dump({
            "schema_version": "paper_a_a3_11b4_nested_inventories_v1",
            "date": "2026-12-29",
            "media_to_align_map": m2a,
            "fit_speakers": fit_spks,
            "dev_speakers": dev_spks,
            "sealed_eval_speakers": eval_spks,
            "inventories": inventories,
            "dev_blocks": v2["dev_blocks"],
            "recordings": b480_recs,
        }, f, indent=2, sort_keys=True)

    # Check exact nesting
    for a, b_name in (("B60", "B120"), ("B120", "B240"), ("B240", "B480")):
        assert inventories[b_name][: len(inventories[a])] == inventories[a], f"Nesting broken {a}->{b_name}"

    receipt = {
        "schema_version": "paper_a_a3_11b4_inventories_receipt_v1",
        "status": "A3_11B4_INVENTORIES_VERIFIED" if all(a["passes_03_exact"] for a in audits.values()) else "A3_11B4_INVENTORIES_EXCEEDS_03",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "exact_nesting_verified": True,
        "b3_60_baseline_preserved": True,
        "solve_info": solve_info,
        "audits": audits,
        "private_manifest_path": man_path,
    }
    out_rcpt = os.path.join(R, "A3_11B4_INVENTORIES_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    for k in ("B60", "B120", "B240", "B480"):
        a = audits[k]
        print(f"  [{k}] blocks={a['n_blocks']} recs={a['n_unique_recs']} pairs={a['n_directed_pairs']} max_dev={a['max_abs_dev_exact']} ({a['max_abs_dev_float']:.5f}) pass03={a['passes_03_exact']}")
    print(f"Wrote {out_rcpt} (status={receipt['status']})")


if __name__ == "__main__":
    main()
