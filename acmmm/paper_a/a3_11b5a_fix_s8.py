"""A3-11B5A surgical repair for official Zenodo 3625687 s8.zip truncated .mpg files.

Across all 23 acquisition speakers (23,000 .mpg files), ONLY s8 contains truncated
<200 KB .mpg files (105/1000; 50 landed in B1200, of which 48 failed with Empty cropped
video and 2 were truncated mid-utterance). All other 22 speakers have 0 files <200 KB.

This script:
  1. Keeps ALL 19 other speakers' blocks untouched AND all clean s8 blocks untouched.
  2. Replaces ONLY dirty s8 blocks in B200 subset B600 subset B1200 using HiGHS MILP,
     preserving exact cmd/col incidence, exact 10/30/60 s8 blocks, exact <=3/100 4-state
     constraints, and exact ln(2) convexity certificates.
  3. Writes nested_inventories_20fit_v2.json and updates A3_11B5A_INVENTORIES_RECEIPT.json
     (recording the exact s8 exclusion & block replacement provenance).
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
MAN_V1 = os.path.join(B5A, "nested_inventories_20fit_v1.json")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")

ATTRS = b1.ATTRS


def block_sig(b: dict) -> tuple:
    return (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))


def is_clean_blk(b: dict, bad_s8: set[str]) -> bool:
    if b["spk"] != "s8":
        return True
    return all(rc["code"] not in bad_s8 for cl in b["cells"].values() for rc in cl)


def main() -> None:
    t0 = time.time()
    man = json.load(open(MAN_V1))
    m2a = man["media_to_align_map_23"]

    s8_dir = os.path.join(B5A, "video", "s8")
    bad_s8 = {
        os.path.splitext(f)[0]
        for f in os.listdir(s8_dir)
        if f.endswith(".mpg") and not f.startswith("._") and os.path.getsize(os.path.join(s8_dir, f)) < 200000
    }
    print(f"s8 truncated <200KB .mpg files: {len(bad_s8)}", flush=True)

    # Parse raw alignments for ALL 20 fit speakers (for auditing) and clean s8 pool
    raw_orig = r3.parse_raw()
    raw_media = {}
    for mspk, aspk in m2a.items():
        for (sp, c), rec in raw_orig.items():
            if sp == aspk:
                nr = dict(rec)
                nr["spk"] = mspk
                nr["align_spk"] = aspk
                raw_media[(mspk, c)] = nr

    # Identify clean kept blocks vs dirty s8 blocks in each nested level
    invs_v1 = man["inventories"]
    s1_sigs = {block_sig(b) for b in invs_v1["B200"]}
    s2_sigs = {block_sig(b) for b in invs_v1["B600"]}

    tier_blocks = {"B200": [], "B600": [], "B1200": []}
    for b in invs_v1["B1200"]:
        sg = block_sig(b)
        if sg in s1_sigs:
            tier_blocks["B200"].append(b)
        elif sg in s2_sigs:
            tier_blocks["B600"].append(b)
        else:
            tier_blocks["B1200"].append(b)

    kept_by_tier = {}
    n_replace_by_tier = {}
    used_recs = set()
    for t in ("B200", "B600", "B1200"):
        kept = [b for b in tier_blocks[t] if is_clean_blk(b, bad_s8)]
        n_dirty = len(tier_blocks[t]) - len(kept)
        kept_by_tier[t] = kept
        n_replace_by_tier[t] = n_dirty
        for b in kept:
            for cl in b["cells"].values():
                for rc in cl:
                    used_recs.add((b["spk"], rc["code"]))
        print(f"  {t}: kept={len(kept)}, dirty_s8_to_replace={n_dirty}", flush=True)

    # Build a rich candidate pool of clean s8 blocks disjoint from used_recs
    clean_s8_rem = [
        v for (sp, c), v in raw_media.items()
        if sp == "s8" and c not in bad_s8 and (sp, c) not in used_recs
    ]
    print(f"  clean unused s8 recordings available: {len(clean_s8_rem)}", flush=True)

    rng = np.random.default_rng(2027)
    added_so_far = []
    base_mc = np.zeros((4, 4), dtype=np.int64)
    base_cmd, base_col = {}, {}
    new_invs = {}
    audits, certs, solve_info = {}, {}, {}

    for tgt_total, t in ((200, "B200"), (600, "B600"), (1200, "B1200")):
        for b in kept_by_tier[t]:
            added_so_far.append(b)
            for c in b["cmd_pair"]:
                base_cmd[c] = base_cmd.get(c, 0) + 1
            for k in b["col_pair"]:
                base_col[k] = base_col.get(k, 0) + 1
            base_mc = base_mc + b1.block_match_counts(b, raw_media)

        need_n = n_replace_by_tier[t]
        if need_n > 0:
            rem_now = [v for v in clean_s8_rem if ("s8", v["code"]) not in used_recs]
            cand_b = []
            for _ in range(12):
                cand_b.extend(r3.pack_random_natural_blocks(rem_now, rng))
            m = len(cand_b)
            cand_mc = np.stack([b1.block_match_counts(b, raw_media) for b in cand_b], axis=0)
            tgt_inc = (tgt_total * 2) // 4
            bnds = b1.exact_integer_bounds(tgt_total)

            rows_A, lb, ub = [], [], []
            def add(e, lo, hi):
                rows_A.append(e); lb.append(lo); ub.append(hi)

            add([(j, 1.0) for j in range(m)], float(need_n), float(need_n))
            by_rec = collections.defaultdict(list)
            for j, b in enumerate(cand_b):
                for cl in b["cells"].values():
                    for rc in cl:
                        by_rec[rc["code"]].append(j)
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
                    col = cand_mc[:, si, ai]
                    nz = np.nonzero(col)[0]
                    add([(int(j), float(col[j])) for j in nz], float(lo - int(base_mc[si, ai])), float(hi - int(base_mc[si, ai])))

            A = lil_matrix((len(rows_A), m), dtype=np.float64)
            for ri, ents in enumerate(rows_A):
                for ci, val in ents:
                    A[ri, ci] = val
            ts = time.time()
            res = milp(
                c=np.zeros(m, dtype=np.float64),
                integrality=np.ones(m, dtype=np.int64),
                bounds=Bounds(np.zeros(m), np.ones(m)),
                constraints=LinearConstraint(csc_matrix(A), lb, ub),
                options={"time_limit": 90, "presolve": True},
            )
            info = {"pool_size": m, "rows": len(rows_A), "success": bool(res.success), "status": int(res.status), "msg": str(res.message), "solve_time_s": round(time.time() - ts, 3)}
            solve_info[t] = info
            print(f"  replace {t} ({need_n} s8 blks): ok={info['success']} pool={m} t={info['solve_time_s']}s", flush=True)
            assert res.success and res.x is not None, f"Failed to replace {t}: {info}"
            picked = [cand_b[j] for j in range(m) if res.x[j] > 0.5]
            assert len(picked) == need_n
            for b in picked:
                added_so_far.append(b)
                for cl in b["cells"].values():
                    for rc in cl:
                        used_recs.add(("s8", rc["code"]))
                for c in b["cmd_pair"]:
                    base_cmd[c] = base_cmd.get(c, 0) + 1
                for k in b["col_pair"]:
                    base_col[k] = base_col.get(k, 0) + 1
                base_mc = base_mc + b1.block_match_counts(b, raw_media)

        new_invs[t] = list(added_so_far)
        audits[t] = b4inv.exact_audit_blocks(new_invs[t], raw_media)
        certs[t] = b5f.verify_convexity_cert(new_invs[t], raw_media)
        assert audits[t]["passes_03_exact"] is True
        assert certs[t]["exact_ln2_certified"] is True

    # Build union_recs
    union_recs = {}
    for b in new_invs["B1200"]:
        s = b["spk"]
        for cl in b["cells"].values():
            for rc in cl:
                c = rc["code"]
                mr = raw_media[(s, c)]
                assert not (s == "s8" and c in bad_s8)
                union_recs[f"{s}/{c}"] = {
                    "role": "fit", "spk": s, "align_spk": m2a[s], "code": c,
                    "cmd": mr["cmd"], "col": mr["col"], "prep": mr["prep"],
                    "let": mr["let"], "dig": mr["dig"], "adv": mr["adv"],
                    "cmd_start_s": mr["cmd_start_s"], "cmd_col_end_s": mr["cmd_col_end_s"],
                    "prep_onset_s": mr["prep_onset_s"], "cmd_col_dur_s": mr["cmd_col_dur_s"],
                    "gap_col_to_prep_s": mr["gap_col_to_prep_s"],
                }
    for k, rec in man["recordings"].items():
        if rec["role"] == "dev":
            union_recs[k] = rec

    man_v2 = {
        "schema_version": "paper_a_a3_11b5a_nested_inventories_20fit_v2",
        "date": "2026-12-29",
        "supersedes": MAN_V1,
        "s8_truncated_excluded_count": len(bad_s8),
        "s8_blocks_replaced_by_tier": n_replace_by_tier,
        "media_to_align_map_23": m2a,
        "fit_speakers": man["fit_speakers"],
        "dev_speakers": man["dev_speakers"],
        "sealed_eval_speakers": man["sealed_eval_speakers"],
        "inventories": new_invs,
        "dev_blocks": man["dev_blocks"],
        "recordings": union_recs,
    }
    json.dump(man_v2, open(MAN_V2, "w"), indent=2, sort_keys=True)

    # Update inventories receipt cleanly preserving k_feas from v1
    old_rcpt = json.load(open(os.path.join(R, "A3_11B5A_INVENTORIES_RECEIPT.json")))
    new_rcpt = dict(old_rcpt)
    new_rcpt["schema_version"] = "paper_a_a3_11b5a_inventories_receipt_v2"
    new_rcpt["status"] = "A3_11B5A_INVENTORIES_VERIFIED"
    new_rcpt["s8_corruption_repair"] = {
        "cause": "Official MD5-verified Zenodo 3625687 s8.zip contains 105/1000 truncated <200 KB .mpg files (5-11 readable frames vs 74 header frames; all other 22 speakers have 0 files <200 KB).",
        "s8_excluded_count": len(bad_s8),
        "s8_blocks_replaced_by_tier": n_replace_by_tier,
        "other_19_fit_speakers_unchanged": True,
        "replace_solve_info": solve_info,
        "elapsed_s": round(time.time() - t0, 2),
    }
    new_rcpt["audits"] = audits
    new_rcpt["convexity_certificates"] = certs
    new_rcpt["n_union_recordings"] = len(union_recs)
    new_rcpt["private_manifest_path"] = MAN_V2
    json.dump(new_rcpt, open(os.path.join(R, "A3_11B5A_INVENTORIES_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"Wrote {MAN_V2} and updated A3_11B5A_INVENTORIES_RECEIPT.json (replaced={n_replace_by_tier}, union={len(union_recs)})")


if __name__ == "__main__":
    main()
