"""A3-11B5A Steps 4 & 5 — Reconstruct all 23 media->align bijections & build nested B200/B600/B1200 + k20/k200/k600.

Preserves all historical artifacts unmodified. Zero evaluation media access.
"""
from __future__ import annotations

import collections
from fractions import Fraction
import json
import os
import sys
import time
import zipfile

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

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")
PROTO_PATH = os.path.join(P, "A3_11B5A_FROZEN_PROTOCOL.json")

ATTRS = b1.ATTRS
STATES = b1.STATES
CHANCE_FRAC = b1.CHANCE_FRAC
THRESH = Fraction(3, 100)


def media_root_for(spk: str) -> str:
    return B0 if os.path.isdir(os.path.join(B0, "video", spk)) else B5A


def verify_convexity_cert(blks: list[dict], raw_media: dict) -> dict:
    """Verify exact per-recording weighted label balance in BOTH audio & video slots for BOTH targets."""
    rows = [r for b in blks for q in r3.make_supports(b, raw_media) for r in q]
    max_grad = 0.0
    for target in ("yC", "yK"):
        for slot in ("audio", "video"):
            sums = collections.defaultdict(lambda: [0, 0])
            for r in rows:
                k = (r[slot]["spk"], r[slot]["code"])
                sums[k][r[target]] += 1
            for c0, c1 in sums.values():
                if c0 + c1 > 0:
                    max_grad = max(max_grad, abs(c0 - c1) / (c0 + c1))
    return {"n_rows": len(rows), "max_abs_grad_at_zero": max_grad, "exact_ln2_certified": max_grad == 0.0}


def solve_step(fit_spks: list[str], raw_media: dict, rng: np.random.Generator, tgt_total: int, per_spk_add: int, used_recs: set, base_mc: np.ndarray, base_cmd: dict, base_col: dict, n_reps: int = 3, time_limit: int = 90) -> tuple[list[dict], dict]:
    cand_b = []
    for s in fit_spks:
        rem = [v for (sp, c), v in raw_media.items() if sp == s and (sp, c) not in used_recs]
        for _ in range(n_reps):
            cand_b.extend(r3.pack_random_natural_blocks(rem, rng))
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
        options={"time_limit": time_limit, "presolve": True},
    )
    elapsed_s = round(time.time() - ts, 3)
    info = {"pool_size": m, "rows": len(rows_A), "success": bool(res.success), "status": int(res.status), "msg": str(res.message), "solve_time_s": elapsed_s}
    if not res.success or res.x is None:
        return [], info
    added = [cand_b[j] for j in range(m) if res.x[j] > 0.5]
    return added, info


def main() -> None:
    t0 = time.time()
    proto = json.load(open(PROTO_PATH))
    fit20 = list(proto["canonical_media_speaker_roles"]["fit_20"])
    dev3 = list(proto["canonical_media_speaker_roles"]["dev_3"])
    eval10 = set(proto["canonical_media_speaker_roles"]["sealed_eval_10"])
    all23 = sorted(fit20 + dev3, key=lambda x: int(x[1:]))
    assert len(all23) == 23 and set(all23).isdisjoint(eval10)

    # Confirm zero eval media exists in B0 or B5A
    for ev in sorted(eval10, key=lambda x: int(x[1:])):
        for root in (B0, B5A):
            assert not os.path.exists(os.path.join(root, "video", ev))
            assert not os.path.exists(os.path.join(root, "audio", ev))
            assert not os.path.exists(os.path.join(root, "downloads", f"{ev}.zip"))

    # Step 4: Independently reconstruct ALL 23 media -> align bijections from complete 1000/1000 inventories
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    align_codes = collections.defaultdict(set)
    for m in zf.infolist():
        if m.is_dir() or "__MACOSX" in m.filename or not m.filename.endswith(".align"):
            continue
        sp = next((p for p in m.filename.split("/") if p.startswith("s") and p[1:].isdigit()), None)
        if sp:
            align_codes[sp].add(os.path.splitext(os.path.basename(m.filename))[0])
    zf.close()

    m2a_23 = {}
    per_spk = {}
    for mspk in all23:
        root = media_root_for(mspk)
        v_codes = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "video", mspk)) if not f.startswith("._") and f.endswith((".mpg", ".mp4", ".avi"))}
        a_codes = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "audio", mspk)) if not f.startswith("._") and f.endswith(".wav")}
        assert len(v_codes) == len(a_codes) == 1000 and v_codes == a_codes, f"Media mismatch {mspk}: v={len(v_codes)} a={len(a_codes)}"
        exact = [aspk for aspk, ac in sorted(align_codes.items(), key=lambda x: int(x[0][1:])) if ac == v_codes]
        assert len(exact) == 1, f"Non-unique align match for {mspk}: {exact}"
        aspk = exact[0]
        m2a_23[mspk] = aspk
        per_spk[mspk] = {"role": "fit" if mspk in fit20 else "dev", "root": os.path.basename(root), "n_paired": 1000, "matched_align_spk": aspk, "permuted": mspk != aspk}
    assert len(set(m2a_23.values())) == 23, "Non-injective 23-speaker mapping!"
    n_perm = sum(1 for k, v in m2a_23.items() if k != v)
    print(f"ALL 23 MEDIA->ALIGN BIJECTIONS VERIFIED (n_permuted={n_perm}/23)", flush=True)

    # Parse raw alignments remapped to MEDIA speaker IDs for all 23 speakers
    raw_orig = r3.parse_raw()
    raw_media = {}
    for mspk, aspk in m2a_23.items():
        for (sp, c), rec in raw_orig.items():
            if sp == aspk:
                nr = dict(rec); nr["spk"] = mspk; nr["align_spk"] = aspk
                raw_media[(mspk, c)] = nr

    # Verify lexical consistency for all 23,000 recordings (6-char code check!)
    dig_map = {"zero": "z", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
    for (mspk, code), rec in raw_media.items():
        exp = f"{rec['cmd'][0]}{rec['col'][0]}{rec['prep'][0]}{rec['let'][0]}{dig_map[rec['dig']]}{rec['adv'][0]}"
        assert code == exp, f"Lexical mismatch {mspk}/{code} vs {exp}"

    # Step 5: Construct nested B200 (10/spk) subset B600 (30/spk) subset B1200 (60/spk)
    rng = np.random.default_rng(42)
    selected, used_recs = [], set()
    base_mc = np.zeros((4, 4), dtype=np.int64)
    base_cmd, base_col = {}, {}
    inventories, audits, solve_info, certs = {}, {}, {}, {}

    for tgt_total, per_spk_add, n_reps, tl in ((200, 10, 3, 60), (600, 20, 3, 90), (1200, 30, 3, 120)):
        added, info = solve_step(fit20, raw_media, rng, tgt_total, per_spk_add, used_recs, base_mc, base_cmd, base_col, n_reps=n_reps, time_limit=tl)
        solve_info[f"B{tgt_total}"] = info
        print(f"  B{tgt_total}: ok={info['success']} status={info['status']} pool={info['pool_size']} t={info['solve_time_s']}s", flush=True)
        if not info["success"]:
            break
        for b in added:
            selected.append(b)
            for cl in b["cells"].values():
                for rc in cl:
                    used_recs.add((b["spk"], rc["code"]))
            for c in b["cmd_pair"]: base_cmd[c] = base_cmd.get(c, 0) + 1
            for k in b["col_pair"]: base_col[k] = base_col.get(k, 0) + 1
        base_mc = base_mc + sum(b1.block_match_counts(b, raw_media) for b in added)
        inventories[f"B{tgt_total}"] = list(selected)
        audits[f"B{tgt_total}"] = b4inv.exact_audit_blocks(selected, raw_media)
        certs[f"B{tgt_total}"] = verify_convexity_cert(selected, raw_media)

    # Also test nested distinguishing support feasibility k20 subset k200 (against common B600 background)
    k_feas = {}
    if "B600" in inventories:
        b600 = inventories["B600"]
        b600_used = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
        # k20 subset k200 drawn strictly from B200 (which is subset of B600; k200 == B200!)
        k20_add, k20_info = solve_step(fit20, raw_media, np.random.default_rng(1027), 20, 1, set(), np.zeros((4, 4), dtype=np.int64), {}, {}, n_reps=4, time_limit=60)
        k_feas["k20_independent"] = {"feasible": k20_info["success"], "solve_info": k20_info}
        k_feas["k200_equals_B200"] = {"feasible": "B200" in inventories, "passes_03_exact": audits.get("B200", {}).get("passes_03_exact", False)}
        k_feas["k600_equals_B600"] = {"feasible": "B600" in inventories, "passes_03_exact": audits.get("B600", {}).get("passes_03_exact", False)}
        if k20_info["success"]:
            k_feas["k20_independent"]["audit"] = b4inv.exact_audit_blocks(k20_add, raw_media)
            k_feas["k20_independent"]["convexity"] = verify_convexity_cert(k20_add, raw_media)

    # Save canonical mapping receipt
    map_rcpt = {
        "schema_version": "paper_a_a3_11b5a_mapping_23_receipt_v1",
        "status": "A3_11B5A_MAPPING_23_VERIFIED",
        "date": "2026-12-29",
        "n_speakers_verified": 23,
        "n_permuted_vs_alignments_zip": n_perm,
        "all_23000_lexical_codes_verified": True,
        "sealed_eval_speakers_absent_verified": True,
        "media_to_align_map_23": m2a_23,
        "per_speaker": per_spk,
    }
    json.dump(map_rcpt, open(os.path.join(R, "A3_11B5A_MAPPING_23_RECEIPT.json"), "w"), indent=2, sort_keys=True)

    # Save private inventory manifest (union of feasible fit inventories + unchanged V2 dev blocks)
    v2 = json.load(open(os.path.join(B0, "grid_pilot_blocks_v2.json")))
    max_bk = max(inventories.keys(), key=lambda x: int(x[1:])) if inventories else None
    union_recs = {}
    if max_bk:
        for b in inventories[max_bk]:
            s = b["spk"]
            for cl in b["cells"].values():
                for rc in cl:
                    c = rc["code"]; mr = raw_media[(s, c)]
                    union_recs[f"{s}/{c}"] = {
                        "role": "fit", "spk": s, "align_spk": m2a_23[s], "code": c,
                        "cmd": mr["cmd"], "col": mr["col"], "prep": mr["prep"],
                        "let": mr["let"], "dig": mr["dig"], "adv": mr["adv"],
                        "cmd_start_s": mr["cmd_start_s"], "cmd_col_end_s": mr["cmd_col_end_s"],
                        "prep_onset_s": mr["prep_onset_s"], "cmd_col_dur_s": mr["cmd_col_dur_s"],
                        "gap_col_to_prep_s": mr["gap_col_to_prep_s"],
                    }
    for k, rec in v2["pilot_recordings"].items():
        if rec["role"] == "dev":
            union_recs[k] = rec

    man_path = os.path.join(B5A, "nested_inventories_20fit_v1.json")
    json.dump({
        "schema_version": "paper_a_a3_11b5a_nested_inventories_20fit_v1",
        "date": "2026-12-29",
        "media_to_align_map_23": m2a_23,
        "fit_speakers": fit20,
        "dev_speakers": dev3,
        "sealed_eval_speakers": sorted(eval10, key=lambda x: int(x[1:])),
        "inventories": inventories,
        "dev_blocks": v2["dev_blocks"],
        "recordings": union_recs,
    }, open(man_path, "w"), indent=2, sort_keys=True)

    inv_rcpt = {
        "schema_version": "paper_a_a3_11b5a_inventories_receipt_v1",
        "status": "A3_11B5A_INVENTORIES_VERIFIED" if ("B200" in inventories and "B600" in inventories and "B1200" in inventories) else "A3_11B5A_INVENTORIES_PARTIAL",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "solve_info": solve_info,
        "audits": audits,
        "convexity_certificates": certs,
        "distinguishing_support_feasibility": k_feas,
        "max_feasible_budget": max_bk,
        "n_union_recordings": len(union_recs),
        "private_manifest_path": man_path,
    }
    json.dump(inv_rcpt, open(os.path.join(R, "A3_11B5A_INVENTORIES_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"Wrote A3_11B5A_MAPPING_23_RECEIPT.json & A3_11B5A_INVENTORIES_RECEIPT.json (status={inv_rcpt['status']}, max_bk={max_bk}, union_recs={len(union_recs)})")


if __name__ == "__main__":
    main()
