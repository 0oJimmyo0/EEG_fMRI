"""A5-0B — GQA Structured Relational Coverage Feasibility Audit (Train Metadata Only).

CPU-only. Allocated compute node recommended. NO training, NO GPU, NO images/features,
NO validation/testdev/test/challenge extraction or reading.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time
import zipfile

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
RAW = os.path.join(DATA, "paper_a-a5_0b", "raw_meta")
TR_ONLY = os.path.join(DATA, "paper_a-a5_0b", "train_only")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_0b")

ID_STRIP = re.compile(r"\s*\(\s*\d+(?:\s*,\s*\d+)*\s*\)\s*")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")
EXAMPLE_BUDGETS = [128, 256, 512, 1024]
REL_COUNTS = [4, 8, 16, 32]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def strip_ids(arg: str) -> str:
    return re.sub(r"\s+", " ", ID_STRIP.sub(" ", str(arg))).strip().lower()


def build_keys(q_rec: dict) -> tuple[str, str, str, str, list[str], int]:
    """Build deterministic Keys A, B, C, D WITHOUT using answer, fullAnswer, types.detailed, entailed, equivalent."""
    ka = norm_q(q_rec.get("question", ""))
    sem = q_rec.get("semantic", []) or []
    b_parts, c_parts, d_parts, preds = [], [], [], []
    # Compute DAG depth from dependencies
    depths = []
    for idx, step in enumerate(sem):
        op = str(step.get("operation", "")).strip().lower()
        deps = tuple(int(x) for x in step.get("dependencies", []) if isinstance(x, (int, str)) and str(x).lstrip("-").isdigit())
        d = 1 + (max((depths[x] for x in deps if 0 <= x < len(depths)), default=0))
        depths.append(d)
        raw_arg = str(step.get("argument", ""))
        clean_arg = strip_ids(raw_arg)
        b_parts.append(f"{op}[{','.join(str(x) for x in deps)}]")
        if op == "select":
            c_arg = "<OBJ>"
            d_arg = clean_arg if clean_arg else "<OBJ>"
        elif op == "relate":
            m = REL_ARG.match(clean_arg)
            if m:
                subj, pred, direc = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
                c_arg = f"_,{pred},{direc}"
                d_arg = f"{subj or '_'},{pred},{direc}"
                if pred:
                    preds.append(pred)
            else:
                c_arg = "<REL>"
                d_arg = clean_arg if clean_arg else "<REL>"
        else:
            c_arg = clean_arg
            d_arg = clean_arg
        c_parts.append(f"{op}:{c_arg}[{','.join(str(x) for x in deps)}]")
        d_parts.append(f"{op}:{d_arg}[{','.join(str(x) for x in deps)}]")
    prog_depth = max(depths) if depths else 0
    return ka, "->".join(b_parts), "->".join(c_parts), "->".join(d_parts), preds, prog_depth


def greedy_disjoint_yn_pairs(yes_imgs: list[str], no_imgs: list[str]) -> tuple[int, int]:
    """Return (greedy_lower_bound, trivial_upper_bound) for distinct-image opposite yes/no pairs."""
    ys = sorted(yes_imgs); ns = sorted(no_imgs)
    ub = min(len(ys), len(ns))
    used = set(); n = 0; j = 0
    for yi in ys:
        if yi in used:
            continue
        # Advance j to find first unused image != yi
        while j < len(ns) and (ns[j] in used or ns[j] == yi):
            j += 1
        if j >= len(ns):
            break
        used.add(yi); used.add(ns[j]); n += 1; j += 1
    return n, ub


def main() -> None:
    t0 = time.time()
    os.makedirs(R, exist_ok=True)
    os.makedirs(OUT_PRIV, exist_ok=True)

    # 1. Load train_sceneGraphs.json
    sg_path = os.path.join(TR_ONLY, "train_sceneGraphs.json")
    t_sg = time.time()
    sg = json.load(open(sg_path))
    n_sg_imgs = len(sg)
    n_sg_objs = sum(len(v.get("objects", {})) for v in sg.values())
    n_sg_rels = sum(len(o.get("relations", [])) for v in sg.values() for o in v.get("objects", {}).values())
    sg_img_set = set(sg.keys())
    del sg
    print(f"Loaded train_sceneGraphs: imgs={n_sg_imgs}, objs={n_sg_objs}, rels={n_sg_rels} ({time.time()-t_sg:.1f}s)", flush=True)

    # 2. Load train_balanced_questions.json (PRIMARY)
    qb_path = os.path.join(TR_ONLY, "train_balanced_questions.json")
    t_qb = time.time()
    qb = json.load(open(qb_path))
    print(f"Loaded train_balanced_questions: n={len(qb)} ({time.time()-t_qb:.1f}s)", flush=True)

    ans_c = collections.Counter()
    t_struct = collections.Counter()
    t_sem = collections.Counter()
    t_det = collections.Counter()
    op_c = collections.Counter()
    pred_c = collections.Counter()
    depth_c = collections.Counter()
    missing_fields = collections.Counter()
    imgs_b = set()
    n_sg_linked = 0
    n_yn = 0
    n_dup_normq_img = 0
    seen_qi = set()

    # Key maps for balanced yes/no questions ONLY (compact memory!)
    yn_by_ka = collections.defaultdict(lambda: {"yes": [], "no": []})
    yn_by_kd = collections.defaultdict(lambda: {"yes": [], "no": []})
    yn_by_kc_all = collections.defaultdict(lambda: {"yes": set(), "no": set(), "kd": set(), "ka": set(), "preds": collections.Counter(), "n_yes": 0, "n_no": 0})
    asym_det = collections.defaultdict(lambda: [0, 0])  # [yes, no]
    asym_kc = collections.defaultdict(lambda: [0, 0])
    ka_set, kb_set, kc_set, kd_set = set(), set(), set(), set()
    kc_to_kb = collections.defaultdict(set)
    kb_to_kc = collections.defaultdict(set)
    ka_to_kd = collections.defaultdict(set)
    samples_priv = []
    n_non_yn = 0
    non_yn_imgs = set()
    kc_all_imgs = collections.defaultdict(set)

    req_fields = ["question", "imageId", "answer", "semantic", "types", "isBalanced"]
    for qid, rec in qb.items():
        for f in req_fields:
            if f not in rec or rec[f] is None:
                missing_fields[f] += 1
        iid = str(rec.get("imageId", ""))
        imgs_b.add(iid)
        if iid in sg_img_set:
            n_sg_linked += 1
        ans = str(rec.get("answer", "")).strip().lower()
        ans_c[ans] += 1
        tp = rec.get("types", {}) or {}
        ts = str(tp.get("structural", "MISSING"))
        tm = str(tp.get("semantic", "MISSING"))
        td = str(tp.get("detailed", "MISSING"))
        t_struct[ts] += 1; t_sem[tm] += 1; t_det[td] += 1

        ka, kb, kc, kd, preds, pdepth = build_keys(rec)
        if (iid, ka) in seen_qi:
            n_dup_normq_img += 1
        seen_qi.add((iid, ka))
        ka_set.add(ka); kb_set.add(kb); kc_set.add(kc); kd_set.add(kd)
        kc_to_kb[kc].add(kb); kb_to_kc[kb].add(kc); ka_to_kd[ka].add(kd)
        depth_c[pdepth] += 1
        kc_all_imgs[kc].add(iid)
        for st in (rec.get("semantic", []) or []):
            op_c[str(st.get("operation", "")).strip().lower()] += 1
        for pr in preds:
            pred_c[pr] += 1

        if len(samples_priv) < 25:
            samples_priv.append({"qid": qid, "imageId": iid, "ka": ka, "kb": kb, "kc": kc, "kd": kd, "types": tp, "answer": ans})

        if ans in ("yes", "no"):
            n_yn += 1
            idx_a = 0 if ans == "yes" else 1
            asym_det[td][idx_a] += 1
            asym_kc[kc][idx_a] += 1
            yn_by_ka[ka][ans].append(iid)
            yn_by_kd[kd][ans].append(iid)
            st_c = yn_by_kc_all[kc]
            st_c[ans].add(iid); st_c["kd"].add(kd); st_c["ka"].add(ka)
            for pr in preds:
                st_c["preds"][pr] += 1
            if ans == "yes":
                st_c["n_yes"] += 1
            else:
                st_c["n_no"] += 1
        else:
            n_non_yn += 1
            non_yn_imgs.add(iid)

    n_bal = len(qb)
    del qb
    json.dump(samples_priv, open(os.path.join(OUT_PRIV, "gqa_train_samples_private.json"), "w"), indent=2)
    print(f"Audited train_balanced: n={n_bal}, imgs={len(imgs_b)}, yn={n_yn}, ka={len(ka_set)}, kb={len(kb_set)}, kc={len(kc_set)}, kd={len(kd_set)}", flush=True)

    # 3. Stream train_all_questions shards (report full training inventory separately!)
    all_shards = []
    n_all_total = 0
    n_all_yn = 0
    with zipfile.ZipFile(os.path.join(RAW, "questions1.2.zip")) as zf:
        for sh in range(10):
            m = f"train_all_questions/train_all_questions_{sh}.json"
            d = json.loads(zf.read(m))
            ns = len(d)
            ny = sum(1 for v in d.values() if str(v.get("answer", "")).strip().lower() in ("yes", "no"))
            n_all_total += ns; n_all_yn += ny
            all_shards.append({"shard": sh, "n_questions": ns, "n_yn": ny})
            del d
            print(f"  Streamed {m}: n={ns}, yn={ny}", flush=True)

    # 4. Inventory CSV
    inv_rows = [
        {"metric": "train_balanced_questions", "value": n_bal},
        {"metric": "train_balanced_unique_images", "value": len(imgs_b)},
        {"metric": "train_balanced_sg_linked_questions", "value": n_sg_linked},
        {"metric": "train_balanced_yes_no_questions", "value": n_yn},
        {"metric": "train_balanced_non_yes_no_questions", "value": n_non_yn},
        {"metric": "train_balanced_yes_count", "value": ans_c["yes"]},
        {"metric": "train_balanced_no_count", "value": ans_c["no"]},
        {"metric": "train_balanced_unique_answers", "value": len(ans_c)},
        {"metric": "train_balanced_dup_img_normq", "value": n_dup_normq_img},
        {"metric": "train_balanced_keyA_norm_q", "value": len(ka_set)},
        {"metric": "train_balanced_keyB_skeleton", "value": len(kb_set)},
        {"metric": "train_balanced_keyC_predicate_program", "value": len(kc_set)},
        {"metric": "train_balanced_keyD_grounded_composition", "value": len(kd_set)},
        {"metric": "train_balanced_keyA_multi_keyD_collisions", "value": sum(1 for v in ka_to_kd.values() if len(v) > 1)},
        {"metric": "train_sceneGraphs_images", "value": n_sg_imgs},
        {"metric": "train_sceneGraphs_objects", "value": n_sg_objs},
        {"metric": "train_sceneGraphs_relations", "value": n_sg_rels},
        {"metric": "train_all_questions_total", "value": n_all_total},
        {"metric": "train_all_yes_no_total", "value": n_all_yn},
    ]
    with open(os.path.join(P, "A5_0B_INVENTORY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "value"]); w.writeheader(); w.writerows(inv_rows)

    # 5. Complementary-pair feasibility (distinct images, yes/no opposite answer)
    # 5A: Exact normalized question (Key A)
    exact_raw_pairs = 0
    exact_disjoint_lb = 0
    exact_ub = 0
    exact_pairable_keys = 0
    for ka, d in yn_by_ka.items():
        if d["yes"] and d["no"]:
            exact_pairable_keys += 1
            lb, ub = greedy_disjoint_yn_pairs(d["yes"], d["no"])
            exact_disjoint_lb += lb; exact_ub += ub
            # Exact distinct-image pair count: |Y|*|N| - overlap
            yc = collections.Counter(d["yes"]); nc = collections.Counter(d["no"])
            same_img = sum(yc[im] * nc[im] for im in set(yc) & set(nc))
            exact_raw_pairs += len(d["yes"]) * len(d["no"]) - same_img

    # 5B: Equivalent grounded semantics (Key D) with DIFFERENT wording (Key A)
    # Check per Key D: count how many distinct Key A appear in yes vs no
    eq_diffw_keys = 0
    eq_disjoint_lb_total = 0
    eq_ub_total = 0
    kd_meta_by_q = {}  # build small check only for kd with both yes and no
    eq_total_pairable_kd = 0
    for kd, d in yn_by_kd.items():
        if d["yes"] and d["no"]:
            eq_total_pairable_kd += 1
            lb, ub = greedy_disjoint_yn_pairs(d["yes"], d["no"])
            eq_disjoint_lb_total += lb; eq_ub_total += ub
    # Count exact different-wording Key D support directly from Key A -> Key D
    kd_to_ka_yn = collections.defaultdict(lambda: {"yes": set(), "no": set()})
    for ka, kd_s in ka_to_kd.items():
        d = yn_by_ka.get(ka)
        if not d:
            continue
        for kd in kd_s:
            if d["yes"]:
                kd_to_ka_yn[kd]["yes"].add(ka)
            if d["no"]:
                kd_to_ka_yn[kd]["no"].add(ka)
    for kd, s in kd_to_ka_yn.items():
        if len(s["yes"] | s["no"]) >= 2 and s["yes"] and s["no"]:
            # Has at least one (yes_ka, no_ka) with yes_ka != no_ka
            if any(ya != na for ya in s["yes"] for na in s["no"]):
                eq_diffw_keys += 1

    # 6. Relationship (Key C) capacity & coverage/transfer feasibility table
    kc_rows = []
    for kc, st in yn_by_kc_all.items():
        lb, ub = greedy_disjoint_yn_pairs(list(st["yes"]), list(st["no"]))
        n_tot = st["n_yes"] + st["n_no"]
        if lb > 0 or n_tot >= 50:
            kc_rows.append({
                "key_c_len": len(kc),
                "n_yes": st["n_yes"], "n_no": st["n_no"],
                "yes_frac": round(st["n_yes"] / max(1, n_tot), 4),
                "uniq_yes_imgs": len(st["yes"]), "uniq_no_imgs": len(st["no"]),
                "uniq_grounded_kd": len(st["kd"]), "uniq_wording_ka": len(st["ka"]),
                "greedy_img_disjoint_lb": lb, "trivial_ub": ub,
                "top_pred": st["preds"].most_common(1)[0][0] if st["preds"] else "",
                "key_c": kc,
            })
    kc_rows.sort(key=lambda r: (-r["greedy_img_disjoint_lb"], -(r["n_yes"] + r["n_no"])))
    with open(os.path.join(P, "A5_0B_KEYC_CAPACITY_TOP50.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kc_rows[0].keys())); w.writeheader(); w.writerows(kc_rows[:50])

    # Coverage grid: budgets [128,256,512,1024] x relationship counts [4,8,16,32]
    grid_rows = []
    for r_cnt in REL_COUNTS:
        top_r = kc_rows[:r_cnt]
        min_lb = min(x["greedy_img_disjoint_lb"] for x in top_r) if len(top_r) == r_cnt else 0
        sum_lb = sum(x["greedy_img_disjoint_lb"] for x in top_r)
        for ex_b in EXAMPLE_BUDGETS:
            per_rel = ex_b // r_cnt
            even_feas = (len(top_r) == r_cnt and min_lb >= per_rel)
            grid_rows.append({
                "rel_count": r_cnt, "example_budget": ex_b, "examples_per_rel": per_rel,
                "min_rel_greedy_lb": min_lb, "sum_rel_greedy_lb": sum_lb,
                "even_alloc_feasible_lb": even_feas,
                "sum_capacity_feasible_lb": sum_lb >= ex_b,
            })
    with open(os.path.join(P, "A5_0B_COVERAGE_GRID.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys())); w.writeheader(); w.writerows(grid_rows)

    # Answer leakage / positive-negative asymmetry summary (top 15 detailed types)
    asym_rows = []
    for td, (ny, nn) in sorted(asym_det.items(), key=lambda x: -(x[1][0] + x[1][1]))[:15]:
        asym_rows.append({"types_detailed": td, "n_yes": ny, "n_no": nn, "yes_frac": round(ny / max(1, ny + nn), 4)})
    # Also count Key C programs that are 100% yes or 100% no (n>=20)
    n_kc_skew_ge20 = sum(1 for kc, (ny, nn) in asym_kc.items() if (ny + nn) >= 20 and (ny == 0 or nn == 0))
    n_kc_ge20 = sum(1 for kc, (ny, nn) in asym_kc.items() if (ny + nn) >= 20)

    rcpt = {
        "schema_version": "paper_a_a5_0b_audit_receipt_v1",
        "stage": "A5-0B",
        "status": "A5_0B_AUDIT_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a5_0b_audit.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "train_only_no_val_test": True,
        "raw_sceneGraphs_sha256": sha256_file(os.path.join(RAW, "sceneGraphs.zip")),
        "raw_questions12_sha256": sha256_file(os.path.join(RAW, "questions1.2.zip")),
        "train_balanced_n": n_bal,
        "train_balanced_imgs": len(imgs_b),
        "train_balanced_sg_linked": n_sg_linked,
        "train_balanced_yn": n_yn,
        "train_balanced_non_yn": n_non_yn,
        "train_balanced_non_yn_imgs": len(non_yn_imgs),
        "train_all_total": n_all_total,
        "train_all_yn": n_all_yn,
        "train_all_shards": all_shards,
        "missing_fields": dict(missing_fields),
        "types_structural": dict(t_struct),
        "types_semantic": dict(t_sem),
        "top15_types_detailed": t_det.most_common(15),
        "top15_operations": op_c.most_common(15),
        "top15_predicates": pred_c.most_common(15),
        "program_depth_counts": {str(k): v for k, v in sorted(depth_c.items())},
        "keys": {"A_norm_q": len(ka_set), "B_skeleton": len(kb_set), "C_predicate_program": len(kc_set), "D_grounded_composition": len(kd_set)},
        "complementary_pairs": {
            "exact_norm_q_pairable_keys": exact_pairable_keys,
            "exact_norm_q_raw_pairs_distinct_img": exact_raw_pairs,
            "exact_norm_q_greedy_disjoint_lb_sum": exact_disjoint_lb,
            "exact_norm_q_trivial_ub_sum": exact_ub,
            "grounded_kd_pairable_keys": eq_total_pairable_kd,
            "grounded_kd_diff_wording_keys": eq_diffw_keys,
            "grounded_kd_greedy_disjoint_lb_sum": eq_disjoint_lb_total,
            "grounded_kd_trivial_ub_sum": eq_ub_total,
        },
        "asymmetry_leakage_audit": {
            "top15_detailed_yes_no": asym_rows,
            "n_keyc_ge20": n_kc_ge20,
            "n_keyc_ge20_single_polarity": n_kc_skew_ge20,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R, "A5_0B_AUDIT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-0B AUDIT: bal={n_bal}, all={n_all_total}, exact_lb={exact_disjoint_lb}, kd_diffw_keys={eq_diffw_keys}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
