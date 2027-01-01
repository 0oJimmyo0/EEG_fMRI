"""A5-0B-R — Corrected GQA Semantic Pairing & Globally Image-Disjoint Coverage Feasibility.

CPU-only. Preserves A5-0B unchanged. Reuses train_balanced_questions.json ONLY.
No downloads, images, training, feature extraction, or val/test/sealed access.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_ONLY = os.path.join(DATA, "paper_a-a5_0b", "train_only")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_0b_r")

ID_OR_DASH = re.compile(r"\s*\(\s*(?:\d+(?:\s*,\s*\d+)*|-)\s*\)\s*")
HAS_DASH = re.compile(r"\(\s*-\s*\)")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")
N_GRID = [128, 256, 512, 1024]
R_GRID = [4, 8, 16, 32]
PROBE_BUDGETS = [32, 64, 128]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def strip_ids(arg: str) -> str:
    return re.sub(r"\s+", " ", ID_OR_DASH.sub(" ", str(arg))).strip().lower()


def parse_record(rec: dict) -> dict:
    """Parse Keys A/B/C/D and directed relational (P, C) without using answer/fullAnswer/types.detailed."""
    ka = norm_q(rec.get("question", ""))
    sem = rec.get("semantic", []) or []
    bp, cp, dp = [], [], []
    depths = []
    step_objs = {}
    rel_p = []
    rel_c = []
    n_rel_ops = 0
    n_rel_unresolved = 0
    has_missing_marker = False
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        deps = tuple(int(x) for x in st.get("dependencies", []) if str(x).lstrip("-").isdigit())
        d = 1 + max((depths[x] for x in deps if 0 <= x < len(depths)), default=0)
        depths.append(d)
        raw_arg = str(st.get("argument", ""))
        if HAS_DASH.search(raw_arg):
            has_missing_marker = True
        ca = strip_ids(raw_arg)
        bp.append(f"{op}[{','.join(str(x) for x in deps)}]")
        if op == "select":
            step_objs[idx] = ca or "<OBJ>"
            c_a, d_a = "<OBJ>", (ca or "<OBJ>")
        elif op in ("relate", "verify rel"):
            n_rel_ops += 1
            m = REL_ARG.match(ca)
            if m:
                arg_obj, pred, role = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
                dep_obj = step_objs.get(deps[0], "_") if deps else "_"
                if pred and role in ("s", "o"):
                    c_a = f"_,{pred},{role}"
                    d_a = f"{arg_obj or '_'},{pred},{role}"
                    # Resolve directed subject -> predicate -> object using dep_obj and arg_obj
                    if role == "o":
                        subj, obj = dep_obj, (arg_obj or "_")
                    else:
                        subj, obj = (arg_obj or "_"), dep_obj
                    rel_p.append((pred, role))
                    rel_c.append((subj, pred, obj))
                else:
                    n_rel_unresolved += 1
                    c_a, d_a = "<REL>", (ca or "<REL>")
            else:
                n_rel_unresolved += 1
                c_a, d_a = "<REL>", (ca or "<REL>")
        else:
            if deps and deps[0] in step_objs:
                step_objs[idx] = step_objs[deps[0]]
            c_a, d_a = ca, ca
        cp.append(f"{op}:{c_a}[{','.join(str(x) for x in deps)}]")
        dp.append(f"{op}:{d_a}[{','.join(str(x) for x in deps)}]")
    # Primary directed relation P/C when exactly one reliably parsed relational op exists
    p_key = f"{rel_p[0][0]}|{rel_p[0][1]}" if len(rel_p) == 1 else ""
    c_key = f"{rel_c[0][0]}|{rel_c[0][1]}|{rel_c[0][2]}" if len(rel_c) == 1 else ""
    return {
        "ka": ka, "kb": "->".join(bp), "kc": "->".join(cp), "kd": "->".join(dp),
        "p_key": p_key, "c_key": c_key, "depth": max(depths) if depths else 0,
        "n_rel_ops": n_rel_ops, "n_rel_unresolved": n_rel_unresolved,
        "has_missing_marker": has_missing_marker,
    }


def pair_greedy_distinct_img(yes_recs: list[tuple[str, str, str]], no_recs: list[tuple[str, str, str]], diff_wording: bool, used_imgs: set[str], limit: int | None = None) -> list[tuple[str, str, str, str]]:
    """Pair (qid, img, ka) from yes_recs and no_recs with distinct images (and optionally ka1 != ka2)."""
    ys = sorted(yes_recs, key=lambda x: (x[1], x[0]))
    ns = sorted(no_recs, key=lambda x: (x[1], x[0]))
    out = []
    used_n = set()
    ptr = 0
    for qy, iy, ky in ys:
        if iy in used_imgs:
            continue
        chosen = None
        for j in range(ptr, len(ns)):
            qn, in_, kn = ns[j]
            if j in used_n or in_ in used_imgs or in_ == iy:
                continue
            if diff_wording and ky == kn:
                continue
            chosen = j
            break
        if chosen is not None:
            qn, in_, kn = ns[chosen]
            used_imgs.add(iy); used_imgs.add(in_); used_n.add(chosen)
            out.append((qy, iy, qn, in_))
            if limit is not None and len(out) >= limit:
                break
        if not diff_wording:
            while ptr < len(ns) and (ptr in used_n or ns[ptr][1] in used_imgs):
                ptr += 1
    return out


def gini(vals: list[int]) -> float:
    a = np.sort(np.array(vals, dtype=np.float64))
    if a.sum() == 0:
        return 0.0
    n = len(a)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * a) / (n * np.sum(a))) - (n + 1) / n)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))
    print(f"Loaded train_balanced_questions: {len(qb)}", flush=True)

    # Task 1 & 2 parsing across all 943,000 records (compact storage for yes/no)
    n_rel_ops_tot = 0
    n_rel_unres_tot = 0
    n_miss_dash_yes = 0
    n_miss_dash_no = 0
    n_yn = 0
    n_single_rel_yn = 0
    parser_examples = {"missing_marker": [], "unresolved_rel": []}

    ka_to_kds = collections.defaultdict(set)
    yn_by_kakd = collections.defaultdict(lambda: {"yes": [], "no": []})
    yn_by_kd = collections.defaultdict(lambda: {"yes": [], "no": []})
    p_stats = collections.defaultdict(lambda: {"yes": [], "no": [], "comps": set(), "kas": set(), "depths": [], "miss_yes": 0, "miss_no": 0})
    c_stats = collections.defaultdict(lambda: {"yes": [], "no": [], "p_key": ""})
    rec_meta = {}  # only for single-rel yes/no records (qid -> (img, ans, ka, kd, p_key, c_key, miss))
    n_kb_set = set()
    n_kc_set = set()

    for qid, rec in qb.items():
        pr = parse_record(rec)
        n_rel_ops_tot += pr["n_rel_ops"]
        n_rel_unres_tot += pr["n_rel_unresolved"]
        n_kb_set.add(pr["kb"]); n_kc_set.add(pr["kc"])
        ka_to_kds[pr["ka"]].add(pr["kd"])
        ans = str(rec.get("answer", "")).strip().lower()
        iid = str(rec.get("imageId", ""))
        if pr["has_missing_marker"] and len(parser_examples["missing_marker"]) < 10:
            parser_examples["missing_marker"].append({"qid": qid, "ans": ans, "sem": rec.get("semantic", [])})
        if pr["n_rel_unresolved"] > 0 and len(parser_examples["unresolved_rel"]) < 10:
            parser_examples["unresolved_rel"].append({"qid": qid, "ans": ans, "sem": rec.get("semantic", [])})
        if ans not in ("yes", "no"):
            continue
        n_yn += 1
        if pr["has_missing_marker"]:
            if ans == "yes": n_miss_dash_yes += 1
            else: n_miss_dash_no += 1
        yn_by_kakd[(pr["ka"], pr["kd"])][ans].append((qid, iid, pr["ka"]))
        yn_by_kd[pr["kd"]][ans].append((qid, iid, pr["ka"]))
        if pr["p_key"] and pr["c_key"]:
            n_single_rel_yn += 1
            rec_meta[qid] = (iid, ans, pr["ka"], pr["kd"], pr["p_key"], pr["c_key"], pr["has_missing_marker"])
            ps = p_stats[pr["p_key"]]
            ps[ans].append((qid, iid, pr["ka"]))
            ps["comps"].add(pr["c_key"]); ps["kas"].add(pr["ka"]); ps["depths"].append(pr["depth"])
            if pr["has_missing_marker"]:
                if ans == "yes": ps["miss_yes"] += 1
                else: ps["miss_no"] += 1
            cs = c_stats[(pr["p_key"], pr["c_key"])]
            cs[ans].append((qid, iid, pr["ka"])); cs["p_key"] = pr["p_key"]
    del qb

    # Task 1: Corrected record-level pairing
    n_ambig_ka = sum(1 for kds in ka_to_kds.values() if len(kds) > 1)
    exact_compat_groups = 0
    exact_compat_lb = 0
    exact_compat_ub = 0
    exact_compat_excl_ambig_groups = 0
    for (ka, kd), d in yn_by_kakd.items():
        if d["yes"] and d["no"]:
            if len(ka_to_kds[ka]) > 1:
                exact_compat_excl_ambig_groups += 1
            exact_compat_groups += 1
            ub = min(len(d["yes"]), len(d["no"]))
            pr_list = pair_greedy_distinct_img(d["yes"], d["no"], False, set())
            exact_compat_lb += len(pr_list); exact_compat_ub += ub

    kd_all_groups = 0
    kd_all_lb = 0
    kd_all_ub = 0
    kd_diffw_groups = 0
    kd_diffw_lb = 0
    diffw_witnesses_sample = []
    for kd, d in yn_by_kd.items():
        if not (d["yes"] and d["no"]):
            continue
        kd_all_groups += 1
        kd_all_ub += min(len(d["yes"]), len(d["no"]))
        all_p = pair_greedy_distinct_img(d["yes"], d["no"], False, set())
        kd_all_lb += len(all_p)
        # Check diff-wording directly from individual records!
        y_kas = {x[2] for x in d["yes"]}
        n_kas = {x[2] for x in d["no"]}
        if any(yk != nk for yk in y_kas for nk in n_kas):
            dw_p = pair_greedy_distinct_img(d["yes"], d["no"], True, set())
            if dw_p:
                kd_diffw_groups += 1
                kd_diffw_lb += len(dw_p)
                if len(diffw_witnesses_sample) < 10:
                    qy, iy, qn, in_ = dw_p[0]
                    diffw_witnesses_sample.append({"kd": kd, "q_yes": qy, "img_yes": iy, "q_no": qn, "img_no": in_})

    assert kd_diffw_groups <= kd_all_groups, f"Impossible: {kd_diffw_groups} > {kd_all_groups}"
    assert kd_diffw_lb <= kd_all_lb, f"Impossible: {kd_diffw_lb} > {kd_all_lb}"
    print(f"TASK 1 FIXED: exact_compat_groups={exact_compat_groups} (lb={exact_compat_lb}), kd_all_groups={kd_all_groups} (lb={kd_all_lb}), kd_diffw_groups={kd_diffw_groups} (lb={kd_diffw_lb})", flush=True)

    # Task 2: Predicate (P) & composition (C) frequencies (polarity-aware, NO generic skeletons!)
    # Only keep compositions C that have BOTH yes and no records (same grounded composition opposite polarity!)
    comp_pairs_by_p = collections.defaultdict(list)  # p_key -> list of (c_key, [(qy,iy,qn,in_), ...])
    p_rows = []
    for p_key, st in p_stats.items():
        if not (st["yes"] and st["no"]):
            continue
        # Count compatible-composition pairable instances within this predicate P
        n_comp_pairable = 0
        c_list = []
        for ck in st["comps"]:
            cd = c_stats[(p_key, ck)]
            if cd["yes"] and cd["no"]:
                prs = pair_greedy_distinct_img(cd["yes"], cd["no"], False, set())
                if prs:
                    n_comp_pairable += len(prs)
                    c_list.append((ck, prs))
        if n_comp_pairable == 0:
            continue
        comp_pairs_by_p[p_key] = c_list
        n_tot = len(st["yes"]) + len(st["no"])
        p_rows.append({
            "p_key": p_key, "n_yes": len(st["yes"]), "n_no": len(st["no"]),
            "yes_frac": round(len(st["yes"]) / n_tot, 4),
            "n_uniq_comps": len(st["comps"]), "n_pairable_comps": len(c_list),
            "indep_comp_pair_lb": n_comp_pairable,
            "n_uniq_wording_ka": len(st["kas"]),
            "mean_depth": round(float(np.mean(st["depths"])), 2),
            "miss_dash_yes": st["miss_yes"], "miss_dash_no": st["miss_no"],
        })
    p_rows.sort(key=lambda r: (-r["indep_comp_pair_lb"], -r["n_pairable_comps"], r["p_key"]))
    with open(os.path.join(P, "A5_0B_R_PREDICATES_TOP50.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(p_rows[0].keys())); w.writeheader(); w.writerows(p_rows[:50])
    print(f"TASK 2: pairable directed predicates P={len(p_rows)}, top5={[(r['p_key'], r['indep_comp_pair_lb']) for r in p_rows[:5]]}", flush=True)

    # Task 3: Construct ACTUAL globally image-disjoint joint witnesses for N=[128,256,512,1024] x R=[4,8,16,32]
    # Also simultaneously reserve probe budgets [32, 64, 128] per regime (unseen_image, unseen_composition, withheld_predicate)
    def build_joint_witness(selected_ps: list[str], quota: int, probe_b: int) -> dict:
        used_global = set()
        # Sort selected predicates scarcest-first (MRV) for greedy joint allocation
        ordered_ps = sorted(selected_ps, key=lambda pk: sum(len(prs) for _, prs in comp_pairs_by_p[pk]))
        fit_by_p = {}
        fit_comps_by_p = {}
        ok_fit = True
        for pk in ordered_ps:
            got = []
            used_c = set()
            for ck, prs in sorted(comp_pairs_by_p[pk], key=lambda x: -len(x[1])):
                for qy, iy, qn, in_ in prs:
                    if iy in used_global or in_ in used_global:
                        continue
                    used_global.add(iy); used_global.add(in_)
                    got.append([qy, iy, qn, in_, ck, pk])
                    used_c.add(ck)
                    if len(got) == quota:
                        break
                if len(got) == quota:
                    break
            if len(got) < quota:
                ok_fit = False
            fit_by_p[pk] = got
            fit_comps_by_p[pk] = used_c

        if not ok_fit or probe_b == 0:
            return {"status": "CONSTRUCTIVE_LB_FEASIBLE" if ok_fit else "UNRESOLVED_SEARCH_FAILED", "ok_fit": ok_fit, "fit_by_p": fit_by_p, "probe_ui": [], "probe_uc": [], "probe_wp": []}

        # Simultaneous globally disjoint probes!
        # 1. unseen_image (same selected_ps, new images)
        p_ui = []
        for pk in ordered_ps:
            for ck, prs in comp_pairs_by_p[pk]:
                for qy, iy, qn, in_ in prs:
                    if iy in used_global or in_ in used_global:
                        continue
                    used_global.add(iy); used_global.add(in_)
                    p_ui.append([qy, iy, qn, in_, ck, pk])
                    if len(p_ui) == probe_b:
                        break
                if len(p_ui) == probe_b:
                    break
            if len(p_ui) == probe_b:
                break
        # 2. unseen_composition (same selected_ps, compositions NOT in fit_comps_by_p)
        p_uc = []
        for pk in ordered_ps:
            for ck, prs in comp_pairs_by_p[pk]:
                if ck in fit_comps_by_p[pk]:
                    continue
                for qy, iy, qn, in_ in prs:
                    if iy in used_global or in_ in used_global:
                        continue
                    used_global.add(iy); used_global.add(in_)
                    p_uc.append([qy, iy, qn, in_, ck, pk])
                    if len(p_uc) == probe_b:
                        break
                if len(p_uc) == probe_b:
                    break
            if len(p_uc) == probe_b:
                break
        # 3. withheld_predicate (predicates NOT in selected_ps)
        sel_set = set(selected_ps)
        p_wp = []
        for r_info in p_rows:
            pk = r_info["p_key"]
            if pk in sel_set:
                continue
            for ck, prs in comp_pairs_by_p[pk]:
                for qy, iy, qn, in_ in prs:
                    if iy in used_global or in_ in used_global:
                        continue
                    used_global.add(iy); used_global.add(in_)
                    p_wp.append([qy, iy, qn, in_, ck, pk])
                    if len(p_wp) == probe_b:
                        break
                if len(p_wp) == probe_b:
                    break
            if len(p_wp) == probe_b:
                break
        return {
            "status": "CONSTRUCTIVE_LB_FEASIBLE" if (len(p_ui) == probe_b and len(p_uc) == probe_b and len(p_wp) == probe_b) else "FIT_OK_PROBE_SHORTFALL",
            "ok_fit": True, "fit_by_p": fit_by_p,
            "probe_ui": p_ui, "probe_uc": p_uc, "probe_wp": p_wp,
        }

    witnesses_priv = {}
    grid_rows = []
    for r_cnt in R_GRID:
        sel_ps = [x["p_key"] for x in p_rows[:r_cnt]]
        for n_pairs in N_GRID:
            quota = n_pairs // r_cnt
            for pb in [0] + PROBE_BUDGETS:
                if pb > 0 and n_pairs not in (256, 512, 1024):
                    continue
                res = build_joint_witness(sel_ps, quota, pb)
                wk = f"R{r_cnt}_N{n_pairs}_PB{pb}"
                if res["ok_fit"] and (pb == 0 or pb == 128):
                    witnesses_priv[wk] = {"R": r_cnt, "N": n_pairs, "quota": quota, "probe_budget": pb, "selected_ps": sel_ps, "fit_by_p": res["fit_by_p"], "probe_ui": res["probe_ui"], "probe_uc": res["probe_uc"], "probe_wp": res["probe_wp"]}
                grid_rows.append({
                    "R_predicates": r_cnt, "N_pairs": n_pairs, "quota_per_pred": quota,
                    "probe_budget_per_regime": pb,
                    "fit_ok": res["ok_fit"],
                    "probe_ui_n": len(res["probe_ui"]), "probe_uc_n": len(res["probe_uc"]), "probe_wp_n": len(res["probe_wp"]),
                    "status": res["status"],
                })
    with open(os.path.join(P, "A5_0B_R_JOINT_GRID.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys())); w.writeheader(); w.writerows(grid_rows)

    # Alternative counterbalanced predicate set (rank 8..16 vs 0..8)
    alt_r8 = [x["p_key"] for x in p_rows[8:16]]
    alt_res = build_joint_witness(alt_r8, 512 // 8, 128)

    # Fixed predicate count (R=8), varying compositions per predicate [2, 4, 8, 16]
    var_comp_rows = []
    sel_r8 = [x["p_key"] for x in p_rows[:8]]
    for k_comp in [2, 4, 8, 16]:
        min_inst = min(len(sorted(comp_pairs_by_p[pk], key=lambda x: -len(x[1]))[:k_comp]) for pk in sel_r8)
        ok_kc = all(len(comp_pairs_by_p[pk]) >= k_comp for pk in sel_r8)
        var_comp_rows.append({"R": 8, "comps_per_pred": k_comp, "all_preds_have_k_comps": ok_kc, "min_comps_avail": min_inst})

    # Fixed composition count (16 compositions), varying instances per composition [2, 4, 8]
    all_c_ranked = sorted([(ck, len(prs)) for pk in sel_r8 for ck, prs in comp_pairs_by_p[pk]], key=lambda x: -x[1])
    var_inst_rows = [{"K_comps": 16, "instances_per_comp": m_inst, "feasible_16_comps": (len(all_c_ranked) >= 16 and all_c_ranked[15][1] >= m_inst), "rank16_avail_inst": all_c_ranked[15][1] if len(all_c_ranked) >= 16 else 0} for m_inst in [2, 4, 8]]

    # Save private witnesses + examples
    wit_path = os.path.join(OUT_PRIV, "a5_0b_r_witnesses_private.json")
    json.dump({"witnesses": witnesses_priv, "diffw_samples": diffw_witnesses_sample, "parser_examples": parser_examples}, open(wit_path, "w"))
    wit_sha = sha256_file(wit_path)

    # Confounder summary
    p_gini = gini([r["indep_comp_pair_lb"] for r in p_rows])
    tot_p_lb = sum(r["indep_comp_pair_lb"] for r in p_rows)
    top5_share = sum(r["indep_comp_pair_lb"] for r in p_rows[:5]) / max(1, tot_p_lb)

    rcpt = {
        "schema_version": "paper_a_a5_0b_r_audit_receipt_v1",
        "stage": "A5-0B-R",
        "status": "A5_0B_R_AUDIT_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a5_0b_r_audit.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "train_only_no_val_test": True,
        "private_witnesses_sha256": wit_sha,
        "parser_audit": {
            "total_rel_ops": n_rel_ops_tot,
            "unresolved_rel_ops": n_rel_unres_tot,
            "missing_dash_marker_yes": n_miss_dash_yes,
            "missing_dash_marker_no": n_miss_dash_no,
            "single_rel_yn_records": n_single_rel_yn,
            "total_yn_records": n_yn,
            "keyB_unique": len(n_kb_set),
            "keyC_unique": len(n_kc_set),
        },
        "corrected_pairing": {
            "ambiguous_ka_multi_kd": n_ambig_ka,
            "exact_compat_groups": exact_compat_groups,
            "exact_compat_excl_ambig_groups": exact_compat_excl_ambig_groups,
            "exact_compat_greedy_lb": exact_compat_lb,
            "exact_compat_trivial_ub": exact_compat_ub,
            "kd_all_pairable_groups": kd_all_groups,
            "kd_all_greedy_lb": kd_all_lb,
            "kd_all_trivial_ub": kd_all_ub,
            "kd_diff_wording_groups": kd_diffw_groups,
            "kd_diff_wording_greedy_lb": kd_diffw_lb,
            "invariant_diffw_le_all_groups": kd_diffw_groups <= kd_all_groups,
        },
        "predicate_summary": {
            "n_pairable_directed_predicates": len(p_rows),
            "gini_concentration": round(p_gini, 4),
            "top5_share": round(top5_share, 4),
            "alt_counterbalanced_r8_n512_pb128_status": alt_res["status"],
        },
        "varying_comps_fixed_r8": var_comp_rows,
        "varying_insts_fixed_c16": var_inst_rows,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R, "A5_0B_R_AUDIT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-0B-R AUDIT: witnesses={len(witnesses_priv)}, wit_sha={wit_sha[:12]}..., elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
