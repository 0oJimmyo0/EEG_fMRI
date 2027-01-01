"""A5-1A-R — Repair A5-1A Gating & Construct Compact Matched GQA Coverage Designs.

CPU-only. SLURM batch/neurogroup. Metadata only; preserves A5-1A untouched.
1. Recomputes original A5-1A 72-row grid with independent N=128 vs N=256 gating.
2. Constructs compact matched grid (K2_N64, K4_N64, K8_N64, K4_N128, K8_N128, K8_N256)
   for Tier A/B x R in [4, 8] x 3 draws (reusing A5-1A TB_R4_d0/TB_R8_d0 K8 witnesses).
3. Constructs common globally disjoint UI/UC/WP probes (budgets [32, 64, 128]).
4. Checks scene-graph object grounding on positive endpoints and nuisance diagnostics.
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
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_ONLY = os.path.join(DATA, "paper_a-a5_0b", "train_only")
A51A_WIT = os.path.join(DATA, "paper_a-a5_1a", "a5_1a_witnesses_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1a_r")

ID_OR_DASH = re.compile(r"\s*\(\s*(?:\d+(?:\s*,\s*\d+)*|-)\s*\)\s*")
HAS_DASH = re.compile(r"\(\s*-\s*\)")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")
PLACEHOLDERS = {"", "_", "<obj>", "<rel>", "<OBJ>", "<REL>"}
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]
COMPACT_ARMS = [(2, 64), (4, 64), (8, 64), (4, 128), (8, 128), (8, 256)]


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


def strict_parse(rec: dict) -> tuple[bool, str, dict]:
    sem = rec.get("semantic", []) or []
    if not sem:
        return False, "empty_sem", {}
    canon_steps, depths, step_objs, rel_hits = [], [], {}, []
    has_missing = False
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        deps = []
        for x in st.get("dependencies", []):
            if not (isinstance(x, (int, str)) and str(x).isdigit()):
                return False, "bad_dep", {}
            xi = int(x)
            if xi < 0 or xi >= idx:
                return False, "invalid_dep_dag", {}
            deps.append(xi)
        d = 1 + max((depths[x] for x in deps), default=0)
        depths.append(d)
        raw_arg = str(st.get("argument", ""))
        if HAS_DASH.search(raw_arg):
            has_missing = True
        ca = strip_ids(raw_arg)
        if op == "select":
            if ca in PLACEHOLDERS:
                return False, "placeholder_select", {}
            step_objs[idx] = ca; canon_arg = ca
        elif op in ("relate", "verify rel"):
            m = REL_ARG.match(ca)
            if not m:
                return False, "unresolved_rel", {}
            ao, pred, role = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if not pred or role not in ("s", "o") or not deps or deps[0] not in step_objs:
                return False, "unresolved_rel_role_or_dep", {}
            do = step_objs[deps[0]]
            if ao in PLACEHOLDERS or do in PLACEHOLDERS:
                return False, "placeholder_rel_obj", {}
            subj, obj = (do, ao) if role == "o" else (ao, do)
            rel_hits.append((pred, role, subj, obj))
            canon_arg = f"{ao},{pred},{role}"
        else:
            if deps and deps[0] in step_objs:
                step_objs[idx] = step_objs[deps[0]]
            canon_arg = ca
        canon_steps.append(f"{op}:{canon_arg}[{','.join(str(x) for x in deps)}]")
    if len(rel_hits) != 1:
        return False, "rel_count_ne_1", {}
    pred, role, subj, obj = rel_hits[0]
    return True, "ok", {
        "ka": norm_q(rec.get("question", "")),
        "canon_prog": "->".join(canon_steps),
        "base_pred": pred, "role": role,
        "p_key": f"{pred}|{role}",
        "c_key": f"{subj}|{pred}|{obj}|{role}",
        "subj": subj, "obj": obj,
        "depth": max(depths), "has_missing": has_missing,
        "q_len_words": len(norm_q(rec.get("question", "")).split()),
    }


def pair_records(yes_l, no_l, diff_wording: bool):
    ys = sorted(yes_l, key=lambda x: (x[1], x[0]))
    ns = sorted(no_l, key=lambda x: (x[1], x[0]))
    out, used, used_n = [], set(), set()
    for qy, iy, ky in ys:
        if iy in used:
            continue
        for j, (qn, in_, kn) in enumerate(ns):
            if j in used_n or in_ in used or in_ == iy:
                continue
            if diff_wording and ky == kn:
                continue
            used.add(iy); used.add(in_); used_n.add(j)
            out.append((qy, iy, qn, in_))
            break
    return out


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    sg = json.load(open(os.path.join(TR_ONLY, "train_sceneGraphs.json")))
    sg_obj_names = {iid: {o.get("name", "").strip().lower() for o in v.get("objects", {}).values()} for iid, v in sg.items()}
    del sg
    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))
    prev_wit = json.load(open(A51A_WIT))["witnesses"]

    tier_a_groups = collections.defaultdict(lambda: {"yes": [], "no": [], "p_key": "", "c_key": "", "base_pred": "", "depth": 0, "subj": "", "obj": ""})
    tier_b_groups = collections.defaultdict(lambda: {"yes": [], "no": [], "p_key": "", "c_key": "", "base_pred": "", "depth": 0, "subj": "", "obj": ""})
    q_meta = {}

    for qid, rec in qb.items():
        ans = str(rec.get("answer", "")).strip().lower()
        if ans not in ("yes", "no"):
            continue
        iid = str(rec.get("imageId", ""))
        if iid not in sg_obj_names:
            continue
        ok, _, info = strict_parse(rec)
        if not ok:
            continue
        q_meta[qid] = (iid, ans, info["ka"], info["subj"], info["obj"], info["depth"], info["q_len_words"], info["has_missing"])
        for grps, gkey in ((tier_a_groups, (info["ka"], info["canon_prog"])), (tier_b_groups, info["canon_prog"])):
            g = grps[gkey]
            g[ans].append((qid, iid, info["ka"]))
            g["p_key"] = info["p_key"]; g["c_key"] = info["c_key"]; g["base_pred"] = info["base_pred"]; g["depth"] = info["depth"]
            g["subj"] = info["subj"]; g["obj"] = info["obj"]
    del qb

    def build_tier_pool(groups: dict, diff_wording: bool):
        by_pc = collections.defaultdict(lambda: collections.defaultdict(list))
        p_base = {}
        for g in groups.values():
            if not (g["yes"] and g["no"]):
                continue
            prs = pair_records(g["yes"], g["no"], diff_wording)
            if not prs:
                continue
            pk, ck, bp = g["p_key"], g["c_key"], g["base_pred"]
            p_base[pk] = bp
            for qy, iy, qn, in_ in prs:
                by_pc[pk][ck].append([qy, iy, qn, in_, ck, pk, bp, g["depth"]])
        clean_pc = collections.defaultdict(dict)
        for pk, cmap in by_pc.items():
            for ck, plist in cmap.items():
                used, kept = set(), []
                for row in sorted(plist, key=lambda r: (r[1], r[3], r[0])):
                    if row[1] in used or row[3] in used:
                        continue
                    used.add(row[1]); used.add(row[3])
                    kept.append(row)
                if kept:
                    clean_pc[pk][ck] = kept
        return clean_pc, p_base

    pool_a, base_a = build_tier_pool(tier_a_groups, False)
    pool_b, base_b = build_tier_pool(tier_b_groups, True)

    def select_preds(pool, p_base, r_cnt):
        ranked = []
        for pk, cmap in pool.items():
            cl = sorted([len(v) for v in cmap.values()], reverse=True)
            if len(cl) < 2:
                continue
            ranked.append((pk, p_base[pk], len(cl), cl[7] if len(cl) >= 8 else 0, cl[1], sum(cl)))
        ranked.sort(key=lambda x: (-int(x[2] >= 8), -x[3], -x[4], -x[5], x[0]))
        sel, used_b = [], set()
        for pk, bp, nc, *_ in ranked:
            if bp in used_b or nc < 8:
                continue
            sel.append(pk); used_b.add(bp)
            if len(sel) == r_cnt:
                break
        return sel, used_b, ranked

    # 1. Recompute ORIGINAL A5-1A 72-row grid with INDEPENDENT N=128 vs N=256 gating!
    orig_csv = list(csv.DictReader(open(os.path.join(P, "A5_1A_FEASIBILITY_GRID.csv"))))
    orig_map = {(r["tier"], int(r["R"]), int(r["K"]), int(r["N"]), int(r["draw"])): (r["fit_ok"] == "True") for r in orig_csv}
    recomp_rows = []
    n_changed = 0
    for tier_name, pool, p_base in (("A", pool_a, base_a), ("B", pool_b, base_b)):
        for r_cnt in (4, 8):
            sel_ps, used_b, ranked = select_preds(pool, p_base, r_cnt)
            for dr in DRAWS:
                rng = np.random.default_rng(seed=SEEDS[dr] * 1000 + r_cnt * 10 + (1 if tier_name == "A" else 2))
                q_k2_max = (256 // (r_cnt * 2)) + 16
                comps_nested = {}
                for pk in sel_ps:
                    c_all = sorted(pool[pk].items(), key=lambda kv: (-len(kv[1]), kv[0]))
                    tp = [ck for ck, pl in c_all if len(pl) >= q_k2_max]
                    tp = tp[:min(16, len(tp))] if len(tp) >= 8 else [ck for ck, _ in c_all[:min(16, len(c_all))]]
                    if dr == 0:
                        c8 = tp[:8]
                    else:
                        perm = rng.permutation(len(tp))[:8]
                        c8 = sorted([tp[int(i)] for i in perm], key=lambda ck: (-len(pool[pk][ck]), ck))
                    comps_nested[pk] = {"K2": c8[:2], "K4": c8[:4], "K8": c8[:8]}
                for k_cnt in (2, 4, 8):
                    q128 = 128 // (r_cnt * k_cnt)
                    q256 = 256 // (r_cnt * k_cnt)
                    used_k = set(); f256 = {}; f128 = {}
                    for pk in sel_ps:
                        for ck in comps_nested[pk][f"K{k_cnt}"]:
                            got = []
                            for row in pool[pk][ck]:
                                if row[1] in used_k or row[3] in used_k:
                                    continue
                                used_k.add(row[1]); used_k.add(row[3]); got.append(row)
                                if len(got) == q256:
                                    break
                            f256[ck] = got; f128[ck] = got[:q128]
                    for n_cnt, fm, qn in ((128, f128, q128), (256, f256, q256)):
                        ok_ind = (len(fm) == r_cnt * k_cnt and all(len(v) == qn for v in fm.values()))
                        prev_ok = orig_map[(tier_name, r_cnt, k_cnt, n_cnt, dr)]
                        if ok_ind != prev_ok:
                            n_changed += 1
                        recomp_rows.append({
                            "tier": tier_name, "R": r_cnt, "K": k_cnt, "N": n_cnt, "draw": dr,
                            "quota_per_comp": qn, "prev_a51a_fit_ok": prev_ok, "indep_fit_ok": ok_ind,
                            "changed": ok_ind != prev_ok,
                            "min_comp_achieved": min((len(v) for v in fm.values()), default=0),
                            "status": "FEASIBLE" if ok_ind else "UNRESOLVED_SEARCH_FAILED",
                        })
    with open(os.path.join(P, "A5_1A_R_ORIGINAL_GRID_RECOMPUTED.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recomp_rows[0].keys())); w.writeheader(); w.writerows(recomp_rows)
    print(f"TASK 1 REPAIRED GRID: indep_ok={sum(r['indep_fit_ok'] for r in recomp_rows)}/72, changed_vs_a51a={n_changed}", flush=True)

    # 2. Construct COMPACT MATCHED GRID: (2,64), (4,64), (8,64), (4,128), (8,128), (8,256)
    compact_rows = []
    compact_witnesses = {}
    assign_overlap_rows = []
    sg_grounding = {"pos_checked": 0, "pos_both_in_sg": 0, "pos_subj_absent": 0, "pos_obj_absent": 0}

    for tier_name, pool, p_base in (("A", pool_a, base_a), ("B", pool_b, base_b)):
        for r_cnt in (4, 8):
            sel_ps, used_b, ranked = select_preds(pool, p_base, r_cnt)
            # Reuse A5-1A K8_N256 predicates for TB d0 when available!
            pw_key = f"T{tier_name}_R{r_cnt}_d0"
            if pw_key in prev_wit:
                sel_ps = list(prev_wit[pw_key]["selected_ps"])
                used_b = set(prev_wit[pw_key]["fit_base_preds"])

            seen_assign_sigs = set()
            draw_k8_sets = {}
            for dr in DRAWS:
                rng = np.random.default_rng(seed=SEEDS[dr] * 10000 + r_cnt * 100 + (1 if tier_name == "A" else 2))
                comps_nested = {}
                if dr == 0 and pw_key in prev_wit:
                    comps_nested = {pk: {kk: list(vv) for kk, vv in prev_wit[pw_key]["comps_nested"][pk].items()} for pk in sel_ps}
                else:
                    for pk in sel_ps:
                        c_all = sorted(pool[pk].items(), key=lambda kv: (-len(kv[1]), kv[0]))
                        # Eligible pool of compositions with >= 8 pairs (enough for K2_N64 at R=4!)
                        q_need = max(64 // (r_cnt * 2), 256 // (r_cnt * 8))
                        cand = [ck for ck, pl in c_all if len(pl) >= q_need]
                        if len(cand) < 8:
                            cand = [ck for ck, _ in c_all[:min(24, len(c_all))]]
                        else:
                            cand = cand[:min(24, len(cand))]
                        if dr == 0:
                            c8 = cand[:8]
                        else:
                            perm = rng.permutation(len(cand))[:8]
                            c8 = sorted([cand[int(i)] for i in perm], key=lambda ck: (-len(pool[pk][ck]), ck))
                        comps_nested[pk] = {"K2": c8[:2], "K4": c8[:4], "K8": c8[:8]}

                sig = tuple(sorted(ck for pk in sel_ps for ck in comps_nested[pk]["K8"]))
                is_distinct_draw = (sig not in seen_assign_sigs)
                seen_assign_sigs.add(sig)
                draw_k8_sets[dr] = set(sig)

                # Build all 6 compact arms with strict nesting: N64 subset N128 subset N256 within K8; N64 subset N128 within K4
                arms = {}
                arm_ok = {}
                fit_union = set()
                for k_cnt in (2, 4, 8):
                    req_ns = [n for kk, n in COMPACT_ARMS if kk == k_cnt]
                    max_n = max(req_ns)
                    q_max = max_n // (r_cnt * k_cnt)
                    used_k = set()
                    fit_max = {}
                    # Reuse A5-1A K8_N256 directly on TB d0!
                    if dr == 0 and k_cnt == 8 and pw_key in prev_wit and "K8_N256" in prev_wit[pw_key]["arms"]:
                        fit_max = {ck: list(v) for ck, v in prev_wit[pw_key]["arms"]["K8_N256"].items()}
                        for plist in fit_max.values():
                            for row in plist:
                                used_k.add(row[1]); used_k.add(row[3])
                    else:
                        for pk in sel_ps:
                            for ck in comps_nested[pk][f"K{k_cnt}"]:
                                got = []
                                for row in pool[pk][ck]:
                                    if row[1] in used_k or row[3] in used_k:
                                        continue
                                    used_k.add(row[1]); used_k.add(row[3]); got.append(row)
                                    if len(got) == q_max:
                                        break
                                fit_max[ck] = got
                    fit_union.update(used_k)
                    for n_cnt in req_ns:
                        qn = n_cnt // (r_cnt * k_cnt)
                        fm = {ck: v[:qn] for ck, v in fit_max.items()}
                        ok_a = (len(fm) == r_cnt * k_cnt and all(len(v) == qn for v in fm.values()))
                        arms[f"K{k_cnt}_N{n_cnt}"] = fm
                        arm_ok[(k_cnt, n_cnt)] = ok_a

                # Common UI / UC / WP probes disjoint from fit_union!
                used_probe = set(fit_union)
                k2_lists = [(pk, ck, pool[pk][ck]) for pk in sel_ps for ck in comps_nested[pk]["K2"]]
                p_ui = []
                ptrs = [0] * len(k2_lists)
                while len(p_ui) < 128:
                    prog = False
                    for li, (pk, ck, plist) in enumerate(k2_lists):
                        while ptrs[li] < len(plist) and (plist[ptrs[li]][1] in used_probe or plist[ptrs[li]][3] in used_probe):
                            ptrs[li] += 1
                        if ptrs[li] < len(plist):
                            row = plist[ptrs[li]]; ptrs[li] += 1
                            used_probe.add(row[1]); used_probe.add(row[3]); p_ui.append(row); prog = True
                            if len(p_ui) == 128:
                                break
                    if not prog:
                        break

                k8_all = {ck for pk in sel_ps for ck in comps_nested[pk]["K8"]}
                p_uc = []
                uc_lists = [(pk, ck, pool[pk][ck]) for pk in sel_ps for ck in sorted(pool[pk].keys()) if ck not in k8_all]
                for pk, ck, plist in uc_lists:
                    for row in plist:
                        if row[1] in used_probe or row[3] in used_probe:
                            continue
                        used_probe.add(row[1]); used_probe.add(row[3]); p_uc.append(row)
                        break
                    if len(p_uc) == 128:
                        break
                if len(p_uc) < 128:
                    for pk, ck, plist in uc_lists:
                        for row in plist:
                            if row[1] in used_probe or row[3] in used_probe:
                                continue
                            used_probe.add(row[1]); used_probe.add(row[3]); p_uc.append(row)
                            if len(p_uc) == 128:
                                break
                        if len(p_uc) == 128:
                            break

                p_wp = []
                wp_ps = [pk for pk, bp, *_ in ranked if bp not in used_b]
                for pk in wp_ps:
                    for ck in sorted(pool[pk].keys()):
                        for row in pool[pk][ck]:
                            if row[1] in used_probe or row[3] in used_probe:
                                continue
                            used_probe.add(row[1]); used_probe.add(row[3]); p_wp.append(row)
                            if len(p_wp) == 128:
                                break
                        if len(p_wp) == 128:
                            break
                    if len(p_wp) == 128:
                        break

                bk = f"T{tier_name}_R{r_cnt}_d{dr}"
                all_6_ok = all(arm_ok.values())
                if any(arm_ok.values()) and is_distinct_draw:
                    compact_witnesses[bk] = {
                        "tier": tier_name, "R": r_cnt, "draw": dr,
                        "reused_a51a_k8": (dr == 0 and pw_key in prev_wit),
                        "all_6_arms_feasible": all_6_ok,
                        "selected_ps": sel_ps, "fit_base_preds": sorted(used_b),
                        "comps_nested": comps_nested,
                        "arms": {f"K{k}_N{n}": arms[f"K{k}_N{n}"] for k, n in COMPACT_ARMS if arm_ok[(k, n)]},
                        "probe_ui": p_ui, "probe_uc": p_uc, "probe_wp": p_wp,
                    }
                    # Scene-graph grounding check on positive endpoints of K8_N256 or first ok arm
                    ak0 = next(iter(compact_witnesses[bk]["arms"].keys()))
                    for plist in compact_witnesses[bk]["arms"][ak0].values():
                        for row in plist:
                            qy, iy = row[0], row[1]
                            _, _, _, subj, obj, *_ = q_meta[qy]
                            objs_img = sg_obj_names[iy]
                            sg_grounding["pos_checked"] += 1
                            s_ok = subj in objs_img; o_ok = obj in objs_img
                            if s_ok and o_ok: sg_grounding["pos_both_in_sg"] += 1
                            if not s_ok: sg_grounding["pos_subj_absent"] += 1
                            if not o_ok: sg_grounding["pos_obj_absent"] += 1

                for k_cnt, n_cnt in COMPACT_ARMS:
                    ok_a = arm_ok[(k_cnt, n_cnt)]
                    compact_rows.append({
                        "tier": tier_name, "R": r_cnt, "K": k_cnt, "N": n_cnt, "draw": dr,
                        "distinct_draw": is_distinct_draw, "quota_per_comp": n_cnt // (r_cnt * k_cnt),
                        "fit_ok": ok_a, "ui_n": len(p_ui), "uc_n": len(p_uc), "wp_n": len(p_wp),
                        "pb32_ok": ok_a and len(p_ui) >= 32 and len(p_uc) >= 32 and len(p_wp) >= 32,
                        "pb64_ok": ok_a and len(p_ui) >= 64 and len(p_uc) >= 64 and len(p_wp) >= 64,
                        "pb128_ok": ok_a and len(p_ui) == 128 and len(p_uc) == 128 and len(p_wp) == 128,
                    })

            # Assignment Jaccard overlap across draws
            for i in range(3):
                for j in range(i + 1, 3):
                    a, b = draw_k8_sets[i], draw_k8_sets[j]
                    jacc = len(a & b) / max(1, len(a | b))
                    assign_overlap_rows.append({"tier": tier_name, "R": r_cnt, "pair": f"d{i}-d{j}", "k8_overlap": len(a & b), "jaccard": round(jacc, 4)})

    with open(os.path.join(P, "A5_1A_R_COMPACT_GRID.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(compact_rows[0].keys())); w.writeheader(); w.writerows(compact_rows)
    wit_path = os.path.join(OUT_PRIV, "a5_1a_r_witnesses_private.json")
    json.dump({"witnesses": compact_witnesses}, open(wit_path, "w"))
    wit_sha = sha256_file(wit_path)

    n_all6 = sum(1 for bw in compact_witnesses.values() if bw["all_6_arms_feasible"])
    rcpt = {
        "schema_version": "paper_a_a5_1a_r_construct_receipt_v1",
        "stage": "A5-1A-R",
        "status": "A5_1A_R_CONSTRUCT_COMPLETE",
        "date": "2027-01-01",
        "generated_by": "acmmm/paper_a/a5_1a_r_construct.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "train_only_no_val_test": True,
        "private_witnesses_sha256": wit_sha,
        "repaired_orig_grid_indep_ok": sum(r["indep_fit_ok"] for r in recomp_rows),
        "repaired_orig_grid_changed": n_changed,
        "n_compact_bundles_saved": len(compact_witnesses),
        "n_compact_all_6_arms_feasible_bundles": n_all6,
        "sg_grounding_pos_check": sg_grounding,
        "assignment_overlap": assign_overlap_rows,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R_DIR, "A5_1A_R_CONSTRUCT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-1A-R CONSTRUCT: orig_changed={n_changed}, bundles={len(compact_witnesses)}, all6_ok={n_all6}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
