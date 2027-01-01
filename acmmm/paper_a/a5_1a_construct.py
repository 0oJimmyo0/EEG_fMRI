"""A5-1A — GQA Controlled Composition-Coverage Construction Feasibility (Metadata Only).

CPU-only. SLURM batch/neurogroup. Zero training/downloads/images/sealed access.
Constructs Tier A (exact norm_q + canon_prog) and Tier B (diff norm_q + canon_prog)
controlled factorial witnesses: R in [4,8] (distinct base predicates) x K in [2,4,8]
(nested K2 subset K4 subset K8) x N in [128,256] (nested N128 subset N256), with 3
deterministic alternative composition assignments and common globally image-disjoint
UI / UC / WP probes (budgets [32,64,128]).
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
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1a")

ID_OR_DASH = re.compile(r"\s*\(\s*(?:\d+(?:\s*,\s*\d+)*|-)\s*\)\s*")
HAS_DASH = re.compile(r"\(\s*-\s*\)")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")
PLACEHOLDERS = {"", "_", "<obj>", "<rel>", "<OBJ>", "<REL>"}

R_GRID = [4, 8]
K_GRID = [2, 4, 8]
N_GRID = [128, 256]
PROBE_BUDGETS = [32, 64, 128]
DRAWS = [0, 1, 2]
SEEDS = [42, 1027, 3407]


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
    """Strictly parse single-relation program preserving concepts, predicates, roles, attributes, logic & DAG."""
    sem = rec.get("semantic", []) or []
    if not sem:
        return False, "empty_sem", {}
    canon_steps = []
    depths = []
    step_objs = {}
    rel_hits = []
    has_missing = False
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        raw_deps = st.get("dependencies", [])
        deps = []
        for x in raw_deps:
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
            step_objs[idx] = ca
            canon_arg = ca
        elif op in ("relate", "verify rel"):
            m = REL_ARG.match(ca)
            if not m:
                return False, "unresolved_rel", {}
            arg_obj, pred, role = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if not pred or role not in ("s", "o") or not deps or deps[0] not in step_objs:
                return False, "unresolved_rel_role_or_dep", {}
            dep_obj = step_objs[deps[0]]
            if arg_obj in PLACEHOLDERS or dep_obj in PLACEHOLDERS:
                return False, "placeholder_rel_obj", {}
            subj, obj = (dep_obj, arg_obj) if role == "o" else (arg_obj, dep_obj)
            rel_hits.append((pred, role, subj, obj))
            canon_arg = f"{arg_obj},{pred},{role}"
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
        "base_pred": pred,
        "role": role,
        "p_key": f"{pred}|{role}",
        "c_key": f"{subj}|{pred}|{obj}|{role}",
        "subj": subj, "obj": obj,
        "depth": max(depths),
        "has_missing": has_missing,
    }


def pair_records(yes_l: list[tuple[str, str, str]], no_l: list[tuple[str, str, str]], diff_wording: bool) -> list[tuple[str, str, str, str]]:
    """Pair (qid, img, ka) with distinct images (and ka_y != ka_n if diff_wording) without image reuse."""
    ys = sorted(yes_l, key=lambda x: (x[1], x[0]))
    ns = sorted(no_l, key=lambda x: (x[1], x[0]))
    out = []
    used = set()
    used_n = set()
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
    sg_imgs = set(sg.keys())
    del sg
    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))
    print(f"Loaded train_balanced_questions: {len(qb)}", flush=True)

    excl = collections.Counter()
    n_yn = 0
    n_non_yn = 0
    n_strict_ok = 0
    n_miss_y = 0; n_miss_n = 0
    tier_a_groups = collections.defaultdict(lambda: {"yes": [], "no": [], "p_key": "", "c_key": "", "base_pred": "", "depth": 0, "miss_y": 0, "miss_n": 0})
    tier_b_groups = collections.defaultdict(lambda: {"yes": [], "no": [], "p_key": "", "c_key": "", "base_pred": "", "depth": 0, "miss_y": 0, "miss_n": 0})
    all_depths = collections.Counter()
    obj_freq = collections.Counter()

    for qid, rec in qb.items():
        ans = str(rec.get("answer", "")).strip().lower()
        if ans not in ("yes", "no"):
            n_non_yn += 1
            continue
        n_yn += 1
        iid = str(rec.get("imageId", ""))
        if iid not in sg_imgs:
            excl["missing_sg_img"] += 1
            continue
        ok, reason, info = strict_parse(rec)
        if not ok:
            excl[reason] += 1
            continue
        n_strict_ok += 1
        all_depths[info["depth"]] += 1
        obj_freq[info["subj"]] += 1; obj_freq[info["obj"]] += 1
        if info["has_missing"]:
            if ans == "yes": n_miss_y += 1
            else: n_miss_n += 1

        ka_k = (info["ka"], info["canon_prog"])
        ga = tier_a_groups[ka_k]
        ga[ans].append((qid, iid, info["ka"]))
        ga["p_key"] = info["p_key"]; ga["c_key"] = info["c_key"]; ga["base_pred"] = info["base_pred"]; ga["depth"] = info["depth"]
        if info["has_missing"]:
            if ans == "yes": ga["miss_y"] += 1
            else: ga["miss_n"] += 1

        gb = tier_b_groups[info["canon_prog"]]
        gb[ans].append((qid, iid, info["ka"]))
        gb["p_key"] = info["p_key"]; gb["c_key"] = info["c_key"]; gb["base_pred"] = info["base_pred"]; gb["depth"] = info["depth"]
        if info["has_missing"]:
            if ans == "yes": gb["miss_y"] += 1
            else: gb["miss_n"] += 1
    del qb

    # Build pair pools per (tier, p_key, c_key)
    def build_tier_pool(groups: dict, diff_wording: bool) -> tuple[dict, dict]:
        # p_key -> c_key -> list of [qy, iy, qn, in_, ck, pk, base_pred, depth]
        by_pc = collections.defaultdict(lambda: collections.defaultdict(list))
        p_base = {}
        n_groups_pairable = 0
        n_pairs_tot = 0
        for g in groups.values():
            if not (g["yes"] and g["no"]):
                continue
            prs = pair_records(g["yes"], g["no"], diff_wording)
            if not prs:
                continue
            n_groups_pairable += 1
            n_pairs_tot += len(prs)
            pk, ck, bp = g["p_key"], g["c_key"], g["base_pred"]
            p_base[pk] = bp
            for qy, iy, qn, in_ in prs:
                by_pc[pk][ck].append([qy, iy, qn, in_, ck, pk, bp, g["depth"]])
        # Deduplicate images within each (pk, ck) so every pair in a single comp is image-disjoint
        clean_pc = collections.defaultdict(dict)
        for pk, cmap in by_pc.items():
            for ck, plist in cmap.items():
                used = set(); kept = []
                for row in sorted(plist, key=lambda r: (r[1], r[3], r[0])):
                    if row[1] in used or row[3] in used:
                        continue
                    used.add(row[1]); used.add(row[3])
                    kept.append(row)
                if kept:
                    clean_pc[pk][ck] = kept
        return clean_pc, {"p_base": p_base, "n_groups_pairable": n_groups_pairable, "n_pairs_raw_within_g": n_pairs_tot}

    pool_a, meta_a = build_tier_pool(tier_a_groups, False)
    pool_b, meta_b = build_tier_pool(tier_b_groups, True)
    print(f"Strict ok={n_strict_ok}/{n_yn} | Tier A pairable preds={len(pool_a)} (groups={meta_a['n_groups_pairable']}) | Tier B pairable preds={len(pool_b)} (groups={meta_b['n_groups_pairable']})", flush=True)

    # Controlled factorial construction
    feas_rows = []
    witnesses_priv = {}
    for tier_name, pool, tmeta in (("A", pool_a, meta_a), ("B", pool_b, meta_b)):
        # Rank (p_key) by how many compositions have >= 16 pairs, then total pairs; enforce DISTINCT base_pred!
        p_ranked = []
        for pk, cmap in pool.items():
            c_lens = sorted([len(v) for v in cmap.values()], reverse=True)
            if len(c_lens) < 2:
                continue
            p_ranked.append((pk, tmeta["p_base"][pk], len(c_lens), c_lens[7] if len(c_lens) >= 8 else 0, c_lens[1], sum(c_lens)))
        p_ranked.sort(key=lambda x: (-int(x[2] >= 8), -x[3], -x[4], -x[5], x[0]))

        for r_cnt in R_GRID:
            sel_ps = []
            used_bases = set()
            for pk, bp, nc, c8, c2, tot in p_ranked:
                if bp in used_bases or nc < 8:
                    continue
                sel_ps.append(pk); used_bases.add(bp)
                if len(sel_ps) == r_cnt:
                    break
            if len(sel_ps) < r_cnt:
                for k_cnt in K_GRID:
                    for n_cnt in N_GRID:
                        for dr in DRAWS:
                            feas_rows.append({"tier": tier_name, "R": r_cnt, "K": k_cnt, "N": n_cnt, "draw": dr, "quota_per_comp": n_cnt // (r_cnt * k_cnt), "fit_ok": False, "probe_ui_n": 0, "probe_uc_n": 0, "probe_wp_n": 0, "status": "INSUFFICIENT_DISTINCT_BASE_PREDS"})
                continue

            for dr in DRAWS:
                rng = np.random.default_rng(seed=SEEDS[dr] * 1000 + r_cnt * 10 + (1 if tier_name == "A" else 2))
                # Choose nested K2 subset K4 subset K8 per predicate from eligible compositions
                # Prioritize compositions with >= (256//(r_cnt*2)) + 16 pairs for K2 headroom on draw 0, shuffled among top-16 for draws 0/1/2
                q_k2_max = (256 // (r_cnt * 2)) + 16
                comps_nested = {}
                for pk in sel_ps:
                    c_all = sorted(pool[pk].items(), key=lambda kv: (-len(kv[1]), kv[0]))
                    top_pool = [ck for ck, pl in c_all if len(pl) >= q_k2_max]
                    if len(top_pool) < 8:
                        top_pool = [ck for ck, _ in c_all[:min(16, len(c_all))]]
                    else:
                        top_pool = top_pool[:min(16, len(top_pool))]
                    if dr == 0:
                        chosen_8 = top_pool[:8]
                    else:
                        perm = rng.permutation(len(top_pool))[:8]
                        chosen_8 = [top_pool[int(i)] for i in perm]
                        chosen_8.sort(key=lambda ck: (-len(pool[pk][ck]), ck))
                    comps_nested[pk] = {"K2": chosen_8[:2], "K4": chosen_8[:4], "K8": chosen_8[:8]}

                # Build nested fit witnesses: N128 subset N256 within each K
                # Track UNION of ALL fitting images across ALL (K, N) cells in this (tier, R, draw)!
                arm_fits = {}
                all_fit_imgs_union = set()
                all_k_ok = True
                for k_cnt in K_GRID:
                    q128 = 128 // (r_cnt * k_cnt)
                    q256 = 256 // (r_cnt * k_cnt)
                    used_k = set()
                    fit_256 = {}
                    fit_128 = {}
                    ok_k = True
                    for pk in sel_ps:
                        for ck in comps_nested[pk][f"K{k_cnt}"]:
                            got = []
                            for row in pool[pk][ck]:
                                if row[1] in used_k or row[3] in used_k:
                                    continue
                                used_k.add(row[1]); used_k.add(row[3])
                                got.append(row)
                                if len(got) == q256:
                                    break
                            if len(got) < q256:
                                ok_k = False
                            fit_256[ck] = got
                            fit_128[ck] = got[:q128]
                    all_fit_imgs_union.update(used_k)
                    arm_fits[(k_cnt, 128)] = (fit_128, ok_k and all(len(v) == q128 for v in fit_128.values()))
                    arm_fits[(k_cnt, 256)] = (fit_256, ok_k and all(len(v) == q256 for v in fit_256.values()))
                    all_k_ok = all_k_ok and arm_fits[(k_cnt, 256)][1]

                # Build COMMON UI / UC / WP probes disjoint from UNION of ALL fitting images!
                used_probe = set(all_fit_imgs_union)
                # UI: compositions in K2 (common to EVERY fit arm!)
                p_ui = []
                k2_lists = [(pk, ck, pool[pk][ck]) for pk in sel_ps for ck in comps_nested[pk]["K2"]]
                idx_ptrs = [0] * len(k2_lists)
                while len(p_ui) < 128:
                    progressed = False
                    for li, (pk, ck, plist) in enumerate(k2_lists):
                        while idx_ptrs[li] < len(plist) and (plist[idx_ptrs[li]][1] in used_probe or plist[idx_ptrs[li]][3] in used_probe):
                            idx_ptrs[li] += 1
                        if idx_ptrs[li] < len(plist):
                            row = plist[idx_ptrs[li]]; idx_ptrs[li] += 1
                            used_probe.add(row[1]); used_probe.add(row[3])
                            p_ui.append(row); progressed = True
                            if len(p_ui) == 128:
                                break
                    if not progressed:
                        break

                # UC: seen predicates, compositions ABSENT from K8!
                p_uc = []
                k8_all = {ck for pk in sel_ps for ck in comps_nested[pk]["K8"]}
                uc_lists = [(pk, ck, pool[pk][ck]) for pk in sel_ps for ck in sorted(pool[pk].keys()) if ck not in k8_all]
                for pk, ck, plist in uc_lists:
                    for row in plist:
                        if row[1] in used_probe or row[3] in used_probe:
                            continue
                        used_probe.add(row[1]); used_probe.add(row[3])
                        p_uc.append(row)
                        break
                    if len(p_uc) == 128:
                        break
                if len(p_uc) < 128:
                    for pk, ck, plist in uc_lists:
                        for row in plist:
                            if row[1] in used_probe or row[3] in used_probe:
                                continue
                            used_probe.add(row[1]); used_probe.add(row[3])
                            p_uc.append(row)
                            if len(p_uc) == 128:
                                break
                        if len(p_uc) == 128:
                            break

                # WP: base_pred ABSENT from used_bases!
                p_wp = []
                wp_ps = [pk for pk, bp, *_ in p_ranked if bp not in used_bases]
                for pk in wp_ps:
                    for ck in sorted(pool[pk].keys()):
                        for row in pool[pk][ck]:
                            if row[1] in used_probe or row[3] in used_probe:
                                continue
                            used_probe.add(row[1]); used_probe.add(row[3])
                            p_wp.append(row)
                            if len(p_wp) == 128:
                                break
                        if len(p_wp) == 128:
                            break
                    if len(p_wp) == 128:
                        break

                bundle_key = f"T{tier_name}_R{r_cnt}_d{dr}"
                # Save bundle whenever at least one (K, N) cell succeeded (no silent relaxation!)
                feasible_arms = {f"K{k}_N{n}": arm_fits[(k, n)][0] for k in K_GRID for n in N_GRID if arm_fits[(k, n)][1]}
                if feasible_arms:
                    witnesses_priv[bundle_key] = {
                        "tier": tier_name, "R": r_cnt, "draw": dr,
                        "all_6_arms_feasible": all_k_ok,
                        "selected_ps": sel_ps, "fit_base_preds": sorted(used_bases),
                        "comps_nested": comps_nested,
                        "arms": feasible_arms,
                        "probe_ui": p_ui, "probe_uc": p_uc, "probe_wp": p_wp,
                    }
                for k_cnt in K_GRID:
                    for n_cnt in N_GRID:
                        ok_fit = arm_fits[(k_cnt, n_cnt)][1]
                        st = "FEASIBLE_FIT_AND_PB128" if (ok_fit and len(p_ui) == 128 and len(p_uc) == 128 and len(p_wp) == 128) else ("FIT_OK_PROBE_SHORTFALL" if ok_fit else "UNRESOLVED_FIT_SHORTFALL")
                        feas_rows.append({
                            "tier": tier_name, "R": r_cnt, "K": k_cnt, "N": n_cnt, "draw": dr,
                            "quota_per_comp": n_cnt // (r_cnt * k_cnt),
                            "fit_ok": ok_fit,
                            "probe_ui_n": len(p_ui), "probe_uc_n": len(p_uc), "probe_wp_n": len(p_wp),
                            "feas_pb32": ok_fit and len(p_ui) >= 32 and len(p_uc) >= 32 and len(p_wp) >= 32,
                            "feas_pb64": ok_fit and len(p_ui) >= 64 and len(p_uc) >= 64 and len(p_wp) >= 64,
                            "feas_pb128": ok_fit and len(p_ui) == 128 and len(p_uc) == 128 and len(p_wp) == 128,
                            "status": st,
                        })

    with open(os.path.join(P, "A5_1A_FEASIBILITY_GRID.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(feas_rows[0].keys())); w.writeheader(); w.writerows(feas_rows)

    wit_path = os.path.join(OUT_PRIV, "a5_1a_witnesses_private.json")
    json.dump({"witnesses": witnesses_priv}, open(wit_path, "w"))
    wit_sha = sha256_file(wit_path)

    # Compact nuisance / confounder summary
    n_feas_pb128 = sum(1 for r in feas_rows if r["status"] == "FEASIBLE_FIT_AND_PB128")
    n_feas_fit = sum(1 for r in feas_rows if r["fit_ok"])
    rcpt = {
        "schema_version": "paper_a_a5_1a_construct_receipt_v1",
        "stage": "A5-1A",
        "status": "A5_1A_CONSTRUCT_COMPLETE",
        "date": "2027-01-01",
        "generated_by": "acmmm/paper_a/a5_1a_construct.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "train_only_no_val_test": True,
        "private_witnesses_sha256": wit_sha,
        "n_yn_total": n_yn,
        "n_non_yn_retention_support": n_non_yn,
        "n_strict_single_rel_ok": n_strict_ok,
        "exclusions": dict(excl),
        "missing_dash_marker_yes": n_miss_y,
        "missing_dash_marker_no": n_miss_n,
        "depth_distribution": {str(k): v for k, v in sorted(all_depths.items())},
        "top10_objects": obj_freq.most_common(10),
        "tier_A_pairable_preds": len(pool_a),
        "tier_A_pairable_groups": meta_a["n_groups_pairable"],
        "tier_B_pairable_preds": len(pool_b),
        "tier_B_pairable_groups": meta_b["n_groups_pairable"],
        "n_bundles_saved": len(witnesses_priv),
        "n_grid_rows": len(feas_rows),
        "n_fit_ok_rows": n_feas_fit,
        "n_feas_fit_and_pb128_rows": n_feas_pb128,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R_DIR, "A5_1A_CONSTRUCT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-1A CONSTRUCT: bundles={len(witnesses_priv)}, fit_ok={n_feas_fit}/{len(feas_rows)}, pb128={n_feas_pb128}/{len(feas_rows)}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
