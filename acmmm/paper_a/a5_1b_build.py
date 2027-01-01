"""A5-1B — Definitive GQA Counterbalanced Composition-Coverage Design & Baseline Prep.

Metadata only. CPU-only. SLURM batch/neurogroup.
Zero downloads, images, training, feature extraction, model scoring, or sealed access.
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
A51AR_WIT = os.path.join(DATA, "paper_a-a5_1a_r", "a5_1a_r_witnesses_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1b")

ID_OR_DASH = re.compile(r"\s*\(\s*(?:\d+(?:\s*,\s*\d+)*|-)\s*\)\s*")
HAS_DASH = re.compile(r"\(\s*-\s*\)")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")
PLACEHOLDERS = {"", "_", "<obj>", "<rel>", "<OBJ>", "<REL>"}
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]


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


def strict_parse(rec: dict):
    sem = rec.get("semantic", []) or []
    if not sem:
        return False, {}
    cs, depths, so, rh = [], [], {}, []
    has_missing = False
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        deps = []
        for x in st.get("dependencies", []):
            if not (isinstance(x, (int, str)) and str(x).isdigit()):
                return False, {}
            xi = int(x)
            if xi < 0 or xi >= idx:
                return False, {}
            deps.append(xi)
        d = 1 + max((depths[x] for x in deps), default=0)
        depths.append(d)
        raw_arg = str(st.get("argument", ""))
        if HAS_DASH.search(raw_arg):
            has_missing = True
        ca = strip_ids(raw_arg)
        if op == "select":
            if ca in PLACEHOLDERS:
                return False, {}
            so[idx] = ca; carg = ca
        elif op in ("relate", "verify rel"):
            m = REL_ARG.match(ca)
            if not m:
                return False, {}
            ao, pr, rl = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if not pr or rl not in ("s", "o") or not deps or deps[0] not in so:
                return False, {}
            do = so[deps[0]]
            if ao in PLACEHOLDERS or do in PLACEHOLDERS:
                return False, {}
            sb, ob = (do, ao) if rl == "o" else (ao, do)
            rh.append((pr, rl, sb, ob))
            carg = f"{ao},{pr},{rl}"
        else:
            if deps and deps[0] in so:
                so[idx] = so[deps[0]]
            carg = ca
        cs.append(f"{op}:{carg}[{','.join(str(x) for x in deps)}]")
    if len(rh) != 1:
        return False, {}
    pr, rl, sb, ob = rh[0]
    return True, {
        "ka": norm_q(rec.get("question", "")), "canon_prog": "->".join(cs),
        "base_pred": pr, "role": rl, "p_key": f"{pr}|{rl}",
        "c_key": f"{sb}|{pr}|{ob}|{rl}", "subj": sb, "obj": ob,
        "depth": max(depths), "has_missing": has_missing,
        "q_len": len(norm_q(rec.get("question", "")).split()),
    }


def pair_records(yes_l, no_l):
    ys = sorted(yes_l, key=lambda x: (x[1], x[0]))
    ns = sorted(no_l, key=lambda x: (x[1], x[0]))
    out, used, used_n = [], set(), set()
    for qy, iy, ky in ys:
        if iy in used:
            continue
        for j, (qn, in_, kn) in enumerate(ns):
            if j in used_n or in_ in used or in_ == iy or ky == kn:
                continue
            used.add(iy); used.add(in_); used_n.add(j)
            out.append((qy, iy, qn, in_))
            break
    return out


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    prev = json.load(open(A51AR_WIT))["witnesses"]
    sg = json.load(open(os.path.join(TR_ONLY, "train_sceneGraphs.json")))
    # Compact SG index: imageId -> (set(obj_names), set((subj_name, rel_name, obj_name)))
    sg_objs = {}
    sg_edges = {}
    for iid, v in sg.items():
        objs = v.get("objects", {})
        id_to_nm = {oid: o.get("name", "").strip().lower() for oid, o in objs.items()}
        sg_objs[iid] = set(id_to_nm.values())
        edges = set()
        for oid, o in objs.items():
            sn = id_to_nm[oid]
            for rel in o.get("relations", []):
                on = id_to_nm.get(str(rel.get("object", "")), "")
                rn = str(rel.get("name", "")).strip().lower()
                if sn and rn and on:
                    edges.add((sn, rn, on))
        sg_edges[iid] = edges
    del sg

    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))

    # Collect Tier B candidate pool for UI per-composition probe bank + reserve inventory
    tb_groups = collections.defaultdict(lambda: {"yes": [], "no": [], "p_key": "", "c_key": "", "base_pred": "", "depth": 0})
    all_q_imgs = set()
    q_info = {}
    bg_q_total = 0
    bg_imgs_all = set()
    for qid, rec in qb.items():
        iid = str(rec.get("imageId", ""))
        all_q_imgs.add(iid)
        ans = str(rec.get("answer", "")).strip().lower()
        ok, info = strict_parse(rec) if ans in ("yes", "no") else (False, {})
        if ok:
            q_info[qid] = (iid, ans, info)
            g = tb_groups[info["canon_prog"]]
            g[ans].append((qid, iid, info["ka"]))
            g["p_key"] = info["p_key"]; g["c_key"] = info["c_key"]; g["base_pred"] = info["base_pred"]; g["depth"] = info["depth"]
    # Build clean per-(pk, ck) Tier B pair pool
    tb_pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for g in tb_groups.values():
        if not (g["yes"] and g["no"]):
            continue
        for qy, iy, qn, in_ in pair_records(g["yes"], g["no"]):
            tb_pool[g["p_key"]][g["c_key"]].append([qy, iy, qn, in_, g["c_key"], g["p_key"], g["base_pred"], g["depth"]])

    designs = {}
    all_design_imgs_union = set()
    all_design_comps_union = set()
    all_design_preds_union = set()
    ui_bank_summary = []

    for dr in DRAWS:
        bk = f"TB_R4_d{dr}"
        src = prev[bk]
        sel_ps = list(src["selected_ps"])
        k8_n256 = src["arms"]["K8_N256"]
        k8_n128 = src["arms"]["K8_N128"]
        all_design_preds_union.update(sel_ps)

        # Track union of ALL fitting images in this draw
        fit_imgs = set()
        for plist in k8_n256.values():
            for row in plist:
                fit_imgs.add(row[1]); fit_imgs.add(row[3])
        all_design_imgs_union.update(fit_imgs)

        # Partition each predicate's 8 compositions into 4 disjoint groups of 2 (independent of support!)
        groups_by_p = {}
        for p_idx, pk in enumerate(sel_ps):
            rng = np.random.default_rng(seed=SEEDS[dr] * 10000 + p_idx * 100 + 518)
            c8 = sorted(src["comps_nested"][pk]["K8"])
            perm = rng.permutation(8)
            p_c = [c8[int(i)] for i in perm]
            groups_by_p[pk] = [p_c[0:2], p_c[2:4], p_c[4:6], p_c[6:8]]
            all_design_comps_union.update(c8)

        # Construct N=64 counterbalanced arms
        arms_64 = {
            "K2_g0": {}, "K2_g1": {}, "K2_g2": {}, "K2_g3": {},
            "K4_g01": {}, "K4_g23": {},
            "K8_all": {},
        }
        for pk in sel_ps:
            gs = groups_by_p[pk]
            for gi in range(4):
                for ck in gs[gi]:
                    arms_64[f"K2_g{gi}"][ck] = list(k8_n256[ck][:8])
            for ck in gs[0] + gs[1]:
                arms_64["K4_g01"][ck] = list(k8_n256[ck][:4])
            for ck in gs[2] + gs[3]:
                arms_64["K4_g23"][ck] = list(k8_n256[ck][:4])
            for ck in gs[0] + gs[1] + gs[2] + gs[3]:
                arms_64["K8_all"][ck] = list(k8_n256[ck][:2])

        # Verify exact representation invariant: mean 2.0 pairs/comp across all 32 comps within K2, K4, K8
        for grp_name, arm_names in (("K2", ["K2_g0", "K2_g1", "K2_g2", "K2_g3"]), ("K4", ["K4_g01", "K4_g23"]), ("K8", ["K8_all"])):
            cc = collections.Counter()
            for an in arm_names:
                for ck, pl in arms_64[an].items():
                    cc[ck] += len(pl)
            exp_sum = 2 * len(arm_names)
            assert len(cc) == 32 and all(v == exp_sum for v in cc.values()), f"Imbalance in {bk} {grp_name}: {set(cc.values())} != {exp_sum}"

        # Common UC and WP probes (reused from verified A5-1A-R, guaranteed disjoint from fit_imgs)
        p_uc = list(src["probe_uc"])
        p_wp = list(src["probe_wp"])
        used_p = set(fit_imgs)
        for row in p_uc + p_wp:
            used_p.add(row[1]); used_p.add(row[3])
            all_design_imgs_union.add(row[1]); all_design_imgs_union.add(row[3])

        # Fixed per-composition UI probe bank across ALL 32 K8 compositions (new images only!)
        ui_bank = {}
        c_counts = []
        for pk in sel_ps:
            for ck in sorted(src["comps_nested"][pk]["K8"]):
                got = []
                for row in tb_pool[pk][ck]:
                    if row[1] in used_p or row[3] in used_p:
                        continue
                    used_p.add(row[1]); used_p.add(row[3])
                    all_design_imgs_union.add(row[1]); all_design_imgs_union.add(row[3])
                    got.append(row)
                    if len(got) == 4:
                        break
                ui_bank[ck] = got
                c_counts.append(len(got))
        ui_bank_summary.append({
            "draw": dr, "n_comps": 32,
            "comps_ge1": sum(c >= 1 for c in c_counts),
            "comps_ge2": sum(c >= 2 for c in c_counts),
            "comps_ge4": sum(c >= 4 for c in c_counts),
            "total_ui_pairs": sum(c_counts),
            "min_per_comp": min(c_counts),
            "max_per_comp": max(c_counts),
        })

        designs[bk] = {
            "draw": dr, "selected_ps": sel_ps, "fit_base_preds": sorted(src["fit_base_preds"]),
            "groups_by_p": groups_by_p,
            "arms_N64": arms_64,
            "control_K8_N128": k8_n128,
            "control_K8_N256": k8_n256,
            "probe_uc": p_uc, "probe_wp": p_wp, "ui_bank_per_comp": ui_bank,
        }

    # Tier A counterpart feasibility check (from A5-1A-R without relaxing semantics!)
    ta_src = prev.get("TA_R4_d0")
    ta_status = {
        "bundle_present": ta_src is not None,
        "arms_available": sorted(ta_src["arms"].keys()) if ta_src else [],
        "k8_n256_available": bool(ta_src and "K8_N256" in ta_src["arms"]),
        "note": "Tier A cannot form 4 disjoint K2 N64 arms (requires 8 pairs/comp in K8_N256) without relaxing exact-wording constraint.",
    }

    # Task 3: Grounding & directed relation edge check on ALL unique positive endpoints in designs
    checked_pos = set()
    gnd_stats = {"uniq_pos_checked": 0, "both_obj_in_sg": 0, "directed_edge_in_sg": 0, "subj_absent": 0, "obj_absent": 0}
    depth_c = collections.Counter()
    q_len_list = []
    for d in designs.values():
        all_rows_d = [r for pl in d["control_K8_N256"].values() for r in pl] + d["probe_uc"] + d["probe_wp"] + [r for pl in d["ui_bank_per_comp"].values() for r in pl]
        for r in all_rows_d:
            qy, iy = r[0], r[1]
            if qy in checked_pos:
                continue
            checked_pos.add(qy)
            _, _, info = q_info[qy]
            depth_c[info["depth"]] += 1; q_len_list.append(info["q_len"])
            objs = sg_objs[iy]; edges = sg_edges[iy]
            s_ok = info["subj"] in objs; o_ok = info["obj"] in objs
            gnd_stats["uniq_pos_checked"] += 1
            if s_ok and o_ok: gnd_stats["both_obj_in_sg"] += 1
            if (info["subj"], info["base_pred"], info["obj"]) in edges: gnd_stats["directed_edge_in_sg"] += 1
            if not s_ok: gnd_stats["subj_absent"] += 1
            if not o_ok: gnd_stats["obj_absent"] += 1

    # Task 4: Background & retention candidate inventory (excluding UNION of all fit/probe images across draws!)
    bg_imgs_avail = set()
    bg_qs_avail = 0
    bg_yn_avail = 0
    bg_non_yn_avail = 0
    bg_overlap_pred = 0
    bg_overlap_comp = 0
    for qid, rec in qb.items():
        iid = str(rec.get("imageId", ""))
        if iid in all_design_imgs_union:
            continue
        bg_imgs_avail.add(iid)
        bg_qs_avail += 1
        ans = str(rec.get("answer", "")).strip().lower()
        if ans in ("yes", "no"):
            bg_yn_avail += 1
        else:
            bg_non_yn_avail += 1
        if qid in q_info:
            inf = q_info[qid][2]
            if inf["p_key"] in all_design_preds_union:
                bg_overlap_pred += 1
            if inf["c_key"] in all_design_comps_union:
                bg_overlap_comp += 1
    del qb

    # Cross-draw K8 overlap
    d_sets = {dr: {ck for pk in designs[f"TB_R4_d{dr}"]["selected_ps"] for ck in designs[f"TB_R4_d{dr}"]["control_K8_N256"]} for dr in DRAWS}
    cross_draw_ov = [{"pair": f"d{i}-d{j}", "overlap": len(d_sets[i] & d_sets[j]), "jaccard": round(len(d_sets[i] & d_sets[j]) / len(d_sets[i] | d_sets[j]), 4)} for i in range(3) for j in range(i + 1, 3)]

    # Save private designs + image-ID manifests
    des_path = os.path.join(OUT_PRIV, "a5_1b_designs_private.json")
    json.dump({"designs": designs}, open(des_path, "w"))
    des_sha = sha256_file(des_path)
    man_path = os.path.join(OUT_PRIV, "a5_1b_image_manifests_private.json")
    json.dump({
        "fit_probe_union_image_ids": sorted(all_design_imgs_union),
        "n_fit_probe_union_imgs": len(all_design_imgs_union),
        "n_bg_retention_imgs": len(bg_imgs_avail),
    }, open(man_path, "w"))
    man_sha = sha256_file(man_path)

    with open(os.path.join(P, "A5_1B_UI_BANK_SUMMARY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ui_bank_summary[0].keys())); w.writeheader(); w.writerows(ui_bank_summary)

    rcpt = {
        "schema_version": "paper_a_a5_1b_build_receipt_v1",
        "stage": "A5-1B",
        "status": "A5_1B_BUILD_COMPLETE",
        "date": "2027-01-01",
        "generated_by": "acmmm/paper_a/a5_1b_build.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "train_only_no_val_test": True,
        "private_designs_sha256": des_sha,
        "private_image_manifest_sha256": man_sha,
        "n_draws": len(designs),
        "ui_bank_summary": ui_bank_summary,
        "tier_a_counterpart": ta_status,
        "cross_draw_k8_overlap": cross_draw_ov,
        "grounding_stats_uniq_pos": gnd_stats,
        "depth_distribution_uniq_pos": {str(k): v for k, v in sorted(depth_c.items())},
        "mean_q_len_words_uniq_pos": round(float(np.mean(q_len_list)), 2),
        "background_retention_inventory": {
            "fit_probe_union_imgs_excluded": len(all_design_imgs_union),
            "bg_imgs_available": len(bg_imgs_avail),
            "bg_questions_available": bg_qs_avail,
            "bg_yes_no_available": bg_yn_avail,
            "bg_non_yes_no_available": bg_non_yn_avail,
            "bg_strict_rel_overlap_design_preds": bg_overlap_pred,
            "bg_strict_rel_overlap_design_comps": bg_overlap_comp,
        },
        "storage_and_acquisition_estimates": {
            "local_gqa_images_cached": False,
            "official_images_zip_approx_gb": 52.9,
            "note": "No download performed. Full GQA images.zip is ~52.9 GB; subset extraction for 72k train imgs + ViT-B/16 FP16 cache (~75 MiB for 72k x 512d) + question embeddings (~1-2 GiB) would fit easily once authorized.",
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R_DIR, "A5_1B_BUILD_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-1B BUILD: draws={len(designs)}, fit_probe_imgs={len(all_design_imgs_union)}, bg_imgs={len(bg_imgs_avail)}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
