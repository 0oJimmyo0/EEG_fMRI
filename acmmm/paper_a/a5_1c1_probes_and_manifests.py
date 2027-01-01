"""A5-1C1 Tasks 2 & 3 — Predicate-Balanced Transfer Probes & Additive v2 Role Manifests.

CPU-only. SLURM batch/neurogroup. Strictly metadata-only & outcome-blind.
Preserves historical A5-1B/C0 probes, fit arms, and retention split unchanged.
Constructs:
- UC_bal: equal pair quotas across all 4 fitted predicates (on|s, wearing|o, in|s, of|s),
          compositions absent from fitting union across draws.
- WP_bal: >=4 distinct withheld base predicates (excl. all fitted base preds regardless of role),
          equal pair quotas.
- Additive v2 NATURAL / CONTROLLED background manifests excluding all newly reserved probe images.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_ONLY = os.path.join(DATA, "paper_a-a5_0b", "train_only")
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
A51C0_MAN = os.path.join(DATA, "paper_a-a5_1c0", "a5_1c0_role_manifests_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1c1")

ID_OR_DASH = re.compile(r"\s*\(\s*(?:\d+(?:\s*,\s*\d+)*|-)\s*\)\s*")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")
PLACEHOLDERS = {"", "_", "<obj>", "<rel>", "<OBJ>", "<REL>"}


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
    cs, so, rh = [], {}, []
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
        ca = strip_ids(st.get("argument", ""))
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
    }


def parse_all_rels(rec: dict):
    sem = rec.get("semantic", []) or []
    so, rels, any_u = {}, [], False
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        deps = [int(x) for x in st.get("dependencies", []) if isinstance(x, (int, str)) and str(x).isdigit()]
        ca = strip_ids(st.get("argument", ""))
        if op == "select":
            if ca in PLACEHOLDERS: any_u = True
            else: so[idx] = ca
        elif op in ("relate", "verify rel"):
            m = REL_ARG.match(ca)
            if not m: any_u = True; continue
            ao, pr, rl = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if not pr or rl not in ("s", "o"): any_u = True; continue
            do = so.get(deps[0], "") if (deps and deps[0] in so) else ""
            if ao in PLACEHOLDERS or do in PLACEHOLDERS:
                any_u = True; rels.append((pr, rl, do or "_", ao or "_"))
            else:
                sb, ob = (do, ao) if rl == "o" else (ao, do)
                rels.append((pr, rl, sb, ob)); so[idx] = ao if rl == "o" else do
        else:
            if deps and deps[0] in so:
                so[idx] = so[deps[0]]
    return any_u, rels


def pair_records(yes_l, no_l):
    ys = sorted(yes_l, key=lambda x: (x[1], x[0]))
    ns = sorted(no_l, key=lambda x: (x[1], x[0]))
    out, used, used_n = [], set(), set()
    for qy, iy, ky in ys:
        if iy in used: continue
        for j, (qn, in_, kn) in enumerate(ns):
            if j in used_n or in_ in used or in_ == iy or ky == kn: continue
            used.add(iy); used.add(in_); used_n.add(j)
            out.append((qy, iy, qn, in_))
            break
    return out


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    designs = json.load(open(A51B_DES))["designs"]
    man_c0 = json.load(open(A51C0_MAN))
    ret_set = set(man_c0["retention_image_ids"])
    all_bal_imgs = set(man_c0["authorized_train_image_ids"])

    # Union of ALL fitting images, UI bank images, fitting compositions, and fitted base predicates across d0/d1/d2
    fit_and_ui_imgs = set()
    fit_comps_union = set()
    ui_comps_union = set()
    fit_preds = list(designs["TB_R4_d0"]["selected_ps"])
    fit_base_preds = set(designs["TB_R4_d0"]["fit_base_preds"])
    for dk, dv in designs.items():
        assert dv["selected_ps"] == fit_preds
        for ck, pl in dv["control_K8_N256"].items():
            fit_comps_union.add(ck)
            for row in pl:
                fit_and_ui_imgs.add(row[1]); fit_and_ui_imgs.add(row[3])
        for ck, pl in dv["ui_bank_per_comp"].items():
            ui_comps_union.add(ck)
            for row in pl:
                fit_and_ui_imgs.add(row[1]); fit_and_ui_imgs.add(row[3])
        # Also keep historical UC/WP images excluded from new probes so v2 probes are strictly fresh & non-colliding? No, we can reuse pool excluding fit+UI+retention!

    # Forbidden images for new balanced UC/WP: fit union + UI union + retention
    forbidden_imgs = fit_and_ui_imgs | ret_set

    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))
    tb_groups = collections.defaultdict(lambda: {"yes": [], "no": [], "p_key": "", "c_key": "", "base_pred": ""})
    for qid, rec in qb.items():
        iid = str(rec.get("imageId", ""))
        if iid in forbidden_imgs:
            continue
        ans = str(rec.get("answer", "")).strip().lower()
        if ans not in ("yes", "no"):
            continue
        ok, info = strict_parse(rec)
        if not ok:
            continue
        g = tb_groups[info["canon_prog"]]
        g[ans].append((qid, iid, info["ka"]))
        g["p_key"] = info["p_key"]; g["c_key"] = info["c_key"]; g["base_pred"] = info["base_pred"]

    # Build pair pools by p_key (UC) and by base_pred (WP)
    uc_pool_by_p = collections.defaultdict(list)
    wp_pool_by_bp = collections.defaultdict(list)
    for g in tb_groups.values():
        if not (g["yes"] and g["no"]):
            continue
        pk, ck, bp = g["p_key"], g["c_key"], g["base_pred"]
        prs = pair_records(g["yes"], g["no"])
        if not prs:
            continue
        if pk in fit_preds and ck not in fit_comps_union:
            for qy, iy, qn, in_ in prs:
                uc_pool_by_p[pk].append([qy, iy, qn, in_, ck, pk, bp])
        elif bp not in fit_base_preds:
            for qy, iy, qn, in_ in prs:
                wp_pool_by_bp[bp].append([qy, iy, qn, in_, ck, pk, bp])

    # Determine achievable target in [128, 64, 32] with EQUAL quota across 4 preds (UC) and 4 withheld base preds (WP)
    used_p = set(forbidden_imgs)

    def try_build_balanced(pool_dict, keys_ordered, quota: int, used_set: set):
        sel = []
        local_used = set(used_set)
        for k in keys_ordered:
            got = []
            # Sort deterministically for reproducibility
            for row in sorted(pool_dict[k], key=lambda r: (r[4], r[1], r[3], r[0])):
                if row[1] in local_used or row[3] in local_used:
                    continue
                local_used.add(row[1]); local_used.add(row[3])
                got.append(row)
                if len(got) == quota:
                    break
            if len(got) < quota:
                return None, used_set
            sel.extend(got)
        return sel, local_used

    # Choose top-4 withheld base predicates by available pairable count
    wp_bp_ranked = sorted(wp_pool_by_bp.keys(), key=lambda bp: (-len(wp_pool_by_bp[bp]), bp))
    uc_target = 0; uc_bal = []
    for tgt in (128, 64, 32):
        res, nu = try_build_balanced(uc_pool_by_p, fit_preds, tgt // 4, used_p)
        if res is not None:
            uc_target = tgt; uc_bal = res; used_p = nu
            break

    # Select 4 withheld base predicates that maximize feasibility
    wp_target = 0; wp_bal = []; wp_bps_sel = []
    for tgt in (128, 64, 32):
        q = tgt // 4
        picked = []; local_u = set(used_p); got_all = []
        for bp in wp_bp_ranked:
            got = []
            for row in sorted(wp_pool_by_bp[bp], key=lambda r: (r[4], r[1], r[3], r[0])):
                if row[1] in local_u or row[3] in local_u:
                    continue
                local_u.add(row[1]); local_u.add(row[3])
                got.append(row)
                if len(got) == q:
                    break
            if len(got) == q:
                picked.append(bp); got_all.extend(got)
                if len(picked) == 4:
                    break
        if len(picked) == 4:
            wp_target = tgt; wp_bal = got_all; wp_bps_sel = picked; used_p = local_u
            break

    print(f"Balanced probes built: UC={uc_target} ({collections.Counter(r[5] for r in uc_bal)}), WP={wp_target} ({collections.Counter(r[6] for r in wp_bal)})", flush=True)

    # All newly reserved probe images (shared across all 3 draws!)
    new_probe_imgs = {r[1] for r in uc_bal + wp_bal} | {r[3] for r in uc_bal + wp_bal}
    eval_comps_v2 = fit_comps_union | ui_comps_union | {r[4] for r in uc_bal + wp_bal}
    wp_bps_v2 = set(wp_bps_sel)

    # Build additive v2 NATURAL / CONTROLLED background manifests (retention unchanged!)
    design_v2_union = fit_and_ui_imgs | new_probe_imgs
    bg_pool_v2 = sorted(all_bal_imgs - ret_set - design_v2_union)
    bg_v2_set = set(bg_pool_v2)
    assert len(design_v2_union & ret_set) == 0
    assert len(design_v2_union & bg_v2_set) == 0
    assert len(ret_set & bg_v2_set) == 0

    nat_v2 = []; ctrl_v2 = []; ctrl_excl = collections.Counter()
    for qid, rec in qb.items():
        iid = str(rec.get("imageId", ""))
        if iid not in bg_v2_set:
            continue
        nat_v2.append(qid)
        any_u, rels = parse_all_rels(rec)
        reason = None
        if any_u:
            reason = "unresolved_rel_op"
        else:
            for pr, rl, sb, ob in rels:
                if pr in wp_bps_v2:
                    reason = "withheld_base_pred_v2"; break
                if f"{sb}|{pr}|{ob}|{rl}" in eval_comps_v2:
                    reason = "eval_composition_v2"; break
        if reason is None:
            ctrl_v2.append(qid)
        else:
            ctrl_excl[reason] += 1
    del qb

    probes_path = os.path.join(OUT_PRIV, "a5_1c1_balanced_probes_private.json")
    json.dump({
        "fit_preds": fit_preds, "fit_base_preds": sorted(fit_base_preds),
        "uc_target": uc_target, "uc_bal": uc_bal,
        "wp_target": wp_target, "wp_bps_selected": wp_bps_sel, "wp_bal": wp_bal,
        "eval_comps_v2": sorted(eval_comps_v2),
    }, open(probes_path, "w"))
    probes_sha = sha256_file(probes_path)

    man_v2_path = os.path.join(OUT_PRIV, "a5_1c1_role_manifests_v2_private.json")
    json.dump({
        "design_v2_union_image_ids": sorted(design_v2_union),
        "retention_image_ids": man_c0["retention_image_ids"],
        "bg_pool_v2_image_ids": bg_pool_v2,
        "bg_NATURAL_v2_qids": sorted(nat_v2),
        "bg_CONTROLLED_v2_qids": sorted(ctrl_v2),
        "retention_qids": man_c0["retention_qids"],
    }, open(man_v2_path, "w"))
    man_v2_sha = sha256_file(man_v2_path)

    probe_rows = []
    for pk, cnt in sorted(collections.Counter(r[5] for r in uc_bal).items()):
        probe_rows.append({"regime": "UC_bal", "group": pk, "n_pairs": cnt})
    for bp, cnt in sorted(collections.Counter(r[6] for r in wp_bal).items()):
        probe_rows.append({"regime": "WP_bal", "group": bp, "n_pairs": cnt})
    with open(os.path.join(P, "A5_1C1_BALANCED_PROBES_SUMMARY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "group", "n_pairs"]); w.writeheader(); w.writerows(probe_rows)

    rcpt = {
        "schema_version": "paper_a_a5_1c1_probes_v2_receipt_v1",
        "stage": "A5-1C1",
        "status": "A5_1C1_PROBES_V2_COMPLETE",
        "date": "2027-01-01",
        "generated_by": "acmmm/paper_a/a5_1c1_probes_and_manifests.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "outcome_blind": True,
        "private_probes_sha256": probes_sha,
        "private_manifests_v2_sha256": man_v2_sha,
        "uc_target_achieved": uc_target,
        "uc_pred_dist": dict(collections.Counter(r[5] for r in uc_bal)),
        "wp_target_achieved": wp_target,
        "wp_base_pred_dist": dict(collections.Counter(r[6] for r in wp_bal)),
        "wp_base_preds_selected": wp_bps_sel,
        "n_design_v2_union_imgs": len(design_v2_union),
        "n_retention_imgs": len(ret_set),
        "n_bg_pool_v2_imgs": len(bg_pool_v2),
        "n_bg_natural_v2_qids": len(nat_v2),
        "n_bg_controlled_v2_qids": len(ctrl_v2),
        "controlled_v2_exclusions": dict(ctrl_excl),
        "computed_overlaps": {
            "design_v2_vs_retention": len(design_v2_union & ret_set),
            "design_v2_vs_bg_v2": len(design_v2_union & bg_v2_set),
            "retention_vs_bg_v2": len(ret_set & bg_v2_set),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R_DIR, "A5_1C1_PROBES_V2_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-1C1 PROBES+V2: UC={uc_target}, WP={wp_target}, bg_nat={len(nat_v2)}, bg_ctrl={len(ctrl_v2)}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
