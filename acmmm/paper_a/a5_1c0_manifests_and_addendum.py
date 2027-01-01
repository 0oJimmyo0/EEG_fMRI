"""A5-1C0 Tasks 1 & 2 — Freeze Role Manifests (NATURAL/CONTROLLED/retention) & A5-1B Addendum.

CPU-only. SLURM batch/neurogroup. Zero downloads, GPU, training, or model scoring.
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
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1c0")

ID_OR_DASH = re.compile(r"\s*\(\s*(?:\d+(?:\s*,\s*\d+)*|-)\s*\)\s*")
REL_ARG = re.compile(r"^([^,]*),([^,]*),([so])$")
PLACEHOLDERS = {"", "_", "<obj>", "<rel>", "<OBJ>", "<REL>"}
RET_SEED = 42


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


def parse_all_rels(rec: dict) -> tuple[bool, list[tuple[str, str, str, str]]]:
    """Return (any_unresolved, list of (pred, role, subj, obj)) across ALL steps in program."""
    sem = rec.get("semantic", []) or []
    so = {}
    rels = []
    any_unres = False
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        raw_deps = st.get("dependencies", [])
        deps = []
        for x in raw_deps:
            if isinstance(x, (int, str)) and str(x).isdigit():
                deps.append(int(x))
        ca = strip_ids(st.get("argument", ""))
        if op == "select":
            if ca in PLACEHOLDERS:
                any_unres = True
            else:
                so[idx] = ca
        elif op in ("relate", "verify rel"):
            m = REL_ARG.match(ca)
            if not m:
                any_unres = True
                continue
            ao, pr, rl = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            if not pr or rl not in ("s", "o"):
                any_unres = True
                continue
            do = so.get(deps[0], "") if (deps and deps[0] in so) else ""
            if ao in PLACEHOLDERS or do in PLACEHOLDERS:
                any_unres = True
                rels.append((pr, rl, do or "_", ao or "_"))
            else:
                sb, ob = (do, ao) if rl == "o" else (ao, do)
                rels.append((pr, rl, sb, ob))
                so[idx] = ao if rl == "o" else do
        else:
            if deps and deps[0] in so:
                so[idx] = so[deps[0]]
    return any_unres, rels


def parse_strict_single(rec: dict):
    sem = rec.get("semantic", []) or []
    cs, so, rh = [], {}, []
    for idx, st in enumerate(sem):
        op = str(st.get("operation", "")).strip().lower()
        deps = [int(x) for x in st.get("dependencies", [])]
        ca = strip_ids(st.get("argument", ""))
        if op == "select":
            so[idx] = ca; carg = ca
        elif op in ("relate", "verify rel"):
            m = REL_ARG.match(ca)
            ao, pr, rl = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            do = so[deps[0]]
            sb, ob = (do, ao) if rl == "o" else (ao, do)
            rh.append((pr, f"{pr}|{rl}", f"{sb}|{pr}|{ob}|{rl}"))
            carg = f"{ao},{pr},{rl}"
        else:
            if deps and deps[0] in so:
                so[idx] = so[deps[0]]
            carg = ca
        cs.append(f"{op}:{carg}[{','.join(str(x) for x in deps)}]")
    assert len(rh) == 1
    return norm_q(rec["question"]), "->".join(cs), rh[0][0], rh[0][1], rh[0][2]


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    designs = json.load(open(A51B_DES))["designs"]
    qb = json.load(open(os.path.join(TR_ONLY, "train_balanced_questions.json")))

    # Reconstruct complete union of fit + UI + UC + WP images, evaluation compositions, and withheld base predicates
    design_union_imgs = set()
    eval_comps = set()
    wp_base_preds = set()
    all_needed_qids = set()
    probe_pred_dists = {}

    for dk, dv in designs.items():
        wp_bp_d = collections.Counter()
        uc_pk_d = collections.Counter()
        ui_pk_d = collections.Counter()
        for pl in dv["control_K8_N256"].values():
            for row in pl:
                qy, iy, qn, in_, ck, pk, bp, _ = row
                design_union_imgs.add(str(qb[qy]["imageId"]))
                design_union_imgs.add(str(qb[qn]["imageId"]))
                eval_comps.add(ck)
                all_needed_qids.add(qy); all_needed_qids.add(qn)
        for pn, ctr in (("probe_uc", uc_pk_d), ("probe_wp", wp_bp_d)):
            for row in dv[pn]:
                qy, iy, qn, in_, ck, pk, bp, _ = row
                design_union_imgs.add(str(qb[qy]["imageId"]))
                design_union_imgs.add(str(qb[qn]["imageId"]))
                eval_comps.add(ck)
                if pn == "probe_wp":
                    wp_base_preds.add(bp)
                    ctr[bp] += 1
                else:
                    ctr[pk] += 1
                all_needed_qids.add(qy); all_needed_qids.add(qn)
        for ck, pl in dv["ui_bank_per_comp"].items():
            for row in pl:
                qy, iy, qn, in_, ck_r, pk, bp, _ = row
                design_union_imgs.add(str(qb[qy]["imageId"]))
                design_union_imgs.add(str(qb[qn]["imageId"]))
                eval_comps.add(ck_r)
                ui_pk_d[pk] += 1
                all_needed_qids.add(qy); all_needed_qids.add(qn)
        probe_pred_dists[dk] = {"UC": dict(uc_pk_d), "WP_base": dict(wp_bp_d), "UI": dict(ui_pk_d)}

    # Task 2: A5-1B verification addendum (both endpoints from raw records!)
    rm = {}
    for qid in all_needed_qids:
        rec = qb[qid]
        ka, cp, bp, pk, ck = parse_strict_single(rec)
        rm[qid] = (str(rec["answer"]).strip().lower(), str(rec["imageId"]), ka, cp, bp, pk, ck)
    addendum_ok = True
    for dk, dv in designs.items():
        arms = dv["arms_N64"]
        k8_c = set(dv["control_K8_N256"].keys())
        fit_bps = set(dv["fit_base_preds"])
        for grp_nms in (["K2_g0", "K2_g1", "K2_g2", "K2_g3"], ["K4_g01", "K4_g23"], ["K8_all"]):
            cc = collections.Counter()
            for an in grp_nms:
                for ck, pl in arms[an].items():
                    cc[ck] += len(pl)
            assert set(cc.keys()) == k8_c and all(v == 2 * len(grp_nms) for v in cc.values())
        for ck, pl in dv["control_K8_N256"].items():
            assert arms["K8_all"][ck] == pl[:2]
            for qy, iy, qn, in_, *_ in pl:
                ay, iyr, kay, cpy, bpy, pky, cky = rm[qy]
                an, inr, kan, cpn, bpn, pkn, ckn = rm[qn]
                assert ay == "yes" and an == "no" and kay != kan and cpy == cpn and cky == ck == ckn and iy == iyr and in_ == inr and iyr != inr
        for row in dv["probe_uc"]:
            qy, _, qn, *_ = row
            assert rm[qy][4] in fit_bps and rm[qy][6] not in k8_c and rm[qn][6] not in k8_c
        for row in dv["probe_wp"]:
            qy, _, qn, *_ = row
            assert rm[qy][4] not in fit_bps and rm[qn][4] not in fit_bps

    # Task 1: Deterministic 10% retention split from remaining balanced train images
    all_bal_imgs = sorted({str(rec["imageId"]) for rec in qb.values()})
    rem_imgs = sorted(set(all_bal_imgs) - design_union_imgs)
    rng = np.random.default_rng(seed=RET_SEED)
    perm = rng.permutation(len(rem_imgs))
    n_ret = int(round(0.10 * len(rem_imgs)))
    ret_imgs = sorted(rem_imgs[int(i)] for i in perm[:n_ret])
    bg_imgs = sorted(rem_imgs[int(i)] for i in perm[n_ret:])
    ret_set = set(ret_imgs); bg_set = set(bg_imgs)

    # Assert exact 3-way partition disjointness (ZERO hardcoded flags!)
    assert len(design_union_imgs & ret_set) == 0
    assert len(design_union_imgs & bg_set) == 0
    assert len(ret_set & bg_set) == 0
    assert len(design_union_imgs) + len(ret_set) + len(bg_set) == len(all_bal_imgs)

    # Build NATURAL and CONTROLLED background manifests + retention manifest
    nat_qids = []
    ctrl_qids = []
    ret_qids = []
    ctrl_excl = collections.Counter()
    ans_nat = collections.Counter()
    ans_ctrl = collections.Counter()
    ans_ret = collections.Counter()

    for qid, rec in qb.items():
        iid = str(rec["imageId"])
        ans = str(rec["answer"]).strip().lower()
        if iid in ret_set:
            ret_qids.append(qid); ans_ret[ans] += 1
        elif iid in bg_set:
            nat_qids.append(qid); ans_nat[ans] += 1
            any_unres, rels = parse_all_rels(rec)
            excl_reason = None
            if any_unres:
                excl_reason = "unresolved_rel_op"
            else:
                for pr, rl, sb, ob in rels:
                    if pr in wp_base_preds:
                        excl_reason = "withheld_base_pred"
                        break
                    if f"{sb}|{pr}|{ob}|{rl}" in eval_comps:
                        excl_reason = "eval_composition"
                        break
            if excl_reason is None:
                ctrl_qids.append(qid); ans_ctrl[ans] += 1
            else:
                ctrl_excl[excl_reason] += 1
    del qb

    # Save private role manifests
    man_path = os.path.join(OUT_PRIV, "a5_1c0_role_manifests_private.json")
    json.dump({
        "authorized_train_image_ids": all_bal_imgs,
        "design_union_image_ids": sorted(design_union_imgs),
        "retention_image_ids": ret_imgs,
        "bg_pool_image_ids": bg_imgs,
        "bg_natural_qids": sorted(nat_qids),
        "bg_controlled_qids": sorted(ctrl_qids),
        "retention_qids": sorted(ret_qids),
    }, open(man_path, "w"))
    man_sha = sha256_file(man_path)

    role_rows = [
        {"role": "design_fit_probe_union", "n_images": len(design_union_imgs), "n_questions": len(all_needed_qids), "n_yes": "", "n_no": ""},
        {"role": "retention_10pct", "n_images": len(ret_imgs), "n_questions": len(ret_qids), "n_yes": ans_ret["yes"], "n_no": ans_ret["no"]},
        {"role": "bg_NATURAL", "n_images": len(bg_imgs), "n_questions": len(nat_qids), "n_yes": ans_nat["yes"], "n_no": ans_nat["no"]},
        {"role": "bg_CONTROLLED", "n_images": len({i for i in bg_imgs}), "n_questions": len(ctrl_qids), "n_yes": ans_ctrl["yes"], "n_no": ans_ctrl["no"]},
    ]
    with open(os.path.join(P, "A5_1C0_ROLE_SUMMARY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(role_rows[0].keys())); w.writeheader(); w.writerows(role_rows)

    rcpt = {
        "schema_version": "paper_a_a5_1c0_manifests_receipt_v1",
        "stage": "A5-1C0",
        "status": "A5_1C0_MANIFESTS_FROZEN",
        "date": "2027-01-01",
        "generated_by": "acmmm/paper_a/a5_1c0_manifests_and_addendum.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "train_only_no_val_test": True,
        "private_manifests_sha256": man_sha,
        "n_authorized_train_images": len(all_bal_imgs),
        "n_design_union_images": len(design_union_imgs),
        "n_retention_images": len(ret_imgs),
        "n_bg_pool_images": len(bg_imgs),
        "n_bg_natural_qids": len(nat_qids),
        "n_bg_controlled_qids": len(ctrl_qids),
        "n_retention_qids": len(ret_qids),
        "controlled_exclusions": dict(ctrl_excl),
        "n_eval_comps_excluded": len(eval_comps),
        "n_wp_base_preds_excluded": len(wp_base_preds),
        "computed_overlaps": {
            "design_vs_retention": len(design_union_imgs & ret_set),
            "design_vs_bg": len(design_union_imgs & bg_set),
            "retention_vs_bg": len(ret_set & bg_set),
        },
        "a5_1b_addendum_verified": addendum_ok,
        "probe_pred_distributions": probe_pred_dists,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R_DIR, "A5_1C0_MANIFESTS_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-1C0 MANIFESTS: auth_imgs={len(all_bal_imgs)}, design={len(design_union_imgs)}, ret={len(ret_imgs)}, bg_nat={len(nat_qids)}, bg_ctrl={len(ctrl_qids)}, man_sha={man_sha[:12]}..., elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
