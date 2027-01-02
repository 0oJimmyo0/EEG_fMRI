"""A8-1A Step 4 — Resolve A7-2 Technical Limitations.

1. Independently reconstructs semantic checks from raw authorized GQA functional
   programs and scene graphs across all 483 unique pairs, with deep diagnosis of
   ALL 81 `of|s` pairs, distinguishing:
     - METADATA_SUPPORTED
     - UNCERTAIN (caution token / ops differ)
     - ABSENT_GROUNDING_EVIDENCE (missing SG object ID or `(-)` marker)
     - PARSER_DISAGREEMENT (attribute-verification / indirect relate chain where
       GQA `of|s` encodes owner->part or missing annotation linkage)
     - EXPLICIT_CONTRADICTION (both IDs exist in SG AND polarity directly contradicts edge)
   Preserves historical A7-2 classifications untouched.

2. Reconciles hierarchical (primary) vs pooled (prevalence-weighted) replay-adjusted
   utility across all 72 rows of A7_2_TRANSFER_ACCOUNTING.csv.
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
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
TR_SG = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_sceneGraphs.json")
A72_PRIV = os.path.join(DATA, "paper_a-a7_2")
PAIR_AUDIT = os.path.join(A72_PRIV, "a7_2_pair_semantic_audit_private.json")
A72_ACCT = os.path.join(P, "A7_2_TRANSFER_ACCOUNTING.csv")
A72_PROTO = os.path.join(P, "A7_2_FROZEN_PROTOCOL.json")

SG_ID_RE = re.compile(r"\((\d+)\)")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_rel(qrec: dict) -> dict | None:
    sem = qrec.get("semantic") or []
    step_ids: dict[int, list[str]] = {}
    for idx, step in enumerate(sem):
        op = str(step.get("operation", "")).strip().lower()
        arg = str(step.get("argument", ""))
        ids = SG_ID_RE.findall(arg)
        step_ids[idx] = ids
        if op in ("verify rel", "verify_rel", "relate"):
            base = arg.split("(")[0].strip()
            parts = [p.strip().lower() for p in base.split(",")]
            if len(parts) < 3:
                return None
            deps = step.get("dependencies") or []
            dep_ids = step_ids.get(deps[0], []) if deps and isinstance(deps[0], int) else []
            has_dash = "(-)" in arg
            return {
                "op": op,
                "final_op": str(sem[-1].get("operation", "")).strip().lower(),
                "target_name": parts[0],
                "rel": parts[1],
                "role_dir": parts[2],
                "arg_ids": ids,
                "dep_ids": dep_ids,
                "has_dash": has_dash,
                "ops_seq": "|".join(str(s.get("operation", "")).strip().lower() for s in sem),
            }
    return None


def inspect_endpoint(qrec: dict, sg_img: dict | None, answer: str) -> dict:
    if sg_img is None:
        return {"cat": "ABSENT_GROUNDING_EVIDENCE", "detail": "MISSING_SCENE_GRAPH", "edge": False, "rev_edge": False, "any_rel_name_match": False}
    objs = sg_img.get("objects", {}) or {}
    ri = parse_rel(qrec)
    if ri is None:
        return {"cat": "PARSER_DISAGREEMENT", "detail": "NO_REL_STEP", "edge": False, "rev_edge": False, "any_rel_name_match": False}
    rel_name, role_dir = ri["rel"], ri["role_dir"]
    if role_dir == "s":
        subj_ids = [i for i in ri["arg_ids"] if i in objs]
        obj_ids = [i for i in ri["dep_ids"] if i in objs]
    else:
        subj_ids = [i for i in ri["dep_ids"] if i in objs]
        obj_ids = [i for i in ri["arg_ids"] if i in objs]

    def has_edge(srcs: list[str], dsts: list[str], rnm: str) -> bool:
        ds = set(dsts)
        for sid in srcs:
            for r in objs[sid].get("relations", []):
                if str(r.get("name", "")).strip().lower() == rnm and str(r.get("object", "")) in ds:
                    return True
        return False

    both_exist = bool(subj_ids and obj_ids)
    edge = has_edge(subj_ids, obj_ids, rel_name) if both_exist else False
    rev_edge = (not edge and both_exist and has_edge(obj_ids, subj_ids, rel_name))
    any_rel_name_match = any(
        str(r.get("name", "")).strip().lower() == rel_name
        for o in objs.values()
        for r in o.get("relations", [])
    )
    polarity_tests_rel = ri["final_op"] in ("exist", "verify rel", "verify_rel")

    if answer == "yes":
        if not both_exist:
            cat = "ABSENT_GROUNDING_EVIDENCE"
            det = "POS_DASH_MARKER" if ri["has_dash"] else "POS_ID_MISSING_IN_SG"
        elif edge:
            cat = "OK"
            det = "POS_EXACT_EDGE"
        elif rev_edge:
            cat = "PARSER_DISAGREEMENT"
            det = "POS_REV_EDGE_ONLY"
        else:
            cat = "EXPLICIT_CONTRADICTION"
            det = "POS_BOTH_IDS_NO_EDGE"
    else:
        if not polarity_tests_rel:
            # Attribute verification over relate chain (e.g., of|s)
            if edge:
                cat = "OK"
                det = "NEG_ATTR_REL_GROUNDED"
            elif not both_exist:
                if ri["has_dash"]:
                    cat = "ABSENT_GROUNDING_EVIDENCE"
                    det = "NEG_ATTR_DASH_MARKER"
                else:
                    cat = "ABSENT_GROUNDING_EVIDENCE"
                    det = "NEG_ATTR_ID_MISSING_IN_SG"
            elif rev_edge:
                cat = "PARSER_DISAGREEMENT"
                det = "NEG_ATTR_REV_EDGE_ONLY"
            else:
                # Non-exist attribute check: relation edge missing even though both IDs exist
                cat = "PARSER_DISAGREEMENT"
                det = "NEG_ATTR_BOTH_IDS_NO_EDGE"
        else:
            if both_exist and edge:
                cat = "EXPLICIT_CONTRADICTION"
                det = "NEG_EDGE_PRESENT"
            elif not both_exist:
                cat = "OK"
                det = "NEG_ABSENT_CONSISTENT"
            else:
                cat = "OK"
                det = "NEG_NO_EDGE_CONSISTENT"

    return {
        "cat": cat,
        "detail": det,
        "edge": edge,
        "rev_edge": rev_edge,
        "any_rel_name_match": any_rel_name_match,
        "has_dash": ri["has_dash"],
        "final_op": ri["final_op"],
        "ops_seq": ri["ops_seq"],
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(R_DIR, exist_ok=True)
    raw_q = json.load(open(TR_Q))
    raw_sg = json.load(open(TR_SG))
    hist_audit = json.load(open(PAIR_AUDIT))
    caution_set = set(json.load(open(A72_PROTO))["semantic_validity_rules"]["caution_tokens"])

    # 1. Deep independent semantic diagnosis preserving historical A7-2 classifications
    summary_by_pred = collections.defaultdict(collections.Counter)
    ofs_rows = []
    hist_vs_diag = collections.Counter()

    for pk, hrec in sorted(hist_audit.items()):
        pred = hrec["predicate"]
        qy = raw_q[hrec["q_yes_id"]]
        qn = raw_q[hrec["q_no_id"]]
        ey = inspect_endpoint(qy, raw_sg.get(str(qy["imageId"])), "yes")
        en = inspect_endpoint(qn, raw_sg.get(str(qn["imageId"])), "no")
        cats = {ey["cat"], en["cat"]}
        if "EXPLICIT_CONTRADICTION" in cats:
            d_status = "EXPLICIT_CONTRADICTION"
        elif "PARSER_DISAGREEMENT" in cats:
            d_status = "PARSER_DISAGREEMENT"
        elif "ABSENT_GROUNDING_EVIDENCE" in cats:
            d_status = "ABSENT_GROUNDING_EVIDENCE"
        elif (not hrec["ops_eq"]) or hrec["caution_present"]:
            d_status = "UNCERTAIN"
        else:
            d_status = "METADATA_SUPPORTED"

        summary_by_pred["ALL"][d_status] += 1
        summary_by_pred[pred][d_status] += 1
        hist_vs_diag[(hrec["status"], d_status)] += 1

        if pred == "of|s":
            ofs_rows.append({
                "pair_key": pk,
                "historical_a7_2_status": hrec["status"],
                "reconciled_status": d_status,
                "yes_cat": ey["cat"],
                "yes_detail": ey["detail"],
                "yes_final_op": ey["final_op"],
                "yes_any_of_edge_in_sg": ey["any_rel_name_match"],
                "no_cat": en["cat"],
                "no_detail": en["detail"],
                "no_final_op": en["final_op"],
                "no_has_dash": en["has_dash"],
                "no_any_of_edge_in_sg": en["any_rel_name_match"],
                "caution_present": hrec["caution_present"],
            })

    sem_cats = ["METADATA_SUPPORTED", "UNCERTAIN", "ABSENT_GROUNDING_EVIDENCE", "PARSER_DISAGREEMENT", "EXPLICIT_CONTRADICTION"]
    sem_rows = []
    for scope in ["ALL", "in|s", "of|s", "on|s", "wearing|o"]:
        cnt = summary_by_pred[scope]
        tot = sum(cnt.values())
        row = {"predicate_scope": scope, "n_unique_pairs": tot}
        for c in sem_cats:
            row[c] = cnt[c]
            row[f"{c}_pct"] = round(100.0 * cnt[c] / max(tot, 1), 2)
        sem_rows.append(row)

    with open(os.path.join(P, "A8_1A_SEMANTIC_DIAGNOSIS_SUMMARY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sem_rows[0].keys()))
        w.writeheader()
        w.writerows(sem_rows)

    with open(os.path.join(P, "A8_1A_OFS_DIAGNOSIS.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ofs_rows[0].keys()))
        w.writeheader()
        w.writerows(ofs_rows)

    # 2. Reconcile hierarchical (primary) vs pooled (prevalence-weighted) replay-adjusted utility
    with open(A72_ACCT) as f:
        acct = list(csv.DictReader(f))
    recon_rows = []
    max_abs_diff_lr = 0.0
    max_abs_diff_dr = 0.0
    for r in acct:
        hlr = float(r["local_minus_replay"]) if r["local_minus_replay"] != "NA" else float("nan")
        hdr = float(r["distant_minus_replay"]) if r["distant_minus_replay"] != "NA" else float("nan")
        plr = float(r["prev_net_loc_vs_rep"]) if r["prev_net_loc_vs_rep"] != "NA" else float("nan")
        pdr = float(r["prev_net_dst_vs_rep"]) if r["prev_net_dst_vs_rep"] != "NA" else float("nan")
        dlr = round(hlr - plr, 6) if np.isfinite(hlr) and np.isfinite(plr) else "NA"
        ddr = round(hdr - pdr, 6) if np.isfinite(hdr) and np.isfinite(pdr) else "NA"
        if dlr != "NA":
            max_abs_diff_lr = max(max_abs_diff_lr, abs(dlr))
        if ddr != "NA":
            max_abs_diff_dr = max(max_abs_diff_dr, abs(ddr))
        recon_rows.append({
            "family": r["family"],
            "update": r["update"],
            "cohort": r["cohort"],
            "wording": r["wording"],
            "n_interventions": r["n_interventions"],
            "n_nonempty": r["n_nonempty"],
            "n_target_evals": r["n_target_evals"],
            "primary_hier_loc_vs_rep": r["local_minus_replay"],
            "pooled_prev_loc_vs_rep": r["prev_net_loc_vs_rep"],
            "diff_hier_minus_pooled_lr": dlr,
            "primary_hier_dst_vs_rep": r["distant_minus_replay"],
            "pooled_prev_dst_vs_rep": r["prev_net_dst_vs_rep"],
            "diff_hier_minus_pooled_dr": ddr,
        })
    with open(os.path.join(P, "A8_1A_UTILITY_RECONCILIATION.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recon_rows[0].keys()))
        w.writeheader()
        w.writerows(recon_rows)

    ofs_cnt = summary_by_pred["of|s"]
    receipt = {
        "schema_version": "paper_a_a8_1a_reconcile_receipt_v1",
        "stage": "A8-1A",
        "status": "A8_1A_RECONCILE_COMPLETE",
        "date": "2027-01-02",
        "n_unique_pairs": len(hist_audit),
        "n_ofs_pairs": len(ofs_rows),
        "ofs_breakdown": dict(ofs_cnt),
        "all_breakdown": dict(summary_by_pred["ALL"]),
        "historical_vs_reconciled_counts": {f"{k[0]} -> {k[1]}": v for k, v in sorted(hist_vs_diag.items())},
        "n_utility_rows_reconciled": len(recon_rows),
        "max_abs_diff_hier_minus_pooled_lr": round(max_abs_diff_lr, 6),
        "max_abs_diff_hier_minus_pooled_dr": round(max_abs_diff_dr, 6),
        "primary_utility_rule": "Hierarchical weighting (target -> non-empty intervention -> draw -> seed) is primary; pooled prevalence-weighted reported alongside.",
        "elapsed_s": round(time.time() - t0, 2),
        "script_sha256": sha256_file(__file__),
    }
    with open(os.path.join(R_DIR, "A8_1A_RECONCILE_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"A8-1A RECONCILE DONE in {time.time() - t0:.1f}s | of|s={dict(ofs_cnt)} | max_lr_diff={max_abs_diff_lr:.6f}", flush=True)


if __name__ == "__main__":
    main()
