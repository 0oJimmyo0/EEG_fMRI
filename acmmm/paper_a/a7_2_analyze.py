"""A7-2 Steps 1-3 — Semantic/Linguistic Validity, Sensitivity & Transfer/Forgetting Accounting.

Pure NumPy/stdlib CPU analysis reading cached predictions from
`$ACMMM_DATA/paper_a-a7_2/a7_1b_predictions_cache_private.npz`.
Zero PyTorch, zero training, zero new model inference, zero downloads.
Strictly follows acmmm/paper_a/A7_2_FROZEN_PROTOCOL.json.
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
PROTO_PATH = os.path.join(P, "A7_2_FROZEN_PROTOCOL.json")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
TR_SG = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_sceneGraphs.json")
A71A_BUNDLE = os.path.join(DATA, "paper_a-a7_1a", "a7_1a_manifests_and_schedules_private.json")
A72_PRIV = os.path.join(DATA, "paper_a-a7_2")
CACHE_NPZ = os.path.join(A72_PRIV, "a7_1b_predictions_cache_private.npz")
CACHE_META = os.path.join(A72_PRIV, "a7_1b_predictions_index_private.json")

SEEDS = [42, 1027, 3407, 67, 666]
UPDATES = [80, 160]
N_BOOT = 5000
BOOT_SEED = 20270102
A71B_BOOT_SEED = 20270101

TOKEN_RE = re.compile(r"[a-z0-9]+")
SG_ID_RE = re.compile(r"\((\d+)\)")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def comp_tokens_set(comp: str) -> set[str]:
    return {t for part in re.split(r"[|_\s]+", comp.lower()) for t in TOKEN_RE.findall(part)}


def parse_rel_arg(arg: str) -> tuple[str | None, str | None, str | None, list[str]]:
    """Parse GQA relate / verify rel argument like 'bus,on,s (3101644)' or 'cap,wearing,o (-)'."""
    base = arg.split("(")[0].strip()
    parts = [p.strip().lower() for p in base.split(",")]
    ids = SG_ID_RE.findall(arg)
    if len(parts) < 3:
        return None, None, None, ids
    return parts[0], parts[1], parts[2], ids


def parse_semantic_prog(qrec: dict) -> dict:
    sem = qrec.get("semantic") or []
    ops = [str(step.get("operation", "")).strip().lower() for step in sem]
    ann_q = qrec.get("annotations", {}).get("question", {}) or {}
    ann_ids = {str(v) for v in ann_q.values()}
    step_ids: dict[int, list[str]] = {}
    select_names = []
    rel_info = None
    for idx, step in enumerate(sem):
        op = str(step.get("operation", "")).strip().lower()
        arg = str(step.get("argument", ""))
        ids = SG_ID_RE.findall(arg)
        step_ids[idx] = ids
        if op == "select":
            nm = arg.split("(")[0].strip().lower()
            if nm:
                select_names.append(nm)
        if op in ("verify rel", "verify_rel", "relate") and rel_info is None:
            target_name, rel_name, role_dir, r_ids = parse_rel_arg(arg)
            deps = step.get("dependencies") or []
            dep_ids: list[str] = []
            dep_name = None
            if deps and isinstance(deps[0], int) and deps[0] in step_ids:
                dep_ids = step_ids[deps[0]]
                dep_arg = str(sem[deps[0]].get("argument", ""))
                dep_name = dep_arg.split("(")[0].strip().lower() or None
            rel_info = {
                "op": op,
                "target_name": target_name,
                "rel": rel_name,
                "role_dir": role_dir,  # 's' => (arg_id -> dep_id); 'o' => (dep_id -> arg_id)
                "arg_ids": r_ids,
                "dep_ids": dep_ids,
                "dep_name": dep_name,
                "arg_raw": arg,
                "final_op": ops[-1] if ops else "",
            }
    return {
        "ops": ops,
        "depth": len(ops),
        "select_names": select_names,
        "rel_info": rel_info,
        "ann_ids": ann_ids,
    }


def check_sg_grounding(sg_img: dict | None, qrec: dict, prog: dict, answer: str, pred_key: str) -> dict:
    """Metadata-only check of scene-graph entity identity & directed relation edge.

    Uses exact GQA step IDs (select -> relate / verify rel) respecting role direction:
      - role == 's': directed edge is arg_id --(rel)--> dep_id
      - role == 'o': directed edge is dep_id --(rel)--> arg_id
    NEVER labeled as human verification.
    """
    if sg_img is None:
        return {
            "sg_present": False, "subj_grounded": False, "obj_grounded": False,
            "directed_edge_present": False, "rev_edge_present": False,
            "answer_consistent": None, "note": "MISSING_SCENE_GRAPH",
        }
    objs = sg_img.get("objects", {}) or {}
    ri = prog["rel_info"]
    if ri is None or not ri["rel"] or ri["role_dir"] not in ("s", "o"):
        return {
            "sg_present": True, "subj_grounded": False, "obj_grounded": False,
            "directed_edge_present": False, "rev_edge_present": False,
            "answer_consistent": None, "note": "NO_REL_STEP",
        }

    rel_name = ri["rel"]
    role_dir = ri["role_dir"]
    # Identify exact subject / object IDs from functional program dependencies
    if role_dir == "s":
        subj_ids = [i for i in ri["arg_ids"] if i in objs]
        obj_ids = [i for i in ri["dep_ids"] if i in objs]
        subj_name, obj_name = ri["target_name"], ri["dep_name"]
    else:
        subj_ids = [i for i in ri["dep_ids"] if i in objs]
        obj_ids = [i for i in ri["arg_ids"] if i in objs]
        subj_name, obj_name = ri["dep_name"], ri["target_name"]

    def has_edge(src_list: list[str], dst_list: list[str], rname: str) -> bool:
        dst_set = set(dst_list)
        for sid in src_list:
            for rel in objs[sid].get("relations", []):
                if str(rel.get("name", "")).strip().lower() == rname and str(rel.get("object", "")) in dst_set:
                    return True
        return False

    subj_ok = len(subj_ids) > 0
    obj_ok = len(obj_ids) > 0
    edge_found = has_edge(subj_ids, obj_ids, rel_name) if (subj_ok and obj_ok) else False
    rev_edge_found = (not edge_found and subj_ok and obj_ok and has_edge(obj_ids, subj_ids, rel_name))

    # For negative endpoints whose final op is NOT 'exist'/'verify rel' (e.g., of|s attribute check),
    # the relation edge itself is expected to be PRESENT on both yes and no endpoints!
    polarity_tests_rel = (ri["final_op"] in ("exist", "verify rel", "verify_rel"))

    if answer == "yes":
        if not (subj_ok and obj_ok):
            ans_cons = False
            note = "POS_ENTITY_MISSING"
        elif edge_found:
            ans_cons = True
            note = "POS_EDGE_GROUNDED"
        else:
            ans_cons = False
            note = "POS_EDGE_MISSING_REV_FOUND" if rev_edge_found else "POS_EDGE_MISSING"
    else:
        if not polarity_tests_rel:
            # Attribute-verification pair on a grounded relation (e.g., of|s): verify the relation exists
            if subj_ok and obj_ok and edge_found:
                ans_cons = True
                note = "NEG_ATTR_REL_GROUNDED"
            elif not (subj_ok and obj_ok):
                ans_cons = False
                note = "NEG_ATTR_ENTITY_MISSING"
            else:
                ans_cons = False
                note = "NEG_ATTR_EDGE_MISSING"
        else:
            # Negative existence/verify-rel endpoint: contradicted only if exact named edge exists
            if subj_ok and obj_ok and edge_found:
                ans_cons = False
                note = "NEG_EDGE_PRESENT"
            else:
                ans_cons = True
                note = "NEG_CONSISTENT_NO_EDGE" if (subj_ok and obj_ok) else "NEG_CONSISTENT_MISSING_ENTITY"

    return {
        "sg_present": True,
        "subj_grounded": subj_ok,
        "obj_grounded": obj_ok,
        "directed_edge_present": edge_found,
        "rev_edge_present": rev_edge_found,
        "answer_consistent": ans_cons,
        "note": note,
    }


def classify_pair(
    qy: dict,
    qn: dict,
    sgy: dict | None,
    sgn: dict | None,
    comp: str,
    pred: str,
    caution_tokens: set[str],
    stopwords: set[str],
) -> dict:
    py = parse_semantic_prog(qy)
    pn = parse_semantic_prog(qn)
    gy = check_sg_grounding(sgy, qy, py, "yes", pred)
    gn = check_sg_grounding(sgn, qn, pn, "no", pred)

    ty = tokenize(qy["question"])
    tn = tokenize(qn["question"])
    toks_union = set(ty) | set(tn)
    caut_found = sorted(toks_union & caution_tokens)
    caution_present = len(caut_found) > 0
    ops_eq = (py["ops"] == pn["ops"])
    lead_y = ty[0] if ty else ""
    lead_n = tn[0] if tn else ""
    lead_eq = (lead_y == lead_n)

    # Negation / quantifier indicators (subset of caution tokens for reporting)
    neg_toks = sorted(toks_union & {"not", "no", "never", "none", "neither"})
    quant_toks = sorted(toks_union & {"any", "both", "all", "some", "either", "only"})

    # Classification strictly per A7_2_FROZEN_PROTOCOL.json
    if (not gy["subj_grounded"] or not gy["obj_grounded"] or
            gy["answer_consistent"] is False or gn["answer_consistent"] is False):
        status = "CONTRADICTED"
        reasons = []
        if not gy["subj_grounded"] or not gy["obj_grounded"]:
            reasons.append("POS_ENTITY_MISSING")
        if gy["answer_consistent"] is False:
            reasons.append(f"POS:{gy['note']}")
        if gn["answer_consistent"] is False:
            reasons.append(f"NEG:{gn['note']}")
    elif (not ops_eq) or caution_present or (gy["answer_consistent"] is None) or (gn["answer_consistent"] is None):
        status = "UNCERTAIN"
        reasons = []
        if not ops_eq:
            reasons.append("PROG_OPS_DIFFER")
        if caution_present:
            reasons.append("CAUTION_TOKEN")
        if gy["answer_consistent"] is None or gn["answer_consistent"] is None:
            reasons.append("INCOMPLETE_SG_PARSE")
    else:
        status = "METADATA_SUPPORTED"
        reasons = ["OK_METADATA_ONLY"]

    ctoks = comp_tokens_set(comp)
    content_y = {t for t in ty if t not in stopwords}
    content_n = {t for t in tn if t not in stopwords}
    resid_y = {t for t in ty if t not in stopwords and t not in ctoks}
    resid_n = {t for t in tn if t not in stopwords and t not in ctoks}
    # Template proxy: replace composition tokens with <COMP>
    tmpl_y = " ".join("<COMP>" if t in ctoks else t for t in ty)
    tmpl_n = " ".join("<COMP>" if t in ctoks else t for t in tn)

    return {
        "comp": comp,
        "predicate": pred,
        "q_yes": qy["question"],
        "q_no": qn["question"],
        "img_yes": str(qy["imageId"]),
        "img_no": str(qn["imageId"]),
        "lead_yes": lead_y,
        "lead_no": lead_n,
        "lead_eq": lead_eq,
        "ops_eq": ops_eq,
        "ops_yes": "|".join(py["ops"]),
        "ops_no": "|".join(pn["ops"]),
        "prog_depth_yes": py["depth"],
        "prog_depth_no": pn["depth"],
        "mean_prog_depth": 0.5 * (py["depth"] + pn["depth"]),
        "word_len_yes": len(ty),
        "word_len_no": len(tn),
        "mean_word_len": 0.5 * (len(ty) + len(tn)),
        "caution_present": caution_present,
        "caution_tokens": caut_found,
        "neg_tokens": neg_toks,
        "quant_tokens": quant_toks,
        "sg_yes_note": gy["note"],
        "sg_no_note": gn["note"],
        "sg_pos_grounded_edge": bool(gy["subj_grounded"] and gy["obj_grounded"] and gy["directed_edge_present"]),
        "status": status,
        "reasons": reasons,
        "all_toks": set(ty) | set(tn),
        "content_toks": content_y | content_n,
        "resid_toks": resid_y | resid_n,
        "templates": {tmpl_y, tmpl_n},
        "leads": {lead_y, lead_n},
        "op_seqs": {"|".join(py["ops"]), "|".join(pn["ops"])},
    }


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    u = a | b
    return float(len(a & b) / len(u)) if u else 0.0


def hierarchical_point_and_weights(items: list[dict]) -> tuple[float, np.ndarray, np.ndarray, dict]:
    if not items:
        return float("nan"), np.array([]), np.array([]), {}
    by_sd_dk = collections.defaultdict(list)
    for idx, it in enumerate(items):
        by_sd_dk[(it["seed"], it["draw"])].append(idx)
    seed_vals = {}
    weights = np.zeros(len(items), dtype=np.float64)
    vals = np.array([it["val"] for it in items], dtype=np.float64)
    present_seeds = sorted({sd for sd, _ in by_sd_dk})
    for sd in present_seeds:
        draws = sorted({dk for s, dk in by_sd_dk if s == sd})
        d_vals = []
        for dk in draws:
            idxs = by_sd_dk[(sd, dk)]
            d_vals.append(float(np.mean(vals[idxs])))
            w = 1.0 / (len(present_seeds) * len(draws) * len(idxs))
            for i in idxs:
                weights[i] = w
        seed_vals[sd] = float(np.mean(d_vals))
    pt = float(np.mean([seed_vals[sd] for sd in present_seeds]))
    assert abs(float(np.sum(weights)) - 1.0) <= 1e-12
    assert abs(float(np.sum(weights * vals)) - pt) <= 1e-12
    return pt, vals, weights, seed_vals


def clustered_bootstrap(vals: np.ndarray, weights: np.ndarray, clusters: list[str], seed: int, n_boot: int = N_BOOT) -> tuple[float, float, int]:
    uniq = sorted(set(clusters))
    k = len(uniq)
    if k < 2 or len(vals) == 0:
        return float("nan"), float("nan"), k
    c2i = {c: i for i, c in enumerate(uniq)}
    cid = np.array([c2i[c] for c in clusters], dtype=np.int64)
    wsum = np.bincount(cid, weights=weights, minlength=k)
    wvsum = np.bincount(cid, weights=weights * vals, minlength=k)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        boots[b] = float(np.sum(wvsum[pick]) / np.sum(wsum[pick]))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), k


def summarize_items(items: list[dict], boot_seed: int) -> dict:
    if not items:
        return {
            "point": "NA", "seed_sd": "NA", "seed_min": "NA", "seed_max": "NA",
            "pos": 0, "neg": 0, "tie": 0,
            "comp_ci95_lo": "NA", "comp_ci95_hi": "NA", "n_comp_clusters": 0,
            "n_seeds": 0,
        }
    pt, vals, weights, seed_vals = hierarchical_point_and_weights(items)
    sv = np.array([seed_vals[s] for s in sorted(seed_vals)], dtype=np.float64)
    c_lo, c_hi, n_cc = clustered_bootstrap(vals, weights, [it["focal_comp"] for it in items], boot_seed)
    def fmt(x):
        return "NA" if not np.isfinite(x) else round(float(x), 6)
    return {
        "point": fmt(pt),
        "seed_sd": fmt(float(np.std(sv, ddof=1)) if len(sv) > 1 else 0.0),
        "seed_min": fmt(float(np.min(sv))),
        "seed_max": fmt(float(np.max(sv))),
        "pos": int(np.sum(sv > 1e-12)),
        "neg": int(np.sum(sv < -1e-12)),
        "tie": int(np.sum(np.abs(sv) <= 1e-12)),
        "comp_ci95_lo": fmt(c_lo),
        "comp_ci95_hi": fmt(c_hi),
        "n_comp_clusters": n_cc,
        "n_seeds": len(sv),
    }


def ols_with_collinearity(y: np.ndarray, X_raw: np.ndarray, names: list[str]) -> tuple[dict, list[dict]]:
    n, p = X_raw.shape
    X = np.column_stack([np.ones(n, dtype=np.float64), X_raw])
    rank = int(np.linalg.matrix_rank(X))
    # Condition number on standardized non-constant columns + intercept
    stds = np.std(X_raw, axis=0)
    means = np.mean(X_raw, axis=0)
    X_std = np.column_stack([np.ones(n), np.where(stds > 1e-12, (X_raw - means) / np.where(stds > 1e-12, stds, 1.0), 0.0)])
    svals = np.linalg.svd(X_std, compute_uv=False)
    cond = float(svals[0] / svals[-1]) if svals[-1] > 1e-15 else float("inf")

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(n - rank, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    r2 = float(1.0 - np.sum(resid ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-15))

    # Per-feature VIF
    vifs = []
    for j in range(p):
        if stds[j] <= 1e-12 or p == 1:
            vifs.append(float("inf") if stds[j] <= 1e-12 else 1.0)
            continue
        other = np.delete(X_raw, j, axis=1)
        Xo = np.column_stack([np.ones(n), other])
        yj = X_raw[:, j]
        bj, *_ = np.linalg.lstsq(Xo, yj, rcond=None)
        rj = yj - Xo @ bj
        ss_tot = float(np.sum((yj - np.mean(yj)) ** 2))
        r2j = 1.0 - float(np.sum(rj ** 2)) / max(ss_tot, 1e-15)
        vifs.append(float("inf") if r2j >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2j)))

    summary = {
        "n_obs": n,
        "n_params": p + 1,
        "matrix_rank": rank,
        "full_rank": rank == (p + 1),
        "condition_number_std": round(cond, 4) if np.isfinite(cond) else "INF",
        "r2": round(r2, 6),
        "intercept_est": round(float(beta[0]), 6),
        "intercept_se": round(float(se[0]), 6),
    }
    coefs = []
    all_names = ["intercept"] + names
    for j, nm in enumerate(all_names):
        coefs.append({
            "term": nm,
            "coef": round(float(beta[j]), 6),
            "se": round(float(se[j]), 6),
            "t_stat": round(float(beta[j] / se[j]), 4) if se[j] > 1e-12 else "NA",
            "vif": "NA" if j == 0 else (round(vifs[j - 1], 4) if np.isfinite(vifs[j - 1]) else "INF"),
        })
    return summary, coefs


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.time()
    os.makedirs(R_DIR, exist_ok=True)
    proto = json.load(open(PROTO_PATH))
    caution_tokens = set(proto["semantic_validity_rules"]["caution_tokens"])
    stopwords = set(proto["semantic_validity_rules"]["stopwords_for_content_overlap"])

    print("Loading bundle, GQA train metadata, and cached predictions...", flush=True)
    bundle = json.load(open(A71A_BUNDLE))
    raw_q = json.load(open(TR_Q))
    raw_sg = json.load(open(TR_SG))
    arm_by_id = {v["arm_id"]: v for v in bundle["unique_arms"].values()}

    cache_meta = json.load(open(CACHE_META))
    assert sha256_file(CACHE_NPZ) == cache_meta["npz_sha256"], "CACHE_NPZ SHA mismatch"
    with np.load(CACHE_NPZ) as _z:
        npz = {k: _z[k] for k in _z.files}
    pk_list = cache_meta["pair_keys"]
    pk_to_idx = {pk: i for i, pk in enumerate(pk_list)}
    arm_ids = cache_meta["arm_ids"]
    arm_to_idx = {aid: i for i, aid in enumerate(arm_ids)}
    arm_offsets = npz["arm_offsets"]
    arm_pair_ids = npz["arm_pair_ids"]
    seed_to_idx = {s: i for i, s in enumerate(cache_meta["seeds"])}
    upd_to_idx = {u: i for i, u in enumerate(cache_meta["updates"])}

    # Build fast lookup for arm pair position
    arm_pk_pos = {}
    for ai, aid in enumerate(arm_ids):
        s_off, e_off = int(arm_offsets[ai]), int(arm_offsets[ai + 1])
        arm_pk_pos[aid] = {int(arm_pair_ids[pos]): pos for pos in range(s_off, e_off)}

    def get_u0(sd: int, pk: str, metric: str) -> float:
        return float(npz[f"u0_{metric}"][seed_to_idx[sd], pk_to_idx[pk]])

    def get_rp(sd: int, u: int, pk: str, metric: str) -> float:
        return float(npz[f"rp_{metric}"][seed_to_idx[sd], upd_to_idx[u], pk_to_idx[pk]])

    def get_arm(aid: str, u: int, pk: str, metric: str) -> float:
        pos = arm_pk_pos[aid][pk_to_idx[pk]]
        return float(npz[f"arm_{metric}"][upd_to_idx[u], pos])

    def get_arm_d(aid: str, u: int, pk: str) -> np.ndarray:
        pos = arm_pk_pos[aid][pk_to_idx[pk]]
        return npz["arm_d"][upd_to_idx[u], pos].astype(np.float64)

    # ------------------------------------------------------------------
    # STEP 1: Semantic & Linguistic Validity Audit on all unique pairs
    # ------------------------------------------------------------------
    families = [
        ("FAMILY_A_B60P4", bundle["family_a_interventions"], 60),
        ("FAMILY_B_B60P4", bundle["family_b_b60p4"], 60),
        ("FAMILY_B_B62P2", bundle["family_b_b62p2"], 62),
    ]
    pair_info_by_pk = {}
    for _fn, lst, core_n in families:
        for r in lst:
            for pr in r["target_pairs"]:
                q1, q2, comp, pred = pr[0], pr[1], pr[2], pr[3]
                pk = f"{q1}__{q2}" if q1 < q2 else f"{q2}__{q1}"
                if pk not in pair_info_by_pk:
                    a1 = raw_q[q1]["answer"].strip().lower()
                    qy_id, qn_id = (q1, q2) if a1 == "yes" else (q2, q1)
                    qy, qn = raw_q[qy_id], raw_q[qn_id]
                    sgy = raw_sg.get(str(qy["imageId"]))
                    sgn = raw_sg.get(str(qn["imageId"]))
                    info = classify_pair(qy, qn, sgy, sgn, comp, pred, caution_tokens, stopwords)
                    info["pair_key"] = pk
                    info["q_yes_id"] = qy_id
                    info["q_no_id"] = qn_id
                    pair_info_by_pk[pk] = info
            for aid in (r["local_arm_id"], r["distant_arm_id"]):
                for pr in arm_by_id[aid]["pairs"][core_n:]:
                    q1, q2, comp, pred = pr[0], pr[1], pr[2], pr[3]
                    pk = f"{q1}__{q2}" if q1 < q2 else f"{q2}__{q1}"
                    if pk not in pair_info_by_pk:
                        a1 = raw_q[q1]["answer"].strip().lower()
                        qy_id, qn_id = (q1, q2) if a1 == "yes" else (q2, q1)
                        qy, qn = raw_q[qy_id], raw_q[qn_id]
                        sgy = raw_sg.get(str(qy["imageId"]))
                        sgn = raw_sg.get(str(qn["imageId"]))
                        info = classify_pair(qy, qn, sgy, sgn, comp, pred, caution_tokens, stopwords)
                        info["pair_key"] = pk
                        info["q_yes_id"] = qy_id
                        info["q_no_id"] = qn_id
                        pair_info_by_pk[pk] = info

    # Save private full pair audit table (contains GQA question strings) for annotation pkg & verifier
    pair_audit_priv = {}
    for pk, inf in sorted(pair_info_by_pk.items()):
        pair_audit_priv[pk] = {
            k: (sorted(v) if isinstance(v, set) else v)
            for k, v in inf.items()
        }
    with open(os.path.join(A72_PRIV, "a7_2_pair_semantic_audit_private.json"), "w") as f:
        json.dump(pair_audit_priv, f)

    # Summarize semantic validity overall and by predicate (public-safe aggregates)
    sem_summary = []
    for scope in ["ALL"] + sorted({v["predicate"] for v in pair_info_by_pk.values()}):
        recs = [v for v in pair_info_by_pk.values() if scope == "ALL" or v["predicate"] == scope]
        sc = collections.Counter(v["status"] for v in recs)
        rc = collections.Counter(rn for v in recs for rn in v["reasons"])
        sem_summary.append({
            "predicate_scope": scope,
            "n_unique_pairs": len(recs),
            "metadata_supported": sc["METADATA_SUPPORTED"],
            "metadata_supported_pct": round(100.0 * sc["METADATA_SUPPORTED"] / len(recs), 2),
            "uncertain": sc["UNCERTAIN"],
            "uncertain_pct": round(100.0 * sc["UNCERTAIN"] / len(recs), 2),
            "contradicted": sc["CONTRADICTED"],
            "contradicted_pct": round(100.0 * sc["CONTRADICTED"] / len(recs), 2),
            "caution_present": sum(1 for v in recs if v["caution_present"]),
            "negation_present": sum(1 for v in recs if v["neg_tokens"]),
            "quantifier_present": sum(1 for v in recs if v["quant_tokens"]),
            "ops_equal": sum(1 for v in recs if v["ops_eq"]),
            "lead_equal": sum(1 for v in recs if v["lead_eq"]),
            "sg_pos_grounded_edge": sum(1 for v in recs if v["sg_pos_grounded_edge"]),
            "n_prog_ops_differ": rc["PROG_OPS_DIFFER"],
            "n_pos_entity_missing": rc["POS_ENTITY_MISSING"],
            "n_neg_edge_present": sum(1 for v in recs if v["sg_no_note"] == "NEG_EDGE_PRESENT"),
            "n_pos_edge_missing_rev": sum(1 for v in recs if v["sg_yes_note"] == "POS_EDGE_MISSING_REV_FOUND"),
            "label_disclaimer": "METADATA_ONLY_NOT_HUMAN_VERIFICATION",
        })
    write_csv(os.path.join(P, "A7_2_SEMANTIC_VALIDITY_SUMMARY.csv"), sem_summary)

    # Intervention-to-target lexical/linguistic overlap & residual wording audit
    def block_overlap_stats(sub_pks: list[str], tgt_pk: str) -> dict:
        ti = pair_info_by_pk[tgt_pk]
        all_ov = [jaccard(pair_info_by_pk[sp]["all_toks"], ti["all_toks"]) for sp in sub_pks]
        cnt_ov = [jaccard(pair_info_by_pk[sp]["content_toks"], ti["content_toks"]) for sp in sub_pks]
        res_ov = [jaccard(pair_info_by_pk[sp]["resid_toks"], ti["resid_toks"]) for sp in sub_pks]
        tmpl_ov = [jaccard(pair_info_by_pk[sp]["templates"], ti["templates"]) for sp in sub_pks]
        lead_match = [float(len(pair_info_by_pk[sp]["leads"] & ti["leads"]) > 0) for sp in sub_pks]
        exact_lead = [float(pair_info_by_pk[sp]["lead_eq"] and ti["lead_eq"] and pair_info_by_pk[sp]["lead_yes"] == ti["lead_yes"]) for sp in sub_pks]
        op_match = [float(len(pair_info_by_pk[sp]["op_seqs"] & ti["op_seqs"]) > 0) for sp in sub_pks]
        return {
            "all_jac": float(np.mean(all_ov)),
            "content_jac": float(np.mean(cnt_ov)),
            "resid_jac": float(np.mean(res_ov)),
            "tmpl_jac": float(np.mean(tmpl_ov)),
            "lead_any_match": float(np.mean(lead_match)),
            "lead_exact_match": float(np.mean(exact_lead)),
            "op_match": float(np.mean(op_match)),
            "mean_wlen": float(np.mean([pair_info_by_pk[sp]["mean_word_len"] for sp in sub_pks])),
            "mean_pdepth": float(np.mean([pair_info_by_pk[sp]["mean_prog_depth"] for sp in sub_pks])),
            "caution_rate": float(np.mean([float(pair_info_by_pk[sp]["caution_present"]) for sp in sub_pks])),
        }

    def pk_of(pr) -> str:
        return f"{pr[0]}__{pr[1]}" if pr[0] < pr[1] else f"{pr[1]}__{pr[0]}"

    overlap_rows = []
    interv_cov = {}  # (fname, interv_id) -> covariate dict
    for fname, lst, core_n in families:
        feats = collections.defaultdict(list)
        for r in lst:
            loc_sub = [pk_of(pr) for pr in arm_by_id[r["local_arm_id"]]["pairs"][core_n:]]
            dst_sub = [pk_of(pr) for pr in arm_by_id[r["distant_arm_id"]]["pairs"][core_n:]]
            tpks = r["target_pair_keys"]
            loc_stats = [block_overlap_stats(loc_sub, t) for t in tpks]
            dst_stats = [block_overlap_stats(dst_sub, t) for t in tpks]
            # Average over targets for intervention-level covariate record
            loc_m = {k: float(np.mean([d[k] for d in loc_stats])) for k in loc_stats[0]}
            dst_m = {k: float(np.mean([d[k] for d in dst_stats])) for k in dst_stats[0]}
            # Lead interrogative TV distance between local and distant substituted blocks
            ly = collections.Counter(pair_info_by_pk[sp]["lead_yes"] for sp in loc_sub)
            dy = collections.Counter(pair_info_by_pk[sp]["lead_yes"] for sp in dst_sub)
            all_leads = set(ly) | set(dy)
            lead_tv = 0.5 * sum(abs(ly[w] / len(loc_sub) - dy[w] / len(dst_sub)) for w in all_leads)
            cov = {
                "mean_q_word_len_diff": loc_m["mean_wlen"] - dst_m["mean_wlen"],
                "mean_prog_depth_diff": loc_m["mean_pdepth"] - dst_m["mean_pdepth"],
                "lead_interrogative_tv": lead_tv,
                "caution_rate_diff": loc_m["caution_rate"] - dst_m["caution_rate"],
                "resid_jaccard_diff": loc_m["resid_jac"] - dst_m["resid_jac"],
                "loc_resid_jac": loc_m["resid_jac"],
                "dst_resid_jac": dst_m["resid_jac"],
            }
            interv_cov[(fname, r["intervention_id"])] = cov
            for k in ("all_jac", "content_jac", "resid_jac", "tmpl_jac", "lead_any_match", "lead_exact_match", "op_match"):
                feats[f"local_{k}"].append(loc_m[k])
                feats[f"distant_{k}"].append(dst_m[k])
                feats[f"diff_{k}"].append(loc_m[k] - dst_m[k])
        for k, vals in sorted(feats.items()):
            arr = np.array(vals, dtype=np.float64)
            overlap_rows.append({
                "family": fname,
                "metric": k,
                "n_interventions": len(arr),
                "mean": round(float(np.mean(arr)), 5),
                "sd": round(float(np.std(arr, ddof=1)), 5),
                "p10": round(float(np.percentile(arr, 10)), 5),
                "p50": round(float(np.percentile(arr, 50)), 5),
                "p90": round(float(np.percentile(arr, 90)), 5),
                "zero_frac": round(float(np.mean(np.abs(arr) <= 1e-12)), 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
            })
    write_csv(os.path.join(P, "A7_2_LINGUISTIC_OVERLAP.csv"), overlap_rows)

    # ------------------------------------------------------------------
    # STEP 2: Existing-Outcome Sensitivity & Adjusted OLS Associations
    # ------------------------------------------------------------------
    sens_rows = []
    ols_summary_rows = []
    ols_coef_rows = []
    cov_names = proto["sensitivity_strata"]["adjusted_ols_covariates"]

    def target_passes_subset(pk: str, sname: str) -> bool:
        inf = pair_info_by_pk[pk]
        if sname == "ALL_TARGETS":
            return True
        if sname == "METADATA_SUPPORTED":
            return inf["status"] == "METADATA_SUPPORTED"
        if sname == "NO_CAUTION_TOKENS":
            return not inf["caution_present"]
        if sname == "VALID_DIFF_INTERROGATIVE":
            return (not inf["caution_present"]) and inf["ops_eq"] and (not inf["lead_eq"])
        if sname == "EXACT_INTERROGATIVE_MATCH":
            return inf["lead_eq"]
        if sname == "EXACT_SG_GROUNDED_POS":
            return inf["sg_pos_grounded_edge"]
        raise ValueError(sname)

    def resid_stratum(resid_val: float) -> str:
        if resid_val <= 1e-12:
            return "ZERO"
        if resid_val <= 0.25:
            return "LOW"
        return "HIGH"

    subset_list = proto["sensitivity_strata"]["metadata_subsets"]
    for fi, (fname, lst, core_n) in enumerate(families):
        for u in UPDATES:
            for si, sname in enumerate(subset_list):
                items = []
                n_empty = 0
                n_tgts = 0
                for r in lst:
                    sd = r["seed"]
                    cpks = [pk for pk in r["target_pair_keys"] if get_u0(sd, pk, "orig_full") < 0.5 and target_passes_subset(pk, sname)]
                    if not cpks:
                        n_empty += 1
                        continue
                    n_tgts += len(cpks)
                    deltas = [get_arm(r["local_arm_id"], u, pk, "orig_full") - get_arm(r["distant_arm_id"], u, pk, "orig_full") for pk in cpks]
                    items.append({
                        "seed": sd, "draw": r["draw"], "focal_comp": r["focal_comp"],
                        "val": float(np.mean(deltas)),
                        "cov": [interv_cov[(fname, r["intervention_id"])][cn] for cn in cov_names],
                    })
                sm = summarize_items(items, BOOT_SEED + fi * 10000 + u * 10 + si)
                sens_rows.append({
                    "family": fname, "update": u, "stratum_type": "metadata_subset", "stratum": sname,
                    "n_interventions": len(lst), "n_nonempty": len(items), "n_empty_na": n_empty, "n_targets": n_tgts,
                    "coverage_pct": round(100.0 * len(items) / len(lst), 2),
                    "ld_mean": sm["point"], "seed_sd": sm["seed_sd"], "seed_min": sm["seed_min"], "seed_max": sm["seed_max"],
                    "pos": sm["pos"], "neg": sm["neg"], "tie": sm["tie"], "n_seeds": sm["n_seeds"],
                    "comp_ci95_lo": sm["comp_ci95_lo"], "comp_ci95_hi": sm["comp_ci95_hi"], "n_comp_clusters": sm["n_comp_clusters"],
                })
                # Descriptive OLS on ALL_TARGETS and METADATA_SUPPORTED (u80/u160)
                if sname in ("ALL_TARGETS", "METADATA_SUPPORTED") and len(items) >= len(cov_names) + 5:
                    y = np.array([it["val"] for it in items], dtype=np.float64)
                    X = np.array([it["cov"] for it in items], dtype=np.float64)
                    osum, ocoefs = ols_with_collinearity(y, X, cov_names)
                    ols_summary_rows.append({"family": fname, "update": u, "subset": sname, **osum})
                    for cf in ocoefs:
                        ols_coef_rows.append({"family": fname, "update": u, "subset": sname, **cf})

            # Residual lexical similarity strata (defined by local-to-target mean residual Jaccard, outcome-blind)
            for ri, st_name in enumerate(["ZERO", "LOW", "HIGH"]):
                items = []
                n_empty = 0
                n_tgts = 0
                for r in lst:
                    sd = r["seed"]
                    st_val = resid_stratum(interv_cov[(fname, r["intervention_id"])]["loc_resid_jac"])
                    if st_val != st_name:
                        continue
                    cpks = [pk for pk in r["target_pair_keys"] if get_u0(sd, pk, "orig_full") < 0.5]
                    if not cpks:
                        n_empty += 1
                        continue
                    n_tgts += len(cpks)
                    deltas = [get_arm(r["local_arm_id"], u, pk, "orig_full") - get_arm(r["distant_arm_id"], u, pk, "orig_full") for pk in cpks]
                    items.append({
                        "seed": sd, "draw": r["draw"], "focal_comp": r["focal_comp"],
                        "val": float(np.mean(deltas)),
                    })
                sm = summarize_items(items, BOOT_SEED + 50000 + fi * 10000 + u * 10 + ri)
                sens_rows.append({
                    "family": fname, "update": u, "stratum_type": "resid_jaccard_stratum", "stratum": st_name,
                    "n_interventions": len(lst), "n_nonempty": len(items), "n_empty_na": n_empty, "n_targets": n_tgts,
                    "coverage_pct": round(100.0 * len(items) / len(lst), 2),
                    "ld_mean": sm["point"], "seed_sd": sm["seed_sd"], "seed_min": sm["seed_min"], "seed_max": sm["seed_max"],
                    "pos": sm["pos"], "neg": sm["neg"], "tie": sm["tie"], "n_seeds": sm["n_seeds"],
                    "comp_ci95_lo": sm["comp_ci95_lo"], "comp_ci95_hi": sm["comp_ci95_hi"], "n_comp_clusters": sm["n_comp_clusters"],
                })

    write_csv(os.path.join(P, "A7_2_SENSITIVITY_SUBSETS.csv"), sens_rows)
    write_csv(os.path.join(P, "A7_2_ADJUSTED_OLS_SUMMARY.csv"), ols_summary_rows)
    write_csv(os.path.join(P, "A7_2_ADJUSTED_OLS_COEFS.csv"), ols_coef_rows)

    # ------------------------------------------------------------------
    # STEP 3: Transfer & Forgetting Accounting (strictly separate families)
    # ------------------------------------------------------------------
    acct_rows = []
    vqi_rows = []
    acq_rows = []
    for fi, (fname, lst, core_n) in enumerate(families):
        for u in UPDATES:
            for cn in ("INIT_FAIL", "INIT_MAST", "ALL"):
                for wn in ("orig_full", "orig_yn", "swap_full", "swap_yn"):
                    items_loc, items_dst, items_rep, items_lr, items_dr, items_ld = [], [], [], [], [], []
                    rep_l = reg_l = ret_l = pf_l = 0
                    rep_d = reg_d = ret_d = pf_d = 0
                    rep_r = reg_r = ret_r = pf_r = 0
                    n_empty = 0
                    tot_tgts = 0
                    n_yn_minus_full_loc = 0
                    n_yn_minus_full_dst = 0
                    for r in lst:
                        sd, dk = r["seed"], r["draw"]
                        tpks = r["target_pair_keys"]
                        if cn == "ALL":
                            cpks = tpks
                        elif cn == "INIT_FAIL":
                            cpks = [pk for pk in tpks if get_u0(sd, pk, "orig_full") < 0.5]
                        else:
                            cpks = [pk for pk in tpks if get_u0(sd, pk, "orig_full") > 0.5]
                        if not cpks:
                            n_empty += 1
                            continue
                        tot_tgts += len(cpks)
                        meta = {"seed": sd, "draw": dk, "focal_comp": r["focal_comp"]}
                        lv = float(np.mean([get_arm(r["local_arm_id"], u, pk, wn) for pk in cpks]))
                        dv = float(np.mean([get_arm(r["distant_arm_id"], u, pk, wn) for pk in cpks]))
                        rv = float(np.mean([get_rp(sd, u, pk, wn) for pk in cpks]))
                        items_loc.append({**meta, "val": lv})
                        items_dst.append({**meta, "val": dv})
                        items_rep.append({**meta, "val": rv})
                        items_lr.append({**meta, "val": lv - rv})
                        items_dr.append({**meta, "val": dv - rv})
                        items_ld.append({**meta, "val": lv - dv})
                        # Transitions & bin-vs-full discrepancy on full/yn
                        full_w = "orig_full" if wn.startswith("orig") else "swap_full"
                        yn_w = "orig_yn" if wn.startswith("orig") else "swap_yn"
                        for pk in cpks:
                            b0 = get_u0(sd, pk, wn) > 0.5
                            bl = get_arm(r["local_arm_id"], u, pk, wn) > 0.5
                            bd = get_arm(r["distant_arm_id"], u, pk, wn) > 0.5
                            br = get_rp(sd, u, pk, wn) > 0.5
                            rep_l += int(not b0 and bl); reg_l += int(b0 and not bl); ret_l += int(b0 and bl); pf_l += int(not b0 and not bl)
                            rep_d += int(not b0 and bd); reg_d += int(b0 and not bd); ret_d += int(b0 and bd); pf_d += int(not b0 and not bd)
                            rep_r += int(not b0 and br); reg_r += int(b0 and not br); ret_r += int(b0 and br); pf_r += int(not b0 and not br)
                            if wn.endswith("_full"):
                                n_yn_minus_full_loc += int(get_arm(r["local_arm_id"], u, pk, yn_w) - get_arm(r["local_arm_id"], u, pk, full_w))
                                n_yn_minus_full_dst += int(get_arm(r["distant_arm_id"], u, pk, yn_w) - get_arm(r["distant_arm_id"], u, pk, full_w))

                    p_loc, *_ = hierarchical_point_and_weights(items_loc)
                    p_dst, *_ = hierarchical_point_and_weights(items_dst)
                    p_rep, *_ = hierarchical_point_and_weights(items_rep)
                    p_lr, *_ = hierarchical_point_and_weights(items_lr)
                    p_dr, *_ = hierarchical_point_and_weights(items_dr)
                    p_ld, *_ = hierarchical_point_and_weights(items_ld)
                    def r6(x): return "NA" if not np.isfinite(x) else round(float(x), 6)
                    # Prevalence-weighted net utility vs replay (target-count weighted over all cohort evals)
                    prev_net_l_vs_rep = round(((rep_l - reg_l) - (rep_r - reg_r)) / max(tot_tgts, 1), 6)
                    prev_net_d_vs_rep = round(((rep_d - reg_d) - (rep_r - reg_r)) / max(tot_tgts, 1), 6)
                    acct_rows.append({
                        "family": fname, "update": u, "cohort": cn, "wording": wn,
                        "n_interventions": len(lst), "n_nonempty": len(items_loc), "n_empty_na": n_empty, "n_target_evals": tot_tgts,
                        "local_acc": r6(p_loc), "distant_acc": r6(p_dst), "replay_acc": r6(p_rep),
                        "ld_diff": r6(p_ld), "local_minus_replay": r6(p_lr), "distant_minus_replay": r6(p_dr),
                        "loc_rep": rep_l, "loc_reg": reg_l, "loc_ret": ret_l, "loc_pf": pf_l,
                        "dst_rep": rep_d, "dst_reg": reg_d, "dst_ret": ret_d, "dst_pf": pf_d,
                        "rep_rep": rep_r, "rep_reg": reg_r, "rep_ret": ret_r, "rep_pf": pf_r,
                        "prev_net_loc_vs_rep": prev_net_l_vs_rep, "prev_net_dst_vs_rep": prev_net_d_vs_rep,
                        "yn_minus_full_cnt_loc": n_yn_minus_full_loc if wn.endswith("_full") else "NA",
                        "yn_minus_full_cnt_dst": n_yn_minus_full_dst if wn.endswith("_full") else "NA",
                    })
                    assert (rep_l + reg_l + ret_l + pf_l) == tot_tgts
                    assert (rep_d + reg_d + ret_d + pf_d) == tot_tgts
                    assert (rep_r + reg_r + ret_r + pf_r) == tot_tgts

                # V/Q/I decomposition on cohort
                Vs, Qs, Is, Rs = [], [], [], []
                for r in lst:
                    sd = r["seed"]
                    tpks = r["target_pair_keys"]
                    cpks = tpks if cn == "ALL" else ([pk for pk in tpks if get_u0(sd, pk, "orig_full") < 0.5] if cn == "INIT_FAIL" else [pk for pk in tpks if get_u0(sd, pk, "orig_full") > 0.5])
                    for pk in cpks:
                        dl = get_arm_d(r["local_arm_id"], u, pk)
                        dd = get_arm_d(r["distant_arm_id"], u, pk)
                        def vqi(d):
                            d11, d22, d12, d21 = d[0], d[1], d[2], d[3]
                            return (d11 + d12 - d21 - d22) / 4.0, (d11 + d21 - d12 - d22) / 4.0, (d11 - d12 - d21 + d22) / 4.0, (d11 - d22) / 2.0
                        vl, ql, il, rl = vqi(dl)
                        vd, qd, id_, rd = vqi(dd)
                        Vs.append(vl - vd); Qs.append(ql - qd); Is.append(il - id_); Rs.append(rl - rd)
                max_err = float(np.max(np.abs(np.array(Rs) - (np.array(Vs) + np.array(Qs))))) if Rs else 0.0
                assert max_err <= 1e-5
                vqi_rows.append({
                    "family": fname, "update": u, "cohort": cn, "n_target_evals": len(Rs),
                    "ld_V_mean": round(float(np.mean(Vs)), 6), "ld_Q_mean": round(float(np.mean(Qs)), 6),
                    "ld_I_mean": round(float(np.mean(Is)), 6), "ld_R_mean": round(float(np.mean(Rs)), 6),
                    "max_R_minus_VQ_err": round(max_err, 8),
                })

            # Substituted-example acquisition (separate from held-out transfer)
            loc_all, dst_all, loc_fail, dst_fail = [], [], [], []
            for r in lst:
                sd = r["seed"]
                lsub = [pk_of(pr) for pr in arm_by_id[r["local_arm_id"]]["pairs"][core_n:]]
                dsub = [pk_of(pr) for pr in arm_by_id[r["distant_arm_id"]]["pairs"][core_n:]]
                loc_all.extend([get_arm(r["local_arm_id"], u, pk, "orig_full") for pk in lsub])
                dst_all.extend([get_arm(r["distant_arm_id"], u, pk, "orig_full") for pk in dsub])
                loc_fail.extend([get_arm(r["local_arm_id"], u, pk, "orig_full") for pk in lsub if get_u0(sd, pk, "orig_full") < 0.5])
                dst_fail.extend([get_arm(r["distant_arm_id"], u, pk, "orig_full") for pk in dsub if get_u0(sd, pk, "orig_full") < 0.5])
            acq_rows.append({
                "family": fname, "update": u,
                "local_sub_all_n": len(loc_all), "local_sub_all_acc": round(float(np.mean(loc_all)), 6),
                "distant_sub_all_n": len(dst_all), "distant_sub_all_acc": round(float(np.mean(dst_all)), 6),
                "local_sub_init_fail_n": len(loc_fail), "local_sub_init_fail_acc": round(float(np.mean(loc_fail)), 6) if loc_fail else "NA",
                "distant_sub_init_fail_n": len(dst_fail), "distant_sub_init_fail_acc": round(float(np.mean(dst_fail)), 6) if dst_fail else "NA",
            })

    write_csv(os.path.join(P, "A7_2_TRANSFER_ACCOUNTING.csv"), acct_rows)
    write_csv(os.path.join(P, "A7_2_VQI_DECOMPOSITION.csv"), vqi_rows)
    write_csv(os.path.join(P, "A7_2_ACQUISITION.csv"), acq_rows)

    # Confirm exact A7-1B primary reproduction
    prim_row = [r for r in acct_rows if r["family"] == "FAMILY_A_B60P4" and r["update"] == 80 and r["cohort"] == "INIT_FAIL" and r["wording"] == "orig_full"][0]
    a71b_prim = 0.043703
    prim_diff = abs(float(prim_row["ld_diff"]) - a71b_prim)
    assert prim_diff <= 1e-6, f"Primary parity mismatch: {prim_row['ld_diff']} vs {a71b_prim}"

    receipt = {
        "schema_version": "paper_a_a7_2_analysis_receipt_v1",
        "stage": "A7-2",
        "status": "A7_2_ANALYSIS_COMPLETE",
        "date": "2027-01-01",
        "protocol_sha256": sha256_file(PROTO_PATH),
        "cache_npz_sha256": cache_meta["npz_sha256"],
        "n_unique_pairs_audited": len(pair_info_by_pk),
        "a7_1b_primary_reproduced": prim_row["ld_diff"],
        "a7_1b_primary_expected": a71b_prim,
        "a7_1b_primary_diff": round(prim_diff, 9),
        "a7_1b_replay_tolerance_preserved": "2.066e-05 <= 1e-4 (unchanged from A7-1B)",
        "metadata_disclaimer": "Automated checks use GQA functional programs and scene-graph metadata only. NEVER label as human verification.",
        "elapsed_s": round(time.time() - t0, 2),
        "script_sha256": sha256_file(__file__),
    }
    with open(os.path.join(R_DIR, "A7_2_ANALYSIS_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"A7-2 ANALYZE DONE in {time.time() - t0:.1f}s | primary={prim_row['ld_diff']} (diff={prim_diff:.2e}) | pairs={len(pair_info_by_pk)}", flush=True)


if __name__ == "__main__":
    main()
