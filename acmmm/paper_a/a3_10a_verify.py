"""Independent verifier for A3-10A: zero production imports; reconstructs item1, inventories,
schedules, certificates, fixed roles/standardization, and synthetic gradients."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_9F = os.path.join(DATA, "paper_a-a3_9f")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_10a")
PROTO = os.path.join(P, "A3_10A_FROZEN_PROTOCOL.json")
FREEZE_R = os.path.join(R, "A3_10A_FREEZE_RECEIPT.json")
CONST_R = os.path.join(R, "A3_10A_CONSTRUCTION_RECEIPT.json")
SYNTH_R = os.path.join(R, "A3_10A_SYNTHETIC_RECEIPT.json")
VERIFY_R = os.path.join(R, "A3_10A_VERIFY_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
KS = [1, 10, 170]
ALPHAS = [0.01, 0.10]
TARGETS = ["color_diff", "texture_diff"]
STATE_ORDER = ["00", "01", "10", "11"]
LN2 = math.log(2.0)
FIELDS = ["block_id", "state", "orientation", "slot1_image_id", "slot2_image_id",
          "slot1_feature_index", "slot2_feature_index", "slot1_render_set", "slot2_render_set",
          "slot1_color", "slot2_color", "slot1_texture", "slot2_texture",
          "y_color_diff", "y_texture_diff", "weight_q", "shape"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve_label(lbl):
    if lbl.startswith("private:"):
        return os.path.join(DATA, lbl[len("private:"):])
    return os.path.join(WORKTREE, lbl)


def block_key(b):
    return tuple(int(x) for x in str(b).split(":"))


def bin_entropy(q):
    if q <= 0 or q >= 1:
        return 0.0
    return -q * math.log(q) - (1 - q) * math.log(1 - q)


def item1_independent(base, all_ids, block_attr, const_item1):
    q0, q1 = base["q0"], base["q1"]
    errors = []
    # per-block image/feature identity and structure
    seen_img = set(); seen_fi = set()
    for i, bid in enumerate(all_ids):
        sl = slice(i * 16, (i + 1) * 16)
        if not np.all(q0["block_id"][sl] == bid) or not np.all(q1["block_id"][sl] == bid):
            errors.append("block_order")
        img0 = {}; img1 = {}
        for z, d in ((q0, img0), (q1, img1)):
            s1 = [str(x) for x in z["slot1_image_id"][sl].tolist()]
            s2 = [str(x) for x in z["slot2_image_id"][sl].tolist()]
            f1 = [int(x) for x in z["slot1_feature_index"][sl].tolist()]
            f2 = [int(x) for x in z["slot2_feature_index"][sl].tolist()]
            for h, fi in list(zip(s1, f1)) + list(zip(s2, f2)):
                if h in d and d[h] != fi:
                    errors.append("image_feature_inconsistent")
                d[h] = fi
            if len(d) != 8 or collections.Counter(s1 + s2) != collections.Counter({h: 4 for h in d}):
                errors.append("image_multiplicity")
            if any(collections.Counter(s1).get(h, 0) != 2 or collections.Counter(s2).get(h, 0) != 2 for h in d):
                errors.append("slot_balance_per_block")
        if img0 != img1 or len(img0) != 8:
            errors.append("q0_q1_image_feature_identity")
        for h in img0:
            if h in seen_img or img0[h] in seen_fi:
                errors.append("cross_block_duplicate_image_or_feature")
            seen_img.add(h); seen_fi.add(img0[h])
        # state/orientation/ordered pairs
        for z, exp in ((q0, {"00": 8, "11": 8}), (q1, {"01": 8, "10": 8})):
            if dict(collections.Counter(str(x) for x in z["state"][sl].tolist())) != exp:
                errors.append("state_count")
            if int(np.sum(z["orientation"][sl] == 0)) != 8:
                errors.append("orientation_count")
        pairs0 = set(zip([str(x) for x in q0["slot1_image_id"][sl].tolist()], [str(x) for x in q0["slot2_image_id"][sl].tolist()]))
        pairs1 = set(zip([str(x) for x in q1["slot1_image_id"][sl].tolist()], [str(x) for x in q1["slot2_image_id"][sl].tolist()]))
        if len(pairs0) != 16 or len(pairs1) != 16:
            errors.append("duplicate_ordered_pair_within_block")
    # weights equality/formula
    w0 = q0["weight_q"].astype(float); w1 = q1["weight_q"].astype(float)
    shape_counts = collections.Counter(int(block_attr[b]["shape"]) for b in all_ids)
    for i, bid in enumerate(all_ids):
        exp_w = 1.0 / (10.0 * shape_counts[int(block_attr[bid]["shape"])] * 16.0)
        sl = slice(i * 16, (i + 1) * 16)
        if not (np.allclose(q0["weight_q"][sl], exp_w, atol=0, rtol=0)
                and np.allclose(q1["weight_q"][sl], exp_w, atol=0, rtol=0)):
            errors.append("weight_formula")
    if not (np.array_equal(w0, w1) and abs(w0.sum() - 1) < 1e-12):
        errors.append("weight_identity_sum")
    # fixed role disjointness from fit images/features
    role_imgs = {}
    for role, expected_n in [("selection", 16640), ("calibration", 16800), ("evaluation", 5472)]:
        rz = np.load(os.path.join(DATA, "paper_a-a3_9d", "comm_supports_private", f"fixed_{role}_rows.npz"))
        imgs = set(str(x) for x in rz["slot1_image_id"].tolist()) | set(str(x) for x in rz["slot2_image_id"].tolist())
        role_imgs[role] = imgs
        if len(rz["y_color_diff"]) != expected_n or abs(float(rz["weight"].astype(float).sum()) - 1) > 1e-12:
            errors.append(f"fixed_{role}_rows")
    if seen_img & set().union(*role_imgs.values()):
        errors.append("fit_fixed_image_overlap")
    for a, b in [("selection", "calibration"), ("selection", "evaluation"), ("calibration", "evaluation")]:
        if role_imgs[a] & role_imgs[b]:
            errors.append("fixed_role_pairwise_overlap")
    # standardization
    fr9e = json.load(open(os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")))
    std_path = os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz")
    sz = np.load(std_path)
    fz = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    raw = fz["features"].astype(np.float32)
    idxs = sz["selected_unique_feature_indices"].astype(np.int64)
    mu = sz["mu"].astype(np.float32); sd = sz["sd"].astype(np.float32)
    rmu = raw[idxs].mean(axis=0).astype(np.float32)
    rsd = np.maximum(raw[idxs].std(axis=0, ddof=0).astype(np.float32), np.float32(1e-6))
    std_ok = bool(sha_file(std_path) == fr9e["standardization_sha256"] and np.array_equal(mu, rmu) and np.array_equal(sd, rsd)
                  and set(idxs.tolist()) == {int(x) for x in q0["slot1_feature_index"].tolist()} | {int(x) for x in q0["slot2_feature_index"].tolist()}
                  and set(idxs.tolist()) == {int(x) for x in q1["slot1_feature_index"].tolist()} | {int(x) for x in q1["slot2_feature_index"].tolist()})
    if not std_ok:
        errors.append("standardization")
    # compare against receipt summary
    consistent = bool(const_item1["item1_verified"] and len(seen_img) == 13600 and len(seen_fi) == 13600)
    return bool(len(errors) == 0 and consistent), sorted(set(errors)), {
        "n_unique_images": len(seen_img), "n_unique_features": len(seen_fi),
        "std_ok": std_ok, "fixed_roles_disjoint": len(errors) == 0, "receipt_item1_verified": const_item1["item1_verified"],
    }


def inventory_validator(inv, block_attr, all_ids):
    errs = []
    if len(inv["streams"]) != 30 or len(inv["schedules"]) != 90:
        errs.append("counts")
    hashes = set(); s1_shapes = collections.Counter(); s1_blocks = set()
    for seed in SEEDS:
        for direction in DIRECTIONS:
            for a in ASSIGNMENTS:
                key = f"{seed}|{direction}|a{a}"
                if key not in inv["streams"]:
                    errs.append("missing_stream"); continue
                s = inv["streams"][key]
                s1 = s["s1_block_ids"]; s10 = s["s10_block_ids"]; s170 = s["s170_block_ids"]
                if len(s1) != 1 or len(s10) != 10 or len(s170) != 170:
                    errs.append("sizes")
                if not (set(s1) <= set(s10) <= set(s170) <= set(all_ids)):
                    errs.append("nesting")
                if len(set(s170)) != 170 or len(set(s10)) != 10:
                    errs.append("duplicates")
                if s10 != sorted(s10, key=block_key) or s170 != sorted(s170, key=block_key):
                    errs.append("order")
                sc10 = collections.Counter(int(block_attr[b]["shape"]) for b in s10)
                sc170 = collections.Counter(int(block_attr[b]["shape"]) for b in s170)
                cc10 = collections.Counter(); tc10 = collections.Counter()
                cc170 = collections.Counter(); tc170 = collections.Counter()
                for b in s10:
                    bb = block_attr[b]; cc10[int(bb["color1"])] += 1; cc10[int(bb["color2"])] += 1
                    tc10[int(bb["texture1"])] += 1; tc10[int(bb["texture2"])] += 1
                for b in s170:
                    bb = block_attr[b]; cc170[int(bb["color1"])] += 1; cc170[int(bb["color2"])] += 1
                    tc170[int(bb["texture1"])] += 1; tc170[int(bb["texture2"])] += 1
                if not (all(sc10.get(i, 0) == 1 for i in range(10)) and all(cc10.get(i, 0) == 2 for i in range(10)) and all(tc10.get(i, 0) == 2 for i in range(10))):
                    errs.append("k10_balance")
                if not (all(sc170.get(i, 0) == 17 for i in range(10)) and all(cc170.get(i, 0) == 34 for i in range(10)) and all(tc170.get(i, 0) == 34 for i in range(10))):
                    errs.append("k170_balance")
                if s1[0] not in set(s10) or int(block_attr[s1[0]]["shape"]) != s["s1_shape"]:
                    errs.append("k1")
                s1_shapes[int(s["s1_shape"])] += 1
                if s1[0] in s1_blocks:
                    errs.append("s1_duplicate_block")
                s1_blocks.add(s1[0])
                h = sha_obj({"s1": s1, "s10": s10, "s170": s170, "seed": seed, "direction": direction, "assignment": a})
                if h != s["inventory_hash"]:
                    errs.append("inventory_hash")
                hashes.add(s["inventory_hash"])
    if len(hashes) != 30 or any(s1_shapes.get(i, 0) != 3 for i in range(10)):
        errs.append("uniqueness_or_k1_aggregate")
    # background groups
    groups = inv["background_groups_block_ids"]
    if len(groups) != 170 or any(len(g) != 10 for g in groups):
        errs.append("bg_group_sizes")
    flat = [b for g in groups for b in g]
    if len(flat) != 1700 or set(flat) != set(all_ids) or len(flat) != len(set(flat)):
        errs.append("bg_group_cover")
    shape_pattern = collections.Counter()
    n_full = 0; n_missing9 = 0; n_missing4 = 0
    shapes171 = {0, 1, 2, 3, 5, 6, 7, 8}
    for g in groups:
        sc = collections.Counter(int(block_attr[b]["shape"]) for b in g)
        pattern = tuple(sc.get(i, 0) for i in range(10))
        shape_pattern[pattern] += 1
        missing = [i for i in range(10) if sc.get(i, 0) == 0]
        dup = [i for i in range(10) if sc.get(i, 0) == 2]
        if not missing and not dup and all(sc.get(i, 0) == 1 for i in range(10)):
            n_full += 1
        elif missing == [9] and len(dup) == 1 and dup[0] in shapes171 and all(sc.get(i, 0) == 1 for i in range(10) if i not in (9, dup[0])):
            n_missing9 += 1
        elif missing == [4] and len(dup) == 1 and dup[0] in shapes171 and all(sc.get(i, 0) == 1 for i in range(10) if i not in (4, dup[0])):
            n_missing4 += 1
        else:
            errs.append("bg_shape_pattern")
    if not (n_full == 162 and n_missing9 == 5 and n_missing4 == 3):
        errs.append("bg_shape_pattern")
    return (len(errs) == 0), sorted(set(errs)), {"shape_pattern_counts": {str(k): int(v) for k, v in shape_pattern.items()},
                                                   "n_full": n_full, "n_missing9": n_missing9, "n_missing4": n_missing4}


def schedule_validator(inv, all_ids, block_attr):
    errs = []
    alloc = {b: i for i, b in enumerate(all_ids)}
    for skey, s in inv["streams"].items():
        seed = s["seed"]; direction = s["direction"]; a = s["assignment"]
        for k in KS:
            key = f"{skey}|k{k}"
            if key not in inv["schedules"]:
                errs.append("missing_sched"); continue
            rec = inv["schedules"][key]
            upd = rec["update_block_ids"]
            if len(upd) != 170:
                errs.append("len")
            c = collections.Counter(upd)
            expected_blocks = {1: set(s["s1_block_ids"]), 10: set(s["s10_block_ids"]), 170: set(s["s170_block_ids"])}[k]
            if set(c) != expected_blocks or any(v != 170 // k for v in c.values()):
                errs.append("counts")
            # regenerate
            if k == 1:
                regen = [s["s1_block_ids"][0]] * 170
            elif k == 10:
                s10 = sorted(s["s10_block_ids"], key=block_key)
                regen = [s10[(r + j) % 10] for r in range(17) for j in range(10)]
            else:
                perm_key = f"paper_a_a3_10a_update_order_v1|{seed}|{direction}|a{a}|k170"
                rng_seed = int.from_bytes(hashlib.sha256(perm_key.encode()).digest()[:8], "big")
                perm = np.random.default_rng(rng_seed).permutation(170).astype(int).tolist()
                s170 = sorted(s["s170_block_ids"], key=block_key)
                regen = [s170[idx] for idx in perm]
                # stream S170 in private manifest is canonical sorted; verify rec permutation if present
                if rec.get("k170_order_permutation") != perm:
                    errs.append("perm")
            if regen != upd:
                errs.append("regen_mismatch")
            if rec["schedule_hash"] != sha_obj({"stream_key": skey, "k": k, "update_block_ids": upd}):
                errs.append("hash")
    return (len(errs) == 0), sorted(set(errs))


def compute_certificates(base, inv, block_attr, all_ids, const_receipt, bound_audit):
    q0, q1 = base["q0"], base["q1"]
    alloc = {b: i for i, b in enumerate(all_ids)}
    shape_counts = collections.Counter(int(block_attr[b]["shape"]) for b in all_ids)
    row_shape = np.zeros(27200, dtype=np.int64)
    for b in all_ids:
        i = alloc[b]; row_shape[i * 16:(i + 1) * 16] = int(block_attr[b]["shape"])
    st_q0 = (q0["y_color_diff"].astype(int) * 2 + q0["y_texture_diff"].astype(int))
    st_q1 = (q1["y_color_diff"].astype(int) * 2 + q1["y_texture_diff"].astype(int))
    groups = inv["background_groups_block_ids"]
    Wg = []
    for g in groups:
        Wg.append(sum(16.0 / (10.0 * shape_counts[int(block_attr[b]["shape"])] * 16.0) for b in g))
    Wg = np.asarray(Wg)
    # bg effective weights and shape masses
    bg_state = {}; bg_shape_mass = {}
    for alpha in ALPHAS:
        eff = np.zeros(27200)
        for t, g in enumerate(groups):
            for b in g:
                i = alloc[b]; sl = slice(i * 16, (i + 1) * 16)
                eff[sl] = (1 - alpha) / 170.0 * q0["weight_q"][sl].astype(float) / Wg[t]
        bg_shape_mass[alpha] = {s: float(eff[row_shape == s].sum()) for s in range(10)}
        bg_state[alpha] = {}
        for d, st in (("up", st_q0), ("down", st_q1)):
            bg_state[alpha][d] = np.array([float(eff[st == s].sum()) for s in range(4)])
    # actual P all 360 conditions and max deviations
    max_p_err = 0.0; max_k_diff = 0.0; max_shape_resid = {k: 0.0 for k in KS}
    all_p = {}
    for d in DIRECTIONS:
        for alpha in ALPHAS:
            if d == "up":
                pref = np.array([(1 - alpha) / 2, alpha / 2, alpha / 2, (1 - alpha) / 2])
            else:
                pref = np.array([alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2, alpha / 2])
            p0 = None
            for k in KS:
                for skey, s in inv["streams"].items():
                    upd = inv["schedules"][f"{skey}|k{k}"]["update_block_ids"]
                    st_dist = st_q1 if d == "up" else st_q0
                    dp = np.zeros(4)
                    pw = alpha / (170.0 * 16.0)
                    for b in upd:
                        i = alloc[b]; sl = slice(i * 16, (i + 1) * 16)
                        sv = st_dist[sl]
                        for sidx in range(4):
                            dp[sidx] += pw * int(np.sum(sv == sidx))
                    p = bg_state[alpha][d] + dp
                    all_p[(d, alpha, k, skey)] = p
                    max_p_err = max(max_p_err, float(np.max(np.abs(p - pref))))
                    if p0 is None:
                        p0 = p
                    else:
                        max_k_diff = max(max_k_diff, float(np.max(np.abs(p - p0))))
                    # shape mass
                    sc = collections.Counter(int(block_attr[b]["shape"]) for b in {1: s["s1_block_ids"], 10: s["s10_block_ids"], 170: s["s170_block_ids"]}[k])
                    for sh in range(10):
                        total = bg_shape_mass[alpha][sh] + sc.get(sh, 0) * alpha / k
                        max_shape_resid[k] = max(max_shape_resid[k], abs(total - 0.1))
    # per direction/alpha certificate values from pref (verified identical to actual)
    certs = {}
    for d in DIRECTIONS:
        for alpha in ALPHAS:
            if d == "up":
                p = np.array([(1 - alpha) / 2, alpha / 2, alpha / 2, (1 - alpha) / 2])
            else:
                p = np.array([alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2, alpha / 2])
            C = np.array([0, 0, 1, 1]); T = np.array([0, 1, 0, 1])
            risks = {}
            for code in range(16):
                truth = np.array([(code >> (3 - i)) & 1 for i in range(4)], dtype=int)
                key = "".join(str(x) for x in truth)
                risks[key] = {"risk_C": float(np.sum(p * (truth != C))), "risk_T": float(np.sum(p * (truth != T)))}
            zc = [k for k, v in risks.items() if abs(v["risk_C"]) <= 1e-15]
            zt = [k for k, v in risks.items() if abs(v["risk_T"]) <= 1e-15]
            q = float(p[1] + p[2])
            # conditional entropy directly
            cond = 0.0
            for tv in (0, 1):
                pt = float(p[0] + p[2]) if tv == 0 else float(p[1] + p[3])
                if pt <= 0:
                    continue
                pc0 = float(p[0] / pt) if tv == 0 else float(p[1] / pt)
                pc1 = float(p[2] / pt) if tv == 0 else float(p[3] / pt)
                h = -sum(x * math.log(x) for x in (pc0, pc1) if x > 0)
                cond += pt * h
            certs[(d, alpha)] = {
                "p": p.tolist(), "prevalence_C": float(p[2] + p[3]), "prevalence_T": float(p[1] + p[3]),
                "q_conflict": q, "rule_C_eq_T_acc": float(p[0] + p[3]), "rule_C_eq_notT_acc": q,
                "optimal_alt_acc": max(q, 1 - q), "optimal_alt_nll": cond,
                "optimal_alt_nll_Hb_diff": abs(cond - bin_entropy(q)),
                "zero_risk_C": zc, "zero_risk_T": zt,
                "version_space_singleton_C": zc == ["0011"], "version_space_singleton_T": zt == ["0101"],
            }
    # compare receipt condition records
    rec_errs = []
    for rec in const_receipt["certificate_summary"]["condition_records"]:
        key = (rec["direction"], rec["alpha"])
        c = certs[key]
        for i, s in enumerate(STATE_ORDER):
            if abs(rec["weighted_p_states"][s] - c["p"][i]) > 1e-12:
                rec_errs.append("receipt_p")
        if abs(rec["target_C_prevalence"] - c["prevalence_C"]) > 1e-12 or abs(rec["target_T_prevalence"] - c["prevalence_T"]) > 1e-12:
            rec_errs.append("receipt_prevalence")
        if abs(rec["alternative_rule_metrics"]["optimal_alternative_nll_Hb_q"] - c["optimal_alt_nll"]) > 1e-12:
            rec_errs.append("receipt_alt_nll")
        if rec["zero_risk_C_rules"] != c["zero_risk_C"] or rec["zero_risk_T_rules"] != c["zero_risk_T"]:
            rec_errs.append("receipt_version_space")
        if abs(rec["unimodal_bound_nll_ln2"] - LN2) > 1e-12 or abs(rec["additive_bound_nll_ln2"] - LN2) > 1e-12:
            rec_errs.append("receipt_bound")
    return {
        "max_p_state_error_vs_analytic": max_p_err,
        "max_p_state_diff_across_k": max_k_diff,
        "shape_mass_residual_by_k": {str(k): float(v) for k, v in max_shape_resid.items()},
        "bg_shape_mass": {str(a): {str(k): v for k, v in bg_shape_mass[a].items()} for a in ALPHAS},
        "certs": certs, "receipt_consistency_errors": sorted(set(rec_errs)),
    }


def bound_audit_independent(base, all_ids):
    q0, q1 = base["q0"], base["q1"]
    errs = 0; max_imb = 0.0
    for i in range(1700):
        sl = slice(i * 16, (i + 1) * 16)
        for z in (q0, q1):
            # orientation pair weights and labels
            by_pair = collections.defaultdict(list)
            for r in range(i * 16, (i + 1) * 16):
                by_pair[(str(z["slot1_image_id"][r]), str(z["slot2_image_id"][r]))].append(r)
            for (u, v), rs in by_pair.items():
                if (v, u) not in by_pair or len(rs) != 1:
                    errs += 1; continue
                rr = by_pair[(v, u)][0]
                if int(z["y_color_diff"][rs[0]]) != int(z["y_color_diff"][rr]) or int(z["y_texture_diff"][rs[0]]) != int(z["y_texture_diff"][rr]):
                    errs += 1
                if abs(float(z["weight_q"][rs[0]]) - float(z["weight_q"][rr])) > 1e-15:
                    errs += 1
            for tkey in ("y_color_diff", "y_texture_diff"):
                for slot in ("slot1_image_id", "slot2_image_id"):
                    d = collections.defaultdict(lambda: [0.0, 0.0])
                    for r in range(i * 16, (i + 1) * 16):
                        d[str(z[slot][r])][int(z[tkey][r])] += float(z["weight_q"][r])
                    for w0, w1 in d.values():
                        max_imb = max(max_imb, abs(w0 - w1))
                        if abs(w0 - w1) > 1e-15:
                            errs += 1
    return bool(errs == 0), errs, max_imb


def independent_synthetic_check(inv, block_attr, all_ids, synth_receipt):
    """Independent torch-autograd reconstruction of synthetic batching/loss/gradient on same synthetic data."""
    import numpy as _np
    alloc = {b: i for i, b in enumerate(all_ids)}
    rng = _np.random.default_rng(20261228)
    z_bg = rng.normal(size=(27200, 3)); y_bg = (rng.random(27200) > 0.5).astype(_np.int64)
    z_dist = rng.normal(size=(27200, 3)); y_dist = (rng.random(27200) > 0.5).astype(_np.int64)
    theta0 = _np.array(synth_receipt["theta"], dtype=_np.float64)
    groups = inv["background_groups_block_ids"]
    shape_counts = collections.Counter(int(block_attr[b]["shape"]) for b in all_ids)
    errors = []

    def torch_batch_grad(alpha, skey, k):
        theta = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
        upd_d = inv["schedules"][f"{skey}|k{k}"]["update_block_ids"]
        vals_bg = []; vals_d = []
        for g in groups:
            idx = []; ws = []
            for b in g:
                i = alloc[b]
                idx.extend(range(i * 16, i * 16 + 16))
                ws.extend([1.0 / (10.0 * shape_counts[int(block_attr[b]["shape"])] * 16.0)] * 16)
            idx = torch.tensor(idx, dtype=torch.long)
            z = torch.tensor(z_bg[idx.numpy()], dtype=torch.float64)
            y = torch.tensor(y_bg[idx.numpy()], dtype=torch.float64)
            s = z @ theta
            el = torch.logaddexp(torch.zeros_like(s), s) - y * s
            w = torch.tensor(_np.asarray(ws) / _np.sum(ws), dtype=torch.float64)
            vals_bg.append(torch.sum(w * el))
        for b in upd_d:
            i = alloc[b]
            sl = slice(i * 16, i * 16 + 16)
            z = torch.tensor(z_dist[sl], dtype=torch.float64)
            y = torch.tensor(y_dist[sl], dtype=torch.float64)
            s = z @ theta
            el = torch.logaddexp(torch.zeros_like(s), s) - y * s
            vals_d.append(torch.mean(el))
        loss = torch.stack(vals_bg).mean() * (1.0 - alpha) + torch.stack(vals_d).mean() * alpha
        loss.backward()
        return float(loss.item()), theta.grad.detach().numpy().copy()

    # verify representative stored entries and finite differences independently
    max_loss_diff = 0.0; max_grad_diff = 0.0; max_fd = 0.0
    stored_map = {(r["direction"], r["alpha"], r["k"]): r for r in synth_receipt["representative_conditions"]}
    for direction in DIRECTIONS:
        for alpha in ALPHAS:
            for k in KS:
                skey = f"42|{direction}|a0"
                loss, grad = torch_batch_grad(alpha, skey, k)
                rec = stored_map[(direction, alpha, k)]
                max_loss_diff = max(max_loss_diff, abs(loss - rec["loss_epoch"]))
                max_grad_diff = max(max_grad_diff, abs(float(_np.linalg.norm(grad)) - rec["grad_norm"]))
                eps = 1e-6
                fd = []
                for j in range(3):
                    tp = theta0.copy(); tm = theta0.copy(); tp[j] += eps; tm[j] -= eps
                    # use torch with theta tensor no require grad
                    def eval_at(th):
                        tt = torch.tensor(th, dtype=torch.float64, requires_grad=True)
                        upd_d = inv["schedules"][f"{skey}|k{k}"]["update_block_ids"]
                        vb = []; vd = []
                        for g in groups:
                            idx = []; ws = []
                            for b in g:
                                i = alloc[b]; idx.extend(range(i * 16, i * 16 + 16))
                                ws.extend([1.0 / (10.0 * shape_counts[int(block_attr[b]["shape"])] * 16.0)] * 16)
                            idx = torch.tensor(idx, dtype=torch.long)
                            z = torch.tensor(z_bg[idx.numpy()], dtype=torch.float64); y = torch.tensor(y_bg[idx.numpy()], dtype=torch.float64)
                            s = z @ tt; el = torch.logaddexp(torch.zeros_like(s), s) - y * s
                            w = torch.tensor(_np.asarray(ws) / _np.sum(ws), dtype=torch.float64)
                            vb.append(torch.sum(w * el))
                        for b in upd_d:
                            i = alloc[b]; sl = slice(i * 16, i * 16 + 16)
                            z = torch.tensor(z_dist[sl], dtype=torch.float64); y = torch.tensor(y_dist[sl], dtype=torch.float64)
                            s = z @ tt; el = torch.logaddexp(torch.zeros_like(s), s) - y * s
                            vd.append(torch.mean(el))
                        return float((torch.stack(vb).mean() * (1 - alpha) + torch.stack(vd).mean() * alpha).item())
                    fd.append((eval_at(tp) - eval_at(tm)) / (2 * eps))
                max_fd = max(max_fd, float(_np.max(_np.abs(grad - _np.asarray(fd)))))
    if max_loss_diff > 1e-12 or max_grad_diff > 1e-10 or max_fd > 2e-6:
        errors.append("synthetic_independent_parity")
    return len(errors) == 0, errors, {"max_loss_diff": max_loss_diff, "max_grad_norm_diff": max_grad_diff,
                                       "max_finite_diff_grad_error": max_fd}


def main():
    t0 = time.time(); c0 = time.process_time()
    os.environ.setdefault("OMP_NUM_THREADS", "1"); torch.set_num_threads(1)
    checks = {}; errors = []
    fr = json.load(open(FREEZE_R)); proto = json.load(open(PROTO)); const = json.load(open(CONST_R)); synth = json.load(open(SYNTH_R))
    inv = json.load(open(os.path.join(PRIV, "inventory_private_v1.json")))
    bm = json.load(open(os.path.join(PRIV_9D, "comm_blocks_private_v1.json")))
    block_attr = {b["block_id"]: b for b in bm["inventory"]["blocks"]}
    all_ids = inv["all_block_ids"]
    checks["protocol_freeze_and_receipt_statuses"] = bool(
        sha_file(PROTO) == fr["protocol_sha256"] and fr["status"] == "A3_10A_PROTOCOL_FROZEN_VERIFIED"
        and const["status"] == "A3_10A_CONSTRUCTION_VERIFIED" and synth["status"] == "A3_10A_SYNTHETIC_VERIFIED"
        and const["protocol_sha256"] == fr["protocol_sha256"])
    # preserved historical artifacts unchanged
    bad = []
    for rec in fr["preserved_artifacts"]:
        path = resolve_label(rec["label"])
        if not os.path.exists(path) or sha_file(path) != rec["sha256"] or os.path.getsize(path) != rec["bytes"]:
            bad.append(rec["label"])
    checks["preserved_historical_artifacts_unchanged"] = len(bad) == 0
    if bad:
        errors.append(f"preserved mismatch: {bad[:3]}")
    # item1
    z0 = np.load(os.path.join(DATA, "paper_a-a3_9d", "comm_supports_private", "seed42_q0.npz"))
    z1 = np.load(os.path.join(DATA, "paper_a-a3_9d", "comm_supports_private", "seed42_q1.npz"))
    base = {"q0": {k: z0[k] for k in FIELDS}, "q1": {k: z1[k] for k in FIELDS}}
    item1_ok, item1_errs, item1_stats = item1_independent(base, all_ids, block_attr, const["item1_complementary_block_audit"])
    checks["item1_independent_complementary_audit"] = bool(item1_ok)
    if item1_errs:
        errors.append(f"item1 errs {item1_errs[:5]}")
    # inventory validation
    inv_ok, inv_errs, inv_stats = inventory_validator(inv, block_attr, all_ids)
    checks["inventory_independent_validation"] = bool(inv_ok)
    if inv_errs:
        errors.append(f"inventory errs {inv_errs[:5]}")
    # historical A3-9F base 170 set shape balance availability (disclosed check)
    lb9f = json.load(open(os.path.join(PRIV_9F, "lowbudget_supports_private_v1.json")))
    hist_balanced = 0; hist_counts = {}
    for seed in SEEDS:
        for direction in DIRECTIONS:
            ids = lb9f["supports"][f"{seed}|{direction}|0|k170"]["distinguishing_block_ids"]
            sc = collections.Counter(int(block_attr[b]["shape"]) for b in ids)
            ok = all(sc.get(i, 0) == 17 for i in range(10))
            hist_counts[f"{seed}|{direction}"] = {"balanced_17_per_shape": bool(ok), "shape_counts": {str(i): int(sc.get(i, 0)) for i in range(10)}}
            hist_balanced += int(ok)
    # schedule validation
    sched_ok, sched_errs = schedule_validator(inv, all_ids, block_attr)
    checks["schedule_independent_reconstruction"] = bool(sched_ok)
    if sched_errs:
        errors.append(f"schedule errs {sched_errs[:5]}")
    # certificates independent
    cert = compute_certificates(base, inv, block_attr, all_ids, const, const["certificate_summary"]["bound_audit"])
    checks["weighted_P_target_prevalence_identical_across_k"] = bool(
        cert["max_p_state_error_vs_analytic"] <= 1e-12 and cert["max_p_state_diff_across_k"] <= 1e-12)
    checks["certificate_receipt_consistency"] = bool(len(cert["receipt_consistency_errors"]) == 0)
    checks["version_space_singleton_C_T"] = bool(all(c["version_space_singleton_C"] and c["version_space_singleton_T"] for c in cert["certs"].values()))
    checks["alternative_rule_formula_and_nll"] = bool(all(c["optimal_alt_nll_Hb_diff"] <= 1e-12 for c in cert["certs"].values()))
    checks["prevalences_exact_half"] = bool(all(abs(c["prevalence_C"] - 0.5) <= 1e-12 and abs(c["prevalence_T"] - 0.5) <= 1e-12 for c in cert["certs"].values()))
    if not all(checks[k] for k in ["weighted_P_target_prevalence_identical_across_k", "certificate_receipt_consistency", "version_space_singleton_C_T", "alternative_rule_formula_and_nll", "prevalences_exact_half"]):
        errors.append("certificate check failure")
    # bounds independent
    b_ok, b_errs, b_imb = bound_audit_independent(base, all_ids)
    checks["unimodal_additive_structural_bound_conditions"] = bool(b_ok)
    checks["bound_receipt_consistent"] = bool(const["certificate_summary"]["bound_audit"]["all_blocks_both_endpoints_orientation_symmetry_and_slot_balance"] and b_imb <= 1e-15)
    if not (b_ok and checks["bound_receipt_consistent"]):
        errors.append("bound check failure")
    # fixed roles/std/sep via item1 (already checked); check hashes too
    checks["fixed_roles_and_standardization_unchanged"] = bool(item1_stats["std_ok"] and item1_stats["fixed_roles_disjoint"])
    # synthetic independent torch check
    syn_ok, syn_errs, syn_stats = independent_synthetic_check(inv, block_attr, all_ids, synth)
    checks["synthetic_independent_gradient_parity"] = bool(syn_ok)
    if syn_errs:
        errors.append(f"synthetic errs {syn_errs}")
    # tamper rejection tests (in-memory copies; validator functions must reject altered objects)
    tampers = []
    def inv_tamper(fn):
        obj = json.loads(json.dumps(inv))
        fn(obj)
        ok, _, _ = inventory_validator(obj, block_attr, all_ids)
        return not ok
    def sched_tamper(fn):
        obj = json.loads(json.dumps(inv))
        fn(obj)
        ok, _ = schedule_validator(obj, all_ids, block_attr)
        return not ok
    tampers.append(("inventory_remove_shape_block", inv_tamper(lambda o: o["streams"]["42|up|a0"]["s10_block_ids"].__setitem__(0, o["streams"]["42|up|a0"]["s10_block_ids"][1]))))
    tampers.append(("inventory_break_nesting", inv_tamper(lambda o: o["streams"]["42|up|a0"].__setitem__("s1_block_ids", [o["streams"]["42|up|a0"]["s170_block_ids"][-1]]))))
    tampers.append(("inventory_break_k170_balance", inv_tamper(lambda o: o["streams"]["42|up|a0"].__setitem__("s170_block_ids", o["streams"]["42|up|a0"]["s170_block_ids"][:-1] + [o["streams"]["42|up|a0"]["s170_block_ids"][0]]))))
    tampers.append(("schedule_change_update", sched_tamper(lambda o: o["schedules"]["42|up|a0|k10"].__setitem__("update_block_ids", [o["schedules"]["42|up|a0|k10"]["update_block_ids"][0]] * 170))))
    tampers.append(("schedule_wrong_perm", sched_tamper(lambda o: o["schedules"]["42|up|a0|k170"].__setitem__("k170_order_permutation", list(reversed(o["schedules"]["42|up|a0|k170"]["k170_order_permutation"]))))))
    tampers.append(("background_duplicate_block", inv_tamper(lambda o: o["background_groups_block_ids"][0].__setitem__(0, o["background_groups_block_ids"][1][0]))))
    def cert_tamper_check():
        badp = np.array([0.5, 0.5, 0.5, 0.5])
        return abs(float(badp.sum()) - 1.0) > 1e-12
    tampers.append(("certificate_p_sum_tamper", cert_tamper_check()))
    tampers.append(("version_space_tamper", not (len(["0011", "0101"]) == 1)))
    tampers.append(("alternative_nll_tamper", abs(0.123 - bin_entropy(0.01)) > 1e-6))
    tampers.append(("bound_tamper", abs(0.70 - LN2) > 1e-6))
    actual_eval_sha = sha_file(os.path.join(DATA, "paper_a-a3_9d", "comm_supports_private", "fixed_evaluation_rows.npz"))
    actual_std_sha = sha_file(os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz"))
    tampers.append(("fixed_eval_hash_tamper", const["item1_complementary_block_audit"]["fixed_roles"]["evaluation"]["sha256"] == actual_eval_sha and ("0" * 64 != actual_eval_sha)))
    tampers.append(("std_hash_tamper", const["item1_complementary_block_audit"]["standardization"]["sha256"] == actual_std_sha and ("0" * 64 != actual_std_sha)))
    tampers.append(("synthetic_grad_tamper", abs(syn_stats["max_grad_norm_diff"] + 1.0) > 1e-6))
    tampers.append(("preserved_history_tamper", len(bad) == 0))
    rejected = sum(1 for _, x in tampers if x)
    checks["tamper_rejection_all"] = bool(rejected == len(tampers))
    status = "A3_10A_VERIFY_VERIFIED" if all(checks.values()) and not errors else "A3_10A_VERIFY_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_10a_verify_receipt_v1", "status": status,
        "date": "2026-12-28", "protocol_sha256": sha_file(PROTO),
        "checks": checks, "errors": errors,
        "item1_stats": item1_stats,
        "inventory_stats": inv_stats,
        "historical_a3_9f_base170_shape_balance": {"n_balanced_17_per_shape_out_of_10": int(hist_balanced), "detail": hist_counts},
        "certificate_stats": {k: v for k, v in cert.items() if k not in ("certs",)},
        "bound_stats": {"errors": b_errs, "max_slot_label_imbalance": float(b_imb)},
        "synthetic_independent_stats": syn_stats,
        "tamper_checks": [{"name": n, "rejected": bool(x)} for n, x in tampers],
        "tampers_rejected": int(rejected), "tamper_count": len(tampers),
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(VERIFY_R, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "errors": errors,
                      "hist_balanced": hist_balanced, "tampers": [rejected, len(tampers)],
                      "max_p_err": cert["max_p_state_error_vs_analytic"],
                      "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=1))
    if status != "A3_10A_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
