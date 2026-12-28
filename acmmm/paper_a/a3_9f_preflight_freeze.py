"""A3-9F preflight/freeze: construct low-budget nested distinguishing supports, verify certificates, freeze before training."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_9f")
SUP_DIR_9D = os.path.join(PRIV_9D, "comm_supports_private")
PROTO = os.path.join(P, "A3_9F_FROZEN_PROTOCOL.json")
RECEIPT = os.path.join(R, "A3_9F_FREEZE_RECEIPT.json")
REPORT = os.path.join(P, "A3_9F_PREFLIGHT_REPORT.md")
CSV_OUT = os.path.join(P, "A3_9F_CONSTRUCTION_TABLE.csv")
STARTING_HEAD = "7e9a8d31595041dccfe375c65beafa0bc764a3d5"
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID_A39E = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
K_GRID = [0, 1, 2, 5, 10, 20, 50, 100, 170]
K_AUC = [1, 2, 5, 10, 20, 50, 100, 170]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
TARGETS = ["color_diff", "texture_diff"]
STATE_ORDER = ["00", "01", "10", "11"]
LN2 = math.log(2.0)
PIN_COMM = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
SUPPORT_FIELDS = ["block_id", "state", "orientation", "slot1_image_id", "slot2_image_id",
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


def rec_hash(path, label):
    return {"label": label, "bytes": os.path.getsize(path), "sha256": sha_file(path)}


def support_hash(arrays):
    h = hashlib.sha256()
    for k in SUPPORT_FIELDS:
        a = arrays[k]
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def load_base(seed=42):
    q0 = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q0.npz"))
    q1 = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q1.npz"))
    fields = list(q0.keys())
    fields = [f for f in fields if f in set(q1.keys())]
    d0 = {k: q0[k] for k in fields}
    d1 = {k: q1[k] for k in fields}
    # block order consistency
    bids0 = d0["block_id"].reshape(1700, 16)[:, 0]
    bids1 = d1["block_id"].reshape(1700, 16)[:, 0]
    assert np.array_equal(bids0, bids1)
    return d0, d1, [str(x) for x in bids0.tolist()]


def make_support(d0, d1, conflict_flags):
    cf = np.asarray(conflict_flags, dtype=bool)
    out = {}
    for k in SUPPORT_FIELDS:
        a0 = d0[k].reshape(1700, 16); a1 = d1[k].reshape(1700, 16)
        out[k] = np.where(cf[:, None], a1, a0).reshape(-1)
    return out


def block_struct_ok(d0, d1):
    # verify base q0/q1 selected blocks have valid pair structure and K22-like graph
    ok = True
    for base, allowed in [(d0, ("00", "11")), (d1, ("01", "10"))]:
        st = base["state"].reshape(1700, 16)
        ok = ok and all(np.all((st == s).sum(1) == 8) for s in allowed)
        # sample/all graph check K22 is invariant by cell layout; verify image-slot counts per block
        s1 = base["slot1_image_id"].reshape(1700, 16); s2 = base["slot2_image_id"].reshape(1700, 16)
        for b in range(1700):
            imgs = set(s1[b].tolist()) | set(s2[b].tolist())
            if len(imgs) != 8:
                ok = False; break
            for node in imgs:
                if int(np.sum(s1[b] == node)) != 2 or int(np.sum(s2[b] == node)) != 2:
                    ok = False; break
        if not ok:
            break
    return bool(ok)


def structural_support_checks(arr, chosen_set, direction, all_ids):
    n = len(arr["y_color_diff"])
    out = {"N": int(n), "n_blocks": int(len(set(arr["block_id"].tolist())))}
    yC = arr["y_color_diff"].astype(np.int64); yT = arr["y_texture_diff"].astype(np.int64); w = arr["weight_q"].astype(np.float64)
    out["state_counts"] = {s: int(np.sum(arr["state"] == s)) for s in STATE_ORDER}
    out["unweighted_q"] = float(np.mean(yC != yT)); out["weighted_q"] = float(np.sum(w * (yC != yT)) / w.sum())
    out["weights_sum"] = float(w.sum())
    out["shape_weight_sums"] = {str(sh): float(w[arr["shape"].astype(int) == sh].sum()) for sh in range(10)}
    out["target_C1"] = float(yC.mean()); out["target_T1"] = float(yT.mean())
    # block ids order canonical and block types/boolean identification
    bids = arr["block_id"]; st = arr["state"]
    blocks = bids.reshape(1700, 16); states = st.reshape(1700, 16)
    canon = all(str(blocks[i, 0]) == all_ids[i] and len(set(blocks[i].tolist())) == 1 for i in range(1700))
    out["inventory_block_order_canonical"] = bool(canon)
    state_counts = np.stack([(states == s).sum(1) for s in STATE_ORDER], axis=1)
    block_type_ok = bool(np.all((state_counts == np.array([8, 0, 0, 8])) | (state_counts == np.array([0, 8, 8, 0]))))
    conflict_blocks = {str(blocks[i, 0]) for i in range(1700) if (states[i] == "01").sum() == 8}
    agreement_blocks = {str(blocks[i, 0]) for i in range(1700) if (states[i] == "00").sum() == 8}
    recovered_dist = conflict_blocks if direction == "up" else agreement_blocks
    bool_ident = bool(block_type_ok and recovered_dist == set(chosen_set))
    out["block_state_pair_valid"] = block_type_ok
    out["boolean_identification_exact"] = bool_ident
    out["recovered_distinguishing_block_count"] = len(recovered_dist)
    # slot/state/orientation checks
    orient = arr["orientation"].reshape(1700, 16).astype(int)
    orient_ok = bool(np.all((orient == 0).sum(1) == 8) and np.all((orient == 1).sum(1) == 8))
    combo = np.stack([((states == s) & (orient == o)).sum(1) for s in STATE_ORDER for o in (0, 1)], axis=1)
    combo_ok = bool(np.all(np.isin(combo, [0, 4])) and np.all(combo.sum(1) == 16))
    # image structure vectorized
    all_imgs = sorted(set(arr["slot1_image_id"].tolist()) | set(arr["slot2_image_id"].tolist()))
    img_map = {h: i for i, h in enumerate(all_imgs)}
    id1 = np.asarray([img_map[str(x)] for x in arr["slot1_image_id"].tolist()], dtype=np.int64).reshape(1700, 16)
    id2 = np.asarray([img_map[str(x)] for x in arr["slot2_image_id"].tolist()], dtype=np.int64).reshape(1700, 16)
    o1 = np.argsort(id1, axis=1); o2 = np.argsort(id2, axis=1)
    s1 = np.take_along_axis(id1, o1, axis=1); s2 = np.take_along_axis(id2, o2, axis=1)
    uniq1 = 1 + np.sum(np.diff(s1, axis=1) != 0, axis=1); uniq2 = 1 + np.sum(np.diff(s2, axis=1) != 0, axis=1)
    img_ok = bool(np.all(uniq1 == 8) and np.all(uniq2 == 8) and np.all(s1[:, 0::2] == s1[:, 1::2]) and np.all(s2[:, 0::2] == s2[:, 1::2]) and np.all(s1[:, 0::2] == s2[:, 0::2]))
    yCb = yC.reshape(1700, 16); yTb = yT.reshape(1700, 16)
    unimo = True
    for yb in (yCb, yTb):
        for order in (o1, o2):
            lab = np.take_along_axis(yb, order, axis=1)
            if not np.all(lab[:, 0::2] + lab[:, 1::2] == 1):
                unimo = False
    mult = np.bincount(np.concatenate([id1.ravel(), id2.ravel()]), minlength=len(all_imgs))
    hist_ok = bool(len(all_imgs) == 13600 and np.all(mult == 4))
    slot_color_diff = max(abs(int((arr["slot1_color"] == c).sum()) - int((arr["slot2_color"] == c).sum())) for c in range(10))
    slot_texture_diff = max(abs(int((arr["slot1_texture"] == t).sum()) - int((arr["slot2_texture"] == t).sum())) for t in range(10))
    slot_render_diff = max(abs(int((arr["slot1_render_set"] == r).sum()) - int((arr["slot2_render_set"] == r).sum())) for r in range(2))
    out["orientation_ok"] = orient_ok; out["state_orientation_ok"] = combo_ok
    out["image_slot_structure_ok"] = img_ok; out["unimodal_image_slot_balance_ok"] = bool(unimo)
    out["image_multiplicity_histogram"] = {str(int(k)): int(v) for k, v in zip(*np.unique(mult, return_counts=True))}
    out["slot_color_max_abs_diff"] = int(slot_color_diff); out["slot_texture_max_abs_diff"] = int(slot_texture_diff)
    out["slot_render_set_max_abs_diff"] = int(slot_render_diff)
    out["basic_ok"] = bool(canon and block_type_ok and orient_ok and combo_ok and img_ok and unimo and hist_ok
                           and slot_color_diff == 0 and slot_texture_diff == 0 and slot_render_diff == 0
                           and abs(w.sum() - 1.0) < 1e-12 and all(abs(v - 0.1) < 1e-12 for v in out["shape_weight_sums"].values())
                           and abs(out["target_C1"] - 0.5) < 1e-12 and abs(out["target_T1"] - 0.5) < 1e-12)
    return out


def lookup_audit(y, w, keys, block_idx, use_w):
    y = np.asarray(y, np.int64); keys = np.asarray(keys, np.int64)
    ww = np.asarray(w if use_w else np.ones_like(w), float)
    K = int(keys.max()) + 1; B = int(block_idx.max()) + 1
    c1 = np.bincount(keys, weights=ww * y, minlength=K); c0 = np.bincount(keys, weights=ww * (1 - y), minlength=K)
    p_sup = np.where(c1 + c0 > 0, c1 / (c1 + c0), 0.5)
    def met(p):
        sw = ww.sum(); pc = np.clip(p, 1e-12, 1 - 1e-12)
        nll = float(np.sum(ww * (-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))) / sw)
        pred = (p >= 0.5).astype(int)
        pos = y == 1; neg = y == 0
        tp = float(np.sum(ww[(pred == 1) & pos])); fn = float(np.sum(ww[(pred == 0) & pos]))
        tn = float(np.sum(ww[(pred == 0) & neg])); fp = float(np.sum(ww[(pred == 1) & neg]))
        tpr = tp / (tp + fn) if tp + fn > 0 else 0.0; tnr = tn / (tn + fp) if tn + fp > 0 else 0.0
        return {"nll": nll, "balanced_accuracy": 0.5 * (tpr + tnr), "nll_gain": LN2 - nll}
    ms = met(p_sup[keys])
    bc1 = np.zeros((B, K)); bc0 = np.zeros((B, K))
    np.add.at(bc1, (block_idx, keys), ww * y); np.add.at(bc0, (block_idx, keys), ww * (1 - y))
    c1e = c1[keys] - bc1[block_idx, keys]; c0e = c0[keys] - bc0[block_idx, keys]
    p_l = np.where(c1e + c0e > 0, (c1e + 0.5) / (c1e + c0e + 1.0), 0.5)
    ml = met(p_l)
    flag = bool(abs(ml["balanced_accuracy"] - 0.5) >= 0.05 or ml["nll_gain"] >= 0.02)
    return {"support_metrics": ms, "lobo_metrics": ml, "material_chance_deviation": flag}


def nuisance_checks(arr, source_seed_by_feature):
    yC = arr["y_color_diff"].astype(np.int64); yT = arr["y_texture_diff"].astype(np.int64); w = arr["weight_q"].astype(float)
    shape = arr["shape"].astype(np.int64); orient = arr["orientation"].astype(np.int64)
    exact_max_w = 0.0; exact_max_u = 0.0
    for cue in [shape, orient, shape * 2 + orient]:
        for c in np.unique(cue):
            m = cue == c
            for y in (yC, yT):
                exact_max_w = max(exact_max_w, abs(float(np.sum(w[m] * y[m]) / np.sum(w[m])) - 0.5))
                exact_max_u = max(exact_max_u, abs(float(np.mean(y[m])) - 0.5))
    i1 = arr["slot1_feature_index"].astype(np.int64); i2 = arr["slot2_feature_index"].astype(np.int64)
    seed1 = source_seed_by_feature[i1]; seed2 = source_seed_by_feature[i2]
    pair_keys = [(int(min(a, b)), int(max(a, b))) for a, b in zip(seed1.tolist(), seed2.tolist())]
    upairs = sorted(set(pair_keys)); pmap = {k: i for i, k in enumerate(upairs)}
    pair_code = np.asarray([pmap[k] for k in pair_keys], dtype=np.int64)
    ss_keys = [(int(sh), a, b) for sh, (a, b) in zip(shape.tolist(), pair_keys)]
    uskeys = sorted(set(ss_keys)); smap = {k: i for i, k in enumerate(uskeys)}
    ss_code = np.asarray([smap[k] for k in ss_keys], dtype=np.int64)
    bids = arr["block_id"].reshape(1700, 16)[:, 0]
    bmap = {str(b): i for i, b in enumerate(bids.tolist())}
    block_idx = np.asarray([bmap[str(x)] for x in arr["block_id"].tolist()], dtype=np.int64)
    flags = 0; max_abs_lobo_dev = 0.0; max_lobo_gain = -1e9
    detail = {}
    for cue, codes in [("source_seed_pair", pair_code), ("shape_source_seed_pair", ss_code)]:
        detail[cue] = {}
        for tname, y in [("color_diff", yC), ("texture_diff", yT)]:
            detail[cue][tname] = {}
            for mode, use_w in [("weighted", True), ("unweighted", False)]:
                r = lookup_audit(y, w, codes, block_idx, use_w)
                detail[cue][tname][mode] = r
                flags += int(r["material_chance_deviation"])
                max_abs_lobo_dev = max(max_abs_lobo_dev, abs(r["lobo_metrics"]["balanced_accuracy"] - 0.5))
                max_lobo_gain = max(max_lobo_gain, r["lobo_metrics"]["nll_gain"])
    return {"exact_balance_cues_max_abs_dev_weighted": float(exact_max_w),
            "exact_balance_cues_max_abs_dev_unweighted": float(exact_max_u),
            "lookup_material_flag_count": int(flags),
            "lookup_lobo_balanced_acc_max_abs_dev": float(max_abs_lobo_dev),
            "lookup_lobo_nll_gain_max": float(max_lobo_gain),
            "detail": detail}


def main():
    t0 = time.time(); c0 = time.process_time()
    os.makedirs(PRIV, exist_ok=True)
    if os.path.exists(os.path.join(PRIV, "runs")):
        raise RuntimeError("training runs exist before freeze")
    checks = {}
    # preserved artifacts
    preserved = []
    pub_rel = ["acmmm/paper_a/A3_9F_PREFLIGHT_REPORT.md"]
    files_pub = [
        "acmmm/paper_a/A3_9D_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9D_COMM_CONSTRUCTION_REPORT.md",
        "acmmm/paper_a/receipts/A3_9D_COMM_CONSTRUCTION_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9D_VERIFY_RECEIPT.json",
        "acmmm/paper_a/A3_9E_FROZEN_PROTOCOL.json",
        "acmmm/paper_a/A3_9E_PREFLIGHT_REPORT.md",
        "acmmm/paper_a/A3_9E_SCIENTIFIC_REPORT.md",
        "acmmm/paper_a/receipts/A3_9E_FREEZE_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9E_TRAINING_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9E_ANALYSIS_RECEIPT.json",
        "acmmm/paper_a/receipts/A3_9E_VERIFY_RECEIPT.json",
    ]
    for rel in files_pub:
        preserved.append(rec_hash(os.path.join(WORKTREE, rel), rel))
    priv_files = [
        ("private:paper_a-a3_9d/comm_blocks_private_v1.json", os.path.join(PRIV_9D, "comm_blocks_private_v1.json")),
        ("private:paper_a-a3_9d/comm_assignments_private_v1.json", os.path.join(PRIV_9D, "comm_assignments_private_v1.json")),
        ("private:paper_a-a3_9d/comm_certificates_private_v1.json", os.path.join(PRIV_9D, "comm_certificates_private_v1.json")),
        ("private:paper_a-a3_9e/standardization_fit_selected_train_unique_private_v1.npz", os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz")),
    ]
    for seed in SEEDS:
        for q in ["q0", "q1", "q0p1", "q0p9"]:
            fp = os.path.join(SUP_DIR_9D, f"seed{seed}_{q}.npz")
            priv_files.append((f"private:paper_a-a3_9d/comm_supports_private/seed{seed}_{q}.npz", fp))
    for role in ["selection", "calibration", "evaluation"]:
        fp = os.path.join(SUP_DIR_9D, f"fixed_{role}_rows.npz")
        priv_files.append((f"private:paper_a-a3_9d/comm_supports_private/fixed_{role}_rows.npz", fp))
    for lab, path in priv_files:
        preserved.append(rec_hash(path, lab))
    checks["preserved_artifacts_read"] = True
    # A3-9E statuses and endpoint runs
    an9e = json.load(open(os.path.join(R, "A3_9E_ANALYSIS_RECEIPT.json")))
    tr9e = json.load(open(os.path.join(R, "A3_9E_TRAINING_RECEIPT.json")))
    fr9e = json.load(open(os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")))
    checks["a3_9e_verified_pins"] = bool(an9e["status"] == "A3_9E_ANALYSIS_VERIFIED" and tr9e["status"] == "A3_9E_TRAINING_VERIFIED"
                                         and sha_file(os.path.join(P, "A3_9E_FROZEN_PROTOCOL.json")) == fr9e["protocol_sha256"])
    checks["standardization_reused_hash"] = bool(fr9e["standardization_sha256"] == sha_file(os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz")))
    # verify existing endpoint run metas/hashes present
    endpoint_ok = True
    endpoint_runs = []
    for seed in SEEDS:
        for target in TARGETS:
            for q in [0.0, 0.1, 0.9, 1.0]:
                qtag = f"q{q:g}".replace(".", "p")
                p = os.path.join(PRIV_9E, "runs", "ordinary", "FUSE2", target, qtag, f"seed{seed}")
                mp = os.path.join(p, "meta.json")
                if not os.path.exists(mp):
                    endpoint_ok = False; continue
                m = json.load(open(mp))
                for fn, h in m["file_hashes"].items():
                    if sha_file(os.path.join(p, fn)) != h:
                        endpoint_ok = False
                endpoint_runs.append({"seed": seed, "target": target, "q": q, "path": p, "meta": m})
    checks["existing_endpoint_runs_verified"] = bool(endpoint_ok)
    # base q0/q1 identity across seeds
    base_hashes = {}
    for seed in SEEDS:
        for q in ["q0", "q1"]:
            z = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_{q}.npz"))
            h = sha_obj({k: hashlib.sha256(z[k].tobytes()).hexdigest() for k in SUPPORT_FIELDS})
            base_hashes.setdefault(q, set()).add(h)
    checks["q0_q1_identical_across_seeds"] = bool(all(len(v) == 1 for v in base_hashes.values()))
    d0, d1, all_ids = load_base(42)
    # verify q0/q1 canonical block order equals inventory ids sorted numeric
    blocks_m = json.load(open(os.path.join(PRIV_9D, "comm_blocks_private_v1.json")))
    inv_blocks = blocks_m["inventory"]["blocks"]
    inv_ids_sorted = [b["block_id"] for b in sorted(inv_blocks, key=lambda b: (int(b["block_index"]), int(b["block_instance"])))]
    checks["inventory_1700_sorted_matches_q0_order"] = bool(all_ids == inv_ids_sorted and len(all_ids) == 1700)
    block_attr = {b["block_id"]: b for b in inv_blocks}
    checks["base_block_structure_ok"] = block_struct_ok(d0, d1)
    # A3-9D seed-specific assignments and distinguishing sets
    asg9d = json.load(open(os.path.join(PRIV_9D, "comm_assignments_private_v1.json")))["assignments"]
    selected_ids_set = set(all_ids)
    orderings = {}
    dist_sets = {}
    for seed in SEEDS:
        qs = asg9d[str(seed)]["q_conflicts"]
        conflict_01 = set(qs[1]["conflict_block_ids"])
        conflict_09 = set(qs[5]["conflict_block_ids"])
        agree_09 = selected_ids_set - conflict_09
        assert len(conflict_01) == 170 and len(agree_09) == 170
        dist_sets[(seed, "up")] = sorted(conflict_01, key=lambda x: tuple(int(y) for y in x.split(":")))
        dist_sets[(seed, "down")] = sorted(agree_09, key=lambda x: tuple(int(y) for y in x.split(":")))
        # verify assignments sets match endpoint supports
        z01 = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q0p1.npz"))
        z09 = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q0p9.npz"))
        st01 = z01["state"].reshape(1700, 16); st09 = z09["state"].reshape(1700, 16)
        recconf01 = {all_ids[i] for i in range(1700) if (st01[i] == "01").sum() == 8}
        recagree09 = {all_ids[i] for i in range(1700) if (st09[i] == "00").sum() == 8}
        if recconf01 != conflict_01 or recagree09 != agree_09:
            checks["a3_9d_assignments_match_supports"] = False
        for direction in DIRECTIONS:
            base_list = dist_sets[(seed, direction)]
            for a in ASSIGNMENTS:
                key_str = f"paper_a_a3_9f_order_v1|{seed}|{direction}|{a}"
                rng_seed = int.from_bytes(hashlib.sha256(key_str.encode()).digest()[:8], "big")
                rng = np.random.default_rng(rng_seed)
                perm = rng.permutation(170).astype(int).tolist()
                ordered = [base_list[i] for i in perm]
                ohash = sha_obj({"key": key_str, "rng_seed": rng_seed, "ordered": ordered})
                orderings[f"{seed}|{direction}|{a}"] = {"seed": seed, "direction": direction, "assignment": a,
                                                         "derived_rng_key": key_str, "derived_rng_seed_int": rng_seed,
                                                         "order_permutation": perm, "ordered_distinguishing_block_ids": ordered,
                                                         "ordering_hash": ohash}
    checks.setdefault("a3_9d_assignments_match_supports", True)
    ordering_hashes = [v["ordering_hash"] for v in orderings.values()]
    checks["three_orderings_unique_per_unit"] = bool(len(set(ordering_hashes)) == len(orderings))
    # source seeds lookup
    fz = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    source_seed = fz["source_seed"].astype(np.int64)
    # construct supports, checks dedup by support hash
    supports = {}
    unique_checks = {}
    attr_ranges = []
    control_attrs = {}
    endpoint_parity = []
    for seed in SEEDS:
        for direction in DIRECTIONS:
            for a in ASSIGNMENTS:
                ord_list = orderings[f"{seed}|{direction}|{a}"]["ordered_distinguishing_block_ids"]
                for k in K_GRID:
                    chosen = ord_list[:k]
                    chosen_set = set(chosen)
                    if direction == "up":
                        conflict_set = chosen_set
                    else:
                        conflict_set = selected_ids_set - chosen_set
                    cf_flags = np.asarray([bid in conflict_set for bid in all_ids], dtype=bool)
                    arr = make_support(d0, d1, cf_flags)
                    shash = support_hash(arr)
                    key = f"{seed}|{direction}|{a}|k{k}"
                    # endpoint parity checks
                    if k == 0 or k == 170:
                        if direction == "up" and k == 0:
                            zc = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q0.npz"))
                            eq = all(np.array_equal(arr[f], zc[f]) for f in SUPPORT_FIELDS if f in zc)
                            endpoint_parity.append({"seed": seed, "direction": direction, "k": k, "existing_q": 0.0, "support_exact_equal": eq})
                        elif direction == "up" and k == 170:
                            zc = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q0p1.npz"))
                            eq = all(np.array_equal(arr[f], zc[f]) for f in SUPPORT_FIELDS if f in zc)
                            endpoint_parity.append({"seed": seed, "direction": direction, "k": k, "existing_q": 0.1, "support_exact_equal": eq})
                        elif direction == "down" and k == 0:
                            zc = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q1.npz"))
                            eq = all(np.array_equal(arr[f], zc[f]) for f in SUPPORT_FIELDS if f in zc)
                            endpoint_parity.append({"seed": seed, "direction": direction, "k": k, "existing_q": 1.0, "support_exact_equal": eq})
                        else:
                            zc = np.load(os.path.join(SUP_DIR_9D, f"seed{seed}_q0p9.npz"))
                            eq = all(np.array_equal(arr[f], zc[f]) for f in SUPPORT_FIELDS if f in zc)
                            endpoint_parity.append({"seed": seed, "direction": direction, "k": k, "existing_q": 0.9, "support_exact_equal": eq})
                    if shash not in unique_checks:
                        st = structural_support_checks(arr, chosen, direction, all_ids)
                        nu = nuisance_checks(arr, source_seed)
                        unique_checks[shash] = {"basic": st, "nuisance": nu}
                    st = unique_checks[shash]["basic"]; nu = unique_checks[shash]["nuisance"]
                    # coverage/imbalance on distinguishing blocks
                    dist_blocks = [block_attr[b] for b in chosen]
                    shapes_c = collections.Counter(b["shape"] for b in dist_blocks)
                    colors_c = collections.Counter()
                    textures_c = collections.Counter()
                    for b in dist_blocks:
                        colors_c[b["color1"]] += 1; colors_c[b["color2"]] += 1
                        textures_c[b["texture1"]] += 1; textures_c[b["texture2"]] += 1
                    # complement = all blocks - distinguishing
                    comp_blocks = [block_attr[b] for b in all_ids if b not in chosen_set]
                    cs = collections.Counter(b["shape"] for b in comp_blocks)
                    cc = collections.Counter(); ct = collections.Counter()
                    for b in comp_blocks:
                        cc[b["color1"]] += 1; cc[b["color2"]] += 1; ct[b["texture1"]] += 1; ct[b["texture2"]] += 1
                    def tv(cnt1, cnt2, norm1, norm2):
                        keys = set(cnt1) | set(cnt2)
                        return 0.5 * sum(abs(cnt1.get(k, 0) / norm1 - cnt2.get(k, 0) / norm2) for k in keys)
                    if k == 0:
                        imb = {"shape_tv": None, "color_tv": None, "texture_tv": None}
                    else:
                        imb = {"shape_tv": tv(shapes_c, cs, k, 1700 - k),
                               "color_tv": tv(colors_c, cc, 2 * k, 2 * (1700 - k)),
                               "texture_tv": tv(textures_c, ct, 2 * k, 2 * (1700 - k))}
                    supports[key] = {"seed": seed, "direction": direction, "assignment": a, "k": k, "q_nominal": k / 1700.0 if direction == "up" else 1.0 - k / 1700.0,
                                     "support_hash": shash, "support_checks_key": shash,
                                     "distinguishing_block_ids": chosen,
                                     "unweighted_q": st["unweighted_q"], "weighted_q": st["weighted_q"],
                                     "weighted_gap": st["weighted_q"] - (k / 1700.0 if direction == "up" else 1.0 - k / 1700.0),
                                     "weighted_conflict_flag": bool(abs(st["weighted_q"] - (k / 1700.0 if direction == "up" else 1.0 - k / 1700.0)) > 1e-12),
                                     "coverage": {"shape_coverage_count": len(shapes_c), "color_coverage_count": len(colors_c),
                                                  "texture_coverage_count": len(textures_c),
                                                  "shape_counts_distinguishing": {str(x): int(shapes_c[x]) for x in range(10) if shapes_c[x]}},
                                     "imbalance": imb,
                                     "boolean_identification_exact": st["boolean_identification_exact"],
                                     "additive_bounds_unchanged": bool(st["basic_ok"] and st["unimodal_image_slot_balance_ok"] and checks["base_block_structure_ok"]),
                                     "inventory_slot_balance_ok": bool(st["basic_ok"]),
                                     "nuisance_basic_ok": bool(st["basic_ok"] and nu["exact_balance_cues_max_abs_dev_weighted"] <= 1e-12
                                                               and nu["exact_balance_cues_max_abs_dev_unweighted"] <= 1e-12),
                                     "nuisance_lookup_flag_count": nu["lookup_material_flag_count"],
                                     "endpoint_reuse": (k in (0, 170)),
                                     }
    # aggregate checks
    endpoint_mismatch = [x for x in endpoint_parity if not x["support_exact_equal"]]
    checks["endpoint_support_parity_exact"] = len(endpoint_mismatch) == 0 and len(endpoint_parity) == 5 * 2 * 3 * 2
    checks["all_supports_boolean_identification_k_ge1"] = all(v["boolean_identification_exact"] for v in supports.values())
    checks["all_supports_additive_bounds_unchanged"] = all(v["additive_bounds_unchanged"] for v in supports.values())
    checks["all_supports_inventory_slot_balance_ok"] = all(v["inventory_slot_balance_ok"] for v in supports.values())
    checks["all_supports_nuisance_exact_balance_ok"] = all(v["nuisance_basic_ok"] for v in supports.values())
    checks["all_supports_nuisance_lookup_no_material_flags"] = all(v["nuisance_lookup_flag_count"] == 0 for v in supports.values())
    # numeric additive representatives for q0/q1 block types
    from scipy.optimize import minimize
    def num_add(block_idx, base):
        rows = [i for i in range(block_idx * 16, (block_idx + 1) * 16)]
        imgs = sorted(set(base["slot1_image_id"][rows].tolist()) | set(base["slot2_image_id"][rows].tolist()))
        im = {h: i for i, h in enumerate(imgs)}
        for target in ["y_color_diff", "y_texture_diff"]:
            pairs = [(im[str(base["slot1_image_id"][i])], im[str(base["slot2_image_id"][i])], int(base[target][i])) for i in rows]
            def loss(p):
                f = p[:8]; g = p[8:]; tot = 0.0
                for i, j, y in pairs:
                    s = f[i] + g[j]; tot += np.logaddexp(0.0, s) - y * s
                return tot / len(pairs)
            best = 1e9
            for sd in range(3):
                r = minimize(loss, np.random.default_rng(sd).normal(0, 1, 16), method="BFGS", options={"gtol": 1e-9, "maxiter": 1000})
                best = min(best, float(r.fun))
            yield target, best
    num_add_res = {}
    num_add_max_diff = 0.0
    for label, base in [("q0", d0), ("q1", d1)]:
        for tgt, best in num_add(0, base):
            num_add_res[f"{label}_{tgt}"] = float(best)
            num_add_max_diff = max(num_add_max_diff, abs(float(best) - LN2))
    checks["numeric_additive_representative_ln2"] = bool(num_add_max_diff <= 1e-8)
    # existing endpoint runs reuse metadata
    endpoint_reuse_map = {}
    for seed in SEEDS:
        for direction in DIRECTIONS:
            for k in [0, 170]:
                if direction == "up" and k == 0:
                    q_existing = 0.0
                elif direction == "up" and k == 170:
                    q_existing = 0.1
                elif direction == "down" and k == 0:
                    q_existing = 1.0
                else:
                    q_existing = 0.9
                endpoint_reuse_map[f"{seed}|{direction}|k{k}"] = {"existing_q": q_existing,
                                                                   "run_label": f"private:paper_a-a3_9e/runs/ordinary/FUSE2/<target>/q{q_existing:g}/seed{seed}"}
    # CSV table all supports
    csv_rows = []
    for key, s in supports.items():
        csv_rows.append({"key": key, "seed": s["seed"], "direction": s["direction"], "assignment": s["assignment"], "k": s["k"],
                         "q_nominal": s["q_nominal"], "unweighted_q": s["unweighted_q"], "weighted_q": s["weighted_q"],
                         "weighted_gap": s["weighted_gap"], "weighted_conflict": s["weighted_conflict_flag"],
                         "shape_coverage": s["coverage"]["shape_coverage_count"],
                         "color_coverage": s["coverage"]["color_coverage_count"],
                         "texture_coverage": s["coverage"]["texture_coverage_count"],
                         "shape_tv": "" if s["imbalance"]["shape_tv"] is None else s["imbalance"]["shape_tv"],
                         "color_tv": "" if s["imbalance"]["color_tv"] is None else s["imbalance"]["color_tv"],
                         "texture_tv": "" if s["imbalance"]["texture_tv"] is None else s["imbalance"]["texture_tv"],
                         "boolean_identification_exact": s["boolean_identification_exact"],
                         "additive_bounds_unchanged": s["additive_bounds_unchanged"],
                         "inventory_slot_balance_ok": s["inventory_slot_balance_ok"],
                         "nuisance_lookup_flag_count": s["nuisance_lookup_flag_count"],
                         "support_hash": s["support_hash"]})
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys())); w.writeheader(); w.writerows(csv_rows)
    # save private manifest
    priv_manifest = {
        "schema_version": "paper_a_a3_9f_lowbudget_supports_private_v1",
        "all_block_ids": all_ids,
        "base_q0_q1_hashes": {q: next(iter(v)) for q, v in base_hashes.items()},
        "orderings": orderings,
        "supports": supports,
        "unique_support_checks": unique_checks,
        "endpoint_parity": endpoint_parity,
        "endpoint_reuse_map": endpoint_reuse_map,
    }
    priv_path = os.path.join(PRIV, "lowbudget_supports_private_v1.json")
    json.dump(priv_manifest, open(priv_path, "w"), indent=2, sort_keys=True)
    # summary stats
    weighted_conflicts = [s for s in supports.values() if s["weighted_conflict_flag"]]
    attrs = {
        "n_supports": len(supports), "n_unique_supports": len(unique_checks),
        "n_weighted_conflicts": len(weighted_conflicts),
        "max_abs_weighted_gap": max(abs(s["weighted_gap"]) for s in supports.values()),
        "max_abs_unweighted_gap": max(abs(s["unweighted_q"] - s["q_nominal"]) for s in supports.values()),
        "shape_coverage_range": [min(s["coverage"]["shape_coverage_count"] for s in supports.values()),
                                 max(s["coverage"]["shape_coverage_count"] for s in supports.values())],
        "color_coverage_range": [min(s["coverage"]["color_coverage_count"] for s in supports.values()),
                                 max(s["coverage"]["color_coverage_count"] for s in supports.values())],
        "texture_coverage_range": [min(s["coverage"]["texture_coverage_count"] for s in supports.values()),
                                   max(s["coverage"]["texture_coverage_count"] for s in supports.values())],
        "max_shape_tv": max(s["imbalance"]["shape_tv"] for s in supports.values() if s["imbalance"]["shape_tv"] is not None),
        "max_color_tv": max(s["imbalance"]["color_tv"] for s in supports.values() if s["imbalance"]["color_tv"] is not None),
        "max_texture_tv": max(s["imbalance"]["texture_tv"] for s in supports.values() if s["imbalance"]["texture_tv"] is not None),
        "nuisance_lookup_total_material_flags": sum(s["nuisance_lookup_flag_count"] for s in supports.values()),
        "nuisance_exact_max_abs_dev_weighted": max(v["nuisance"]["exact_balance_cues_max_abs_dev_weighted"] for v in unique_checks.values()),
        "nuisance_exact_max_abs_dev_unweighted": max(v["nuisance"]["exact_balance_cues_max_abs_dev_unweighted"] for v in unique_checks.values()),
        "nuisance_lookup_lobo_bal_acc_max_abs_dev": max(v["nuisance"]["lookup_lobo_balanced_acc_max_abs_dev"] for v in unique_checks.values()),
        "nuisance_lookup_lobo_nll_gain_max": max(v["nuisance"]["lookup_lobo_nll_gain_max"] for v in unique_checks.values()),
        "numeric_additive_representatives": num_add_res,
    }
    # protocol
    proto = {
        "schema_version": "paper_a_a3_9f_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_9F_TRAINING_OR_OUTCOMES",
        "date": "2026-12-28", "branch": "codex/acmmm-audit", "starting_head": STARTING_HEAD,
        "seeds": SEEDS, "k_grid": K_GRID, "k_auc_grid": K_AUC, "directions": DIRECTIONS, "assignments": ASSIGNMENTS,
        "targets": TARGETS, "pins": {"comm_official": PIN_COMM, "synib": PIN_SYNIB},
        "scope": {"cpu_only": True, "cpu_core_hours_cap": 12.0, "gpu_hours_cap": 2.0, "gpu_used": 0.0,
                  "cached_features_only": True, "downloads": 0, "installs": 0, "backbone_training": False,
                  "sealed_access": False, "historical_modification": False, "new_architectures": False,
                  "literature_review": False, "publication_verdict": False, "experimental_redesign": False,
                  "icme": False, "paper_b": False},
        "preserved_artifacts": preserved,
        "data": {
            "reuse": "A3-9D/A3-9E exact inventory, standardization, shape-equal weights, fixed selection/calibration/evaluation roles; standardization hash preserved; no refit.",
            "inventory": "1,700 selected fit blocks sorted canonical block_id; each support N=27,200 rows, 16 rows/block, weights weight_q sum1 with 0.1 per shape; identical supports across C/T targets and across model seeds within each seed-specific assignment definition; k=0/170 exact existing seed-specific A3-9D supports.",
            "budgets": "k=[0,1,2,5,10,20,50,100,170]; direction up q=k/1700 (conflict distinguishing blocks); direction down q=1-k/1700 (agreement distinguishing blocks); preserving existing seed-specific k=170 assignments exactly (up: A3-9D q=0.1 conflict blocks; down: A3-9D q=0.9 agreement blocks); k=0 endpoints exact q=0/q=1.",
            "orderings": "Within each seed/direction 170 distinguishing blocks sorted canonical; for assignment a in {0,1,2}, derived RNG key 'paper_a_a3_9f_order_v1|<seed>|<direction>|<a>'; derived seed = first 8 SHA-256 digest bytes big-endian; numpy.random.default_rng(derived_seed).permutation(170); nested prefix first k blocks. Separate derived streams independent of model seeds. All three permutations verified unique; k=170 includes full base distinguishing set exactly.",
            "support_manifest": "private:paper_a-a3_9f/lowbudget_supports_private_v1.json; all supports reconstructed blockwise from A3-9D q=0 (agreement rows) and q=1 (conflict rows); support row hash in manifest and construction CSV.",
            "construction_checks": "inventory block order/feature source preserved; slot balance/image multiplicity4(2 slot1/2 slot2)/slot color-texture-render marginals0/target margins0.5; exact Boolean identification of distinguishing block set from block row-state relation for all supports (k>=1 explicitly required); additive NLL ln2/unimodal/K22 bounds unchanged; nuisance exact balance cues and source_seed_pair/shape_source_seed_pair LOBO diagnostics audited per unique support.",
        },
        "training": {
            "model": "FUSE2 only (exact a3_8b_core.ArmModel FUSE2, 82,370 params), initialization torch.manual_seed(seed); np.random.seed(seed), minibatch torch.Generator().manual_seed(seed+100003), AdamW lr=.001 wd=1e-4 batch=256, weighted CE with per-batch weights normalized to mean1, exact A3-9E fixed epoch-20 protocol.",
            "primary": "Train exactly 20 epochs, no validation selection, no calibration, no tuning; save evaluation-role logits at epochs 1,2,5,10,20 and states at these epochs; record train_loss history each epoch. No secondary selection/calibration is run in A3-9F.",
            "runs": "new runs only for intermediate k={1,2,5,10,20,50,100} (7 k) x 5 seeds x 2 targets x 2 directions x 3 assignments = 420 FUSE2 runs; k=0 and k=170 reuse verified A3-9E ordinary FUSE2 runs (epoch20 primary logits/states) for exact endpoint supports across all three assignments (endpoint supports identical across assignments). Existing A3-9E swapped-head q=1 runs are reported separately as baseline, never pooled into curves.",
            "preprocessing": "A3-9E standardization_fit_selected_train_unique_private.npz reused byte-identically; features cached only; threads1 deterministic CPU workers; no GPU/downloads/installs.",
        },
        "evaluation": {
            "metrics": "Fixed A3-9D/A3-8G fully crossed evaluation role 171 blocks/5,472 rows, shape-equal weights; raw score=logit1-logit0 at primary epochs; half-credit exact ties; intended/alternative U=ln2-weighted NLL, AUROC with exact ties half credit, accuracy; raw DC/DT/DCT from four-state means; four-state means and accuracy; agreement/conflict accuracy; intended U/AUROC/etc identical definitions to A3-9E.",
            "distinguishing_accuracy": "A(target,direction,k)=intended half-credit accuracy on conflict subset (C!=T, states01/10) when direction up (q=k/1700<0.5) and on agreement subset (C=T, states00/11) when direction down (q=1-k/1700>0.5); no q=0.5 case in k grid. Shape-level computed with shape-equal weights; then average assignments (3) and seeds (5) equally within shape: A_bar(target,direction,k,shape).",
            "pooling": "direction-pooled per target A_pool(target,k,shape)=0.5*(A_bar(up)+A_bar(down)); M(k,shape)=0.5*(A_pool(color_diff,k,shape)+A_pool(texture_diff,k,shape)).",
            "primary_contrasts": {
                "H1": "M(170)-M(1)>0 one-sided upper-tail t, df=9 across 10 shapes",
                "H2": "M(20)-M(1)>0 one-sided upper-tail t, df=9 across 10 shapes",
                "H3": "For each target, normalized trapezoidal AUC of A_pool(target,k,shape) over x=log2(k) on k=[1,2,5,10,20,50,100,170], divided by (log2(170)-log2(1)); H3 contrast=AUC_color-AUC_texture two-sided !=0 across 10 shapes.",
                "inference": "Mean shape-level paired contrast, sample SD ddof1, se=sd/sqrt10, t reference df=9, 95% two-sided CI, raw p as above, Holm-3 step-down over H1/H2/H3, exact sign-flip over all 1024 sign patterns (one-sided H1/H2, two-sided H3, tolerance1e-12), LOSO dropping each shape; seed ranges (average assignments within seed) and assignment ranges (average seeds within assignment) descriptive; no iid row/block/seed inference.",
            },
            "threshold_crossings": "Sampled positive k grid [1,2,5,10,20,50,100,170]; for target/direction/assignment/seed curves averaged equally over 10 shapes: first observed crossing = smallest sampled k with accuracy>=threshold (.90 or .95); first sustained crossing = smallest sampled k such that it and every later sampled k has accuracy>=threshold; no interpolation or forced monotonicity; also pooled target/direction curves descriptive; null if never crossed.",
            "represented_unrepresented_shapes": "For each support, represented evaluation shapes = shapes of its k distinguishing blocks; unrepresented = remaining evaluation shapes. Report support-level/aggregate accuracy over represented vs unrepresented shapes where subset nonempty, with counts of evaluation shapes, evaluation blocks and evaluation rows denominators; k=0 represented set empty (undefined), unrepresented all10; coverage limited/unbalanced by assignment/seed; all coverage findings descriptive.",
            "reverse_endpoint": "At q=1 (direction down, k=0) report reused ordinary A3-9E FUSE2 runs and existing A3-9E swapped-head symmetry baseline runs separately; never pooled into main curves.",
        },
        "preflight_checks": checks,
        "preflight_summary": attrs,
        "resource_accounting": "measured per-run CPU/elapsed in meta; enforce CPU <=12 core-hours; GPU 0 (CUDA unavailable); no downloads/installs/backbone; private outputs private:paper_a-a3_9f/*; public sanitized.",
    }
    json.dump(proto, open(PROTO, "w"), indent=2, sort_keys=True)
    proto_sha = sha_file(PROTO)
    status = "A3_9F_PROTOCOL_FROZEN_VERIFIED" if all(checks.values()) else "A3_9F_PREFLIGHT_FAILED"
    receipt = {"schema_version": "paper_a_a3_9f_freeze_receipt_v1", "status": status, "date": "2026-12-28",
               "starting_head": STARTING_HEAD, "protocol_sha256": proto_sha, "seeds": SEEDS,
               "k_grid": K_GRID, "pins": {"comm_official": PIN_COMM, "synib": PIN_SYNIB},
               "checks": checks, "summary": attrs,
               "endpoint_parity": endpoint_parity,
               "endpoint_reuse_map": endpoint_reuse_map,
               "private_manifest": {"label": "private:paper_a-a3_9f/lowbudget_supports_private_v1.json",
                                    "sha256": sha_file(priv_path), "bytes": os.path.getsize(priv_path)},
               "construction_csv_sha256": sha_file(CSV_OUT),
               "n_expected_new_runs": 420, "n_reused_endpoint_runs": 40}
    json.dump(receipt, open(RECEIPT, "w"), indent=2, sort_keys=True)
    rep = []
    rep.append("# A3-9F Preflight and Frozen Protocol Report\n")
    rep.append(f"**Date:** 2026-12-28  \n**Starting HEAD:** `{STARTING_HEAD}`  \n**Status:** `{status}`  \n**Protocol SHA-256:** `{proto_sha}`  \n**Receipt:** `receipts/A3_9F_FREEZE_RECEIPT.json`\n")
    rep.append("- Reused exact A3-9D inventory (1,700 blocks, 27,200 rows/support), A3-9E standardization, shape-equal weights, fixed selection/calibration/evaluation roles; all preserved hashes recorded; no training artifacts existed before freeze.\n")
    rep.append(f"- Budgets k={K_GRID}, directions up/down (q=k/1700, 1-k/1700), targets C/T, seeds {SEEDS}. Existing seed-specific k=170 supports/assignments preserved exactly; endpoint support parity exact: `{checks['endpoint_support_parity_exact']}`; q0/q1 base identical across seeds: `{checks['q0_q1_identical_across_seeds']}`; 30 seed×direction×assignment orderings unique: `{checks['three_orderings_unique_per_unit']}`.\n")
    rep.append(f"- Support construction: {attrs['n_supports']} support specs ({attrs['n_unique_supports']} unique hashes); unweighted q exact (max gap `{attrs['max_abs_unweighted_gap']:.2e}`); weighted-q conflicts `{attrs['n_weighted_conflicts']}/{attrs['n_supports']}`, max gap `{attrs['max_abs_weighted_gap']:.2e}`; shape coverage `{attrs['shape_coverage_range']}`, color coverage `{attrs['color_coverage_range']}`, texture coverage `{attrs['texture_coverage_range']}`; max TV shape/color/texture `{attrs['max_shape_tv']:.3f}/{attrs['max_color_tv']:.3f}/{attrs['max_texture_tv']:.3f}`.\n")
    rep.append(f"- Verified exact Boolean identifying-block recovery: `{checks['all_supports_boolean_identification_k_ge1']}`; unchanged additive bounds/inventory/slot balance: `{checks['all_supports_additive_bounds_unchanged']}` / `{checks['all_supports_inventory_slot_balance_ok']}`; nuisance exact cues `{checks['all_supports_nuisance_exact_balance_ok']}`, lookup material flags total `{attrs['nuisance_lookup_total_material_flags']}` (LOBO bal-acc max abs dev `{attrs['nuisance_lookup_lobo_bal_acc_max_abs_dev']:.4f}`, NLL gain max `{attrs['nuisance_lookup_lobo_nll_gain_max']:.2e}`).\n")
    rep.append("- Training/metrics/inference frozen before outcomes: FUSE2 only fixed epoch20 (no selection/calibration/tuning), 420 new runs at intermediate k + 40 reused A3-9E ordinary endpoint runs; primary H1/H2/H3 with shape-level t df9, Holm-3, exact sign-flip, LOSO, seed/assignment ranges; threshold-crossing and represented/unrepresented-shape analyses descriptive only. CPU ≤12 core-hours; GPU unavailable/0; cached features only; no downloads/installs/backbone training/sealed access/literature/publication verdict/redesign/ICME/Paper B. **STOP after A3-9F.**\n")
    open(REPORT, "w").write("".join(rep))
    print(json.dumps({"status": status, "protocol_sha256": proto_sha, "checks": checks,
                      "summary": {k: v for k, v in attrs.items() if k != "numeric_additive_representatives"},
                      "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0}, indent=1))
    if status != "A3_9F_PROTOCOL_FROZEN_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
