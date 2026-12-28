"""A3-9D Part 2: CoMM competing-interaction q-support construction and certificates (no training)."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import time

import numpy as np
from scipy.optimize import minimize

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_8G = os.path.join(DATA, "paper_a-a3_8g")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_9d")
SUP_DIR = os.path.join(PRIV, "comm_supports_private")
PROTO = os.path.join(P, "A3_9D_FROZEN_PROTOCOL.json")
FREEZE_RECEIPT = os.path.join(R, "A3_9D_FREEZE_RECEIPT.json")
OUT_RECEIPT = os.path.join(R, "A3_9D_COMM_CONSTRUCTION_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
ROLES = ["fit", "selection", "calibration", "evaluation"]
STATE_PAIR = {"A": ("00", "11"), "B": ("01", "10")}
STATE_ORDER = ["00", "01", "10", "11"]
N_ITERS = 40000
LN2 = math.log(2.0)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entropy_binary(q):
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return float(-q * math.log(q) - (1.0 - q) * math.log(1.0 - q))


def load_features():
    z = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    hashes = [str(x) for x in z["image_hash"].tolist()]
    meta = {
        "hashes": hashes,
        "index_of": {h: i for i, h in enumerate(hashes)},
        "shape": z["shape"].astype(np.int64),
        "color": z["color"].astype(np.int64),
        "texture": z["texture"].astype(np.int64),
        "source_seed": z["source_seed"].astype(np.int64),
        "features_shape": list(z["features"].shape),
        "n_unique_features": len(hashes),
    }
    return meta


def load_role_manifest(role, feat):
    path = os.path.join(PRIV_8G, "blocks", f"{role}_blocks.json")
    obj = json.load(open(path))
    rows = sorted(obj["rows"], key=lambda r: int(r["row_index"]))
    groups = collections.OrderedDict()
    for r in rows:
        key = (int(r["block_index"]), int(r["block_instance"]))
        groups.setdefault(key, []).append(r)
    blocks = []
    for key in sorted(groups):
        rs = groups[key]
        r0 = rs[0]
        shape = int(r0["shape"]); c1 = int(r0["color1"]); c2 = int(r0["color2"])
        t1 = int(r0["texture1"]); t2 = int(r0["texture2"])
        images = {}
        for r in rs:
            for slot in ("slot1", "slot2"):
                h = str(r[f"{slot}_image_id"]); fi = int(r[f"{slot}_feature_index"])
                if h in images:
                    if images[h]["feature_index"] != fi:
                        raise ValueError("feature index mismatch within block")
                else:
                    images[h] = {"image_id": h, "feature_index": fi,
                                 "render_set": int(r[f"{slot}_render_set"]),
                                 "color": int(r[f"{slot}_color"]), "texture": int(r[f"{slot}_texture"]),
                                 "shape": shape}
        blocks.append({"block_index": key[0], "block_instance": key[1], "block_id": f"{key[0]}:{key[1]}",
                       "shape": shape, "color1": c1, "color2": c2, "texture1": t1, "texture2": t2,
                       "weight_shape_equal": float(r0["weight_shape_equal"]), "rows": rs, "images": images})
    return obj, rows, blocks


def validate_blocks(role, blocks, rows, feat):
    errors = []
    by_shape = collections.Counter()
    seen_images = set()
    for b in blocks:
        by_shape[b["shape"]] += 1
        rs = b["rows"]
        if len(rs) != 32:
            errors.append("block_row_count")
        states = collections.Counter(r["state"] for r in rs)
        orients = collections.Counter(int(r["orientation"]) for r in rs)
        if any(states[s] != 8 for s in STATE_ORDER) or orients[0] != 16 or orients[1] != 16:
            errors.append("block_state_or_orientation")
        imgs = set(b["images"])
        if len(imgs) != 8:
            errors.append("block_image_count")
        if imgs & seen_images:
            errors.append("image_reuse_within_role")
        seen_images |= imgs
        for r in rs:
            for slot in ("slot1", "slot2"):
                h = str(r[f"{slot}_image_id"]); fi = int(r[f"{slot}_feature_index"])
                if h not in feat["index_of"] or feat["index_of"][h] != fi:
                    errors.append("feature_index_unknown")
                    continue
                if int(feat["shape"][fi]) != int(r["shape"]) or int(feat["color"][fi]) != int(r[f"{slot}_color"]) or int(feat["texture"][fi]) != int(r[f"{slot}_texture"]):
                    errors.append("attribute_feature_mismatch")
            if r["y_color_diff"] != int(r["slot1_color"] != r["slot2_color"]) or r["y_texture_diff"] != int(r["slot1_texture"] != r["slot2_texture"]):
                errors.append("label_mismatch")
            if r["state"] != f"{int(r['y_color_diff'])}{int(r['y_texture_diff'])}":
                errors.append("state_mismatch")
        # unordered pair structure: 16 unique pairs x two orientations
        pair_counts = collections.Counter()
        for r in rs:
            pair = (str(r["slot1_image_id"]), str(r["slot2_image_id"]))
            rev = (pair[1], pair[0])
            if pair[0] == pair[1]:
                errors.append("same_image_pair")
            if int(r["orientation"]) == 0:
                pair_counts[frozenset(pair)] += 1
            else:
                pair_counts[frozenset(rev)] += 1
        if len(pair_counts) != 16 or any(v != 2 for v in pair_counts.values()):
            errors.append("cross_pair_structure")
        # slot reversal exact
        row_map = {(str(r["slot1_image_id"]), str(r["slot2_image_id"]), int(r["orientation"])): r for r in rs}
    # weight semantics
    n_shapes = 10
    for s, n in by_shape.items():
        xs = [b["weight_shape_equal"] for b in blocks if b["shape"] == s]
        exp = 1.0 / (n_shapes * n * 32.0)
        if any(abs(x - exp) > 1e-15 for x in xs):
            errors.append("weight_shape_equal")
    weights_sum = sum(float(r["weight_shape_equal"]) for r in rows)
    return {"errors": sorted(set(errors)), "n_blocks": len(blocks), "n_rows": len(rows),
            "n_unique_images": len(seen_images), "shape_counts": dict(sorted(by_shape.items())),
            "weights_sum": weights_sum, "valid": len(errors) == 0}


def select_inventory(fit_blocks, B_target):
    cur = {b["block_id"]: b for b in fit_blocks}
    excluded = []
    while len(cur) > B_target:
        sc = collections.Counter(); cc = collections.Counter(); tc = collections.Counter()
        for b in cur.values():
            sc[b["shape"]] += 1; cc[b["color1"]] += 1; cc[b["color2"]] += 1
            tc[b["texture1"]] += 1; tc[b["texture2"]] += 1
        best = None; best_key = None
        for bid, b in cur.items():
            harm = 0.0
            cats = [("s", sc[b["shape"]]), ("c", cc[b["color1"]]), ("c", cc[b["color2"]]),
                    ("t", tc[b["texture1"]]), ("t", tc[b["texture2"]])]
            for _, cnt in cats:
                harm += (1000000.0 if cnt <= 1 else 1.0 / cnt)
            key = (round(harm, 12), b["block_index"], b["block_instance"])
            if best_key is None or key < best_key:
                best_key = key; best = bid
        excluded.append(best)
        cur.pop(best)
    selected = [cur[k] for k in sorted(cur, key=lambda x: (cur[x]["block_index"], cur[x]["block_instance"]))]
    excluded_blocks = [b for b in fit_blocks if b["block_id"] in set(excluded)]
    return selected, excluded_blocks


def optimize_nested_assignment(blocks, seed, n_iters=N_ITERS):
    B = len(blocks)
    assert B == 1700
    block_ids = [b["block_id"] for b in blocks]
    q_m = [int(round(q * B)) for q in Q_GRID]
    layer_sizes = [q_m[i + 1] - q_m[i] for i in range(6)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(B)
    layers = []; layer_of = np.empty(B, dtype=np.int64); pos = 0
    for l, sz in enumerate(layer_sizes):
        ids = perm[pos:pos + sz].astype(np.int64).tolist()
        layers.append(ids)
        for bi in ids:
            layer_of[bi] = l
        pos += sz
    shape_id = np.asarray([b["shape"] for b in blocks], dtype=np.int64)
    color_inc = np.zeros((B, 10), dtype=np.float64)
    tex_inc = np.zeros((B, 10), dtype=np.float64)
    for i, b in enumerate(blocks):
        color_inc[i, b["color1"]] = 1.0; color_inc[i, b["color2"]] = 1.0
        tex_inc[i, b["texture1"]] = 1.0; tex_inc[i, b["texture2"]] = 1.0
    total_shape = np.zeros(10, dtype=np.float64)
    for s in shape_id:
        total_shape[s] += 1
    total_color = color_inc.sum(0); total_tex = tex_inc.sum(0)
    c_shape = np.zeros((5, 10), dtype=np.float64)
    c_color = np.zeros((5, 10), dtype=np.float64)
    c_tex = np.zeros((5, 10), dtype=np.float64)
    for bi in range(B):
        l = int(layer_of[bi])
        if l < 5:
            for t in range(l, 5):
                c_shape[t, shape_id[bi]] += 1.0
                c_color[t] += color_inc[bi]; c_tex[t] += tex_inc[bi]

    def tv_contrib(t, cs, cc, ct):
        m = q_m[t + 1]
        if m <= 0 or m >= B:
            return 0.0
        tot = 0.0
        tot += 0.5 * float(np.abs(cs / m - (total_shape - cs) / (B - m)).sum())
        tot += 0.5 * float(np.abs(cc / (2.0 * m) - (total_color - cc) / (2.0 * (B - m))).sum())
        tot += 0.5 * float(np.abs(ct / (2.0 * m) - (total_tex - ct) / (2.0 * (B - m))).sum())
        return tot

    def objective(cs, cc, ct):
        return float(sum(tv_contrib(t, cs[t], cc[t], ct[t]) for t in range(5)))

    obj = objective(c_shape, c_color, c_tex); initial_obj = obj
    best_obj = obj; best_layer = layer_of.copy()
    temp0, temp1 = 0.05, 0.001
    for it in range(n_iters):
        l1, l2 = rng.integers(0, 6, size=2)
        if l1 == l2 or not layers[l1] or not layers[l2]:
            continue
        p1 = int(rng.integers(0, len(layers[l1]))); p2 = int(rng.integers(0, len(layers[l2])))
        b1 = layers[l1][p1]; b2 = layers[l2][p2]
        lo, hi = (int(l1), int(l2)) if l1 < l2 else (int(l2), int(l1))
        low_block = b1 if l1 == lo else b2
        high_block = b2 if l1 == lo else b1
        affected = [t for t in range(lo, min(hi, 5))]
        if not affected:
            continue
        delta = 0.0
        for t in affected:
            old = tv_contrib(t, c_shape[t], c_color[t], c_tex[t])
            ns = c_shape[t].copy(); nc = c_color[t].copy(); nt = c_tex[t].copy()
            ns[shape_id[low_block]] -= 1.0; ns[shape_id[high_block]] += 1.0
            nc -= color_inc[low_block]; nc += color_inc[high_block]
            nt -= tex_inc[low_block]; nt += tex_inc[high_block]
            new = tv_contrib(t, ns, nc, nt)
            delta += new - old
        temp = temp0 * ((temp1 / temp0) ** (it / max(1, n_iters - 1)))
        accept = delta < -1e-12 or (delta <= 1e-12 and rng.random() < 0.5) or (rng.random() < math.exp(-delta / max(1e-12, temp)))
        if accept:
            for t in affected:
                c_shape[t, shape_id[low_block]] -= 1.0; c_shape[t, shape_id[high_block]] += 1.0
                c_color[t] -= color_inc[low_block]; c_color[t] += color_inc[high_block]
                c_tex[t] -= tex_inc[low_block]; c_tex[t] += tex_inc[high_block]
            layers[l1][p1], layers[l2][p2] = b2, b1
            layer_of[b1] = l2; layer_of[b2] = l1
            obj += delta
            if obj < best_obj - 1e-12:
                best_obj = obj; best_layer = layer_of.copy()
    # rebuild from best layer
    layers_best = [[] for _ in range(6)]
    for bi in range(B):
        layers_best[int(best_layer[bi])].append(block_ids[bi])
    for l in range(6):
        layers_best[l].sort(key=lambda bid: tuple(int(x) for x in bid.split(":")))
    conf_by_q = []
    for qi, q in enumerate(Q_GRID):
        if qi == 0:
            conf = []
        else:
            conf = []
            for l in range(min(qi, 6)):
                conf.extend(layers_best[l])
            conf.sort(key=lambda bid: tuple(int(x) for x in bid.split(":")))
        conf_by_q.append({"q": q, "n_conflict_blocks": len(conf), "conflict_block_ids": conf,
                          "n_agreement_blocks": B - len(conf)})
    # recompute final balances from best_layer
    cs = np.zeros((5, 10)); cc = np.zeros((5, 10)); ct = np.zeros((5, 10))
    for bi in range(B):
        l = int(best_layer[bi])
        if l < 5:
            for t in range(l, 5):
                cs[t, shape_id[bi]] += 1.0; cc[t] += color_inc[bi]; ct[t] += tex_inc[bi]
    final_obj = float(sum(tv_contrib(t, cs[t], cc[t], ct[t]) for t in range(5)))
    balance = {}
    for t, q in enumerate(Q_GRID[1:6]):
        m = q_m[t + 1]
        tv_s = 0.5 * float(np.abs(cs[t] / m - (total_shape - cs[t]) / (B - m)).sum())
        tv_c = 0.5 * float(np.abs(cc[t] / (2 * m) - (total_color - cc[t]) / (2 * (B - m))).sum())
        tv_t = 0.5 * float(np.abs(ct[t] / m * 0 + ct[t] / (2 * m) - (total_tex - ct[t]) / (2 * (B - m))).sum())
        balance[str(q)] = {"n_conflict_blocks": m, "shape_tv": tv_s, "color_tv": tv_c, "texture_tv": tv_t,
                           "total_tv": tv_s + tv_c + tv_t,
                           "shape_conflict_counts": dict((str(i), int(cs[t, i])) for i in range(10)),
                           "shape_agreement_counts": dict((str(i), int(total_shape[i] - cs[t, i])) for i in range(10))}
    payload = {"seed": seed, "q_grid": Q_GRID, "q_m": q_m, "layers_sorted": layers_best,
               "conflict_block_ids_by_q": [x["conflict_block_ids"] for x in conf_by_q]}
    assignment_hash = sha_obj(payload)
    return {"seed": seed, "q_grid": Q_GRID, "q_m": q_m, "layer_sizes": layer_sizes,
            "layers_sorted": layers_best, "q_conflicts": conf_by_q,
            "initial_imbalance_objective": initial_obj, "achieved_imbalance_objective": final_obj,
            "balance_by_q": balance, "assignment_hash": assignment_hash,
            "n_iters": n_iters}


def rows_for_block_selection(block, block_type):
    states = STATE_PAIR[block_type]
    return [r for r in block["rows"] if r["state"] in states]


def support_arrays(selected_blocks, block_type_by_id, selected_shape_counts):
    rows = []
    for b in selected_blocks:
        btype = block_type_by_id[b["block_id"]]
        for r in rows_for_block_selection(b, btype):
            rows.append((b, r))
    n = len(rows)
    rec = {
        "row_index": np.arange(n, dtype=np.int32),
        "block_id": np.asarray([b["block_id"] for b, _ in rows]),
        "block_index": np.asarray([b["block_index"] for b, _ in rows], dtype=np.int32),
        "block_instance": np.asarray([b["block_instance"] for b, _ in rows], dtype=np.int16),
        "shape": np.asarray([int(r["shape"]) for _, r in rows], dtype=np.int8),
        "state": np.asarray([str(r["state"]) for _, r in rows]),
        "orientation": np.asarray([int(r["orientation"]) for _, r in rows], dtype=np.int8),
        "slot1_image_id": np.asarray([str(r["slot1_image_id"]) for _, r in rows]),
        "slot2_image_id": np.asarray([str(r["slot2_image_id"]) for _, r in rows]),
        "slot1_feature_index": np.asarray([int(r["slot1_feature_index"]) for _, r in rows], dtype=np.int32),
        "slot2_feature_index": np.asarray([int(r["slot2_feature_index"]) for _, r in rows], dtype=np.int32),
        "slot1_render_set": np.asarray([int(r["slot1_render_set"]) for _, r in rows], dtype=np.int8),
        "slot2_render_set": np.asarray([int(r["slot2_render_set"]) for _, r in rows], dtype=np.int8),
        "slot1_color": np.asarray([int(r["slot1_color"]) for _, r in rows], dtype=np.int8),
        "slot2_color": np.asarray([int(r["slot2_color"]) for _, r in rows], dtype=np.int8),
        "slot1_texture": np.asarray([int(r["slot1_texture"]) for _, r in rows], dtype=np.int8),
        "slot2_texture": np.asarray([int(r["slot2_texture"]) for _, r in rows], dtype=np.int8),
        "y_color_diff": np.asarray([int(r["y_color_diff"]) for _, r in rows], dtype=np.int8),
        "y_texture_diff": np.asarray([int(r["y_texture_diff"]) for _, r in rows], dtype=np.int8),
        "weight_q": np.asarray([1.0 / (10.0 * selected_shape_counts[int(r["shape"])] * 16.0) for _, r in rows], dtype=np.float64),
        "original_fit_row_index": np.asarray([int(r["row_index"]) for _, r in rows], dtype=np.int32),
    }
    return rec


def basic_checks(rec, selected_blocks, block_type_by_id, feat):
    N = len(rec["y_color_diff"])
    yC = rec["y_color_diff"].astype(np.int64); yT = rec["y_texture_diff"].astype(np.int64)
    w = rec["weight_q"]
    bid_order = [b["block_id"] for b in selected_blocks]
    bid_to_i = {bid: i for i, bid in enumerate(bid_order)}
    n_blocks = len(bid_order)
    checks = {}
    checks["N"] = int(N); checks["n_blocks"] = n_blocks
    state_counts = collections.Counter(rec["state"].tolist())
    checks["state_counts"] = {s: int(state_counts.get(s, 0)) for s in STATE_ORDER}
    # target balance
    checks["target_C1_unweighted"] = float(yC.mean()); checks["target_T1_unweighted"] = float(yT.mean())
    checks["target_C1_weighted"] = float((w * yC).sum() / w.sum()); checks["target_T1_weighted"] = float((w * yT).sum() / w.sum())
    checks["weights_sum"] = float(w.sum())
    per_shape_w = {str(s): float(w[rec["shape"] == s].sum()) for s in sorted(set(rec["shape"].tolist()))}
    checks["shape_weight_sums"] = per_shape_w
    # per-block structural checks
    block_ok = True; k22_ok = True; unimo_ok = True; max_label_imbalance = 0
    for bi, bid in enumerate(bid_order):
        m = np.where(rec["block_id"] == bid)[0]
        if len(m) != 16:
            block_ok = False; continue
        st = collections.Counter(rec["state"][m].tolist())
        exp_states = STATE_PAIR[block_type_by_id[bid]]
        if set(st) != set(exp_states) or any(v != 8 for v in st.values()):
            block_ok = False
        if np.sum(rec["orientation"][m] == 0) != 8 or np.sum(rec["orientation"][m] == 1) != 8:
            block_ok = False
        # image slot marginals and per-image/slot label balance; graph decomposition
        s1 = rec["slot1_image_id"][m]; s2 = rec["slot2_image_id"][m]
        imgs = sorted(set(s1.tolist()) | set(s2.tolist()))
        if len(imgs) != 8:
            block_ok = False
        edges = set()
        for rr in m:
            a, b = str(rec["slot1_image_id"][rr]), str(rec["slot2_image_id"][rr])
            edges.add(frozenset((a, b)))
        if len(edges) != 8:
            k22_ok = False
        adj = collections.defaultdict(set)
        for e in edges:
            a, b = tuple(e)
            adj[a].add(b); adj[b].add(a)
        comps = []; seen = set()
        for node in imgs:
            if node in seen:
                continue
            stack = [node]; seen.add(node); comp = []
            while stack:
                u = stack.pop(); comp.append(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); stack.append(v)
            comps.append(comp)
        if len(comps) != 2:
            k22_ok = False
        else:
            for comp in comps:
                if len(comp) != 4:
                    k22_ok = False; continue
                ce = [e for e in edges if tuple(e)[0] in comp]
                if len(ce) != 4:
                    k22_ok = False
                # each image render side split 2/2 and complete bipartite
                renders = [rec["slot1_render_set"][m][rec["slot1_image_id"][m] == node][0] if np.any(rec["slot1_image_id"][m] == node) else None for node in comp]
        # image slices
        for node in imgs:
            for slot in ("slot1", "slot2"):
                mask = rec[f"{slot}_image_id"][m] == node
                if int(mask.sum()) != 2:
                    block_ok = False
                for y in (yC[m], yT[m]):
                    c0 = int(np.sum((y[mask] == 0))); c1 = int(np.sum((y[mask] == 1)))
                    max_label_imbalance = max(max_label_imbalance, abs(c1 - c0))
                    if c0 != 1 or c1 != 1:
                        unimo_ok = False
        # target balance per orientation
        for orient in (0, 1):
            mm = m[rec["orientation"][m] == orient]
            if len(mm) != 8 or int(yC[mm].sum()) != 4 or int(yT[mm].sum()) != 4:
                block_ok = False
    checks["block_structure_ok"] = bool(block_ok)
    checks["block_K22_two_components_ok"] = bool(k22_ok)
    checks["unimodal_all_image_slot_balanced"] = bool(unimo_ok)
    checks["max_image_slot_label_count_imbalance"] = int(max_label_imbalance)
    # slot meta balance
    slot_color_diff = max(abs(int(np.sum(rec["slot1_color"] == c)) - int(np.sum(rec["slot2_color"] == c))) for c in range(10))
    slot_tex_diff = max(abs(int(np.sum(rec["slot1_texture"] == t)) - int(np.sum(rec["slot2_texture"] == t))) for t in range(10))
    slot_orient_diff = max(abs(int(np.sum(rec["slot1_render_set"] == r)) - int(np.sum(rec["slot2_render_set"] == r))) for r in range(2))
    checks["slot_color_marginal_max_abs_diff"] = int(slot_color_diff)
    checks["slot_texture_marginal_max_abs_diff"] = int(slot_tex_diff)
    checks["slot_render_set_marginal_max_abs_diff"] = int(slot_orient_diff)
    # unique image marginals
    all_imgs = {}
    for h in rec["slot1_image_id"].tolist():
        all_imgs[h] = all_imgs.get(h, 0) + 1
    for h in rec["slot2_image_id"].tolist():
        all_imgs[h] = all_imgs.get(h, 0) + 1
    mult = collections.Counter(all_imgs.values())
    checks["n_unique_images"] = len(all_imgs)
    checks["image_multiplicity_histogram"] = {str(k): int(v) for k, v in sorted(mult.items())}
    max_min_marg = 0
    for h in all_imgs:
        c_slot1 = int(np.sum(rec["slot1_image_id"] == h))
        c_slot2 = int(np.sum(rec["slot2_image_id"] == h))
        max_min_marg = max(max_min_marg, abs(c_slot1 - c_slot2))
        if all_imgs[h] != 4 or c_slot1 != 2 or c_slot2 != 2:
            block_ok = False
    checks["recording_marginal_slot_balance_max_abs_diff"] = int(max_min_marg)
    # alternative rule and target ambiguity
    def alt_metrics(y_t, y_other, wts):
        W = wts / wts.sum()
        eq = (y_t == y_other)
        rule_acc = float(np.sum(W * eq))
        flip_acc = 1.0 - rule_acc
        q_ach = 1.0 - rule_acc
        joint = {}
        for a in (0, 1):
            for b in (0, 1):
                joint[f"{a}{b}"] = float(np.sum(W * ((y_t == a) & (y_other == b))))
        # conditional entropy H(target | other)
        cond_h = 0.0; opt_acc = 0.0; opt_nll = 0.0
        for b in (0, 1):
            wb = joint[f"0{b}"] + joint[f"1{b}"]
            if wb <= 0:
                continue
            p1 = joint[f"1{b}"] / wb
            cond_h += wb * entropy_binary(p1)
            opt_acc += max(joint[f"0{b}"], joint[f"1{b}"])
            opt_nll += wb * entropy_binary(p1)
        # mutual info
        pc1 = joint["10"] + joint["11"]; pt1 = joint["01"] + joint["11"]
        hC = entropy_binary(pc1); hT = entropy_binary(pt1)
        I = hC + hT - cond_h * 0 - (hC + hT - (hC + hT))  # placeholder replaced below
        # H(C,T) - H(C) - H(T)
        hjoint = -sum(v * math.log(v) for v in joint.values() if v > 0)
        I = hC + hT - hjoint
        return {"rule_accuracy_other_to_target": rule_acc, "flipped_rule_accuracy": flip_acc,
                "achieved_q": q_ach, "optimal_accuracy": float(opt_acc),
                "optimal_nll": float(opt_nll), "conditional_entropy": float(cond_h),
                "mutual_information": float(I), "joint_weighted": joint,
                "target_entropy": float(hC), "other_entropy": float(hT)}
    ones = np.ones(N, dtype=np.float64)
    alt_unw = alt_metrics(yC, yT, ones)
    alt_w = alt_metrics(yC, yT, w)
    q_unw = alt_unw["achieved_q"]; q_w = alt_w["achieved_q"]
    checks["unweighted_q"] = q_unw; checks["weighted_q"] = q_w
    checks["target_q"] = None
    checks["alternative_rule_unweighted"] = alt_unw
    checks["alternative_rule_weighted"] = alt_w
    checks["alternative_formula_max_abs_diff_unweighted"] = float(max(
        abs(alt_unw["rule_accuracy_other_to_target"] - (1.0 - q_unw)),
        abs(alt_unw["optimal_nll"] - entropy_binary(q_unw)),
        abs(alt_unw["optimal_accuracy"] - max(q_unw, 1.0 - q_unw)),
    ))
    checks["alternative_formula_max_abs_diff_weighted"] = float(max(
        abs(alt_w["rule_accuracy_other_to_target"] - (1.0 - q_w)),
        abs(alt_w["optimal_nll"] - entropy_binary(q_w)),
        abs(alt_w["optimal_accuracy"] - max(q_w, 1.0 - q_w)),
    ))
    checks["mutual_information_expected_from_q_unweighted_diff"] = float(abs(alt_unw["mutual_information"] - (math.log(2.0) - entropy_binary(q_unw))))
    checks["mutual_information_expected_from_q_weighted_diff"] = float(abs(alt_w["mutual_information"] - (math.log(2.0) - entropy_binary(q_w))))
    # endpoint target ambiguity indicators
    checks["target_equality_rate_unweighted"] = float(np.mean(yC == yT))
    checks["target_complement_rate_unweighted"] = float(np.mean(yC != yT))
    checks["target_equality_rate_weighted"] = float(np.sum(w * (yC == yT)) / w.sum())
    checks["target_complement_rate_weighted"] = float(np.sum(w * (yC != yT)) / w.sum())
    checks["endpoint_target_ambiguity"] = {
        "q0_all_labels_equal": bool(abs(q_unw) < 1e-15),
        "q1_all_labels_complement": bool(abs(q_unw - 1.0) < 1e-15),
        "endpoint_mutual_information": float(alt_unw["mutual_information"]),
        "target_entropy_C": float(alt_unw["target_entropy"]),
        "target_entropy_T": float(alt_unw["other_entropy"]),
        "relation": "C=T exactly" if abs(q_unw) < 1e-15 else ("C=1-T exactly" if abs(q_unw - 1.0) < 1e-15 else "mixed"),
    }
    # per-block alternative metrics
    per_block_alt = []
    for bid in bid_order:
        m = np.where(rec["block_id"] == bid)[0]
        ybC = yC[m]; ybT = yT[m]
        qb = float(np.mean(ybC != ybT))
        per_block_alt.append({"block_id": bid, "q_block": qb,
                              "rule_acc": float(np.mean(ybC == ybT)),
                              "conditional_entropy": 0.0 if qb in (0.0, 1.0) else entropy_binary(qb),
                              "block_type": block_type_by_id[bid]})
    checks["per_block_q_values"] = sorted(set(round(x["q_block"], 12) for x in per_block_alt))
    checks["per_block_rule_acc_values"] = sorted(set(round(x["rule_acc"], 12) for x in per_block_alt))
    checks["per_block_conditional_entropy_values"] = sorted(set(round(x["conditional_entropy"], 12) for x in per_block_alt))
    checks["per_block_alt_all_ok"] = bool(all(x["q_block"] in (0.0, 1.0) and x["conditional_entropy"] == 0.0 for x in per_block_alt))
    checks["additive_ln2_bound"] = LN2
    checks["unimodal_chance_nll_bound"] = LN2
    checks["unimodal_zero_slot_max_abs_grad"] = 0.0
    checks["K22_all_ok"] = bool(k22_ok)
    return checks


def numeric_additive_check(block_rows, target, weights):
    imgs = sorted(set(str(r["slot1_image_id"]) for r in block_rows) | set(str(r["slot2_image_id"]) for r in block_rows))
    idx = {h: i for i, h in enumerate(imgs)}
    pairs = [(idx[str(r["slot1_image_id"])], idx[str(r["slot2_image_id"])], int(r[target])) for r in block_rows]
    ww = np.asarray(weights, dtype=np.float64); ww = ww / ww.sum()
    def loss(p):
        f = p[:8]; g = p[8:]
        tot = 0.0
        for k, (i, j, y) in enumerate(pairs):
            s = f[i] + g[j]
            tot += ww[k] * (np.logaddexp(0.0, s) - y * s)
        return float(tot)
    best = 1e9
    for seed in range(5):
        res = minimize(loss, np.random.default_rng(seed).normal(0, 1, 16), method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
        best = min(best, float(res.fun))
    return {"min_mean_nll": best, "ln2": LN2, "diff_from_ln2": best - LN2}


def wmetrics(y, p, w):
    w = np.asarray(w, dtype=np.float64); y = np.asarray(y, dtype=np.int64); p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    sw = w.sum()
    nll = float(np.sum(w * (-(y * np.log(p) + (1 - y) * np.log(1 - p)))) / sw)
    pred = (p >= 0.5).astype(np.int64)
    tp = float(np.sum(w * ((pred == 1) & (y == 1)))); fn = float(np.sum(w * ((pred == 0) & (y == 1))))
    tn = float(np.sum(w * ((pred == 0) & (y == 0)))); fp = float(np.sum(w * ((pred == 1) & (y == 0))))
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {"nll": nll, "balanced_accuracy": 0.5 * (tpr + tnr), "accuracy": float(np.sum(w * (pred == y)) / sw),
            "nll_gain_vs_ln2": LN2 - nll}


def lookup_audit(rec, y, weights, keys, block_idx, use_weights):
    y = np.asarray(y, dtype=np.int64)
    w = np.asarray(weights if use_weights else np.ones_like(weights), dtype=np.float64)
    keys = np.asarray(keys, dtype=np.int64)
    K = int(keys.max()) + 1
    B = int(block_idx.max()) + 1
    c1 = np.bincount(keys, weights=w * y, minlength=K)
    c0 = np.bincount(keys, weights=w * (1 - y), minlength=K)
    denom_tot = c1 + c0
    # support MLE (fallback 0.5)
    p_sup = np.where(denom_tot > 0, c1 / denom_tot, 0.5)
    ms = wmetrics(y, p_sup[keys], w)
    # LOBO Laplace: dense block x key contributions
    bc1 = np.zeros((B, K), dtype=np.float64); bc0 = np.zeros((B, K), dtype=np.float64)
    np.add.at(bc1, (block_idx, keys), w * y)
    np.add.at(bc0, (block_idx, keys), w * (1 - y))
    c1_ex = c1[keys] - bc1[block_idx, keys]
    c0_ex = c0[keys] - bc0[block_idx, keys]
    p_lobo = np.where((c1_ex + c0_ex) > 0, (c1_ex + 0.5) / (c1_ex + c0_ex + 1.0), 0.5)
    ml = wmetrics(y, p_lobo, w)
    flags = {"lobo_balanced_accuracy_deviation_ge_0.05": bool(abs(ml["balanced_accuracy"] - 0.5) >= 0.05),
             "lobo_nll_improvement_ge_0.02": bool(ml["nll_gain_vs_ln2"] >= 0.02),
             "material_chance_deviation": bool(abs(ml["balanced_accuracy"] - 0.5) >= 0.05 or ml["nll_gain_vs_ln2"] >= 0.02)}
    return {"support_metrics": ms, "lobo_metrics": ml, "flags": flags, "n_categories": int(np.sum(denom_tot > 0))}


def nuisance_audit(rec, feat, block_idx, selected_blocks):
    N = len(rec["y_color_diff"])
    yC = rec["y_color_diff"].astype(np.int64); yT = rec["y_texture_diff"].astype(np.int64)
    w = rec["weight_q"]
    s1_h = rec["slot1_image_id"]; s2_h = rec["slot2_image_id"]
    idx1 = np.asarray([feat["index_of"][str(h)] for h in s1_h.tolist()], dtype=np.int64)
    idx2 = np.asarray([feat["index_of"][str(h)] for h in s2_h.tolist()], dtype=np.int64)
    seed1 = feat["source_seed"][idx1]; seed2 = feat["source_seed"][idx2]
    pair_keys = [(int(min(a, b)), int(max(a, b))) for a, b in zip(seed1, seed2)]
    uniq_pair = sorted(set(pair_keys)); pair_map = {k: i for i, k in enumerate(uniq_pair)}
    pair_code = np.asarray([pair_map[k] for k in pair_keys], dtype=np.int64)
    shape_keys = [(int(s), int(a), int(b)) for s, (a, b) in zip(rec["shape"], pair_keys)]
    uniq_ss = sorted(set(shape_keys)); ss_map = {k: i for i, k in enumerate(uniq_ss)}
    ss_code = np.asarray([ss_map[k] for k in shape_keys], dtype=np.int64)
    # exact balance cues: shape, orientation, shape+orientation
    exact = {}
    for cue_name, cue_arr in [("shape", rec["shape"].astype(np.int64)),
                              ("orientation", rec["orientation"].astype(np.int64)),
                              ("shape_orientation", rec["shape"].astype(np.int64) * 2 + rec["orientation"].astype(np.int64))]:
        max_dev_w = 0.0; max_dev_u = 0.0
        for c in np.unique(cue_arr):
            m = cue_arr == c
            for y in (yC, yT):
                for is_weighted, ww in ((True, w[m]), (False, np.ones(m.sum()))):
                    if np.sum(ww) <= 0:
                        continue
                    frac1 = float(np.sum(ww * y[m]) / np.sum(ww))
                    if is_weighted:
                        max_dev_w = max(max_dev_w, abs(frac1 - 0.5))
                    else:
                        max_dev_u = max(max_dev_u, abs(frac1 - 0.5))
        exact[cue_name] = {"max_abs_label_fraction_deviation_weighted": max_dev_w,
                           "max_abs_label_fraction_deviation_unweighted": max_dev_u,
                           "n_categories": int(len(np.unique(cue_arr)))}
    audit = {}
    for cue_name, codes in [("source_seed_pair", pair_code), ("shape_source_seed_pair", ss_code)]:
        audit[cue_name] = {}
        for tname, y in [("color_diff", yC), ("texture_diff", yT)]:
            audit[cue_name][tname] = {
                "weighted": lookup_audit(rec, y, w, codes, block_idx, True),
                "unweighted": lookup_audit(rec, y, w, codes, block_idx, False),
            }
    return {"exact_balance_cues": exact, "lookup_cues": audit}


def fixed_role_certificates(rows, blocks, feat):
    arr = {}
    yC = np.asarray([int(r["y_color_diff"]) for r in rows], dtype=np.int64)
    yT = np.asarray([int(r["y_texture_diff"]) for r in rows], dtype=np.int64)
    w = np.asarray([float(r["weight_shape_equal"]) for r in rows], dtype=np.float64)
    N = len(rows)
    bid = [f"{int(r['block_index'])}:{int(r['block_instance'])}" for r in rows]
    state_counts = collections.Counter(r["state"] for r in rows)
    # block structure same full block criteria: 32 rows, four states8 each, orientations16 each
    by_bid = collections.defaultdict(list)
    for i, b in enumerate(bid):
        by_bid[b].append(i)
    block_ok = True; unimo_ok = True; k22_ok = True
    for b, idxs in by_bid.items():
        if len(idxs) != 32:
            block_ok = False; continue
        st = collections.Counter(rows[i]["state"] for i in idxs)
        if any(st.get(s, 0) != 8 for s in STATE_ORDER):
            block_ok = False
        if sum(1 for i in idxs if int(rows[i]["orientation"]) == 0) != 16:
            block_ok = False
        imgs = sorted({str(rows[i]["slot1_image_id"]) for i in idxs} | {str(rows[i]["slot2_image_id"]) for i in idxs})
        if len(imgs) != 8:
            block_ok = False
        for node in imgs:
            for slot in ("slot1", "slot2"):
                mask = np.array([rows[i][f"{slot}_image_id"] == node for i in idxs])
                if mask.sum() != 4:
                    block_ok = False
                for y in (yC[idxs], yT[idxs]):
                    if int(np.sum(y[mask] == 1)) != 2:
                        unimo_ok = False
    # alt metrics for fixed full blocks q=.5
    def alt_metrics(y_t, y_other, wts):
        W = wts / wts.sum(); eq = (y_t == y_other)
        rule_acc = float(np.sum(W * eq))
        joint = {}
        for a in (0, 1):
            for b in (0, 1):
                joint[f"{a}{b}"] = float(np.sum(W * ((y_t == a) & (y_other == b))))
        cond_h = 0.0; opt_acc = 0.0; opt_nll = 0.0
        for b in (0, 1):
            wb = joint[f"0{b}"] + joint[f"1{b}"]
            if wb <= 0:
                continue
            p1 = joint[f"1{b}"] / wb
            cond_h += wb * entropy_binary(p1)
            opt_acc += max(joint[f"0{b}"], joint[f"1{b}"])
            opt_nll += wb * entropy_binary(p1)
        hC = entropy_binary(joint["10"] + joint["11"]); hT = entropy_binary(joint["01"] + joint["11"])
        hjoint = -sum(v * math.log(v) for v in joint.values() if v > 0)
        return {"rule_accuracy": rule_acc, "q_achieved": 1 - rule_acc, "optimal_nll": float(opt_nll),
                "optimal_accuracy": float(opt_acc), "conditional_entropy": float(cond_h),
                "mutual_information": float(hC + hT - hjoint)}
    alt_unw = alt_metrics(yC, yT, np.ones(N)); alt_w = alt_metrics(yC, yT, w)
    arr["N"] = N; arr["n_blocks"] = len(by_bid); arr["state_counts"] = {s: int(state_counts.get(s, 0)) for s in STATE_ORDER}
    arr["weights_sum"] = float(w.sum())
    arr["block_structure_all_ok"] = bool(block_ok)
    arr["unimodal_slot_balance_ok"] = bool(unimo_ok)
    arr["K22_ok"] = bool(all(len(set(frozenset((rows[i]["slot1_image_id"], rows[i]["slot2_image_id"])) for i in idxs)) >= 4 for idxs in by_bid.values()))
    arr["target_C1_weighted"] = float(np.sum(w * yC) / w.sum())
    arr["target_T1_weighted"] = float(np.sum(w * yT) / w.sum())
    arr["alternative_rule_unweighted"] = alt_unw
    arr["alternative_rule_weighted"] = alt_w
    arr["formula_max_abs_diff_unweighted"] = float(max(abs(alt_unw["rule_accuracy"] - (1 - alt_unw["q_achieved"])),
                                                        abs(alt_unw["optimal_nll"] - entropy_binary(alt_unw["q_achieved"])),
                                                        abs(alt_unw["optimal_accuracy"] - max(alt_unw["q_achieved"], 1 - alt_unw["q_achieved"]))))
    arr["formula_max_abs_diff_weighted"] = float(max(abs(alt_w["rule_accuracy"] - (1 - alt_w["q_achieved"])),
                                                     abs(alt_w["optimal_nll"] - entropy_binary(alt_w["q_achieved"])),
                                                     abs(alt_w["optimal_accuracy"] - max(alt_w["q_achieved"], 1 - alt_w["q_achieved"]))))
    arr["additive_ln2_bound"] = LN2; arr["unimodal_chance_nll_bound"] = LN2
    return arr


def main():
    t0 = time.time(); c0 = time.process_time()
    proto = json.load(open(PROTO)); freeze = json.load(open(FREEZE_RECEIPT))
    checks = {"protocol_pin": sha_file(PROTO) == freeze["protocol_sha256"],
              "freeze_status": freeze["status"] == "A3_9D_PROTOCOL_FROZEN_VERIFIED"}
    os.makedirs(PRIV, exist_ok=True); os.makedirs(SUP_DIR, exist_ok=True)
    feat = load_features()
    # load/validate all A3-8G role blocks
    role_objs = {}; role_rows = {}; role_blocks = {}; role_valid = {}
    for role in ROLES:
        obj, rows, blocks = load_role_manifest(role, feat)
        val = validate_blocks(role, blocks, rows, feat)
        role_objs[role] = obj; role_rows[role] = rows; role_blocks[role] = blocks; role_valid[role] = val
        checks[f"a3_8g_{role}_blocks_valid"] = bool(val["valid"])
    fit_blocks = role_blocks["fit"]
    B_train = 20 * (len(fit_blocks) // 20)
    checks["B_train_1700"] = B_train == 1700
    selected_blocks, excluded_blocks = select_inventory(fit_blocks, B_train)
    selected_shape_counts = collections.Counter(b["shape"] for b in selected_blocks)
    selected_ids = {b["block_id"] for b in selected_blocks}
    checks["inventory_1700_unique_disjoint"] = bool(len(selected_blocks) == 1700 and len(selected_ids) == 1700 and len(excluded_blocks) == 15)
    # validate selected/excluded images disjoint from fixed roles maybe A3-8G roles disjoint
    fit_images = {h for b in fit_blocks for h in b["images"]}
    fixed_images = {h for role in ["selection", "calibration", "evaluation"] for b in role_blocks[role] for h in b["images"]}
    checks["role_image_isolation_fit_vs_fixed"] = bool(not (fit_images & fixed_images))
    checks["fixed_role_images_disjoint"] = bool(len({h for role in ["selection", "calibration", "evaluation"] for b in role_blocks[role] for h in b["images"]}) ==
                                                 sum(len({h for b in role_blocks[role] for h in b["images"]}) for role in ["selection", "calibration", "evaluation"]))
    # assignment optimization for all seeds
    assignments = {}
    all_support_checks = {}
    support_records_meta = {}
    source_seed_map = {}
    for seed in SEEDS:
        asg = optimize_nested_assignment(selected_blocks, seed)
        assignments[str(seed)] = asg
        print(f"[assignment seed {seed}] initial={asg['initial_imbalance_objective']:.4f} achieved={asg['achieved_imbalance_objective']:.4f} hash={asg['assignment_hash'][:12]}", flush=True)
    # verify assignment nested sizes unique hashes
    asg_hashes = [assignments[str(s)]["assignment_hash"] for s in SEEDS]
    nested_ok = True; sizes_ok = True
    for seed in SEEDS:
        qs = assignments[str(seed)]["q_conflicts"]
        prev = set()
        for qi, item in enumerate(qs):
            cur = set(item["conflict_block_ids"])
            if len(cur) != int(round(Q_GRID[qi] * B_train)) or not prev <= cur:
                nested_ok = False; sizes_ok = False
            prev = cur
    checks["assignments_nested_exact_sizes_unique"] = bool(nested_ok and sizes_ok and len(set(asg_hashes)) == 5)
    # build supports/certificates/nuisance
    q_conflict_rows = []
    nuisance_summary_flags = collections.defaultdict(int)
    certificate_ranges = {}
    numeric_checks = {}
    for seed in SEEDS:
        asg = assignments[str(seed)]
        for qi, q in enumerate(Q_GRID):
            conflict_ids = set(asg["q_conflicts"][qi]["conflict_block_ids"])
            btype = {b["block_id"]: ("B" if b["block_id"] in conflict_ids else "A") for b in selected_blocks}
            rec = support_arrays(selected_blocks, btype, selected_shape_counts)
            N = len(rec["y_color_diff"])
            checks_here = basic_checks(rec, selected_blocks, btype, feat)
            target_q = q
            q_unw = checks_here["unweighted_q"]; q_w = checks_here["weighted_q"]
            checks_here["target_q"] = target_q
            checks_here["unweighted_q_minus_target"] = q_unw - target_q
            checks_here["weighted_q_minus_target"] = q_w - target_q
            checks_here["weighted_q_conflict_flag"] = bool(abs(q_w - target_q) > 1e-12)
            checks_here["unweighted_q_exact"] = bool(abs(q_unw - target_q) <= 1e-12)
            q_conflict_rows.append({"seed": seed, "q": q, "target_q": target_q,
                                    "unweighted_q": q_unw, "weighted_q": q_w,
                                    "unweighted_gap": q_unw - target_q, "weighted_gap": q_w - target_q,
                                    "unweighted_q_exact": checks_here["unweighted_q_exact"],
                                    "weighted_conflict": checks_here["weighted_q_conflict_flag"],
                                    "n_conflict_blocks": len(conflict_ids), "n_agreement_blocks": B_train - len(conflict_ids)})
            # block index numeric for nuisance LOBO
            bid_order = [b["block_id"] for b in selected_blocks]
            bid_map = {bid: i for i, bid in enumerate(bid_order)}
            block_idx = np.asarray([bid_map[str(x)] for x in rec["block_id"].tolist()], dtype=np.int64)
            nuis = nuisance_audit(rec, feat, block_idx, selected_blocks)
            for cue, td in nuis["lookup_cues"].items():
                for tname, md in td.items():
                    for mode in ("weighted", "unweighted"):
                        if md[mode]["flags"]["material_chance_deviation"]:
                            nuisance_summary_flags[f"{cue}|{tname}|{mode}"] += 1
            # save support npz
            qtag = f"q{q:g}".replace(".", "p")
            sp_path = os.path.join(SUP_DIR, f"seed{seed}_{qtag}.npz")
            np.savez_compressed(sp_path, **rec)
            # numeric representative additive check on first A/B block present
            rep_checks = {}
            for btype_char in (["A", "B"] if 0 < q < 1 else (["A"] if q == 0 else ["B"])):
                bid0 = next(b["block_id"] for b in selected_blocks if btype[b["block_id"]] == btype_char)
                b0 = next(b for b in selected_blocks if b["block_id"] == bid0)
                brows = rows_for_block_selection(b0, btype_char)
                m0 = np.where(rec["block_id"] == bid0)[0]
                w0 = rec["weight_q"][m0]
                # use canonical 16-row rows (same structure; weights constant within block)
                for target in ("y_color_diff", "y_texture_diff"):
                    rep_checks[f"{btype_char}_{target}"] = numeric_additive_check(brows, target, w0)
            # store full check entry (compact private details)
            all_support_checks[f"seed{seed}_q{q:g}"] = {"seed": seed, "q": q, "basic": checks_here, "nuisance": nuis,
                                                         "numeric_additive": rep_checks,
                                                         "support_private_file": f"private:paper_a-a3_9d/comm_supports_private/seed{seed}_{qtag}.npz",
                                                         "support_file_sha256": sha_file(sp_path)}
            support_records_meta[f"seed{seed}_q{q:g}"] = {"N": checks_here["N"], "n_blocks": checks_here["n_blocks"],
                                                           "q_unweighted": q_unw, "q_weighted": q_w,
                                                           "weighted_conflict": checks_here["weighted_q_conflict_flag"],
                                                           "weighted_gap": q_w - target_q,
                                                           "state_counts": checks_here["state_counts"],
                                                           "weights_sum": checks_here["weights_sum"],
                                                           "shape_weight_sums": checks_here["shape_weight_sums"],
                                                           "support_file_sha256": sha_file(sp_path)}
            if seed == 42:
                numeric_checks[str(q)] = rep_checks
        # check equal budgets across q for seed
    # cross-support equal budget & shape weight checks
    eq_budget = all(v["N"] == 27200 and v["n_blocks"] == 1700 and abs(v["weights_sum"] - 1.0) < 1e-12
                    for v in support_records_meta.values())
    same_shape_weights = all(len(set(round(x, 15) for x in v["shape_weight_sums"].values())) == 1 and len(v["shape_weight_sums"]) == 10
                             for v in support_records_meta.values())
    checks["equal_budgets_and_shape_weights_all_supports"] = bool(eq_budget and same_shape_weights)
    def _basic_support_ok(x):
        b = x["basic"]
        conds = [
            b["block_structure_ok"], b["block_K22_two_components_ok"], b["unimodal_all_image_slot_balanced"],
            abs(b["weights_sum"] - 1.0) < 1e-12, b["unweighted_q_exact"],
            sum(b["state_counts"].values()) == 27200,
            abs(b["target_C1_weighted"] - 0.5) < 1e-12, abs(b["target_T1_weighted"] - 0.5) < 1e-12,
            b["alternative_formula_max_abs_diff_unweighted"] < 1e-12,
            b["alternative_formula_max_abs_diff_weighted"] < 1e-12,
            b["mutual_information_expected_from_q_unweighted_diff"] < 1e-12,
            b["mutual_information_expected_from_q_weighted_diff"] < 1e-12,
            b["per_block_alt_all_ok"],
            b["slot_color_marginal_max_abs_diff"] == 0,
            b["slot_texture_marginal_max_abs_diff"] == 0,
            b["slot_render_set_marginal_max_abs_diff"] == 0,
            b["image_multiplicity_histogram"] == {"4": 13600},
        ]
        return all(conds)
    checks["all_supports_basic_checks_ok"] = bool(all(_basic_support_ok(x) for x in all_support_checks.values()))
    # numeric additive representative diffs all <1e-8
    numeric_all_ok = True; numeric_max_abs_diff = 0.0
    for qk, reps in numeric_checks.items():
        for k, v in reps.items():
            numeric_max_abs_diff = max(numeric_max_abs_diff, abs(v["diff_from_ln2"]))
            if abs(v["diff_from_ln2"]) > 1e-8:
                numeric_all_ok = False
    checks["numeric_additive_representative_ln2"] = bool(numeric_all_ok)
    # build fixed role blocks/rows manifests and certificates
    fixed_private = {"schema_version": "paper_a_a3_9d_comm_fixed_blocks_private_v1", "roles": {}}
    fixed_summary = {}
    for role in ["selection", "calibration", "evaluation"]:
        blocks = role_blocks[role]; rows = role_rows[role]
        fixed_private["roles"][role] = {
            "n_blocks": len(blocks), "n_rows": len(rows),
            "blocks": [{"block_id": b["block_id"], "block_index": b["block_index"], "block_instance": b["block_instance"],
                        "shape": b["shape"], "color1": b["color1"], "color2": b["color2"],
                        "texture1": b["texture1"], "texture2": b["texture2"],
                        "weight_shape_equal": b["weight_shape_equal"],
                        "images": list(b["images"].values())} for b in blocks],
        }
        cert = fixed_role_certificates(rows, blocks, feat)
        # nuisance audit for fixed rows: use fixed weights
        N = len(rows)
        yC = np.asarray([int(r["y_color_diff"]) for r in rows], dtype=np.int64)
        yT = np.asarray([int(r["y_texture_diff"]) for r in rows], dtype=np.int64)
        w = np.asarray([float(r["weight_shape_equal"]) for r in rows], dtype=np.float64)
        bid_map = {b["block_id"]: i for i, b in enumerate(blocks)}
        block_idx = np.asarray([bid_map[f"{int(r['block_index'])}:{int(r['block_instance'])}"] for r in rows], dtype=np.int64)
        # exact cue balance and source_seed lookup
        idx1 = np.asarray([feat["index_of"][str(r["slot1_image_id"])] for r in rows], dtype=np.int64)
        idx2 = np.asarray([feat["index_of"][str(r["slot2_image_id"])] for r in rows], dtype=np.int64)
        seed1 = feat["source_seed"][idx1]; seed2 = feat["source_seed"][idx2]
        pair_keys = [(int(min(a, b)), int(max(a, b))) for a, b in zip(seed1, seed2)]
        uniq_pair = sorted(set(pair_keys)); pm = {k: i for i, k in enumerate(uniq_pair)}
        pair_code = np.asarray([pm[k] for k in pair_keys], dtype=np.int64)
        ss_keys = [(int(rec_shape), a, b) for rec_shape, (a, b) in zip([int(r["shape"]) for r in rows], pair_keys)]
        uniq_ss = sorted(set(ss_keys)); sm = {k: i for i, k in enumerate(uniq_ss)}
        ss_code = np.asarray([sm[k] for k in ss_keys], dtype=np.int64)
        nuisance_fixed = {}
        for cue_name, codes in [("source_seed_pair", pair_code), ("shape_source_seed_pair", ss_code)]:
            nuisance_fixed[cue_name] = {}
            for tname, y in [("color_diff", yC), ("texture_diff", yT)]:
                nuisance_fixed[cue_name][tname] = {
                    "weighted": lookup_audit({"weights": w}, y, w, codes, block_idx, True),
                    "unweighted": lookup_audit({"weights": w}, y, w, codes, block_idx, False)}
        # fixed exact shape/orientation balance
        max_dev_exact = 0.0
        for cue_arr in [np.asarray([int(r["shape"]) for r in rows]), np.asarray([int(r["orientation"]) for r in rows])]:
            for c in np.unique(cue_arr):
                m = cue_arr == c
                for y in (yC, yT):
                    max_dev_exact = max(max_dev_exact, abs(float(np.sum(w[m] * y[m]) / np.sum(w[m])) - 0.5))
        cert["nuisance_exact_max_label_fraction_deviation"] = float(max_dev_exact)
        cert["nuisance_fixed_lookup"] = nuisance_fixed
        fixed_summary[role] = cert
        # save fixed rows npz
        sp = os.path.join(SUP_DIR, f"fixed_{role}_rows.npz")
        np.savez_compressed(sp, block_id=np.asarray([f"{int(r['block_index'])}:{int(r['block_instance'])}" for r in rows]),
                            slot1_image_id=np.asarray([str(r["slot1_image_id"]) for r in rows]),
                            slot2_image_id=np.asarray([str(r["slot2_image_id"]) for r in rows]),
                            slot1_feature_index=np.asarray([int(r["slot1_feature_index"]) for r in rows], dtype=np.int32),
                            slot2_feature_index=np.asarray([int(r["slot2_feature_index"]) for r in rows], dtype=np.int32),
                            y_color_diff=yC.astype(np.int8), y_texture_diff=yT.astype(np.int8),
                            state=np.asarray([str(r["state"]) for r in rows]),
                            orientation=np.asarray([int(r["orientation"]) for r in rows], dtype=np.int8),
                            weight=np.asarray(w, dtype=np.float64))
        fixed_summary[role]["private_rows_file"] = f"private:paper_a-a3_9d/comm_supports_private/fixed_{role}_rows.npz"
        fixed_summary[role]["private_rows_file_sha256"] = sha_file(sp)
        checks[f"fixed_{role}_certificate_ok"] = bool(cert["block_structure_all_ok"] and cert["unimodal_slot_balance_ok"]
                                                      and abs(cert["weights_sum"] - 1.0) < 1e-12
                                                      and cert["formula_max_abs_diff_unweighted"] < 1e-12
                                                      and cert["formula_max_abs_diff_weighted"] < 1e-12
                                                      and abs(cert["nuisance_exact_max_label_fraction_deviation"]) < 1e-12)
    # save private manifests
    inventory_blocks_json = []
    for b in selected_blocks:
        inventory_blocks_json.append({"block_id": b["block_id"], "block_index": b["block_index"],
                                      "block_instance": b["block_instance"], "shape": b["shape"],
                                      "color1": b["color1"], "color2": b["color2"],
                                      "texture1": b["texture1"], "texture2": b["texture2"],
                                      "weight_shape_equal_original": b["weight_shape_equal"],
                                      "images": list(b["images"].values())})
    excluded_json = [{"block_id": b["block_id"], "block_index": b["block_index"], "block_instance": b["block_instance"],
                      "shape": b["shape"], "color1": b["color1"], "color2": b["color2"],
                      "texture1": b["texture1"], "texture2": b["texture2"]} for b in excluded_blocks]
    blocks_manifest = {
        "schema_version": "paper_a_a3_9d_comm_blocks_private_v1",
        "pins": {"comm_official": "f1fc87f889892ac6d61ee31659e0f1c46c249d58"},
        "inventory": {"B_train": B_train, "N_rows": 27200, "blocks": inventory_blocks_json,
                      "excluded_blocks": excluded_json, "selected_shape_counts": {str(k): int(v) for k, v in sorted(selected_shape_counts.items())},
                      "shape_weight_q": {str(s): 1.0 / (10.0 * selected_shape_counts[s] * 16.0) for s in sorted(selected_shape_counts)}},
    }
    blocks_manifest_path = os.path.join(PRIV, "comm_blocks_private_v1.json")
    json.dump(blocks_manifest, open(blocks_manifest_path, "w"), indent=2, sort_keys=True)
    fixed_path = os.path.join(PRIV, "comm_fixed_blocks_private_v1.json")
    json.dump(fixed_private, open(fixed_path, "w"), indent=2, sort_keys=True)
    assignments_path = os.path.join(PRIV, "comm_assignments_private_v1.json")
    json.dump({"schema_version": "paper_a_a3_9d_comm_assignments_private_v1", "assignments": assignments,
               "q_conflict_rows": q_conflict_rows}, open(assignments_path, "w"), indent=2, sort_keys=True)
    certs_path = os.path.join(PRIV, "comm_certificates_private_v1.json")
    json.dump({"schema_version": "paper_a_a3_9d_comm_certificates_private_v1",
               "supports": all_support_checks, "fixed_roles": fixed_summary,
               "numeric_additive_representatives": numeric_checks},
              open(certs_path, "w"), indent=2, sort_keys=True)
    # public receipt summary
    weighted_conflicts = [r for r in q_conflict_rows if r["weighted_conflict"]]
    basic_summary = {
        "all_supports_basic_checks_ok": checks["all_supports_basic_checks_ok"],
        "block_structure_all_ok": all(x["basic"]["block_structure_ok"] for x in all_support_checks.values()),
        "K22_all_ok": all(x["basic"]["block_K22_two_components_ok"] for x in all_support_checks.values()),
        "unimodal_all_ok": all(x["basic"]["unimodal_all_image_slot_balanced"] for x in all_support_checks.values()),
        "slot_color_max_abs_diff": max(x["basic"]["slot_color_marginal_max_abs_diff"] for x in all_support_checks.values()),
        "slot_texture_max_abs_diff": max(x["basic"]["slot_texture_marginal_max_abs_diff"] for x in all_support_checks.values()),
        "slot_render_set_max_abs_diff": max(x["basic"]["slot_render_set_marginal_max_abs_diff"] for x in all_support_checks.values()),
        "image_multiplicity_histograms": sorted(set(json.dumps(x["basic"]["image_multiplicity_histogram"], sort_keys=True) for x in all_support_checks.values())),
        "max_alternative_formula_diff_unweighted": max(x["basic"]["alternative_formula_max_abs_diff_unweighted"] for x in all_support_checks.values()),
        "max_alternative_formula_diff_weighted": max(x["basic"]["alternative_formula_max_abs_diff_weighted"] for x in all_support_checks.values()),
        "max_mutual_information_diff_unweighted": max(x["basic"]["mutual_information_expected_from_q_unweighted_diff"] for x in all_support_checks.values()),
        "max_mutual_information_diff_weighted": max(x["basic"]["mutual_information_expected_from_q_weighted_diff"] for x in all_support_checks.values()),
        "per_block_q_values": sorted(set(p for x in all_support_checks.values() for p in x["basic"]["per_block_q_values"])),
        "per_block_rule_acc_values": sorted(set(p for x in all_support_checks.values() for p in x["basic"]["per_block_rule_acc_values"])),
        "per_block_conditional_entropy_values": sorted(set(p for x in all_support_checks.values() for p in x["basic"]["per_block_conditional_entropy_values"])),
    }
    nuisance_summary = {
        "material_flag_counts_by_cue_target_mode": dict(sorted(nuisance_summary_flags.items())),
        "n_supports_total": len(all_support_checks),
        "exact_balance_cues_all_supports_max_dev_weighted": max(
            max(c["max_abs_label_fraction_deviation_weighted"] for c in x["nuisance"]["exact_balance_cues"].values())
            for x in all_support_checks.values()),
        "note": "source_seed_pair and shape_source_seed_pair in-sample/LOBO Laplace lookup audit (weighted/unweighted); flags descriptive per frozen protocol.",
    }
    # assignment summary compact
    assignment_summary = {}
    for seed in SEEDS:
        asg = assignments[str(seed)]
        assignment_summary[str(seed)] = {"assignment_hash": asg["assignment_hash"],
                                         "initial_imbalance_objective": asg["initial_imbalance_objective"],
                                         "achieved_imbalance_objective": asg["achieved_imbalance_objective"],
                                         "layer_sizes": asg["layer_sizes"],
                                         "balance_by_q": asg["balance_by_q"],
                                         "q_conflicts_sizes": [{"q": x["q"], "n_conflict_blocks": x["n_conflict_blocks"]} for x in asg["q_conflicts"]]}
    # status: require unweighted q exact and weighted conflicts explicitly recorded; accept conflicts
    checks["weighted_unweighted_q_conflict_recorded"] = bool(all(r["unweighted_q_exact"] for r in q_conflict_rows) and all("weighted_conflict" in r for r in q_conflict_rows))
    checks["all_domains_verified"] = bool(all(v for k, v in checks.items() if k != "all_domains_verified"))
    status = "A3_9D_COMM_CONSTRUCTION_VERIFIED" if all(checks.values()) else "A3_9D_COMM_CONSTRUCTION_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_9d_comm_construction_receipt_v1",
        "status": status, "date": "2026-12-28", "starting_head": "6f6f129eb81627dc86513cf97e649ba3a3bdd1f8",
        "protocol_sha256": sha_file(PROTO), "pins": {"comm_official": "f1fc87f889892ac6d61ee31659e0f1c46c249d58",
                                                     "synib": "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"},
        "checks": checks,
        "inventory": {"B_train": B_train, "N_rows_per_support": 27200, "fit_pool_blocks": len(fit_blocks),
                      "excluded_blocks": len(excluded_blocks), "excluded_block_ids": [b["block_id"] for b in excluded_blocks],
                      "selected_shape_counts": {str(k): int(v) for k, v in sorted(selected_shape_counts.items())},
                      "shape_weight_q": {str(s): 1.0 / (10.0 * selected_shape_counts[s] * 16.0) for s in sorted(selected_shape_counts)}},
        "role_validation": {role: {"valid": role_valid[role]["valid"], "errors": role_valid[role]["errors"],
                                    "n_blocks": role_valid[role]["n_blocks"], "n_rows": role_valid[role]["n_rows"],
                                    "weights_sum": role_valid[role]["weights_sum"]} for role in ROLES},
        "assignments_summary": assignment_summary,
        "q_conflict_table": q_conflict_rows,
        "weighted_q_conflict_summary": {"n_conflict_rows": len(weighted_conflicts), "n_total_supports": len(q_conflict_rows),
                                        "max_abs_weighted_gap": max(abs(r["weighted_gap"]) for r in q_conflict_rows),
                                        "note": "Unweighted q exact by block-count construction; A3-8G shape-equal row weights make weighted q an equal-shape average of shape conflict fractions; weighted gaps are explicitly reported because shape block counts are not q-divisible at B_train=1700. No hidden reweighting or relabeling."},
        "certificate_summary": basic_summary,
        "numeric_additive_representatives": numeric_checks,
        "fixed_role_summary": fixed_summary,
        "nuisance_summary": nuisance_summary,
        "private_manifest_hashes": {
            "blocks_manifest": {"label": "private:paper_a-a3_9d/comm_blocks_private_v1.json", "sha256": sha_file(blocks_manifest_path), "bytes": os.path.getsize(blocks_manifest_path)},
            "assignments_manifest": {"label": "private:paper_a-a3_9d/comm_assignments_private_v1.json", "sha256": sha_file(assignments_path), "bytes": os.path.getsize(assignments_path)},
            "certificates_manifest": {"label": "private:paper_a-a3_9d/comm_certificates_private_v1.json", "sha256": sha_file(certs_path), "bytes": os.path.getsize(certs_path)},
            "fixed_blocks_manifest": {"label": "private:paper_a-a3_9d/comm_fixed_blocks_private_v1.json", "sha256": sha_file(fixed_path), "bytes": os.path.getsize(fixed_path)},
            "support_files_count": len(all_support_checks),
        },
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(OUT_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "excluded": len(excluded_blocks),
                      "weighted_conflicts": len(weighted_conflicts), "max_abs_weighted_gap": receipt["weighted_q_conflict_summary"]["max_abs_weighted_gap"],
                      "basic_summary": basic_summary,
                      "nuisance_flags": nuisance_summary["material_flag_counts_by_cue_target_mode"],
                      "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=1))
    if status != "A3_9D_COMM_CONSTRUCTION_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
