"""A3-8G outcome-blind fully crossed same-shape block feasibility and certificates."""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import lil_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE8F = os.path.join(DATA, "paper_a-a3_8f")
STAGE = os.path.join(DATA, "paper_a-a3_8g")
QDIR = os.path.join(STAGE, "blocks")
OUT = os.path.join(R, "A3_8G_FEASIBILITY_RECEIPT.json")
ROLES = ["fit", "selection", "calibration", "evaluation"]
COMM_SEEDS = [42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042]
EXPECTED_COMMIT = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
TARGETS = ["color_diff", "texture_diff"]
STATES = ["00", "01", "10", "11"]

# Prespecified outcome-blind feasibility thresholds (frozen before any model outcomes)
THRESHOLDS = {
    "fit": {"min_total": 800, "min_per_shape": 60},
    "selection": {"min_total": 200, "min_per_shape": 12},
    "calibration": {"min_total": 200, "min_per_shape": 12},
    "evaluation": {"min_total": 80, "min_per_shape": 6},
    "all_shapes": 10,
    "min_colors": 8,
    "min_textures": 8,
}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def solve_block_packing(caps, shape, role, time_limit=120.0):
    """Max disjoint same-shape 2-color x 2-texture blocks with cell render-pair capacities."""
    rects = []
    for t1, t2 in itertools.combinations(range(10), 2):
        for c1, c2 in itertools.combinations(range(10), 2):
            if all(caps.get((t, c), 0) > 0 for t, c in [(t1, c1), (t1, c2), (t2, c1), (t2, c2)]):
                rects.append((t1, t2, c1, c2))
    n = len(rects)
    total_cells = int(sum(caps.values()))
    upper = total_cells // 4
    if n == 0:
        return {"shape": shape, "role": role, "cell_pairs": total_cells, "variables": 0,
                "upper_bound": upper, "optimum": 0, "certified": True, "status": -1,
                "message": "no blocks", "rects": [], "x": [], "time_s": 0.0, "mip_gap": 0.0}
    rows = {tc: i for i, tc in enumerate(itertools.product(range(10), range(10)))}
    A = lil_matrix((100, n), dtype=float)
    ub = np.array([caps.get(tc, 0) for tc in itertools.product(range(10), range(10))], dtype=float)
    for j, (t1, t2, c1, c2) in enumerate(rects):
        for tc in [(t1, c1), (t1, c2), (t2, c1), (t2, c2)]:
            A[rows[tc], j] = 1.0
    st = time.time()
    res = milp(c=np.full(n, -1.0), integrality=np.ones(n), bounds=Bounds(0.0, float(max(1.0, ub.max()))),
               constraints=LinearConstraint(A.tocsr(), -np.inf, ub),
               options={"presolve": True, "mip_rel_gap": 0.0, "time_limit": float(time_limit)})
    dt = time.time() - st
    if res.x is None or res.fun is None:
        raise RuntimeError(f"MILP no solution {role} shape{shape}: {res.message}")
    x = np.rint(res.x).astype(int)
    usage = np.asarray(A.tocsr() @ x).ravel()
    feas = bool(np.all(x >= 0) and np.all(usage <= ub + 1e-9))
    obj = int(round(-res.fun)); int_obj = int(x.sum())
    gap = float(getattr(res, "mip_gap", float("nan")))
    certified = bool(feas and res.status == 0 and obj == int_obj and (abs(gap) <= 1e-9 or int_obj == upper))
    return {"shape": shape, "role": role, "cell_pairs": total_cells, "variables": n,
            "upper_bound": upper, "optimum": obj, "certified": certified,
            "status": int(res.status), "message": str(res.message),
            "rects": rects, "x": x.tolist(), "time_s": dt, "mip_gap": gap}


def make_block_manifest(role, blocks, feature_lookup, n_blocks_by_shape):
    rows = []
    n_shapes = 10
    for bid, b in enumerate(blocks):
        c1, c2, t1, t2 = b["c1"], b["c2"], b["t1"], b["t2"]
        assert c1 < c2 and t1 < t2
        cells = [("A", t1, c1), ("B", t1, c2), ("C", t2, c1), ("D", t2, c2)]
        # deterministic cross-render pairs: R0 (render 0) x R1 (render 1), 4x4 = 16 pairs
        w = 1.0 / (n_shapes * n_blocks_by_shape[b["shape"]] * 32.0)
        for idx0, (code0, tx0, co0) in enumerate(cells):
            for idx1, (code1, tx1, co1) in enumerate(cells):
                pair_index = idx0 * 4 + idx1
                y_color = int(co0 != co1)
                y_texture = int(tx0 != tx1)
                state = f"{y_color}{y_texture}"
                img0 = b["images"][code0]["r0"]
                img1 = b["images"][code1]["r1"]
                for orientation in (0, 1):
                    if orientation == 0:
                        s1, s2 = img0, img1
                        side1, side2 = 0, 1
                        cell1, cell2 = code0 + "0", code1 + "1"
                    else:
                        s1, s2 = img1, img0
                        side1, side2 = 1, 0
                        cell1, cell2 = code1 + "1", code0 + "0"
                    rows.append({
                        "row_index": len(rows), "role": role, "block_index": bid,
                        "block_instance": int(b["instance"]),
                        "shape": int(b["shape"]), "color1": int(c1), "color2": int(c2),
                        "texture1": int(t1), "texture2": int(t2),
                        "pair_index": int(pair_index), "orientation": int(orientation),
                        "slot1_render_set": int(side1), "slot2_render_set": int(side2),
                        "slot1_cell_code": cell1, "slot2_cell_code": cell2,
                        "slot1_color": int(co0 if orientation == 0 else co1),
                        "slot2_color": int(co1 if orientation == 0 else co0),
                        "slot1_texture": int(tx0 if orientation == 0 else tx1),
                        "slot2_texture": int(tx1 if orientation == 0 else tx0),
                        "slot1_image_id": s1, "slot2_image_id": s2,
                        "slot1_feature_index": int(feature_lookup[s1]),
                        "slot2_feature_index": int(feature_lookup[s2]),
                        "y_color_diff": int(y_color), "y_texture_diff": int(y_texture),
                        "y_color": int(y_color), "y_texture": int(y_texture),
                        "state": state,
                        "weight_shape_equal": float(w),
                    })
    return rows


def validate_block_manifest(role, rows, blocks, attrs, feature_lookup, n_blocks_by_shape):
    errors = []
    if len(rows) != len(blocks) * 32:
        errors.append("row_count")
    by_block = collections.defaultdict(list)
    for r in rows:
        by_block[int(r["block_index"])].append(r)
        if r["role"] != role:
            errors.append("role")
        h1, h2 = r["slot1_image_id"], r["slot2_image_id"]
        if h1 == h2:
            errors.append("same_image_slot")
        if feature_lookup.get(h1) != r["slot1_feature_index"] or feature_lookup.get(h2) != r["slot2_feature_index"]:
            errors.append("feature_lookup")
    if len(by_block) != len(blocks):
        errors.append("block_count")
    used_all = set()
    cert = {"rows": len(rows), "blocks": len(blocks), "four_state_rows_each_block": True,
            "cross_render_complete": True, "unimodal_balance": True,
            "disjoint_blocks": True, "same_shape_ordered_nuisance": True}
    for bid, rr in by_block.items():
        if len(rr) != 32:
            errors.append("block_rows_not32"); continue
        b = blocks[bid]
        sh, c1, c2, t1, t2 = int(b["shape"]), int(b["c1"]), int(b["c2"]), int(b["t1"]), int(b["t2"])
        if not (c1 < c2 and t1 < t2):
            errors.append("ordered_axes")
        # 8 distinct images = 4 cells x 2 renders
        imgs_rect = set()
        for r in rr:
            imgs_rect.add(r["slot1_image_id"]); imgs_rect.add(r["slot2_image_id"])
        if len(imgs_rect) != 8:
            cert["four_state_rows_each_block"] = False; errors.append("not_8_images")
        if used_all & imgs_rect:
            cert["disjoint_blocks"] = False; errors.append("overlap_blocks")
        used_all |= imgs_rect
        # verify 4 cells each have exactly 2 distinct render images
        block_images = {}
        for code, tx, co in [("A", t1, c1), ("B", t1, c2), ("C", t2, c1), ("D", t2, c2)]:
            cand = {h for h in imgs_rect if attrs[h] == (sh, tx, co)}
            if len(cand) != 2:
                errors.append("cell_renders_not2")
                block_images[code] = set()
            else:
                block_images[code] = cand
            for r in rr:
                if r["slot1_image_id"] in cand:
                    if (r["slot1_color"], r["slot1_texture"]) != (co, tx):
                        errors.append("slot_attr_mismatch")
                if r["slot2_image_id"] in cand:
                    if (r["slot2_color"], r["slot2_texture"]) != (co, tx):
                        errors.append("slot_attr_mismatch")
        # verify 16 unordered cross-render pairs each orientation; render0/render1 from cell code
        # derive R0 and R1 image sets by slot_render_set occurrence
        pair_seen = {}
        for r in rr:
            key = (int(r["pair_index"]), int(r["orientation"]))
            if key in pair_seen:
                errors.append("duplicate_pair_orientation")
            pair_seen[key] = r
            if int(r["orientation"]) == 0:
                if int(r["slot1_render_set"]) != 0 or int(r["slot2_render_set"]) != 1:
                    cert["cross_render_complete"] = False
            else:
                if int(r["slot1_render_set"]) != 1 or int(r["slot2_render_set"]) != 0:
                    cert["cross_render_complete"] = False
            a1 = attrs[r["slot1_image_id"]]; a2 = attrs[r["slot2_image_id"]]
            yc = int(a1[2] != a2[2]); yt = int(a1[1] != a2[1])
            if int(r["y_color_diff"]) != yc or int(r["y_texture_diff"]) != yt:
                errors.append("label_mismatch")
            if r["state"] != f"{yc}{yt}":
                errors.append("state_code")
            # per-row shape constant
            if r["shape"] != sh or r["color1"] != c1 or r["color2"] != c2 or r["texture1"] != t1 or r["texture2"] != t2:
                errors.append("block_attr_mismatch")
        if len(pair_seen) != 32:
            cert["cross_render_complete"] = False
            errors.append("pair_orientation_count")
        # each pair orientation0 has counterpart orientation1 same unordered pair/labels; cross render complete K4,4
        unordered = set()
        for r in rr:
            if int(r["orientation"]) == 0:
                unordered.add((r["slot1_image_id"], r["slot2_image_id"]))
        if len(unordered) != 16:
            cert["cross_render_complete"] = False
        # verify K4,4 structure: four R0 images (slot1 in orientation0) x four R1 images (slot2 in orientation0)
        R0 = sorted(set(r["slot1_image_id"] for r in rr if int(r["orientation"]) == 0 and int(r["slot1_render_set"]) == 0))
        R1 = sorted(set(r["slot2_image_id"] for r in rr if int(r["orientation"]) == 0 and int(r["slot2_render_set"]) == 1))
        if len(R0) != 4 or len(R1) != 4 or unordered != set(itertools.product(R0, R1)):
            cert["cross_render_complete"] = False
            errors.append("not_K4_4")
        # state counts 8 each
        st = collections.Counter(r["state"] for r in rr)
        if dict(st) != {s: 8 for s in STATES}:
            cert["four_state_rows_each_block"] = False
            errors.append("state_counts")
        # target balance and weight sums
        for target, ykey in [("color", "y_color"), ("texture", "y_texture")]:
            ys = [int(r[ykey]) for r in rr]
            if sum(ys) != 16:
                errors.append("target_balance")
            wsum = sum(float(r["weight_shape_equal"]) for r in rr)
            expected = 1.0 / (10.0 * n_blocks_by_shape[sh])  # per block per target 32 rows x w
            if abs(wsum - expected) > 1e-12:
                errors.append("weight_sum")
        # per-image and per-slot target balance (unimodal/nuisance independence)
        for im in imgs_rect:
            for ykey in ("y_color", "y_texture"):
                labs = [int(r[ykey]) for r in rr if im in (r["slot1_image_id"], r["slot2_image_id"])]
                if len(labs) != 8 or sum(labs) != 4:
                    cert["unimodal_balance"] = False; errors.append("image_balance")
                for slot in ("slot1_image_id", "slot2_image_id"):
                    ll = [int(r[ykey]) for r in rr if r[slot] == im]
                    if len(ll) != 4 or sum(ll) != 2:
                        cert["unimodal_balance"] = False; errors.append("slot_balance")
    # Certify conjunction/shared bounds algebraically on the balanced 4 states
    # state -> (y_color, y_texture)
    labels_by_state = {s: (int(s[0]), int(s[1])) for s in STATES}
    conj_pred = {"00": 0, "01": 0, "10": 0, "11": 1}
    conj_correct = sum(sum(int(conj_pred[s] == y) for y in labels_by_state[s]) for s in STATES)
    conj_mean_acc = conj_correct / (4 * 2)
    max_shared_correct = 0
    for s, ys in labels_by_state.items():
        if ys[0] == ys[1]:
            max_shared_correct += 2
        else:
            max_shared_correct += 1  # any fixed prediction gets one of two opposite labels
    max_shared_acc = max_shared_correct / (4 * 2)
    # shared mean NLL lower bound: opposite-label states minimum average BCE = ln2; equal states 0
    min_mean_nll = sum((0.0 if ys[0] == ys[1] else math.log(2.0)) for ys in labels_by_state.values()) / 4.0
    cert["conjunction_mean_accuracy"] = float(conj_mean_acc)
    cert["shared_task_agnostic_max_mean_accuracy"] = float(max_shared_acc)
    cert["shared_task_agnostic_min_mean_nll"] = float(min_mean_nll)
    cert["conjunction_accuracy_75pct"] = bool(abs(conj_mean_acc - 0.75) < 1e-12)
    cert["shared_accuracy_le_75pct"] = bool(max_shared_acc <= 0.75 + 1e-12)
    cert["shared_mean_nll_ge_ln2_over_2"] = bool(min_mean_nll >= math.log(2.0) / 2 - 1e-12)
    return len(errors) == 0, cert, errors[:10]


def additive_block_certificate():
    """Numerically certify ADD2-style additive NLL>=ln2 per target over a generic block.

    Uses arbitrary per-image slot functions f(slot1 image), g(slot2 image) on the exact 8-image
    block cross-render 32-row layout; minimize mean logistic loss separately for color_diff and
    texture_diff.
    """
    cells = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (0, 1), (1, 0), (1, 1)]
    rows = []
    for i in range(4):
        for j in range(4, 8):
            ci, ti = cells[i]; cj, tj = cells[j]
            yc = int(ci != cj); yt = int(ti != tj)
            rows.append((i, j, yc, yt)); rows.append((j, i, yc, yt))
    result = {}
    for target, col in [("color_diff", 2), ("texture_diff", 3)]:
        def loss(p):
            f = p[:8]; g = p[8:]
            tot = 0.0
            for row in rows:
                i, j = row[0], row[1]; y = row[col]
                s = f[i] + g[j]
                tot += math.log1p(math.exp(-abs(s))) + max(s, 0.0) - y * s
            return tot / len(rows)
        best = 1e9
        for seed in range(5):
            rng = np.random.default_rng(seed)
            res = minimize(loss, rng.normal(0, 1, 16), method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
            best = min(best, float(res.fun))
        result[target] = {"min_mean_nll": best, "ln2": math.log(2.0),
                          "diff_from_ln2": best - math.log(2.0),
                          "certified_ge_ln2_tol_1e-8": bool(best >= math.log(2.0) - 1e-8)}
    return result


def main():
    t0 = time.time(); cpu0 = time.process_time()
    os.makedirs(QDIR, exist_ok=True)
    checks = {}; details = {}
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/codex/acmmm-audit"], cwd=WORKTREE, text=True).split()[0]
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    checks["clean_tree_remote"] = bool(head == remote and tracked == "")
    details["starting_head"] = head
    # reuse verified A3-8F content-deduped unique cache and split rule
    fz = np.load(os.path.join(STAGE8F, "coMM_content_unique_features_private_v1.npz"))
    unique_ids = [str(x) for x in fz["image_hash"]]
    attrs = {h: (int(s), int(t), int(c)) for h, s, t, c in zip(unique_ids, fz["shape"], fz["texture"], fz["color"])}
    source_seed = {h: int(s) for h, s in zip(unique_ids, fz["source_seed"])}
    features = fz["features"].astype(np.float32)
    feature_lookup = {h: i for i, h in enumerate(unique_ids)}
    feas8f = json.load(open(os.path.join(R, "A3_8F_FEASIBILITY_RECEIPT.json")))
    # Reconstruct original A3-8F split from content cache origin metadata and the frozen (shape,color) hash-sort rule.
    train_by_sc = collections.defaultdict(list)
    origin_path = os.path.join(STAGE8F, "content_hash_origin_private_v1.json")
    origin = json.load(open(origin_path))
    for h in unique_ids:
        if origin[h]["split"] == "train":
            s, t, c = attrs[h]
            train_by_sc[(s, c)].append(h)
    role_of = {}
    for (sh, co), hs in sorted(train_by_sc.items()):
        hs = sorted(hs); n = len(hs)
        n_fit = int(math.floor(0.60 * n)); n_sel_end = int(math.floor(0.80 * n))
        for i, h in enumerate(hs):
            role_of[h] = "fit" if i < n_fit else ("selection" if i < n_sel_end else "calibration")
    for h in unique_ids:
        if origin[h]["split"] == "test":
            role_of[h] = "evaluation"
    role_ids = {role: [h for h in unique_ids if role_of[h] == role] for role in ROLES}
    role_counts = {r: len(v) for r, v in role_ids.items()}
    checks["original_a3_8f_roles_reconstructed"] = bool(
        role_counts == feas8f["details"]["split"]["role_counts"] and
        len(set(role_ids["fit"]) | set(role_ids["selection"]) | set(role_ids["calibration"]) | set(role_ids["evaluation"])) == len(unique_ids))
    details["role_counts"] = role_counts
    # packing per shape/role from cell pairs (each block uses 2 images per cell)
    packing = {}; selected_blocks = {r: [] for r in ROLES}
    for role in ROLES:
        packing[role] = {}
        cell_lists = collections.defaultdict(list)
        for h in role_ids[role]:
            s, t, c = attrs[h]
            cell_lists[(s, t, c)].append(h)
        for k in cell_lists:
            cell_lists[k].sort()
        for shape in range(10):
            caps = {(t, c): len(cell_lists.get((shape, t, c), [])) // 2 for t in range(10) for c in range(10)}
            sol = solve_block_packing(caps, shape, role)
            copies = []
            for j, (t1, t2, c1, c2) in enumerate(sol["rects"]):
                cnt = int(sol["x"][j])
                for inst in range(cnt):
                    copies.append((t1, t2, c1, c2, inst))
            if len(copies) != sol["optimum"]:
                raise RuntimeError("block copy count mismatch")
            ptrs = collections.defaultdict(int); used = set(); chosen = []
            for (t1, t2, c1, c2, inst) in copies:
                images = {}
                for code, (tx, co) in [("A", (t1, c1)), ("B", (t1, c2)), ("C", (t2, c1)), ("D", (t2, c2))]:
                    pair = []
                    for render in (0, 1):
                        idx = ptrs[(shape, tx, co)]
                        h = cell_lists[(shape, tx, co)][idx]
                        ptrs[(shape, tx, co)] += 1
                        assert h not in used
                        used.add(h)
                        pair.append(h)
                    images[code] = {"r0": pair[0], "r1": pair[1]}
                chosen.append({"shape": shape, "t1": t1, "t2": t2, "c1": c1, "c2": c2,
                               "instance": inst, "images": images})
            chosen.sort(key=lambda b: (b["shape"], b["c1"], b["c2"], b["t1"], b["t2"], b["instance"]))
            selected_blocks[role].extend(chosen)
            packing[role][str(shape)] = {
                "cell_pairs": sol["cell_pairs"], "variables": sol["variables"], "upper_bound": sol["upper_bound"],
                "optimum": sol["optimum"], "certified": sol["certified"], "status": sol["status"],
                "mip_gap": sol["mip_gap"], "time_s": sol["time_s"], "selected_blocks": len(chosen),
            }
            print(f"[pack] {role:11s} shape{shape} cells={sol['cell_pairs']:3d} blocks={sol['optimum']:3d} cert={sol['certified']} t={sol['time_s']:.2f}s", flush=True)
    packing_cert = all(v["certified"] for role in packing for v in packing[role].values())
    checks["exact_or_certified_block_packing"] = bool(packing_cert)
    totals = {r: sum(v["optimum"] for v in packing[r].values()) for r in ROLES}
    selected_totals = {r: len(selected_blocks[r]) for r in ROLES}
    details["packing"] = {"per_role_shape": packing, "optimum_totals": totals, "selected_totals": selected_totals}
    # coverage and thresholds
    coverage = {}
    for role in ROLES:
        blocks = selected_blocks[role]
        per_shape = collections.Counter(b["shape"] for b in blocks)
        colors = set(); textures = set()
        for b in blocks:
            colors.add(b["c1"]); colors.add(b["c2"]); textures.add(b["t1"]); textures.add(b["t2"])
        coverage[role] = {"blocks": len(blocks), "shapes": len(per_shape),
                          "colors": len(colors), "textures": len(textures),
                          "min_per_shape": int(min(per_shape.values())) if per_shape else 0,
                          "per_shape": dict(sorted(per_shape.items())),
                          "color_set": sorted(colors), "texture_set": sorted(textures)}
    pass_cover = (
        packing_cert and checks["original_a3_8f_roles_reconstructed"]
        and all(coverage[r]["blocks"] >= THRESHOLDS[r]["min_total"]
                and coverage[r]["min_per_shape"] >= THRESHOLDS[r]["min_per_shape"] for r in ROLES)
        and all(coverage[r]["shapes"] == THRESHOLDS["all_shapes"]
                and coverage[r]["colors"] >= THRESHOLDS["min_colors"]
                and coverage[r]["textures"] >= THRESHOLDS["min_textures"] for r in ROLES)
    )
    checks["coverage_thresholds_met_no_adaptive_relaxation"] = bool(pass_cover)
    details["coverage"] = {"thresholds": THRESHOLDS, "observed": coverage,
                           "decision": "fully_crossed_blocks_constructed" if pass_cover else "INSUFFICIENT_STOP"}
    print("[coverage] blocks", {r: {k: coverage[r][k] for k in ("blocks", "shapes", "colors", "textures", "min_per_shape")} for r in ROLES}, flush=True)
    # write manifests and validate certificates
    manifests = {}; certs = {}; manifest_ok = True
    if pass_cover:
        for role in ROLES:
            nby = collections.Counter(b["shape"] for b in selected_blocks[role])
            rows = make_block_manifest(role, selected_blocks[role], feature_lookup, nby)
            ok, cert, errors = validate_block_manifest(role, rows, selected_blocks[role], attrs, feature_lookup, nby)
            manifest_ok = manifest_ok and ok
            manifest_obj = {
                "schema_version": "paper_a_a3_8g_block_manifest_v1", "role": role,
                "construction": "same-shape block: 2 colors x 2 textures x 2 distinct renders/combination = 8 images; all 16 cross-render comparisons (render0 set x render1 set) plus slot reversal = 32 rows; identical rows for color_diff and texture_diff targets (y_color_diff/y_texture_diff).",
                "rows": rows,
            }
            payload = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")).encode()
            with open(os.path.join(QDIR, f"{role}_blocks.json"), "wb") as fh:
                fh.write(payload)
            manifests[role] = {"path_relative_to_stage": f"blocks/{role}_blocks.json",
                               "sha256": sha_bytes(payload), "bytes": len(payload),
                               "n_blocks": len(selected_blocks[role]), "n_rows": len(rows)}
            certs[role] = {"manifest_certificate": cert, "errors": errors}
            print(f"[manifest] {role} blocks={len(selected_blocks[role])} rows={len(rows)} sha={manifests[role]['sha256'][:12]} ok={ok}", flush=True)
    checks["block_manifests_and_certificates"] = bool(pass_cover and manifest_ok)
    addcert = additive_block_certificate()
    checks["additive_block_nll_ge_ln2_certificate"] = bool(all(v["certified_ge_ln2_tol_1e-8"] for v in addcert.values()))
    cert_shared = certs.get("evaluation", {}).get("manifest_certificate") if pass_cover else None
    checks["conjunction_and_shared_ceiling_certificates"] = bool(
        cert_shared and cert_shared["conjunction_accuracy_75pct"] and cert_shared["shared_accuracy_le_75pct"]
        and cert_shared["shared_mean_nll_ge_ln2_over_2"]) if pass_cover else False
    details["certificates"] = {"additive_block_nll": addcert, "manifest_certificates": certs}
    details["feasibility_thresholds_frozen_before_outcomes"] = True
    # save private roles mapping and summary
    role_map_path = os.path.join(STAGE, "roles_private_v1.json")
    with open(role_map_path, "w") as fh:
        json.dump({"role_of": role_of, "role_counts": role_counts}, fh, separators=(",", ":"), sort_keys=True)
    details["cost"] = {"elapsed_s": time.time() - t0, "cpu_s": time.process_time() - cpu0,
                       "cached_feature_payload_bytes_read": 60111194}
    status = "A3_8G_FEASIBILITY_VERIFIED" if all(checks.values()) else "A3_8G_FEASIBILITY_INSUFFICIENT_STOP"
    receipt = {"schema_version": "paper_a_a3_8g_feasibility_v1", "status": status, "date": "2026-12-27",
               "starting_head": head, "checks": checks, "details": details, "manifests": manifests,
               "elapsed_s": time.time() - t0}
    with open(OUT, "w") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "totals": totals, "selected": selected_totals,
                      "coverage": {r: {k: coverage[r][k] for k in ("blocks", "shapes", "colors", "textures", "min_per_shape")} for r in ROLES},
                      "additive_certificate": addcert}, indent=2))
    if status != "A3_8G_FEASIBILITY_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
