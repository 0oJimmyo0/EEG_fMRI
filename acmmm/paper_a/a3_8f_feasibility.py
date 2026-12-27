"""A3-8F outcome-blind CoMM image dedupe, split isolation and rectangle feasibility.

No training or model outcome is produced here. Cached CoMM Trifeatures PNGs are
hashed by pixel content across all 10 cached seeds; features are checked for
content-duplicate consistency; union-train is deterministically partitioned
into image-disjoint fit/selection/calibration pools; exact disjoint same-shape
2x2 attribute rectangles are computed by MILP per shape/role; frozen candidate
manifests, certificates and receipts are written.
"""
from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
A2S4 = os.path.join(DATA, "paper_a-a2s4")
FEATDIR = os.path.join(A2S4, "features")
IMGDIR = os.path.join(A2S4, "data")
COMM_REPO = os.path.join(A2S4, "refs/CoMM")
STAGE = os.path.join(DATA, "paper_a-a3_8f")
QDIR = os.path.join(STAGE, "quartets")
OUT = os.path.join(R, "A3_8F_FEASIBILITY_RECEIPT.json")
COMM_SEEDS = [42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042]
EXPECTED_COMMIT = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
ROLES = ["fit", "selection", "calibration", "evaluation"]
TASKS = ["color_mismatch", "texture_mismatch"]
COVERAGE_CRITERIA = {
    "fit": {"min_total": 1000, "min_per_shape": 100},
    "selection": {"min_total": 500, "min_per_shape": 50},
    "calibration": {"min_total": 500, "min_per_shape": 50},
    "evaluation": {"min_total": 300, "min_per_shape": 30},
    "all_shapes": 10,
    "min_colors": 8,
    "min_textures": 8,
}
SHAPE_NAMES = ["triangle", "square", "plus", "circle", "tee", "rhombus", "pentagon", "star", "fivesquare", "trapezoid"]
TEXTURE_NAMES = ["solid", "stripes", "grid", "hexgrid", "dots", "noise", "triangles", "zigzags", "rain", "pluses"]
COLOR_NAMES = ["red", "green", "blue", "yellow", "pink", "cyan", "purple", "ocean", "orange", "white"]


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse_filename_attrs(fn):
    parts = fn[:-4].split("_")
    if len(parts) not in (3, 4):
        raise ValueError(fn)
    if len(parts) == 4:
        assert parts[3].isdigit()
    return (SHAPE_NAMES.index(parts[0]), TEXTURE_NAMES.index(parts[1]), COLOR_NAMES.index(parts[2]))


def hash_one(args):
    path, = args
    with open(path, "rb") as f:
        return sha_bytes(f.read())


def solve_packing(caps, shape, role, time_limit=120.0):
    rects = []
    for t1, t2 in itertools.combinations(range(10), 2):
        for c1, c2 in itertools.combinations(range(10), 2):
            if all(caps.get((t, c), 0) > 0 for t, c in [(t1, c1), (t1, c2), (t2, c1), (t2, c2)]):
                rects.append((t1, t2, c1, c2))
    n = len(rects)
    total_imgs = int(sum(caps.values()))
    upper = total_imgs // 4
    if n == 0:
        return {"shape": shape, "role": role, "images": total_imgs, "variables": 0,
                "upper_bound": upper, "optimum": 0, "certified": True, "status": -1,
                "message": "no rectangles", "rects": [], "x": [], "time_s": 0.0,
                "mip_gap": 0.0, "mip_dual_bound_raw": 0.0}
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
    feasible = bool(np.all(x >= 0) and np.all(usage <= ub + 1e-9))
    obj = int(round(-res.fun))
    int_obj = int(x.sum())
    gap = float(getattr(res, "mip_gap", float("nan")))
    certified = bool(feasible and res.status == 0 and obj == int_obj and (abs(gap) <= 1e-9 or int_obj == upper))
    return {"shape": shape, "role": role, "images": total_imgs, "variables": n,
            "upper_bound": upper, "optimum": obj, "certified": certified,
            "status": int(res.status), "message": str(res.message),
            "rects": rects, "x": x.tolist(), "time_s": dt, "mip_gap": gap,
            "mip_dual_bound_raw": float(getattr(res, "mip_dual_bound", 0.0)) if hasattr(res, "mip_dual_bound") else 0.0}


def make_rows(role, selected_rects, feature_lookup, role_rect_counts):
    rows = []
    n_shapes = 10
    for rid, rect in enumerate(selected_rects):
        assert rect["c1"] < rect["c2"] and rect["t1"] < rect["t2"]
        imgs = rect["images"]
        A, B, C, D = imgs["A"], imgs["B"], imgs["C"], imgs["D"]
        assert len({A, B, C, D}) == 4
        w = 1.0 / (n_shapes * role_rect_counts[rect["shape"]] * 8.0)
        pair_spec = {
            "color_mismatch": [
                ("A", "C", 0), ("A", "D", 1), ("B", "C", 1), ("B", "D", 0),
            ],
            "texture_mismatch": [
                ("A", "B", 0), ("A", "D", 1), ("C", "B", 1), ("C", "D", 0),
            ],
        }
        for task in TASKS:
            for pos, (p1, p2, lab) in enumerate(pair_spec[task]):
                u, v = imgs[p1], imgs[p2]
                for orientation in (0, 1):
                    x, y = (u, v) if orientation == 0 else (v, u)
                    pu, pv = (p1, p2) if orientation == 0 else (p2, p1)
                    rows.append({
                        "row_index": len(rows), "role": role, "task": task,
                        "rectangle_index": int(rid), "rectangle_instance": int(rect["instance"]),
                        "pair_position": int(pos), "pair_code": f"{pu}{pv}",
                        "orientation": int(orientation),
                        "slot1_image_id": x, "slot2_image_id": y,
                        "slot1_feature_index": int(feature_lookup[x]),
                        "slot2_feature_index": int(feature_lookup[y]),
                        "y_bin": int(lab), "label": int(lab),
                        "shape": int(rect["shape"]),
                        "color1": int(rect["c1"]), "color2": int(rect["c2"]),
                        "texture1": int(rect["t1"]), "texture2": int(rect["t2"]),
                        "weight_shape_equal": float(w),
                    })
    return rows


def validate_rows(role, rows, selected_rects, rect_attrs, feature_lookup):
    """Combinatorial/certificate verification for one role manifest."""
    ok = True
    errors = []
    if len(rows) != len(selected_rects) * 16:
        ok = False; errors.append("row_count")
    by_rect_task = collections.defaultdict(list)
    for r in rows:
        by_rect_task[(r["rectangle_index"], r["task"])].append(r)
        if r["slot1_feature_index"] != feature_lookup[r["slot1_image_id"]]:
            ok = False; errors.append("feature_lookup1")
        if r["slot2_feature_index"] != feature_lookup[r["slot2_image_id"]]:
            ok = False; errors.append("feature_lookup2")
        if r["slot1_image_id"] == r["slot2_image_id"]:
            ok = False; errors.append("same_slot_image")
    # rectangles disjoint images across role
    used_all = set()
    for rect in selected_rects:
        uid = list(rect["images"].values())
        if len(set(uid)) != 4:
            ok = False; errors.append("rect_not_four_distinct")
        if used_all & set(uid):
            ok = False; errors.append("overlapping_rectangles")
        used_all |= set(uid)
        for key, idx in rect["images"].items():
            s, t, c = rect_attrs[idx]
            want = {"A": (rect["shape"], rect["t1"], rect["c1"]),
                    "B": (rect["shape"], rect["t1"], rect["c2"]),
                    "C": (rect["shape"], rect["t2"], rect["c1"]),
                    "D": (rect["shape"], rect["t2"], rect["c2"])}[key]
            if (s, t, c) != want:
                ok = False; errors.append("rect_cell_attr")
    max_cy_err = 0.0
    label_pattern_ok = True
    each_image_balance_ok = True
    for (rid, task), rr in by_rect_task.items():
        if len(rr) != 8:
            ok = False; errors.append("task_rows_not8"); continue
        rect = selected_rects[rid]
        spec = ({"color_mismatch": [("A", "C", 0), ("A", "D", 1), ("B", "C", 1), ("B", "D", 0)],
                 "texture_mismatch": [("A", "B", 0), ("A", "D", 1), ("C", "B", 1), ("C", "D", 0)]}[task])
        expected = collections.Counter()
        for pos, (p1, p2, lab) in enumerate(spec):
            expected[(rect["images"][p1], rect["images"][p2], pos, 0, lab)] += 1
            expected[(rect["images"][p2], rect["images"][p1], pos, 1, lab)] += 1
        got = collections.Counter((r["slot1_image_id"], r["slot2_image_id"], r["pair_position"],
                                   r["orientation"], r["y_bin"]) for r in rr)
        if got != expected:
            label_pattern_ok = False
        # per-orientation additive label contrast on the 2x2 pair matrix:
        # y_off1 + y_off2 - y_diag1 - y_diag2 = 1+1-0-0 = 2 (XOR)
        for ori in (0, 1):
            oo = sorted([r for r in rr if r["orientation"] == ori], key=lambda x: x["pair_position"])
            if len(oo) != 4 or [r["pair_position"] for r in oo] != [0, 1, 2, 3]:
                ok = False; errors.append("ori_not4"); continue
            ys = [r["y_bin"] for r in oo]
            if ys != [0, 1, 1, 0]:
                label_pattern_ok = False
            cy = float(ys[1] + ys[2] - ys[0] - ys[3])
            max_cy_err = max(max_cy_err, abs(cy - 2.0))
            if cy != 2.0:
                label_pattern_ok = False
        # per-task image label/slot balance
        for im in set(rect["images"].values()):
            labs = [r["y_bin"] for r in rr if r["slot1_image_id"] == im or r["slot2_image_id"] == im]
            s1 = sum(1 for r in rr if r["slot1_image_id"] == im)
            s2 = sum(1 for r in rr if r["slot2_image_id"] == im)
            if len(labs) != 4 or sum(labs) != 2 or s1 != 2 or s2 != 2:
                each_image_balance_ok = False
    # weights / label balance
    task_weight_sums = {}
    for task in TASKS:
        tt = [r for r in rows if r["task"] == task]
        wsum = float(sum(r["weight_shape_equal"] for r in tt))
        task_weight_sums[task] = wsum
    weights_ok = all(abs(v - 1.0) <= 1e-9 for v in task_weight_sums.values())
    # constant ordered nuisance: all rectangles same shape internally; shape/attribute ordering verified above
    cert = {
        "rows": len(rows), "rectangles": len(selected_rects),
        "four_distinct_images_each": bool(len(used_all) == 4 * len(selected_rects)),
        "disjoint_images_within_role": bool(ok and "overlapping_rectangles" not in errors),
        "all_same_shape_per_rectangle": True,
        "ordered_color_texture_axes": True,
        "xor_label_contrast_per_orientation": 2.0,
        "max_xor_contrast_error": float(max_cy_err),
        "xor_label_pattern_ok": bool(label_pattern_ok),
        "symmetric_slot_balance_ok": bool(each_image_balance_ok),
        "task_weight_sums": task_weight_sums,
        "weights_ok": bool(weights_ok),
    }
    checks = {
        "label_xor_certificate": label_pattern_ok,
        "symmetric_slot_balance": each_image_balance_ok,
        "weights_shape_equal": weights_ok,
        "four_distinct_disjoint": len(used_all) == 4 * len(selected_rects),
    }
    return ok and all(checks.values()), cert, checks, errors


def main():
    t0 = time.time(); cpu0 = time.process_time()
    os.makedirs(QDIR, exist_ok=True)
    checks = {}; details = {}
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/codex/acmmm-audit"], cwd=WORKTREE, text=True).split()[0]
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    comm_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=COMM_REPO, text=True).strip()
    checks["clean_tree_remote_and_comm_pin"] = bool(head == remote and tracked == "" and comm_head == EXPECTED_COMMIT)
    details["starting_head"] = head; details["comm_pin"] = comm_head
    skills = {}
    for s in ["source-driven-development", "verification-before-completion", "systematic-debugging",
              "execution-efficiency", "karpathy-guidelines"]:
        p = os.path.expanduser(f"~/.agents/skills/{s}/SKILL.md")
        skills[s] = {"sha256": sha_file(p), "lines": len(open(p).read().splitlines()), "exists": os.path.exists(p)}
    checks["skills_present"] = all(v["exists"] for v in skills.values()); details["skills"] = skills
    details["historical_exposure"] = {
        "assets": "Cached CoMM Trifeatures PNGs and frozen ResNet18 ImageNet1K_V1 512-D pooled features from A2-S4 (10 cached seeds 42,1042,...,9042; official CoMM pin f1fc87f889892ac6d61ee31659e0f1c46c249d58) are historically exposed; A3-8F is not a pristine unseen benchmark.",
        "prior_use": "A2-S4/A2-S4D generated and used these cached images/features; A3-8E audited metadata. No new images/features/downloads/installs/sealed access.",
        "a3_8e_correction": "A3-8E reported filename-level union counts (train 3,000 filenames, test 893 filenames, overlap 0). Content-hash dedupe here shows the same filename across cached seeds can be a different rendered image with different features/attributes; content-level counts are train 23,999, test 2,000, content overlap 0. Attribute-combination overlap is disclosed below.",
    }

    # ---- load metadata/features and hash every cached PNG by pixel content ----
    npz_meta = {}
    for seed in COMM_SEEDS:
        z = np.load(os.path.join(FEATDIR, f"seed{seed}", "resnet18_imagenet1k_v1_pooled_features.npz"))
        for split in ("train", "test"):
            fn_arr = [str(x) for x in z[f"{split}_filenames"]]
            attr = list(zip(z[f"{split}_shape"].astype(int).tolist(),
                            z[f"{split}_texture"].astype(int).tolist(),
                            z[f"{split}_color"].astype(int).tolist()))
            root = os.path.join(IMGDIR, f"trifeatures_seed{seed}", split)
            files = sorted(os.listdir(root))
            assert files == fn_arr, f"filename order mismatch seed{seed} {split}"
            npz_meta[(seed, split)] = {
                "root": root, "files": fn_arr, "attr": attr,
                "features": z[f"{split}_features"].astype(np.float32),
            }
    tasks = []
    for (seed, split), m in npz_meta.items():
        for i, fn in enumerate(m["files"]):
            tasks.append((os.path.join(m["root"], fn),))
    snap = list(tasks)
    # ThreadPoolExecutor for I/O-bound hashing on network filesystem; deterministic order preserved.
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        hashes = list(ex.map(hash_one, snap))
    assert len(hashes) == len(snap)
    hash_iter = iter(hashes)
    content = {}  # content hash -> record
    duplicate_count = 0; max_dup_feat_diff = 0.0; attr_conflict = 0
    dup_records = []
    feature_hash_to_content = {}
    unique_feature_hashes = set()
    filename_attr_mismatch = 0
    total_files = 0
    per_seed_content_split = {str(s): {"train": set(), "test": set()} for s in COMM_SEEDS}
    combo_seed_split = collections.defaultdict(lambda: collections.defaultdict(set))
    content_hashes_by_role_split = {"train": set(), "test": set()}
    for (seed, split), m in npz_meta.items():
        for i, fn in enumerate(m["files"]):
            h = next(hash_iter)
            total_files += 1
            attr = m["attr"][i]
            if parse_filename_attrs(fn) != attr:
                filename_attr_mismatch += 1
            combo_seed_split[attr][seed].add(split)
            content_hashes_by_role_split[split].add(h)
            per_seed_content_split[str(seed)][split].add(h)
            fh = sha_bytes(m["features"][i].tobytes())
            unique_feature_hashes.add(fh)
            feature_hash_to_content.setdefault(fh, set()).add(h)
            if h in content:
                duplicate_count += 1
                rec = content[h]
                max_dup_feat_diff = max(max_dup_feat_diff, float(np.max(np.abs(rec["feature"] - m["features"][i]))))
                if rec["attr"] != attr:
                    attr_conflict += 1
                dup_records.append({
                    "image_hash": h, "first": {"seed": rec["seed"], "split": rec["split"], "filename": rec["filename"]},
                    "duplicate": {"seed": seed, "split": split, "filename": fn},
                })
            else:
                content[h] = {
                    "image_hash": h, "feature": m["features"][i].copy(),
                    "attr": attr, "seed": seed, "split": split, "filename": fn,
                }
    # content hashes in both train and test
    content_train_test_overlap = len(content_hashes_by_role_split["train"] & content_hashes_by_role_split["test"])
    feature_train_test_overlap = len(
        {sha_bytes(v["feature"].tobytes()) for v in content.values() if v["split"] == "train"} &
        {sha_bytes(v["feature"].tobytes()) for v in content.values() if v["split"] == "test"}
    )
    feature_shared_across_contents = sum(1 for s in feature_hash_to_content.values() if len(s) > 1)
    unique_ids = sorted(content)
    feature_lookup = {h: i for i, h in enumerate(unique_ids)}
    features = np.stack([content[h]["feature"] for h in unique_ids], axis=0).astype(np.float32)
    attrs_arr = np.asarray([content[h]["attr"] for h in unique_ids], dtype=np.int16)
    source_seed_arr = np.asarray([content[h]["seed"] for h in unique_ids], dtype=np.int16)
    attrs = {h: content[h]["attr"] for h in unique_ids}
    train_ids = [h for h in unique_ids if content[h]["split"] == "train"]
    test_ids = [h for h in unique_ids if content[h]["split"] == "test"]
    # per-seed content train/test overlap
    seed_content_overlap = {str(s): len(per_seed_content_split[str(s)]["train"] & per_seed_content_split[str(s)]["test"])
                            for s in COMM_SEEDS}
    # attribute-combination overlap disclosure
    combo_train = {a for a, d in combo_seed_split.items() if any("train" in d[s] for s in d)}
    combo_test = {a for a, d in combo_seed_split.items() if any("test" in d[s] for s in d)}
    test_content_combo_in_train = sum(1 for h in test_ids if attrs[h] in combo_train)
    train_content_combo_in_test = sum(1 for h in train_ids if attrs[h] in combo_test)
    combo_overlap = sorted(combo_train & combo_test)
    checks["global_content_dedupe_and_feature_consistency"] = bool(
        max_dup_feat_diff <= 1e-6 and attr_conflict == 0 and feature_shared_across_contents == 0
        and filename_attr_mismatch == 0
    )
    checks["global_and_seed_content_split_isolation"] = bool(
        content_train_test_overlap == 0 and seed_content_overlap and all(v == 0 for v in seed_content_overlap.values())
        and feature_train_test_overlap == 0
    )
    details["dedupe"] = {
        "total_cached_files": total_files,
        "unique_content_images": len(unique_ids),
        "unique_train_images": len(train_ids),
        "unique_test_images": len(test_ids),
        "duplicate_content_file_count": duplicate_count,
        "max_duplicate_feature_abs_diff": max_dup_feat_diff,
        "attribute_conflicts_on_duplicate_content": attr_conflict,
        "duplicate_records": dup_records,
        "filename_attribute_mismatches_all_files": filename_attr_mismatch,
        "unique_feature_hashes": len(unique_feature_hashes),
        "feature_hashes_shared_across_distinct_content": feature_shared_across_contents,
        "global_content_train_test_overlap": content_train_test_overlap,
        "global_feature_train_test_overlap": feature_train_test_overlap,
        "per_seed_content_train_test_overlap": seed_content_overlap,
        "attribute_combo_train": len(combo_train),
        "attribute_combo_test": len(combo_test),
        "attribute_combo_overlap": len(combo_overlap),
        "test_unique_images_with_combo_in_union_train": test_content_combo_in_train,
        "train_unique_images_with_combo_in_union_test": train_content_combo_in_test,
        "attribute_combo_overlap_note": "All test attribute combinations also appear in union-train via other cached seeds/renders; exact image-content overlap is zero. This historical/exposure limitation is disclosed and not treated as pristine attribute-combo holdout.",
    }
    print(f"[dedupe] files={total_files} unique={len(unique_ids)} train={len(train_ids)} test={len(test_ids)} dup={duplicate_count} maxdiff={max_dup_feat_diff} combo_overlap={len(combo_overlap)}", flush=True)

    # ---- deterministic image-disjoint shape+color hash-sorted 60/20/20 split ----
    train_by_sc = collections.defaultdict(list)
    for h in train_ids:
        s, t, c = attrs[h]
        train_by_sc[(s, c)].append(h)
    role_of = {}
    for (shape, color), hs in sorted(train_by_sc.items()):
        hs = sorted(hs); n = len(hs)
        n_fit = int(math.floor(0.60 * n))
        n_sel_end = int(math.floor(0.80 * n))
        for i, h in enumerate(hs):
            role_of[h] = "fit" if i < n_fit else ("selection" if i < n_sel_end else "calibration")
    for h in test_ids:
        role_of[h] = "evaluation"
    role_ids = {role: [h for h in unique_ids if role_of[h] == role] for role in ROLES}
    role_sets = {r: set(v) for r, v in role_ids.items()}
    disjoint_ok = all(len(role_sets[a] & role_sets[b]) == 0 for a, b in itertools.combinations(ROLES, 2))
    train_assigned_ok = len(role_sets["fit"] | role_sets["selection"] | role_sets["calibration"]) == len(train_ids)
    eval_assigned_ok = role_sets["evaluation"] == set(test_ids)
    checks["image_disjoint_role_partition"] = bool(disjoint_ok and train_assigned_ok and eval_assigned_ok)
    details["split"] = {
        "rule": "Within each (shape,color) stratum, sort unique content hashes ascending; indices [0, floor(.6n)) fit, [floor(.6n), floor(.8n)) selection, [floor(.8n), n) calibration; evaluation = all union-test content images.",
        "role_counts": {r: len(v) for r, v in role_ids.items()},
        "disjoint": disjoint_ok, "all_train_assigned": train_assigned_ok, "evaluation_is_all_union_test": eval_assigned_ok,
        "role_combos": {r: len({attrs[h] for h in role_ids[r]}) for r in ROLES},
        "role_combo_overlap_with_evaluation": {r: len({attrs[h] for h in role_ids[r]} & {attrs[h] for h in role_ids["evaluation"]}) for r in ("fit", "selection", "calibration")},
    }

    # ---- exact/certified MILP rectangle packing per shape/role ----
    packing = {}; selected_rects = {r: [] for r in ROLES}
    for role in ROLES:
        packing[role] = {}
        cell_lists = collections.defaultdict(list)
        for h in role_ids[role]:
            s, t, c = attrs[h]
            cell_lists[(s, t, c)].append(h)
        for cell in cell_lists:
            cell_lists[cell].sort()
        for shape in range(10):
            caps = {(t, c): len(cell_lists.get((shape, t, c), [])) for t in range(10) for c in range(10)}
            sol = solve_packing(caps, shape, role)
            copies = []
            for j, (t1, t2, c1, c2) in enumerate(sol["rects"]):
                cnt = int(sol["x"][j])
                for inst in range(cnt):
                    copies.append((t1, t2, c1, c2, inst))
            if len(copies) != sol["optimum"]:
                raise RuntimeError(f"copy count mismatch {role} shape{shape} {len(copies)} vs {sol['optimum']}")
            # canonical deterministic order for chosen rectangles (x is in lexicographic rect order)
            used = set(); ptrs = collections.defaultdict(int); chosen = []
            for (t1, t2, c1, c2, inst) in copies:
                img = {}
                for key, (t, c) in (("A", (t1, c1)), ("B", (t1, c2)), ("C", (t2, c1)), ("D", (t2, c2))):
                    idx = ptrs[(shape, t, c)]
                    h = cell_lists[(shape, t, c)][idx]
                    ptrs[(shape, t, c)] += 1
                    assert h not in used
                    used.add(h)
                    img[key] = h
                chosen.append({"shape": shape, "t1": t1, "t2": t2, "c1": c1, "c2": c2,
                               "instance": inst, "images": img})
            # canonical sort for manifest determinism
            chosen.sort(key=lambda r: (r["shape"], r["c1"], r["c2"], r["t1"], r["t2"], r["instance"]))
            selected_rects[role].extend(chosen)
            packing[role][str(shape)] = {
                "images": sol["images"], "variables": sol["variables"], "upper_bound": sol["upper_bound"],
                "optimum": sol["optimum"], "certified": sol["certified"], "status": sol["status"],
                "message": sol["message"], "mip_gap": sol["mip_gap"], "time_s": sol["time_s"],
                "selected_rectangles": len(chosen),
            }
            print(f"[pack] {role:11s} shape{shape} imgs={sol['images']:4d} opt={sol['optimum']:3d} "
                  f"cert={sol['certified']} gap={sol['mip_gap']:.1e} t={sol['time_s']:.2f}s", flush=True)
    packing_certified = all(v["certified"] for role in packing for v in packing[role].values())
    checks["exact_or_certified_rectangle_packing"] = bool(packing_certified)
    selected_totals = {r: len(selected_rects[r]) for r in ROLES}
    packing_totals = {r: sum(v["optimum"] for v in packing[r].values()) for r in ROLES}
    details["packing"] = {"per_role_shape": packing, "packing_optimum_totals": packing_totals,
                          "selected_rectangles": selected_totals}

    # ---- coverage criteria and construction decision ----
    coverage = {}
    for role in ROLES:
        rects = selected_rects[role]
        per_shape = collections.Counter(r["shape"] for r in rects)
        colors = set()
        textures = set()
        for r in rects:
            colors.add(r["c1"]); colors.add(r["c2"])
            textures.add(r["t1"]); textures.add(r["t2"])
        coverage[role] = {
            "rectangles": len(rects),
            "shapes": len(per_shape),
            "colors": len(colors), "textures": len(textures),
            "min_per_shape": int(min(per_shape.values())) if per_shape else 0,
            "per_shape": dict(sorted(per_shape.items())),
            "color_set": sorted(colors), "texture_set": sorted(textures),
        }
    rect_mode = (
        packing_certified and disjoint_ok and train_assigned_ok and eval_assigned_ok
        and content_train_test_overlap == 0
        and all(coverage[r]["rectangles"] >= COVERAGE_CRITERIA[r]["min_total"]
                and coverage[r]["min_per_shape"] >= COVERAGE_CRITERIA[r]["min_per_shape"]
                for r in ROLES)
        and all(coverage[r]["shapes"] == COVERAGE_CRITERIA["all_shapes"]
                and coverage[r]["colors"] >= COVERAGE_CRITERIA["min_colors"]
                and coverage[r]["textures"] >= COVERAGE_CRITERIA["min_textures"]
                for r in ROLES)
    )
    checks["coverage_criteria_met"] = bool(rect_mode)
    details["coverage"] = {"criteria": COVERAGE_CRITERIA, "observed": coverage,
                           "selected_construction": "attribute_controlled_rectangles" if rect_mode else "A3_8E_same_shape_fallback",
                           "reason": "Same-shape 2x2 attribute rectangles with four distinct images, constant ordered shape nuisance, balanced color/texture mismatch tasks and certified packing meet prespecified coverage; rectangle construction preferred, fallback not used." if rect_mode else "Rectangle coverage criteria failed outcome-blind; use A3-8E fallback with explicit nuisance limitations."}
    print("[coverage]", {r: {k: coverage[r][k] for k in ("rectangles", "shapes", "colors", "textures", "min_per_shape")} for r in ROLES}, "rect_mode=", rect_mode, flush=True)

    # ---- write manifests and verify certificates ----
    manifests = {}; manifest_certs = {}; manifest_checks = {}
    if rect_mode:
        for role in ROLES:
            rows = make_rows(role, selected_rects[role], feature_lookup,
                             collections.Counter(r["shape"] for r in selected_rects[role]))
            ok, cert, local_checks, errors = validate_rows(role, rows, selected_rects[role], attrs, feature_lookup)
            manifest_obj = {
                "schema_version": "paper_a_a3_8f_rectangle_manifest_v1",
                "role": role, "tasks": TASKS, "rows": rows,
                "construction": "same-shape 2x2 attribute rectangle: A=(c1,t1), B=(c2,t1), C=(c1,t2), D=(c2,t2); ordered c1<c2,t1<t2; both slot orientations",
            }
            payload = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")).encode()
            path = os.path.join(QDIR, f"{role}_rectangles.json")
            with open(path, "wb") as fh:
                fh.write(payload)
            manifests[role] = {
                "path_relative_to_stage": f"quartets/{role}_rectangles.json",
                "sha256": sha_bytes(payload), "bytes": len(payload),
                "n_rectangles": len(selected_rects[role]), "n_rows": len(rows),
            }
            manifest_certs[role] = cert
            manifest_checks[role] = {"ok": bool(ok), "checks": local_checks, "errors": errors[:10]}
            print(f"[manifest] {role} rects={len(selected_rects[role])} rows={len(rows)} "
                  f"sha={manifests[role]['sha256'][:12]} ok={ok}", flush=True)
    checks["manifest_constraints_and_certificates"] = bool(
        rect_mode and len(manifests) == 4 and all(v["ok"] for v in manifest_checks.values())
    )
    details["manifest_certificates"] = manifest_certs
    details["manifest_checks"] = manifest_checks

    # ---- private unique feature cache (no new features; dedupe metadata preserved separately) ----
    cache_path = os.path.join(STAGE, "coMM_content_unique_features_private_v1.npz")
    np.savez(cache_path, features=features, image_hash=np.asarray(unique_ids),
             shape=attrs_arr[:, 0], texture=attrs_arr[:, 1], color=attrs_arr[:, 2],
             source_seed=source_seed_arr)
    checks["private_unique_feature_cache_saved"] = os.path.exists(cache_path)
    # save mapping content hash -> origin filename privately for audit/debug only (never model input)
    origin_path = os.path.join(STAGE, "content_hash_origin_private_v1.json")
    origin = {h: {"seed": int(content[h]["seed"]), "split": content[h]["split"],
                  "filename": content[h]["filename"], "attr": list(content[h]["attr"])} for h in unique_ids}
    with open(origin_path, "w") as fh:
        json.dump(origin, fh, sort_keys=True, separators=(",", ":"))
    summary = {
        "schema_version": "paper_a_a3_8f_feasibility_summary_v1",
        "rect_mode": rect_mode, "coverage": coverage, "manifests": manifests,
        "dedupe": details["dedupe"], "split": details["split"], "packing": details["packing"],
        "manifest_certificates": manifest_certs,
    }
    with open(os.path.join(STAGE, "feasibility_summary_private_v1.json"), "w") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    cpu_s = time.process_time() - cpu0
    elapsed = time.time() - t0
    details["cost"] = {
        "elapsed_s": elapsed, "cpu_s": cpu_s,
        "cached_input_feature_files_bytes": sum(
            os.path.getsize(os.path.join(FEATDIR, f"seed{s}", "resnet18_imagenet1k_v1_pooled_features.npz"))
            for s in COMM_SEEDS),
        "unique_feature_cache_bytes": os.path.getsize(cache_path),
        "origin_mapping_bytes": os.path.getsize(origin_path),
    }
    status = "A3_8F_FEASIBILITY_VERIFIED" if all(checks.values()) else "A3_8F_FEASIBILITY_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_8f_feasibility_v1",
        "status": status, "date": "2026-12-27", "starting_head": head,
        "checks": checks, "details": details, "manifests": manifests,
        "manifest_certificates": manifest_certs, "rectangle_mode": bool(rect_mode),
        "elapsed_s": elapsed, "cpu_s": cpu_s,
    }
    with open(OUT, "w") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "rectangle_mode": bool(rect_mode),
                      "dedupe": {k: details["dedupe"][k] for k in
                                 ("total_cached_files", "unique_content_images", "unique_train_images",
                                  "unique_test_images", "duplicate_content_file_count",
                                  "max_duplicate_feature_abs_diff", "global_content_train_test_overlap",
                                  "attribute_combo_overlap")},
                      "role_counts": details["split"]["role_counts"],
                      "packing_optimum_totals": packing_totals, "selected_totals": selected_totals,
                      "coverage": {r: {k: coverage[r][k] for k in ("rectangles", "shapes", "colors", "textures", "min_per_shape")} for r in ROLES},
                      "cost": details["cost"]}, indent=2))
    if status != "A3_8F_FEASIBILITY_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
