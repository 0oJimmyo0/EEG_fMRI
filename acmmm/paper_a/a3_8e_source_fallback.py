"""A3-8E source/artifact provenance audit and cached CoMM quartet feasibility.

No score downloads, no model inference, no training, no dataset downloads.
Reads only saved public metadata/docs and cached CoMM attributes/filenames.
"""
from __future__ import annotations

import collections
import hashlib
import heapq
import json
import os
import subprocess
import sys
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8e")
LIT = os.path.join(STAGE, "literature")
REFS = os.path.join(STAGE, "refs")
EXTRACT = os.path.join(STAGE, "refs_extracted")
OUT = os.path.join(R, "A3_8E_SOURCE_FALLBACK_RECEIPT.json")
COMM_DIR = os.path.join(DATA, "paper_a-a2s4/features")
COMM_SEEDS = [42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git_head(repo):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def tree_files(repo):
    return subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=repo, text=True).splitlines()


def max_quartets(shape_list):
    """Exact max number of disjoint 2x2 same-group/different-class quartets.

    shape_list: iterable of (group, class_token, image_id).
    Per group, make image pairs within each class (floor(n_c/2) tokens); then
    maximum number of quartet pairs from different classes is
    min(floor(P/2), P-max_c) where P=sum p_c.
    """
    by_group = collections.defaultdict(lambda: collections.defaultdict(list))
    for g, c, iid in shape_list:
        by_group[g][c].append(iid)
    total_upper = 0; total_built = 0
    per_group = {}
    for g in sorted(by_group):
        pools = {}
        for c in sorted(by_group[g], key=str):
            imgs = sorted(by_group[g][c])
            pools[c] = [(imgs[k], imgs[k + 1]) for k in range(0, len(imgs) - 1, 2)]
        P = sum(len(v) for v in pools.values())
        m = max((len(v) for v in pools.values()), default=0)
        upper = min(P // 2, P - m)
        # greedy pair tokens from different classes (largest pools first)
        heap = [(-len(v), str(c), c) for c, v in pools.items() if v]
        heapq.heapify(heap)
        q = 0; used = set()
        while len(heap) >= 2:
            _, _, c1 = heapq.heappop(heap)
            _, _, c2 = heapq.heappop(heap)
            p1 = pools[c1].pop(); p2 = pools[c2].pop()
            assert c1 != c2
            assert len({p1[0], p1[1], p2[0], p2[1]}) == 4
            used.update([p1[0], p1[1], p2[0], p2[1]])
            q += 1
            if pools[c1]:
                heapq.heappush(heap, (-len(pools[c1]), str(c1), c1))
            if pools[c2]:
                heapq.heappush(heap, (-len(pools[c2]), str(c2), c2))
        total_upper += upper; total_built += q
        per_group[str(g)] = {"upper": int(upper), "built": int(q), "images_used": len(used),
                             "pairs_available": int(P), "max_class_pairs": int(m)}
        assert q == upper
    return total_upper, total_built, per_group


def main():
    t0 = time.time(); cpu0 = time.process_time()
    checks = {}; details = {}
    # --- Source provenance ---
    synib = os.path.join(DATA, "paper_a-a1q/refs/SynIB")
    checks["synib_pin_preserved"] = bool(
        git_head(synib) == "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
        and sha(os.path.join(synib, "src/synib/mydatasets/Irony_Cremad/dataloader.py")) ==
        "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16")
    eq = os.path.join(REFS, "eqben"); sc = os.path.join(REFS, "sugarcrepe"); ar = os.path.join(REFS, "aro")
    aw = os.path.join(REFS, "awesome")
    eq_files = tree_files(eq); sc_files = tree_files(sc); ar_files = tree_files(ar)
    checks["eqben_pin_and_scorer"] = bool(
        git_head(eq) == "ab6c79a3c34656f6a882b4e49439febd6fe313f8"
        and "evaluate_eqben_locally.py" in eq_files
        and "src_file/prediction.npy" in eq_files)
    eq_eval = open(os.path.join(EXTRACT, "eqben_evaluate_eqben_locally.py")).read()
    checks["eqben_eval_matches_winoground_definitions"] = bool(
        "def text_correct" in eq_eval and "def image_correct" in eq_eval and "def group_correct" in eq_eval
        and 'result["c0i0"] > result["c1i0"]' in eq_eval and 'result["c0i0"] > result["c0i1"]' in eq_eval)
    checks["sugarcrepe_pin_and_license"] = bool(
        git_head(sc) == "0047054b243992f0fad63d6f64f7544862daf846"
        and open(os.path.join(EXTRACT, "sugarcrepe_LICENSE")).read().startswith("MIT License"))
    checks["aro_pin_and_license"] = bool(
        git_head(ar) == "81fdd20dc5b6f434aa5a4a971717bc80d1cedb0d"
        and open(os.path.join(EXTRACT, "aro_LICENSE")).read().startswith("MIT License"))
    checks["awesome_collection_pin_and_license"] = bool(
        git_head(aw) == "9a3d7f9637250e2fee9c1ad154d32acc1e23d976"
        and open(os.path.join(EXTRACT, "awesome_LICENSE")).read().startswith("MIT License"))
    # Winoground HF metadata (saved API responses; no gated data/scores)
    hf_api = json.load(open(os.path.join(LIT, "winoground_hf_api.json")))
    hf_tree = json.load(open(os.path.join(LIT, "winoground_hf_tree_main.json")))
    tree_paths = {x["path"]: x for x in hf_tree}
    score_dir = None
    # tree main recursive has paths; check
    score_entries = sorted([p for p in tree_paths if p.startswith("statistics/model_scores/") and p.endswith(".jsonl")])
    checks["winoground_hf_provenance_and_gated_status"] = bool(
        hf_api.get("id") == "facebook/winoground" and hf_api.get("sha") == "b400e173549071916ad1b3d449293bc8d8b4b763"
        and hf_api.get("gated") == "auto"
        and "statistics/compute_statistics.py" in tree_paths
        and "license_agreement.txt" in tree_paths
        and len(score_entries) == 20)
    details["winoground_hf"] = {
        "id": hf_api.get("id"), "sha": hf_api.get("sha"), "gated": hf_api.get("gated"),
        "extra_gated_prompt": hf_api.get("cardData", {}).get("extra_gated_prompt"),
        "license_field": hf_api.get("cardData", {}).get("license"),
        "tree_files_of_interest": {p: {"size": tree_paths[p].get("size")} for p in
                                   ["README.md", "license_agreement.txt", "statistics/compute_statistics.py"] if p in tree_paths},
        "per_example_model_score_files": [{"path": p, "size": tree_paths[p].get("size")} for p in score_entries],
        "n_model_score_files": len(score_entries),
        "n_model_files_excluding_human": len([p for p in score_entries if not p.endswith("/human.jsonl")]),
        "access_attempt": "GET raw README/compute_statistics.py returned HTTP 401 Unauthorized because gated auto; no gated bytes/scores downloaded, gate not bypassed.",
        "license_status": "No SPDX license in card metadata; extra_gated_prompt states research-only and full license agreement is inside gated dataset files (license_agreement.txt, 13,959 B). Full terms not readable without authorized acceptance.",
    }
    details["eqben"] = {"commit": git_head(eq), "license": "Apache-2.0 (repo LICENSE)",
                        "eval_file": "evaluate_eqben_locally.py",
                        "eval_defines_winoground_text_image_group": True,
                        "annotation_release": "README links Google Drive full annotation (~200M), light images (~23G), 10% subtest (~10G); no multi-model score artifacts identified",
                        "repo_score_like_files": ["src_file/prediction.npy", "src_file/private_info.json", "src_file/private_random_idx.json"],
                        "note": "prediction.npy is a single template/score array, not per-model released score artifacts; not downloaded/inspected."}
    details["sugarcrepe"] = {"commit": git_head(sc), "license": "MIT (repo/data card); COCO images subject to COCO terms",
                             "structure": "7 subsets, one image + positive caption + hard negative caption; binary pos>neg accuracy; no 2x2 cross-image score artifact",
                             "gpt4v_results": "README and gpt-4v-results describe per-prompt binary choices (positive-first/negative-first), not continuous 2x2 pair-score matrices; result JSONs not downloaded/inspected."}
    details["aro"] = {"commit": git_head(ar), "license": "MIT (code); VG subset/COCO/Flickr30k subject to source terms",
                      "structure": "VG-R/Attribution one image + two captions; COCO/Flickr30k order retrieval perturbations; no released multi-model per-example 2x2 score files; --save-scores generates scores locally"}
    details["recent_literature"] = {
        "metadata_file": "arxiv_summaries.json", "sha256": sha(os.path.join(LIT, "arxiv_summaries.json")),
        "entries": len(json.load(open(os.path.join(LIT, "arxiv_summaries.json")))),
        "key_recent": ["2608.22432 double-centering ANOVA interaction recovery (LLM judges)",
                       "2611.30538 Winoground Group-score text/image/offset decomposition and mean-erasure",
                       "2610.40124 probe vs retrieval evaluation gap (SVO/SugarCrepe)",
                       "2612.01531 option-order latent semantic stress",
                       "2608.15971 binding limits in dual encoders",
                       "2611.00784 ConstraintBind",
                       "2604.11496 inference-time compositional alignment",
                       "2610.41118 CompoSET single-edit benchmark"]}
    # local evidence hashes/bytes under 50 MiB cap
    def dir_bytes(d):
        total = 0
        for root, ds, fs in os.walk(d):
            for f in fs:
                total += os.path.getsize(os.path.join(root, f))
        return total
    lit_bytes = dir_bytes(LIT); refs_bytes = dir_bytes(REFS); ext_bytes = dir_bytes(EXTRACT)
    checks["literature_reference_storage_under_50MiB"] = bool(lit_bytes + refs_bytes + ext_bytes <= 50 * 1024 * 1024)
    details["literature_reference_storage"] = {"literature_bytes": lit_bytes, "refs_bytes": refs_bytes,
                                               "refs_extracted_bytes": ext_bytes,
                                               "total_bytes": lit_bytes + refs_bytes + ext_bytes,
                                               "cap_bytes": 50 * 1024 * 1024}

    # --- CoMM cached-feature quartet feasibility ---
    comm = {"seeds": {}, "union": {}, "feature_files_bytes": 0}
    train_map = {}; test_map = {}; map_conflict = 0
    attrs_by_file = {}
    for seed in COMM_SEEDS:
        path = os.path.join(COMM_DIR, f"seed{seed}", "resnet18_imagenet1k_v1_pooled_features.npz")
        comm["feature_files_bytes"] += os.path.getsize(path)
        z = np.load(path)
        fn_tr = [str(x) for x in z["train_filenames"]]
        fn_te = [str(x) for x in z["test_filenames"]]
        sh_tr, tx_tr, co_tr = z["train_shape"], z["train_texture"], z["train_color"]
        sh_te, tx_te, co_te = z["test_shape"], z["test_texture"], z["test_color"]
        tr_trip = [(int(sh_tr[i]), int(tx_tr[i]), int(co_tr[i])) for i in range(len(fn_tr))]
        te_trip = [(int(sh_te[i]), int(tx_te[i]), int(co_te[i])) for i in range(len(fn_te))]
        # exact max disjoint quartets: same shape group, two distinct class categories
        color_tr_upper, color_tr_built, _ = max_quartets((s, c, fn_tr[i]) for i, (s, t, c) in enumerate(tr_trip))
        color_te_upper, color_te_built, _ = max_quartets((s, c, fn_te[i]) for i, (s, t, c) in enumerate(te_trip))
        tex_tr_upper, tex_tr_built, _ = max_quartets((s, t, fn_tr[i]) for i, (s, t, c) in enumerate(tr_trip))
        tex_te_upper, tex_te_built, _ = max_quartets((s, t, fn_te[i]) for i, (s, t, c) in enumerate(te_trip))
        # stronger group same shape+texture, class color
        strong_tr_upper, strong_tr_built, _ = max_quartets(((s, t), c, fn_tr[i]) for i, (s, t, c) in enumerate(tr_trip))
        strong_te_upper, strong_te_built, _ = max_quartets(((s, t), c, fn_te[i]) for i, (s, t, c) in enumerate(te_trip))
        comm["seeds"][str(seed)] = {
            "train_n": len(fn_tr), "test_n": len(fn_te),
            "train_unique": len(set(fn_tr)), "test_unique": len(set(fn_te)),
            "train_test_filename_overlap": len(set(fn_tr) & set(fn_te)),
            "train_quartets_color_same_shape": int(color_tr_built),
            "test_quartets_color_same_shape": int(color_te_built),
            "train_quartets_texture_same_shape": int(tex_tr_built),
            "test_quartets_texture_same_shape": int(tex_te_built),
            "train_quartets_color_same_shape_texture": int(strong_tr_built),
            "test_quartets_color_same_shape_texture": int(strong_te_built),
            "upper": [int(color_tr_upper), int(color_te_upper), int(tex_tr_upper), int(tex_te_upper),
                      int(strong_tr_upper), int(strong_te_upper)],
        }
        for fn, tr in zip(fn_tr, tr_trip):
            if fn in train_map and train_map[fn] != tr:
                map_conflict += 1
            train_map[fn] = tr; attrs_by_file[fn] = tr
        for fn, tr in zip(fn_te, te_trip):
            if fn in test_map and test_map[fn] != tr:
                map_conflict += 1
            test_map[fn] = tr; attrs_by_file[fn] = tr
    union_train_unique = len(train_map); union_test_unique = len(test_map)
    union_overlap = len(set(train_map) & set(test_map))
    # cross-seed test vs any train
    cross_test_train_overlap = len(set(test_map) & set(train_map))
    # build union feasibility counts
    tr_upper, tr_built, tr_per = max_quartets((s, c, fn) for fn, (s, t, c) in train_map.items())
    te_upper, te_built, te_per = max_quartets((s, c, fn) for fn, (s, t, c) in test_map.items())
    tx_tr_upper, tx_tr_built, _ = max_quartets((s, t, fn) for fn, (s, t, c) in train_map.items())
    tx_te_upper, tx_te_built, _ = max_quartets((s, t, fn) for fn, (s, t, c) in test_map.items())
    strong_tr_upper, strong_tr_built, _ = max_quartets(((s, t), c, fn) for fn, (s, t, c) in train_map.items())
    strong_te_upper, strong_te_built, _ = max_quartets(((s, t), c, fn) for fn, (s, t, c) in test_map.items())
    comm["union"] = {
        "train_unique_images": union_train_unique, "test_unique_images": union_test_unique,
        "train_test_image_overlap": union_overlap, "cross_seed_test_in_any_train": cross_test_train_overlap,
        "attribute_conflicts_across_seeds": map_conflict,
        "class_color_same_shape_train_quartets": int(tr_built), "class_color_same_shape_test_quartets": int(te_built),
        "class_texture_same_shape_train_quartets": int(tx_tr_built), "class_texture_same_shape_test_quartets": int(tx_te_built),
        "strong_color_same_shape_texture_train_quartets": int(strong_tr_built),
        "strong_color_same_shape_texture_test_quartets": int(strong_te_built),
        "train_per_shape": tr_per, "test_per_shape": te_per,
        "feature_files_bytes": comm["feature_files_bytes"],
    }
    checks["comm_split_isolation"] = bool(
        union_overlap == 0 and cross_test_train_overlap == 0 and map_conflict == 0
        and all(v["train_test_filename_overlap"] == 0 for v in comm["seeds"].values()))
    checks["comm_quartet_feasibility_verified"] = bool(
        tr_built == tr_upper == 750 and te_built == te_upper == 206
        and all(v["train_quartets_color_same_shape"] == v["upper"][0] and
                v["test_quartets_color_same_shape"] == v["upper"][1] for v in comm["seeds"].values()))
    details["comm_fallback"] = comm
    # cost estimates: metadata construction CPU now + future training rough extrapolation from A3-8D
    cpu_s = time.process_time() - cpu0
    details["cost_estimate"] = {
        "metadata_and_quartet_count_construction_cpu_s": cpu_s,
        "cached_feature_files_bytes": comm["feature_files_bytes"],
        "no_new_features_or_downloads": True,
        "future_a3_8f_training_estimate": "Using union primary pools: 750 train quartets (3000 rows) and 206 test quartets (824 rows), 5 arms x 5 seeds x 2 lr = 50 small CPU fits; extrapolating A3-8D (1024 rows/50 fits = 0.053 core-h conservative) gives ~0.2-0.5 CPU core-h plus feature loading, well below 12 core-h; storage <50MB private; 0 GPU.",
    }
    status = "A3_8E_SOURCE_FALLBACK_AUDIT_VERIFIED" if all(checks.values()) else "A3_8E_SOURCE_FALLBACK_AUDIT_FAILED"
    receipt = {"schema_version": "paper_a_a3_8e_source_fallback_v1", "status": status,
               "date": "2026-12-27", "checks": checks, "details": details,
               "elapsed_s": time.time() - t0}
    json.dump(receipt, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "comm_union": {k: comm["union"][k] for k in ["train_unique_images", "test_unique_images",
                                                                    "train_test_image_overlap", "cross_seed_test_in_any_train",
                                                                    "class_color_same_shape_train_quartets",
                                                                    "class_color_same_shape_test_quartets",
                                                                    "class_texture_same_shape_test_quartets",
                                                                    "strong_color_same_shape_texture_test_quartets"]},
                      "feature_files_bytes": comm["feature_files_bytes"],
                      "literature_reference_total_bytes": details["literature_reference_storage"]["total_bytes"],
                      "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if status != "A3_8E_SOURCE_FALLBACK_AUDIT_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
