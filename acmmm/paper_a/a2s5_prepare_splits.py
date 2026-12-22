"""A2-S5 Task 2 split construction: grouped outer development folds, budgets, inner folds."""

from __future__ import annotations

import json
import collections
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s5_common as c
from acmmm.paper_a import a2s5_data as data_mod
from acmmm.paper_a import a2s5_splits as sp


def _group_tables(y: np.ndarray, groups: np.ndarray, K: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    uniq = sorted(set(str(g) for g in groups.tolist()))
    idx_by_g: dict[str, list[int]] = collections.defaultdict(list)
    for i, g in enumerate(groups.tolist()):
        idx_by_g[str(g)].append(i)
    cc = {}; yg = {}; sample_indices = {}
    for g in uniq:
        inds = np.asarray(idx_by_g[g], dtype=np.int64)
        yv = y[inds].astype(np.int64)
        counts = np.bincount(yv, minlength=K).astype(np.float64)
        cc[g] = counts; yg[g] = yv; sample_indices[g] = inds
    return cc, yg, sample_indices, uniq


def _coverage_for_groups(groups: list[str], y_by_group: dict[str, np.ndarray], K: int) -> list[int]:
    cts = np.zeros(K, dtype=int)
    for g in groups:
        cts += np.bincount(y_by_group[g], minlength=K).astype(int)
    return cts.tolist()


def _ensure_class_spread(groups: list[str], class_counts: dict[str, np.ndarray], fold_map: dict[str, int], n_folds: int) -> tuple[dict[str, int], int]:
    """Move deterministic groups so every class with >=2 groups appears in >=2 folds."""
    K = len(next(iter(class_counts.values())))
    for g in groups:
        fold_map.setdefault(g, 0)
    def violations(fm: dict[str, int]) -> tuple[int, list[int]]:
        bad = []
        for k in range(K):
            fold_support = {fm[g] for g in groups if class_counts[g][k] > 0}
            if len(fold_support) < 2:
                # Only a violation if class has at least 2 groups (caller should enforce).
                ng = sum(1 for g in groups if class_counts[g][k] > 0)
                if ng >= 2:
                    bad.append(k)
        return len(bad), bad
    v, bad = violations(fold_map)
    iters = 0
    while v > 0 and iters < 5000:
        iters += 1
        # Try all single-group moves to other folds; pick first reducing violation count, deterministic.
        improved = False
        for g in sorted(groups, key=lambda x: (-int(np.sum(class_counts[x] > 0)), hash(x))):
            old = fold_map[g]
            for new in range(n_folds):
                if new == old:
                    continue
                fold_map[g] = new
                nv, _ = violations(fold_map)
                if nv < v:
                    v = nv; improved = True; break
                fold_map[g] = old
            if improved:
                break
        if not improved:
            # Try pair swaps
            for g1 in groups:
                if improved:
                    break
                for g2 in groups:
                    if g1 >= g2 or fold_map[g1] == fold_map[g2]:
                        continue
                    f1, f2 = fold_map[g1], fold_map[g2]
                    fold_map[g1], fold_map[g2] = f2, f1
                    nv, _ = violations(fold_map)
                    if nv < v:
                        v = nv; improved = True; break
                    fold_map[g1], fold_map[g2] = f1, f2
        if not improved:
            break
    return fold_map, iters


def main() -> None:
    stage = c.stage(); prep = stage / "prepared"
    manifest: dict[str, Any] = {
        "schema_version": "paper_a_a2s5_split_manifest_private_v1",
        "date": "2026-06-22" if False else "2026-12-22",
        "starting_head": c.EXPECTED_HEAD,
        "seeds": list(c.SEEDS),
        "outer_folds": c.OUTER_FOLDS,
        "inner_folds": c.INNER_FOLDS,
        "budget_pcts": list(c.REDUCED_BUDGET_PCTS),
        "datasets": {},
    }
    checks: list[dict[str, Any]] = []

    def check(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(cond), "detail": detail})

    for task in c.DATASET_TASKS:
        d = data_mod.load_task(task, prep)
        X1 = d["X1"]; X2 = d["X2"]; y = d["y"]; groups = d["groups"]
        K = len(d["class_names"])
        if not (len(X1) == len(X2) == len(y) == len(groups)):
            raise RuntimeError(f"Length mismatch {task}")
        cc, yg, sidx, group_list = _group_tables(y, groups, K)
        # Outer 5-fold grouped development split (every dev group appears in exactly one eval fold).
        outer_map = sp.greedy_assign_folds(group_list, cc, c.OUTER_FOLDS, prefix=f"outer|{task}", seed=20261222)
        outer_folds_out = []
        for fold_idx in range(c.OUTER_FOLDS):
            seed = c.SEEDS[fold_idx]
            eval_groups = sorted(g for g in group_list if outer_map[g] == fold_idx)
            all_train_groups = sorted(g for g in group_list if outer_map[g] != fold_idx)
            eval_cov = _coverage_for_groups(eval_groups, yg, K)
            train_cov = _coverage_for_groups(all_train_groups, yg, K)
            check(f"{task}:outer_fold{fold_idx}:eval_all_classes", min(eval_cov) > 0, eval_cov)
            check(f"{task}:outer_fold{fold_idx}:train_all_classes", min(train_cov) > 0, train_cov)
            budgets: dict[str, Any] = {}
            for pct in c.REDUCED_BUDGET_PCTS:
                selected = sp.select_budget_groups(all_train_groups, cc, pct, prefix=f"budget|{task}|{fold_idx}", seed=seed)
                sel_cov = _coverage_for_groups(selected, yg, K)
                check(f"{task}:fold{fold_idx}:budget{pct}:selected_all_classes", min(sel_cov) > 0, sel_cov)
                # Ensure at least min(2, available) groups per class where >=2 are available.
                avail_groups = {k: sum(1 for g in all_train_groups if cc[g][k] > 0) for k in range(K)}
                sel_groups_by_class = {k: sum(1 for g in selected if cc[g][k] > 0) for k in range(K)}
                cov2 = all(sel_groups_by_class[k] >= min(2, avail_groups[k]) for k in range(K))
                check(f"{task}:fold{fold_idx}:budget{pct}:rare_class_group_coverage", cov2,
                      {"available": avail_groups, "selected": sel_groups_by_class})
                inner_map = sp.assign_inner_folds(selected, cc, c.INNER_FOLDS, prefix=f"inner|{task}|{fold_idx}|{pct}", seed=seed)
                inner_map, iters = _ensure_class_spread(selected, cc, inner_map, c.INNER_FOLDS)
                inner_folds_out = []
                for j in range(c.INNER_FOLDS):
                    val_groups = sorted(g for g in selected if inner_map[g] == j)
                    itr_groups = sorted(g for g in selected if inner_map[g] != j)
                    tr_cov = _coverage_for_groups(itr_groups, yg, K)
                    check(f"{task}:fold{fold_idx}:budget{pct}:inner{j}:train_all_classes", min(tr_cov) > 0, tr_cov)
                    inner_folds_out.append({"fold": j, "train_groups": itr_groups, "val_groups": val_groups,
                                            "train_class_counts": tr_cov,
                                            "val_class_counts": _coverage_for_groups(val_groups, yg, K),
                                            "n_train_groups": len(itr_groups), "n_val_groups": len(val_groups)})
                budgets[str(pct)] = {
                    "pct": pct, "seed": seed, "selected_train_groups": selected,
                    "n_selected_groups": len(selected),
                    "selected_class_counts": sel_cov,
                    "coverage_repair_iterations": int(iters),
                    "inner_folds": inner_folds_out,
                }
            outer_folds_out.append({
                "fold": fold_idx, "seed": seed,
                "eval_groups": eval_groups, "all_outer_train_groups": all_train_groups,
                "eval_class_counts": eval_cov, "outer_train_class_counts": train_cov,
                "n_eval_groups": len(eval_groups), "n_outer_train_groups": len(all_train_groups),
                "budgets": budgets,
            })
        manifest["datasets"][task] = {
            "dataset": d["dataset"], "modalities": d["modalities"], "K": K,
            "class_names": d["class_names"], "n_samples": int(len(y)), "n_groups": len(group_list),
            "feature_shapes": {"X1": list(X1.shape), "X2": list(X2.shape)},
            "class_counts": _coverage_for_groups(group_list, yg, K),
            "outer_folds": outer_folds_out,
        }
    mp = prep / "splits_private_v1.json"
    c.write_json(mp, manifest)
    all_ok = all(x["passed"] for x in checks)
    public = {
        "schema_version": "paper_a_a2s5_split_manifest_receipt_v1",
        "status": "A2S5_SPLIT_MANIFEST_COMPLETE" if all_ok else "A2S5_SPLIT_MANIFEST_FAILED",
        "all_checks_passed": bool(all_ok), "date": "2026-12-22", "starting_head": c.EXPECTED_HEAD,
        "seeds": list(c.SEEDS), "outer_folds": c.OUTER_FOLDS, "inner_folds": c.INNER_FOLDS,
        "reduced_budget_pcts": list(c.REDUCED_BUDGET_PCTS),
        "private_split_manifest_sha256": c.sha_file(mp),
        "private_split_manifest_bytes": mp.stat().st_size,
        "datasets": {
            task: {"kind": "sealed_official_test" if task.startswith("mosi") or task == "har_ag" else "new_app_visual_disjoint_reserve_plus_5fold_dev",
                   "n_groups": manifest["datasets"][task]["n_groups"],
                   "n_samples": manifest["datasets"][task]["n_samples"],
                   "class_counts": manifest["datasets"][task]["class_counts"]}
            for task in c.DATASET_TASKS
        },
        "checks_total": len(checks), "checks_passed": sum(1 for x in checks if x["passed"]),
        "failed_checks": [x for x in checks if not x["passed"]][:10],
        "checks": checks,
        "note": "Every development group is evaluated exactly once in outer 5-fold grouped development CV; budget subsets are nested within outer-training groups; inner CV is group-disjoint within selected training groups; sealed test/reserve never enters this manifest.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S5_SPLIT_MANIFEST_RECEIPT.json"
    c.write_json(out, public)
    print(json.dumps({"status": public["status"], "checks_passed": public["checks_passed"], "checks_total": public["checks_total"],
                      "failed": public["failed_checks"], "split_manifest_sha256": public["private_split_manifest_sha256"],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
