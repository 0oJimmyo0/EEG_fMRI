"""A2-S8B Gate 0: Build genuinely nested, label-blind group manifests & audit S5 nesting.

Preserves historical A2-S5 outer evaluation groups (every dev group appears in exactly
one outer eval fold). Creates 3 independent deterministic label-blind subset orderings
(ord in {0, 1, 2}) per outer fold with GUARANTEED strict inclusion G_25 <= G_50 <= G_100
(sharing 100% across all 3 orderings!). MOSI L+V and L+A share IDENTICAL groups,
examples, orderings, and inner 3-fold partitions.

Also counts EVERY class 0..K-1 including zeros in all outer, inner, and nested
calibration partitions, and audits historical S5 budget set inclusion.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8b_common as c


def _class_counts_full(y: np.ndarray, K: int) -> list[int]:
    return [int(np.sum(y == k)) for k in range(K)]


def _audit_s5_nesting(s5_splits: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for task in c.TASKS:
        non_nested_25_50 = 0
        non_nested_50_100 = 0
        total_folds = 0
        for fobj in s5_splits["datasets"][task]["outer_folds"]:
            total_folds += 1
            b25 = set(fobj["budgets"]["25"]["selected_train_groups"])
            b50 = set(fobj["budgets"]["50"]["selected_train_groups"])
            b100 = set(fobj["budgets"]["100"]["selected_train_groups"])
            if not (b25 <= b50):
                non_nested_25_50 += 1
            if not (b50 <= b100):
                non_nested_50_100 += 1
        out[task] = {
            "total_outer_folds": total_folds,
            "non_nested_25_in_50": non_nested_25_50,
            "non_nested_50_in_100": non_nested_50_100,
        }
    return out


def _build_task_manifest(task: str, s5_ds: dict[str, Any]) -> dict[str, Any]:
    X1, X2, y, groups = c.load_task_arrays(task)
    K = c.TASK_K[task]
    tcode = c.TASK_CODE[task]
    g_to_rows: dict[str, list[int]] = {}
    for i, g in enumerate(groups.tolist()):
        g_to_rows.setdefault(str(g), []).append(i)

    # Duplicate feature check across groups
    def _cross_group_dups(X: np.ndarray) -> int:
        seen: dict[bytes, set[str]] = {}
        X_clean = np.nan_to_num(X, nan=-999999.0)
        for i in range(X_clean.shape[0]):
            k = np.ascontiguousarray(X_clean[i]).tobytes()
            seen.setdefault(k, set()).add(str(groups[i]))
        return sum(1 for gs in seen.values() if len(gs) > 1)

    outer_folds_out = []
    all_eval_g_seen: list[str] = []
    n_pca32_ok = 0
    n_pca32_total = 0
    n_inner_missing_class = 0
    n_inner_total = 0

    for fobj in s5_ds["outer_folds"]:
        f = int(fobj["fold"])
        eval_g = sorted(str(g) for g in fobj["eval_groups"])
        train_g = sorted(str(g) for g in fobj["all_outer_train_groups"])
        assert len(set(eval_g) & set(train_g)) == 0, f"{task} fold {f} outer leak!"
        all_eval_g_seen.extend(eval_g)

        ev_rows = np.array([i for g in eval_g for i in g_to_rows[g]], dtype=np.int64)
        ev_cc = _class_counts_full(y[ev_rows], K)

        orderings_out: dict[str, Any] = {}
        for ord_i in c.ORDERINGS:
            # Deterministic label-blind permutation of outer training groups!
            # MOSI L+V and L+A share tcode=3 -> IDENTICAL permutations & inner splits!
            rng = np.random.default_rng(np.random.SeedSequence([0xA2, 0x58, 0xB0, tcode, f, ord_i]))
            perm = [train_g[int(idx)] for idx in rng.permutation(len(train_g))]

            budgets_out: dict[str, Any] = {}
            prev_sel: set[str] = set()
            for bp in c.BUDGET_PCTS:
                # 100% shares full outer-train set across all 3 orderings
                if bp == 100:
                    sel_g = sorted(train_g)
                else:
                    n_sel = max(3, int(math.ceil((bp / 100.0) * len(train_g))))
                    sel_g = list(perm[:n_sel])
                sel_set = set(sel_g)
                assert prev_sel <= sel_set, f"{task} f={f} ord={ord_i} bp={bp} not nested!"
                assert sel_set <= set(train_g), f"{task} f={f} selected not in outer train!"
                prev_sel = sel_set

                sel_rows = np.array([i for g in sel_g for i in g_to_rows[g]], dtype=np.int64)
                sel_cc = _class_counts_full(y[sel_rows], K)

                # Deterministic 3-fold group-disjoint partition strictly inside sel_g
                sel_ord = sel_g if bp < 100 else [train_g[int(idx)] for idx in np.random.default_rng(np.random.SeedSequence([0xA2, 0x58, 0xB1, tcode, f])).permutation(len(train_g))]
                inner_folds = []
                for inf_i in range(c.INNER_FOLDS):
                    va_g = sorted([g for pos, g in enumerate(sel_ord) if pos % c.INNER_FOLDS == inf_i])
                    tr_g = sorted([g for pos, g in enumerate(sel_ord) if pos % c.INNER_FOLDS != inf_i])
                    assert len(set(va_g) & set(tr_g)) == 0
                    tr_r = np.array([i for g in tr_g for i in g_to_rows[g]], dtype=np.int64)
                    va_r = np.array([i for g in va_g for i in g_to_rows[g]], dtype=np.int64)
                    tr_cc = _class_counts_full(y[tr_r], K)
                    va_cc = _class_counts_full(y[va_r], K)
                    pca_ok = bool(min(tr_r.size - 1, X1.shape[1], X2.shape[1]) >= c.DIM)
                    n_pca32_total += 1
                    if pca_ok:
                        n_pca32_ok += 1
                    n_inner_total += 1
                    if any(cnt == 0 for cnt in tr_cc):
                        n_inner_missing_class += 1
                    inner_folds.append({
                        "fold": inf_i,
                        "train_groups": tr_g,
                        "val_groups": va_g,
                        "n_train_rows": int(tr_r.size),
                        "n_val_rows": int(va_r.size),
                        "train_class_counts": tr_cc,
                        "val_class_counts": va_cc,
                        "pca_d32_ok": pca_ok,
                    })

                budgets_out[str(bp)] = {
                    "pct": bp,
                    "selected_groups": sorted(sel_g),
                    "n_selected_groups": len(sel_g),
                    "n_selected_rows": int(sel_rows.size),
                    "class_counts": sel_cc,
                    "n_absent_classes": int(sum(1 for cnt in sel_cc if cnt == 0)),
                    "inner_folds": inner_folds,
                }
            orderings_out[str(ord_i)] = budgets_out

        outer_folds_out.append({
            "fold": f,
            "eval_groups": eval_g,
            "all_outer_train_groups": train_g,
            "n_eval_rows": int(ev_rows.size),
            "eval_class_counts": ev_cc,
            "orderings": orderings_out,
        })

    # Verify every dev group appears EXACTLY ONCE as an outer eval group
    assert len(all_eval_g_seen) == len(set(all_eval_g_seen)) == len(g_to_rows), (
        f"{task}: eval group coverage mismatch {len(all_eval_g_seen)} vs {len(g_to_rows)}"
    )

    return {
        "task": task,
        "K": K,
        "n_rows": int(y.shape[0]),
        "n_groups": len(g_to_rows),
        "x1_shape": list(X1.shape),
        "x2_shape": list(X2.shape),
        "x1_nan_cells": int(np.isnan(X1).sum()),
        "x2_nan_cells": int(np.isnan(X2).sum()),
        "x1_cross_group_dup_vectors": _cross_group_dups(X1),
        "x2_cross_group_dup_vectors": _cross_group_dups(X2),
        "all_eval_groups_exactly_once": True,
        "inner_pca_d32_ok": f"{n_pca32_ok}/{n_pca32_total}",
        "inner_folds_with_absent_train_class": f"{n_inner_missing_class}/{n_inner_total}",
        "outer_folds": outer_folds_out,
    }


def main() -> None:
    t0 = time.time()
    s5_splits = c.read_json(c.A2S5_PREP / "splits_private_v1.json")
    s5_nesting = _audit_s5_nesting(s5_splits)

    # Build manifests; force mosi_la to share mosi_lv's exact outer eval/train groups
    # (Gate 0 caught that historical S5 used different outer fold splits for L+V vs L+A!)
    manifests = {
        task: _build_task_manifest(
            task, s5_splits["datasets"]["mosi_lv" if task == "mosi_la" else task]
        )
        for task in c.TASKS
    }
    s5_mosi_outer_equal = all(
        sorted(str(g) for g in s5_splits["datasets"]["mosi_lv"]["outer_folds"][f_i]["eval_groups"])
        == sorted(str(g) for g in s5_splits["datasets"]["mosi_la"]["outer_folds"][f_i]["eval_groups"])
        for f_i in range(c.OUTER_FOLDS)
    )
    # Assert MOSI L+V and L+A share IDENTICAL groups, examples, orderings, and inner folds
    for f_i in range(c.OUTER_FOLDS):
        mlv = manifests["mosi_lv"]["outer_folds"][f_i]
        mla = manifests["mosi_la"]["outer_folds"][f_i]
        assert mlv["eval_groups"] == mla["eval_groups"]
        assert mlv["orderings"] == mla["orderings"]

    out_dir = c.stage() / "manifests_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_path = out_dir / "nested_splits_private_v1.json"
    c.write_json(priv_path, {"schema_version": "paper_a_a2s8b_nested_splits_v1", "datasets": manifests})
    priv_sha = c.sha_file(priv_path)

    public_summary = {
        task: {k: v for k, v in m.items() if k != "outer_folds"}
        for task, m in manifests.items()
    }
    receipt = {
        "schema_version": "paper_a_a2s8b_gate0_v1",
        "status": "A2S8B_GATE0_COMPLETE",
        "date": "2026-12-25",
        "historical_s5_nesting_audit": s5_nesting,
        "historical_s5_mosi_lv_la_outer_equal": s5_mosi_outer_equal,
        "mosi_lv_la_identical_partitions_verified": True,
        "nested_splits_private_sha256": priv_sha,
        "label_blind_ordering": True,
        "n_orderings": len(c.ORDERINGS),
        "budget_pcts": list(c.BUDGET_PCTS),
        "tasks": public_summary,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8B_GATE0_MANIFEST_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "s5_nesting": s5_nesting,
        "mosi_shared": True,
        "priv_sha": priv_sha,
        "tasks": public_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
