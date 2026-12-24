"""Task 2 selection gate: U1 negative control and exposed/changed record accounting."""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7cr2_common as c

CONTENT_KEYS = ("instance_id", "domain", "task", "fold", "generation_seed", "arch",
                "selected_lr", "selected_weight_decay", "selected_epochs",
                "mean_inner_val_nll", "inner_fold_best_epochs", "inner_fold_best_val_nll",
                "grid", "val_metric")


def content(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: rec.get(k) for k in CONTENT_KEYS}


def grid_max_diff(a: dict[str, Any], b: dict[str, Any]) -> float:
    ga = a.get("grid", []); gb = b.get("grid", [])
    if len(ga) != len(gb):
        return float("inf")
    md = 0.0
    for x, y in zip(ga, gb):
        for k in ("lr", "weight_decay", "mean_val_nll"):
            md = max(md, abs(float(x[k]) - float(y[k])))
        for k in ("fold_best_val_nll",):
            if len(x[k]) != len(y[k]):
                return float("inf")
            for u, v in zip(x[k], y[k]):
                md = max(md, abs(float(u) - float(v)))
    return float(md)


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    stage = c.stage()
    base = stage / "comm_v2"
    sel_dir = base / "selection_v2"; ctrl_dir = base / "selection_control_buggy_v1"
    hist_dir = c.SOURCE_A2S7C_STAGE / "experiments_v1/supervised_selection"
    freeze_sha = c.sha_file(c.config_path())
    keys = [f"cm__{t}__seed{s}__{a}" for t in c.COMM_TASKS for s in c.COMM_SEEDS for a in c.ARCHS]
    missing = []; invalid = []
    rows = []
    by_arch_changed = Counter(); by_arch_total = Counter()
    by_task_arch_changed = Counter(); by_task_arch_total = Counter()
    u1_fail = []
    max_val_diff_changed = 0.0
    max_grid_diff_changed = 0.0
    hist_compare = Counter()
    hist_platform_changes = []
    for key in keys:
        iid, arch = key.rsplit("__", 1)
        task = iid.split("__")[1]
        sp = sel_dir / f"{key}__selection.json"; cp = ctrl_dir / f"{key}__selection.json"
        if not (sp.is_file() and cp.is_file()):
            missing.append(key); continue
        try:
            sr = c.read_json(sp); cr = c.read_json(cp)
        except Exception:
            invalid.append(key); continue
        if (sr.get("status") != "complete" or cr.get("status") != "complete"
                or sr.get("correction_version") != c.CORRECTION_VERSION
                or cr.get("correction_version") != c.CORRECTION_VERSION
                or sr.get("freeze_config_sha256") != freeze_sha
                or cr.get("freeze_config_sha256") != freeze_sha):
            invalid.append(key); continue
        sc = content(sr); cc = content(cr)
        canon_equal = c.canon(sc) == c.canon(cc)
        hp_eq = (float(sr["selected_lr"]) == float(cr["selected_lr"]) and
                 float(sr["selected_weight_decay"]) == float(cr["selected_weight_decay"]))
        ep_eq = int(sr["selected_epochs"]) == int(cr["selected_epochs"])
        val_diff = abs(float(sr["mean_inner_val_nll"]) - float(cr["mean_inner_val_nll"]))
        gd = grid_max_diff(sr, cr)
        changed = not (canon_equal and hp_eq and ep_eq and val_diff == 0.0 and gd == 0.0)
        by_arch_total[arch] += 1; by_task_arch_total[(task, arch)] += 1
        if changed:
            by_arch_changed[arch] += 1; by_task_arch_changed[(task, arch)] += 1
            max_val_diff_changed = max(max_val_diff_changed, val_diff)
            max_grid_diff_changed = max(max_grid_diff_changed, gd)
        if arch == "U1":
            if not (canon_equal and hp_eq and ep_eq and val_diff == 0.0 and gd == 0.0):
                u1_fail.append({"key": key, "canon_equal": canon_equal, "hp_eq": hp_eq,
                                "ep_eq": ep_eq, "val_diff": val_diff, "grid_diff": gd})
        # Compare to historical stored GPU epoch selection metadata (platform diagnostics)
        hpth = hist_dir / f"{key}__selection.json"
        if hpth.is_file():
            hr = c.read_json(hpth)
            same_hp = (float(hr["selected_lr"]) == float(sr["selected_lr"]) and
                       float(hr["selected_weight_decay"]) == float(sr["selected_weight_decay"]))
            same_ep = int(hr["selected_epochs"]) == int(sr["selected_epochs"])
            hdiff = abs(float(hr["mean_inner_val_nll"]) - float(sr["mean_inner_val_nll"]))
            hist_compare["compared"] += 1
            hist_compare["same_hp"] += int(same_hp)
            hist_compare["same_epochs"] += int(same_ep)
            hist_compare["same_hp_and_epochs"] += int(same_hp and same_ep)
            hist_compare["val_nll_diff_gt_1e-5"] += int(hdiff > 1e-5)
            if not (same_hp and same_ep and hdiff <= 1e-5):
                hist_platform_changes.append({"key": key, "same_hp": same_hp, "same_epochs": same_ep,
                                              "hist_epochs": int(hr["selected_epochs"]),
                                              "corr_epochs": int(sr["selected_epochs"]),
                                              "val_nll_abs_diff": hdiff})
        rows.append({"key": key, "arch": arch, "task": task, "changed": bool(changed),
                     "hp_equal": hp_eq, "epochs_equal": ep_eq, "val_nll_diff": val_diff,
                     "grid_max_diff": gd, "canon_equal": canon_equal,
                     "selected_lr": sr["selected_lr"], "selected_weight_decay": sr["selected_weight_decay"],
                     "selected_epochs": sr["selected_epochs"],
                     "mean_inner_val_nll": sr["mean_inner_val_nll"]})
    counts_ok = (len(keys) == 140 and not missing and not invalid and len(rows) == 140)
    u1_controls = sum(1 for r in rows if r["arch"] == "U1")
    u1_ok = bool(counts_ok and u1_controls == 20 and len(u1_fail) == 0)
    receipt = {
        "schema_version": "paper_a_a2s7cr2_task2_selection_gate_v1",
        "status": "A2S7CR2_SELECTION_GATE_PASSED" if (counts_ok and u1_ok) else "A2S7CR2_SELECTION_GATE_FAILED",
        "all_checks_passed": bool(counts_ok and u1_ok),
        "starting_head": c.AUDIT_START_HEAD,
        "exposed_selection_records": 140,
        "corrected_records_complete": len(rows),
        "control_records_complete": len(rows),
        "missing_keys": missing[:20], "invalid_keys": invalid[:20],
        "u1_negative_control": {"u1_records": int(u1_controls), "u1_changed": int(by_arch_changed.get("U1", 0)),
                                "u1_exact_invariance_passed": bool(u1_ok), "failures": u1_fail[:20]},
        "outcome_changed_records_total": int(sum(by_arch_changed.values())),
        "outcome_unchanged_records_total": int(140 - sum(by_arch_changed.values())),
        "changed_by_arch": dict(by_arch_changed), "total_by_arch": dict(by_arch_total),
        "changed_by_task_arch": {f"{k[0]}__{k[1]}": v for k, v in sorted(by_task_arch_changed.items())},
        "total_by_task_arch": {f"{k[0]}__{k[1]}": v for k, v in sorted(by_task_arch_total.items())},
        "max_val_nll_abs_diff_changed": float(max_val_diff_changed),
        "max_grid_diff_changed": float(max_grid_diff_changed),
        "historical_stored_selection_comparison": {
            **{k: int(v) for k, v in hist_compare.items()},
            "note": "corrected CPU selection vs stored historical GPU selection; differences may reflect platform numerical drift, whereas U1 negative control uses same-platform buggy-control exact comparison",
            "n_changed_vs_historical": len(hist_platform_changes),
            "changed_sample": hist_platform_changes[:20],
        },
        "timing": {"wall_s": float(time.time() - t0)},
    }
    priv = base / "selection_gate_v1.json"; c.safe_write_json(priv, receipt, stage)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK2_SELECTION_GATE_RECEIPT.json"
    pub_out = dict(receipt); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": receipt["status"], "all_checks_passed": receipt["all_checks_passed"],
                      "u1": receipt["u1_negative_control"],
                      "changed_total": receipt["outcome_changed_records_total"],
                      "changed_by_arch": receipt["changed_by_arch"],
                      "max_val_diff_changed": receipt["max_val_nll_abs_diff_changed"],
                      "historical_comparison": receipt["historical_stored_selection_comparison"]["same_hp_and_epochs"],
                      "historical_compared": receipt["historical_stored_selection_comparison"]["compared"],
                      "receipt_sha256": c.sha_file(pub)}, indent=2))
    if not receipt["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
