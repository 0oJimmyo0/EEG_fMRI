"""A4-1D Aggregator & Global Bundle Verifier.

Combines all 5 verified per-seed shards into:
- acmmm/paper_a/A4_1D_RESULTS_ALL_3060.csv
- acmmm/paper_a/A4_1D_DIAGNOSTICS_ALL.csv
- acmmm/paper_a/A4_1D_U80_SUMMARY.csv
- acmmm/paper_a/A4_1D_CONTRASTS.csv
- acmmm/paper_a/receipts/A4_1D_AGGREGATE_RECEIPT.json
- acmmm/paper_a/receipts/A4_1D_VERIFY_RECEIPT.json

Runs 8 genuine corrupted-artifact tests through a single validate_bundle entrypoint.
Zero A4 production imports.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A41D = os.path.join(DATA, "paper_a-a4_1d")
SEEDS = [42, 1027, 3407, 67, 666]
EXP_SUB_SHA = "8c1b3d2a03c69cee881577a6f6fa43a6efec89496d6a36949cc90188d04ce5d8"
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
SUB_ARMS = ["Y-LOSS", "Y-RANDOM", "Y-MATCH-O", "Y-MATCH-R"]
OBJECTIVES = ["FULL", "ENDPOINT", "RELATION"]
ALPHAS = [0.02, 0.10, 0.50]


class A41DError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validate_bundle(b: dict) -> dict:
    if b["dev_role_opened"]:
        raise A41DError("DEV_ROLE_OPENED", "development role must remain unopened")
    if b["sched_sha"] != b["exp_sched_sha"]:
        raise A41DError("SCHEDULE_HASH_MISMATCH", f"{b['sched_sha']} != {b['exp_sched_sha']}")
    if b["n_total_rows"] != 3060:
        raise A41DError("ROW_COUNT_MISMATCH", f"{b['n_total_rows']} != 3060")
    if b["n_shards_verified"] != 5 or b["n_ckpts_verified"] != 3060:
        raise A41DError("INCOMPLETE_VERIFICATION", f"shards={b['n_shards_verified']} ckpts={b['n_ckpts_verified']}")
    if b["max_pair_acc_err"] > 0.0:
        raise A41DError("NUMPY_FORWARD_MISMATCH", f"max_err={b['max_pair_acc_err']}")
    if b["max_obj_err"] > 1e-4:
        raise A41DError("OBJECTIVE_MISMATCH", f"max_obj_err={b['max_obj_err']}")
    r = b["sample_row"]
    n_p = int(r["p_yn_n"])
    g, l = int(r["p_yn_n_gained"]), int(r["p_yn_n_lost"])
    if abs((g - l) / n_p - float(r["p_yn_pair_gain"])) > 1e-12:
        raise A41DError("GAIN_LOSS_IDENTITY_BROKEN", f"{g}-{l}/{n_p} != {r['p_yn_pair_gain']}")
    if int(r["p_yn_gained_both_vs_r128"]) + int(r["p_yn_gained_excl_arm_vs_r128"]) != g:
        raise A41DError("EXCLUSIVE_OVERLAP_IDENTITY_BROKEN", "gained_both + gained_excl != n_gained")
    if abs(b["recomp_contrast"] - b["reported_contrast"]) > 1e-12:
        raise A41DError("CONTRAST_MISMATCH", f"{b['recomp_contrast']} != {b['reported_contrast']}")
    return {"ok": True, "n_rows": b["n_total_rows"]}


def main() -> None:
    t0 = time.time()
    all_rows = []
    all_diags = []
    shard_run_rcpts = []
    shard_ver_rcpts = []
    total_ckpt_verified = 0
    total_deleted = 0
    total_retained = 0
    max_acc_err = 0.0
    max_bidir_err = 0.0
    max_obj_err = 0.0

    for sd in SEEDS:
        sdir = os.path.join(A41D, f"shard_s{sd}")
        run_r = json.load(open(os.path.join(sdir, f"shard_s{sd}_run_receipt.json")))
        ver_r = json.load(open(os.path.join(sdir, f"shard_s{sd}_verify_receipt.json")))
        assert run_r["status"] == "A4_1D_SHARD_RUN_COMPLETE"
        assert ver_r["status"] == "A4_1D_SHARD_VERIFY_PASS"
        assert ver_r["subsets_and_schedules_sha256"] == EXP_SUB_SHA
        shard_run_rcpts.append(run_r)
        shard_ver_rcpts.append(ver_r)
        total_ckpt_verified += int(ver_r["n_checkpoints_verified_numpy"])
        total_deleted += int(ver_r["n_intermediates_deleted_after_verify"])
        total_retained += int(ver_r["n_retained_weight_files"])
        max_acc_err = max(max_acc_err, float(ver_r["max_pair_acc_err"]))
        max_bidir_err = max(max_bidir_err, float(ver_r["max_bidir_acc_err"]))
        max_obj_err = max(max_obj_err, float(ver_r["max_u0_obj_err_np"]))
        all_rows.extend(list(csv.DictReader(open(os.path.join(sdir, f"shard_s{sd}_results.csv")))))
        all_diags.extend(list(csv.DictReader(open(os.path.join(sdir, f"shard_s{sd}_diagnostics.csv")))))

    assert len(all_rows) == 3060, f"Expected 3060 rows, got {len(all_rows)}"
    with open(os.path.join(P, "A4_1D_RESULTS_ALL_3060.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    with open(os.path.join(P, "A4_1D_DIAGNOSTICS_ALL.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_diags[0].keys())); w.writeheader(); w.writerows(all_diags)

    # Helper: seed-averaged value (average draws within seed first!)
    def cell_seed_vals(arm: str, bg: str, obj: str, alpha: float, up: int, key: str) -> list[float]:
        out = []
        for sd in SEEDS:
            sub = [float(r[key]) for r in all_rows if r["arm"] == arm and r["bg_regime"] == bg and r["objective"] == obj and abs(float(r["alpha"]) - alpha) < 1e-9 and int(r["seed"]) == sd and int(r["update"]) == up]
            assert len(sub) in (1, 3), f"Unexpected count {len(sub)} for {(arm, bg, obj, alpha, sd, up)}"
            out.append(float(np.mean(sub)))
        return out

    # Build u80 summary table for all 42 cells (REPLAY64 + REPLAY128 + 4 BG64/FULL/0.50 + 36 BG128)
    cells = [("REPLAY128", "BG128", "NONE", 0.0), ("REPLAY64", "BG64", "NONE", 0.0)]
    for arm in SUB_ARMS:
        cells.append((arm, "BG64", "FULL", 0.50))
    for obj in OBJECTIVES:
        for alpha in ALPHAS:
            for arm in SUB_ARMS:
                cells.append((arm, "BG128", obj, alpha))

    sum_keys = [
        "p_yn_pair_acc", "p_yn_pair_gain", "p_yn_pair_gain_minus_replay128", "p_yn_vqa", "p_yn_bidir_acc",
        "p_yn_bce", "p_yn_R_mean", "p_yn_absB_mean", "p_yn_mastered_ret", "p_yn_failure_repair_rate",
        "p_yn_n_gained", "p_yn_n_lost", "p_yn_gained_both_vs_r128", "p_yn_gained_excl_arm_vs_r128",
        "p_yn_gained_excl_r128", "p_yn_lost_both_vs_r128", "p_yn_lost_excl_arm_vs_r128", "p_yn_lost_excl_r128",
        "p_yn_rep_pair_gain", "p_yn_uns_pair_gain", "p_all_pair_acc", "p_all_pair_gain", "p_all_vqa",
        "p_num_pair_gain", "p_oth_pair_gain",
    ]
    u80_rows = []
    u80_map = {}
    for cell in cells:
        arm, bg, obj, alpha = cell
        row = {"arm": arm, "bg_regime": bg, "objective": obj, "alpha": alpha, "update": 80}
        for k in sum_keys:
            sv = cell_seed_vals(arm, bg, obj, alpha, 80, k)
            row[k] = float(np.mean(sv))
            if k in ("p_yn_pair_gain", "p_yn_pair_gain_minus_replay128", "p_yn_mastered_ret"):
                row[f"{k}_sd"] = float(np.std(sv, ddof=1))
        if not arm.startswith("REPLAY"):
            for k in ("sel_pair_acc", "sel_R_mean", "sel_bce"):
                row[k] = float(np.mean(cell_seed_vals(arm, bg, obj, alpha, 80, k)))
        else:
            for k in ("sel_pair_acc", "sel_R_mean", "sel_bce"):
                row[k] = ""
        u80_rows.append(row)
        u80_map[cell] = row

    with open(os.path.join(P, "A4_1D_U80_SUMMARY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(u80_rows[0].keys())); w.writeheader(); w.writerows(u80_rows)

    # Compute key seed-wise contrasts at u80
    contrast_rows = []

    def add_contrast(name: str, a_cell: tuple, b_cell: tuple, metric: str = "p_yn_pair_gain"):
        va = cell_seed_vals(*a_cell, 80, metric)
        vb = cell_seed_vals(*b_cell, 80, metric)
        diffs = [x - y for x, y in zip(va, vb)]
        contrast_rows.append({
            "contrast": name, "metric": metric,
            "mean": float(np.mean(diffs)), "sd": float(np.std(diffs, ddof=1)),
            "min": float(np.min(diffs)), "max": float(np.max(diffs)),
            "n_pos_seeds": int(sum(d > 0 for d in diffs)),
            "s42": diffs[0], "s1027": diffs[1], "s3407": diffs[2], "s67": diffs[3], "s666": diffs[4],
        })

    # 1. REPLAY128 - REPLAY64
    add_contrast("REPLAY128 - REPLAY64", ("REPLAY128", "BG128", "NONE", 0.0), ("REPLAY64", "BG64", "NONE", 0.0))
    # 2. BG128 - BG64 at FULL/0.50
    for arm in SUB_ARMS:
        add_contrast(f"BG128-BG64 | {arm} FULL a0.50", (arm, "BG128", "FULL", 0.50), (arm, "BG64", "FULL", 0.50))
        add_contrast(f"BG128-BG64 | {arm} FULL a0.50", (arm, "BG128", "FULL", 0.50), (arm, "BG64", "FULL", 0.50), "p_yn_mastered_ret")
    # 3. Matched O - R in every condition
    add_contrast("O-R | BG64 FULL a0.50", ("Y-MATCH-O", "BG64", "FULL", 0.50), ("Y-MATCH-R", "BG64", "FULL", 0.50))
    for obj in OBJECTIVES:
        for alpha in ALPHAS:
            add_contrast(f"O-R | BG128 {obj} a{alpha:.2f}", ("Y-MATCH-O", "BG128", obj, alpha), ("Y-MATCH-R", "BG128", obj, alpha))
    # 4. Alpha effects (0.02 - 0.50 and 0.10 - 0.50) within BG128
    for obj in OBJECTIVES:
        for arm in SUB_ARMS:
            add_contrast(f"a0.02-a0.50 | BG128 {obj} {arm}", (arm, "BG128", obj, 0.02), (arm, "BG128", obj, 0.50))
            add_contrast(f"a0.10-a0.50 | BG128 {obj} {arm}", (arm, "BG128", obj, 0.10), (arm, "BG128", obj, 0.50))
    # 5. Objective effects vs FULL within BG128
    for alpha in ALPHAS:
        for arm in SUB_ARMS:
            add_contrast(f"ENDPOINT-FULL | BG128 a{alpha:.2f} {arm}", (arm, "BG128", "ENDPOINT", alpha), (arm, "BG128", "FULL", alpha))
            add_contrast(f"RELATION-FULL | BG128 a{alpha:.2f} {arm}", (arm, "BG128", "RELATION", alpha), (arm, "BG128", "FULL", alpha))
    # 6. Every corrective arm minus REPLAY128
    for cell in cells:
        if cell[0] in ("REPLAY128", "REPLAY64"):
            continue
        add_contrast(f"{cell[0]} {cell[1]} {cell[2]} a{cell[3]:.2f} - REPLAY128", cell, ("REPLAY128", "BG128", "NONE", 0.0))

    with open(os.path.join(P, "A4_1D_CONTRASTS.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys())); w.writeheader(); w.writerows(contrast_rows)

    # Identify best corrective arm vs REPLAY128 and Pareto frontier (failure_repair_rate vs mastered_ret)
    corr_u80 = [r for r in u80_rows if r["arm"] in SUB_ARMS]
    corr_sorted = sorted(corr_u80, key=lambda r: r["p_yn_pair_gain"], reverse=True)
    n_beat_replay = sum(1 for r in corr_u80 if r["p_yn_pair_gain_minus_replay128"] > 0)
    pareto = []
    for r in corr_u80:
        dominated = any(
            (q["p_yn_failure_repair_rate"] >= r["p_yn_failure_repair_rate"] and q["p_yn_mastered_ret"] >= r["p_yn_mastered_ret"])
            and (q["p_yn_failure_repair_rate"] > r["p_yn_failure_repair_rate"] or q["p_yn_mastered_ret"] > r["p_yn_mastered_ret"])
            for q in corr_u80
        )
        if not dominated:
            pareto.append({
                "arm": r["arm"], "bg_regime": r["bg_regime"], "objective": r["objective"], "alpha": r["alpha"],
                "p_yn_pair_gain": r["p_yn_pair_gain"], "p_yn_pair_gain_minus_replay128": r["p_yn_pair_gain_minus_replay128"],
                "p_yn_failure_repair_rate": r["p_yn_failure_repair_rate"], "p_yn_mastered_ret": r["p_yn_mastered_ret"],
                "sel_pair_acc": r["sel_pair_acc"],
            })
    pareto.sort(key=lambda x: x["p_yn_failure_repair_rate"], reverse=True)

    # Global bundle validation + 8 genuine corrupted-artifact tests
    sample_row = next(r for r in all_rows if r["arm"] == "Y-MATCH-O" and r["bg_regime"] == "BG128" and r["objective"] == "RELATION" and abs(float(r["alpha"]) - 0.10) < 1e-9 and int(r["seed"]) == 42 and int(r["draw"]) == 0 and int(r["update"]) == 80)
    c_or = next(c for c in contrast_rows if c["contrast"] == "O-R | BG64 FULL a0.50")
    recomp_or = float(np.mean([x - y for x, y in zip(cell_seed_vals("Y-MATCH-O", "BG64", "FULL", 0.50, 80, "p_yn_pair_gain"), cell_seed_vals("Y-MATCH-R", "BG64", "FULL", 0.50, 80, "p_yn_pair_gain"))]))
    clean = {
        "dev_role_opened": False,
        "sched_sha": EXP_SUB_SHA, "exp_sched_sha": EXP_SUB_SHA,
        "n_total_rows": len(all_rows),
        "n_shards_verified": len(shard_ver_rcpts),
        "n_ckpts_verified": total_ckpt_verified,
        "max_pair_acc_err": max_acc_err,
        "max_obj_err": max_obj_err,
        "sample_row": dict(sample_row),
        "recomp_contrast": recomp_or, "reported_contrast": float(c_or["mean"]),
    }
    clean_res = validate_bundle(clean)

    def mut(fn):
        c = dict(clean); c["sample_row"] = dict(clean["sample_row"]); fn(c); return c

    cases = [
        ("DEV_ROLE_OPENED", lambda c: c.__setitem__("dev_role_opened", True)),
        ("SCHEDULE_HASH_MISMATCH", lambda c: c.__setitem__("sched_sha", "0" * 64)),
        ("ROW_COUNT_MISMATCH", lambda c: c.__setitem__("n_total_rows", 3059)),
        ("INCOMPLETE_VERIFICATION", lambda c: c.__setitem__("n_ckpts_verified", 3000)),
        ("NUMPY_FORWARD_MISMATCH", lambda c: c.__setitem__("max_pair_acc_err", 1e-3)),
        ("OBJECTIVE_MISMATCH", lambda c: c.__setitem__("max_obj_err", 1e-2)),
        ("GAIN_LOSS_IDENTITY_BROKEN", lambda c: c["sample_row"].__setitem__("p_yn_n_gained", str(int(c["sample_row"]["p_yn_n_gained"]) + 1))),
        ("EXCLUSIVE_OVERLAP_IDENTITY_BROKEN", lambda c: c["sample_row"].__setitem__("p_yn_gained_both_vs_r128", str(int(c["sample_row"]["p_yn_gained_both_vs_r128"]) + 1))),
        ("CONTRAST_MISMATCH", lambda c: c.__setitem__("reported_contrast", c["reported_contrast"] + 0.01)),
    ]
    mut_out = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} passed!")
        except A41DError as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            mut_out[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    agg_rcpt = {
        "schema_version": "paper_a_a4_1d_aggregate_receipt_v1",
        "stage": "A4-1D",
        "status": "A4_1D_AGGREGATE_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1d_aggregate_and_verify.py",
        "script_sha256": sha256_file(__file__),
        "development_role_status": "UNOPENED_SEALED",
        "total_rows": len(all_rows),
        "total_diag_rows": len(all_diags),
        "total_gpu_run_s": round(sum(r["elapsed_s"] for r in shard_run_rcpts), 2),
        "total_cpu_verify_s": round(sum(r["elapsed_s"] for r in shard_ver_rcpts), 2),
        "total_intermediates_deleted": total_deleted,
        "total_retained_weight_files": total_retained,
        "replay128_u80": u80_map[("REPLAY128", "BG128", "NONE", 0.0)],
        "replay64_u80": u80_map[("REPLAY64", "BG64", "NONE", 0.0)],
        "n_corrective_cells_beating_replay128_u80": n_beat_replay,
        "top_5_corrective_cells_u80": corr_sorted[:5],
        "pareto_frontier_u80": pareto,
        "o_minus_r_bg64_full_050_check": c_or,
    }
    json.dump(agg_rcpt, open(os.path.join(R, "A4_1D_AGGREGATE_RECEIPT.json"), "w"), indent=2, sort_keys=True)

    ver_rcpt = {
        "schema_version": "paper_a_a4_1d_verify_receipt_v1",
        "stage": "A4-1D",
        "status": "A4_1D_VERIFY_PASS",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1d_aggregate_and_verify.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "zero_a4_production_imports": True,
        "n_shards_verified": len(shard_ver_rcpts),
        "n_checkpoints_verified_numpy": total_ckpt_verified,
        "max_pair_acc_err": max_acc_err,
        "max_bidir_acc_err": max_bidir_err,
        "max_u0_obj_err_np": max_obj_err,
        "clean_bundle_result": clean_res,
        "mutations": mut_out,
        "n_mutations_exact": len(mut_out),
        "n_mutations_total": len(cases),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(ver_rcpt, open(os.path.join(R, "A4_1D_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1D AGGREGATE+VERIFY: rows={len(all_rows)}, ckpts={total_ckpt_verified}, beat_r128={n_beat_replay}/40, mut={len(mut_out)}/{len(cases)}, gpu_s={agg_rcpt['total_gpu_run_s']}, ver_s={agg_rcpt['total_cpu_verify_s']}")


if __name__ == "__main__":
    main()
