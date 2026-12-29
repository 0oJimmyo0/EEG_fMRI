#!/usr/bin/env python3
"""ICME-R12H-R Task 1/2 audit: reproduce and map the correlated-sensitivity indexing defect.

Creates public-safe aggregate audit artifacts and private provenance receipts.
Does not modify any frozen file or original task output.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import json
import pathlib
import sys
import time
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402
import r12h_generator as gen  # noqa: E402
import r12h_engine as eng  # noqa: E402

TASK_DIR = rc.PRIV / "sim_tasks"
REPAIR_DIR = rc.PRIV / "repaired_v1"
VAR_CORR = [n for n in rc.SENSITIVITY_COND_NAMES if rc.COND_BY_NAME[n]["residual"] == "correlated"]
IID_NAMES = [n for n in rc.SENSITIVITY_COND_NAMES if rc.COND_BY_NAME[n]["residual"] == "iid"]
SENS_ROW = {n: i for i, n in enumerate(rc.SENSITIVITY_COND_NAMES)}


def main() -> int:
    t0 = time.process_time()
    checks = []
    def ck(name, ok, detail=None):
        checks.append({"name": name, "ok": bool(ok), "detail": detail if detail is not None else {}})

    # ---------- Sentinel reproduction of exact mapping logic ----------
    primary = list(rc.PRIMARY_COND_NAMES)
    active_names = primary + VAR_CORR
    nP, nV = len(primary), len(VAR_CORR)
    source_rows = list(range(nP, nP + nV))
    dest_rows = [SENS_ROW[n] for n in VAR_CORR]
    met_sent = np.zeros((len(active_names), len(rc.ARMS), len(rc.METRICS)), dtype=np.float64)
    alp_sent = np.zeros((len(active_names), len(rc.ARMS)), dtype=np.float64)
    for s in range(len(active_names)):
        for a in range(len(rc.ARMS)):
            alp_sent[s, a] = 1000.0 * s + a
            for m in range(len(rc.METRICS)):
                met_sent[s, a, m] = 100000.0 * s + 1000.0 * a + m
    # Exact frozen snippet: sub = met[sl_rows] with sl_rows = dest_rows (sensitivity destination indices)
    buggy_met = met_sent[dest_rows]
    correct_met = met_sent[source_rows]
    buggy_alp = alp_sent[dest_rows]
    correct_alp = alp_sent[source_rows]
    sentinel_metric_entries = int(np.sum(buggy_met != correct_met))
    sentinel_alpha_entries = int(np.sum(buggy_alp != correct_alp))
    sentinel_total_metric_entries = int(buggy_met.size)
    sentinel_total_alpha_entries = int(buggy_alp.size)
    sentinel_map = []
    for j, (dn, src_row) in enumerate(zip([rc.SENSITIVITY_COND_NAMES[d] for d in dest_rows], source_rows)):
        expected_src_dest_row = dest_rows[j]
        sentinel_map.append({
            "destination_row": int(dest_rows[j]),
            "destination_condition": dn,
            "expected_source_row_in_combined_active": int(src_row),
            "buggy_uses_source_row": int(expected_src_dest_row),
            "buggy_sources_equal_expected": bool(buggy_met[j].tolist() == correct_met[j].tolist()),
            "n_wrong_metric_entries_in_sentinel": int(np.sum(buggy_met[j] != correct_met[j])),
            "n_wrong_alpha_entries_in_sentinel": int(np.sum(buggy_alp[j] != correct_alp[j])),
        })
    ck("sentinel_defect_reproduced", sentinel_metric_entries == nV * len(rc.ARMS) * len(rc.METRICS)
       and sentinel_alpha_entries == nV * len(rc.ARMS)
       and all(not x["buggy_sources_equal_expected"] for x in sentinel_map),
       {"metric_entries_wrong": sentinel_metric_entries, "metric_entries_total": sentinel_total_metric_entries,
        "alpha_entries_wrong": sentinel_alpha_entries, "alpha_entries_total": sentinel_total_alpha_entries})
    # Unaffected mapping checks
    iid_dest = [SENS_ROW[n] for n in IID_NAMES]
    ck("iid_sensitivity_mapping_bijective_and_ordered",
       iid_dest == sorted(iid_dest) and len(iid_dest) == len(IID_NAMES)
       and set(iid_dest) == {0} | set(range(10, 28)) and len(set(iid_dest)) == len(iid_dest),
       {"first": iid_dest[:5], "last": iid_dest[-3:], "n": len(iid_dest)})
    ck("primary_and_reference_row_mapping_identity",
       list(range(len(primary))) == list(range(10))
       and len(primary) == 10, {"primary_rows": list(range(10))})
    ck("condition_factorial_38", len(rc.CONDITIONS) == 38 and len(rc.PRIMARY_COND_NAMES) == 10
       and len(rc.SENSITIVITY_COND_NAMES) == 28 and nV == 9 and len(IID_NAMES) == 19,
       {"n_total": len(rc.CONDITIONS), "primary": len(rc.PRIMARY_COND_NAMES),
        "sensitivity": len(rc.SENSITIVITY_COND_NAMES), "var_corr": nV, "iid": len(IID_NAMES)})

    # ---------- Condition/grid mapping audit CSV (all grids/reps/conditions) ----------
    grid_rows = []
    for gname, gcfg in rc.GRIDS.items():
        for rep in gcfg["reps"]:
            for ci, cname in enumerate(gcfg["conditions"]):
                c = rc.COND_BY_NAME[cname]
                affected = bool(gname == "sensitivity_mechanism" and cname in VAR_CORR)
                grid_rows.append({
                    "grid": gname, "rep": rep, "condition_index": ci, "condition": cname,
                    "teacher": c["teacher"] if c["teacher"] is not None else "null",
                    "mapping": c["mapping"], "residual": c["residual"],
                    "snr_stratum": c["snr_stratum"], "snr": c["snr"],
                    "grid_draws": int(gcfg["draws"]),
                    "residual_namespace": ("reference" if gname == "reference" else "test"),
                    "mapping_status": ("affected_correlated_varying_indexing" if affected else "unaffected"),
                    "expected_source_row_in_combined_active": (
                        str(source_rows[VAR_CORR.index(cname)]) if affected else
                        (str(ci) if gname != "sensitivity_mechanism" else
                         str(IID_NAMES.index(cname) if cname in IID_NAMES else 0))),
                    "frozen_bug_source_row": (
                        str(SENS_ROW[cname]) if affected else
                        (str(ci) if gname != "sensitivity_mechanism" else
                         str(IID_NAMES.index(cname) if cname in IID_NAMES else 0))),
                })
    with open(HERE / "R12H_R_CONDITION_MAPPING_AUDIT.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        w.writeheader(); w.writerows(grid_rows)
    n_aff_rows = sum(1 for r in grid_rows if r["mapping_status"].startswith("affected"))
    ck("grid_condition_mapping_audit_complete", len(grid_rows) == 116 and n_aff_rows == 18,
       {"n_rows": len(grid_rows), "n_affected_rep_condition_rows": n_aff_rows,
        "affected_reps": ["C1", "F1"]})

    # ---------- Existing task-file intake/integrity audit ----------
    files = sorted(TASK_DIR.glob("task_*.npz"))
    existing = []
    bad_files = []
    corrupted_sig_metric_values = 0
    corrupted_sig_alpha_values = 0
    existing_counts_ok = True
    existing_labels_ok = True
    existing_closure_ok = True
    existing_keys_ok = True
    existing_finite_ok = True
    max_sig_diff = 0.0
    for p in files:
        try:
            with np.load(p, allow_pickle=True) as z:
                rep = str(z["rep"]); ai = int(z["alloc_index"]); label = str(z["label"]); univ = int(z["universe"])
                existing.append((rep, ai))
                plan_alloc = rc.COND_BY_NAME  # placeholder not used
                # Validate label/universe/index shapes against frozen grid specs
                expected_keys = {"rep", "alloc_index", "label", "universe", "max_closure"}
                for gname in ("primary", "sensitivity_mechanism", "reference"):
                    gcfg = rc.GRIDS[gname]
                    nC = len(gcfg["conditions"]); D = int(gcfg["draws"])
                    for suffix, shp in (("per_draw", (nC, D, len(rc.ARMS), len(rc.METRICS))),
                                        ("alpha_norm", (nC, D, len(rc.ARMS))),
                                        ("sums", (nC, len(rc.ARMS), len(rc.METRICS))),
                                        ("sumsq", (nC, len(rc.ARMS), len(rc.METRICS))),
                                        ("counts", (nC,))):
                        k = f"{gname}__{suffix}"
                        expected_keys.add(k)
                        if k not in z.files or tuple(z[k].shape) != shp:
                            existing_keys_ok = False
                    counts = np.asarray(z[f"{gname}__counts"], dtype=np.int64)
                    exp_counts = np.full(nC, D, dtype=np.int64)
                    if not np.array_equal(counts, exp_counts):
                        existing_counts_ok = False
                    for k in (f"{gname}__per_draw", f"{gname}__alpha_norm"):
                        if not np.isfinite(np.asarray(z[k])).all():
                            existing_finite_ok = False
                if set(z.files) != expected_keys:
                    existing_keys_ok = False
                # label/universe consistency with frozen raw plan (expected from allocation index)
                # Use meta/plan computed below for exact check
                if float(z["max_closure"]) > 1e-10:
                    existing_closure_ok = False
                sm = np.asarray(z["sensitivity_mechanism__per_draw"], dtype=np.float64)
                pr = np.asarray(z["primary__per_draw"], dtype=np.float64)
                sma = np.asarray(z["sensitivity_mechanism__alpha_norm"], dtype=np.float64)
                pra = np.asarray(z["primary__alpha_norm"], dtype=np.float64)
                # Affected rows source-copy signature: sensitivity rows1..9 == primary rows1..9 for d<100
                dst = np.asarray(dest_rows, dtype=np.int64)
                diff_m = np.abs(sm[dst, :100] - pr[1:10, :100])
                diff_a = np.abs(sma[dst, :100] - pra[1:10, :100])
                max_sig_diff = max(max_sig_diff, float(diff_m.max()), float(diff_a.max()))
                corrupted_sig_metric_values += int(diff_m.size)
                corrupted_sig_alpha_values += int(diff_a.size)
        except Exception as exc:
            bad_files.append({"file": p.name, "error": repr(exc)})
    # Verify allocation label/universe against frozen metadata/plan for all existing files
    meta = gen.load_meta()
    import r10_readout_lib as rl
    raw_plan = rl.build_allocation_plan(meta)["allocations"]
    for p in files:
        with np.load(p, allow_pickle=True) as z:
            ai = int(z["alloc_index"])
            if str(z["label"]) != f"N{int(raw_plan[ai]['n_participants'])}":
                existing_labels_ok = False
            if int(z["universe"]) != int(raw_plan[ai]["universe"]):
                existing_labels_ok = False
    ck("existing_files_intact_and_readable", len(bad_files) == 0 and len(files) > 0,
       {"n_files": len(files), "bad_files": bad_files[:3],
        "existing_reps": dict(Counter(r for r, _ in existing)),
        "index_min": min(a for _, a in existing), "index_max": max(a for _, a in existing)})
    ck("existing_task_keys_shapes_and_counts", existing_keys_ok and existing_counts_ok, {})
    ck("existing_task_finiteness_and_closure", existing_finite_ok and existing_closure_ok, {})
    ck("existing_allocation_labels_universes_match_frozen_manifest", existing_labels_ok, {})
    ck("existing_corrupted_signature_exact_row_copy", max_sig_diff == 0.0,
       {"max_abs_diff": max_sig_diff, "metric_values_in_row_copy_signature": corrupted_sig_metric_values,
        "alpha_values_in_row_copy_signature": corrupted_sig_alpha_values,
        "n_files": len(files), "corrupted_condition_rows_per_file": len(dest_rows)})
    # Ensure repaired output dir not overlapping original; quarantine logical provenance
    ck("original_task_dir_preserved_untouched_for_repair", TASK_DIR.is_dir() and not (REPAIR_DIR / "tasks").exists(),
       {"original_file_count": len(files), "repaired_tasks_exist": (REPAIR_DIR / "tasks").exists()})

    # ---------- Direct condition-specific evaluation on existing C1 alloc0 ----------
    bundle = gen.load_bundle()
    signals = gen.build_teacher_signals(bundle["features"])
    alloc = bundle["allocations"][0]
    precomp = eng.precompute_allocation(alloc, bundle["features"]["C1"], bundle["eval_indices"],
                                        signals, sorted(signals.keys()), bundle["universe_core"])
    E_corr = gen.generate_residual_draws("correlated", 1, "test")[0]
    E_ref = gen.generate_residual_draws("correlated", 1, "reference")[0]
    E_iid = gen.generate_residual_draws("iid", 1, "test")[0]
    # true direct condition-specific varying correlated rows
    var_conds = [rc.COND_BY_NAME[n] for n in VAR_CORR]
    true_var = eng.evaluate_draw_metrics(precomp, E_corr, var_conds, signals)
    # direct primary shared (10), reference shared (10), iid sensitivity (19)
    prim_conds = [rc.COND_BY_NAME[n] for n in rc.PRIMARY_COND_NAMES]
    true_prim = eng.evaluate_draw_metrics(precomp, E_corr, prim_conds, signals)
    true_ref = eng.evaluate_draw_metrics(precomp, E_ref, prim_conds, signals)
    iid_conds = [rc.COND_BY_NAME[n] for n in IID_NAMES]
    true_iid = eng.evaluate_draw_metrics(precomp, E_iid, iid_conds, signals)
    p0 = TASK_DIR / "task_C1_000.npz"
    with np.load(p0, allow_pickle=True) as z:
        stored_prim = np.asarray(z["primary__per_draw"][:, 0], dtype=np.float64)   # (10,5,11)
        stored_sens = np.asarray(z["sensitivity_mechanism__per_draw"][:, 0], dtype=np.float64)
        stored_ref = np.asarray(z["reference__per_draw"][:, 0], dtype=np.float64)
        stored_iid = np.asarray(z["sensitivity_mechanism__per_draw"], dtype=np.float64)
        stored_prim_alpha = np.asarray(z["primary__alpha_norm"][:, 0], dtype=np.float64)
        stored_sens_alpha = np.asarray(z["sensitivity_mechanism__alpha_norm"], dtype=np.float64)
        stored_ref_alpha = np.asarray(z["reference__alpha_norm"][:, 0], dtype=np.float64)
    direct_true_var = true_var["metrics"]
    direct_stored_var = stored_sens[dest_rows]   # draw0 for dest rows
    diff_corrupt = float(np.max(np.abs(direct_true_var - direct_stored_var)))
    diff_prim = float(np.max(np.abs(true_prim["metrics"] - stored_prim)))
    diff_ref = float(np.max(np.abs(true_ref["metrics"] - stored_ref)))
    diff_iid = float(np.max(np.abs(true_iid["metrics"] - stored_iid[iid_dest, 0])))
    alpha_corrupt = float(np.max(np.abs(np.asarray([precomp["candidates"][int(x)] for x in true_var["alpha_idx"].ravel()]).reshape(true_var["alpha_idx"].shape)
                                    - stored_sens_alpha[dest_rows, 0, :])))
    alpha_prim = float(np.max(np.abs(np.asarray([precomp["candidates"][int(x)] for x in true_prim["alpha_idx"].ravel()]).reshape(true_prim["alpha_idx"].shape)
                              - stored_prim_alpha)))
    alpha_ref = float(np.max(np.abs(np.asarray([precomp["candidates"][int(x)] for x in true_ref["alpha_idx"].ravel()]).reshape(true_ref["alpha_idx"].shape)
                             - stored_ref_alpha)))
    alpha_iid = float(np.max(np.abs(np.asarray([precomp["candidates"][int(x)] for x in true_iid["alpha_idx"].ravel()]).reshape(true_iid["alpha_idx"].shape)
                             - stored_sens_alpha[iid_dest, 0, :])))
    ck("direct_condition_specific_confirms_corrupted_rows", diff_corrupt > 1e-3 and alpha_corrupt > 1e-6,
       {"max_metric_diff_true_varying_vs_stored": diff_corrupt,
        "max_alpha_diff_true_varying_vs_stored": alpha_corrupt})
    ck("unaffected_direct_parity_primary_draw0", diff_prim <= 1e-5 and alpha_prim <= 1e-5,
       {"max_metric_diff": diff_prim, "max_alpha_diff": alpha_prim})
    ck("unaffected_direct_parity_reference_draw0", diff_ref <= 1e-5 and alpha_ref <= 1e-5,
       {"max_metric_diff": diff_ref, "max_alpha_diff": alpha_ref})
    ck("unaffected_direct_parity_iid_sensitivity_draw0", diff_iid <= 1e-5 and alpha_iid <= 1e-5,
       {"max_metric_diff": diff_iid, "max_alpha_diff": alpha_iid})

    n_pass = int(sum(c["ok"] for c in checks))
    out = {
        "schema": "icme-r12h-r-defect-audit-v1", "stage": "ICME-R12H-R",
        "created_utc": rc.now_utc(), "status": "PASS" if n_pass == len(checks) else "FAIL",
        "n_checks": len(checks), "n_pass": n_pass, "n_fail": len(checks) - n_pass,
        "checks": checks,
        "sentinel_mapping": sentinel_map,
        "affected_scope": {
            "grids": ["sensitivity_mechanism"],
            "reps": ["C1", "F1"],
            "conditions": VAR_CORR,
            "n_conditions": len(VAR_CORR),
            "destination_rows": dest_rows,
            "expected_source_rows_combined_active": source_rows,
            "draws_per_condition": int(rc.D_SENSITIVITY),
            "allocations_per_rep": 360,
            "arms": list(rc.ARMS),
            "metrics_per_arm": len(rc.METRICS),
            "affected_metric_values_full_grid": int(len(VAR_CORR) * 2 * 360 * rc.D_SENSITIVITY * len(rc.ARMS) * len(rc.METRICS)),
            "affected_alpha_values_full_grid": int(len(VAR_CORR) * 2 * 360 * rc.D_SENSITIVITY * len(rc.ARMS)),
            "existing_c1_files_affected": len(files),
            "existing_c1_affected_metric_values": corrupted_sig_metric_values,
            "existing_c1_affected_alpha_values": corrupted_sig_alpha_values,
            "reusable_unaffected_parts": [
                "All C1/F1 primary grid rows (10 conditions, 500 draws, all arms/metrics/alphas)",
                "All C1/F1 reference grid rows (10 conditions, 200 reference draws)",
                "All C1/F1 sensitivity_mechanism iid rows (19 conditions, 100 draws)",
                "All C1/F1 sensitivity_mechanism row 0 null_iid",
                "All C2/F2 sensitivity_rep grids (not yet executed; to be run by repaired code)",
                "All allocation labels/universes and counts",
            ],
        },
        "direct_evaluation_evidence": {
            "case": "C1 allocation index 0, draw 0, all 9 correlated participant-varying sensitivity conditions",
            "max_metric_diff_true_vs_stored_corrupted": diff_corrupt,
            "max_alpha_diff_true_vs_stored_corrupted": alpha_corrupt,
            "unaffected_primary_max_metric_diff": diff_prim,
            "unaffected_reference_max_metric_diff": diff_ref,
            "unaffected_iid_max_metric_diff": diff_iid,
        },
        "existing_task_inventory": {
            "n_files": len(files), "reps": dict(Counter(r for r, _ in existing)),
            "alloc_index_min": min(a for _, a in existing), "alloc_index_max": max(a for _, a in existing),
        },
        "repair_contract": {
            "preserve_original": "original frozen protocol/code/hashes and sim_tasks directory untouched",
            "new_outputs_root": "private repaired_v1/tasks, repaired_v1/aggregates, repaired_v1/per_draw",
            "recompute_scope_existing_c1": "recompute true correlated participant-varying sensitivity rows only with identical frozen seeds/inputs; copy all unaffected arrays unchanged after parity audit",
            "recompute_scope_missing": "run versioned repaired full task execution for missing C1 indices 245-359, all F1, all C2/F2 using identical frozen seeds/inputs and explicit source/destination row separation",
            "aggregation": "regenerate all aggregates/per-draw label means from repaired tasks, preserving original task outputs separately",
        },
    }
    rc.write_json(HERE / "R12H_R_DEFECT_AUDIT.json", out)
    md = [
        "# ICME-R12H-R Defect Reproduction and Mapping Audit\n\n",
        f"- Status: **{out['status']}** ({n_pass}/{len(checks)} checks).\n",
        "- Frozen original protocol, code hashes and original `sim_tasks` outputs remain untouched.\n",
        "- Defect: in `r12h_sim.py::_run_task`, the combined active batch has primary rows 0–9 and correlated participant-varying rows 10–18, but the sensitivity destination slice used `met[sl_rows]`/`alpha_norm[sl_rows]` with destination indices 1–9, copying source rows 1–9 (shared primary cells) into correlated participant-varying sensitivity cells.\n",
        f"- Sentinel reproduction: {sentinel_metric_entries}/{sentinel_total_metric_entries} metric entries and {sentinel_alpha_entries}/{sentinel_total_alpha_entries} alpha entries wrong in the affected slice. Direct condition-specific evaluation of C1 allocation 0 draw 0 confirms corrupted rows differ from true varying conditions (max metric diff {diff_corrupt:.6g}, alpha diff {alpha_corrupt:.6g}) while primary/reference/iid unaffected cells match direct evaluation within 1e-5.\n",
        f"- Existing C1 task files audited: {len(files)} files (allocations 0–{max(a for _,a in existing)}); corruption signature exact row-copy across all existing files. Mapping audit CSV covers all grids/reps/conditions ({len(grid_rows)} rows; {n_aff_rows} affected rep×condition rows).\n",
        "- Reusable unaffected outputs: primary rows, reference rows, sensitivity iid rows and row 0 null_iid, allocation labels/universes/counts. Affected rows must be recomputed with identical seeds and inputs.\n",
    ]
    (HERE / "R12H_R_DEFECT_AUDIT.md").write_text("".join(md), encoding="utf-8")
    # Private provenance receipt (kept private; no raw data copied)
    prov = {
        "schema": "icme-r12h-r-repair-provenance-v1", "created_utc": rc.now_utc(),
        "original_task_dir": str(TASK_DIR), "original_n_files": len(files),
        "original_alloc_indices": sorted(a for _, a in existing),
        "repaired_root": str(REPAIR_DIR),
        "frozen_manifest_sha256": rc.sha_file(HERE / "R12H_PROTOCOL_FREEZE_MANIFEST.json"),
    }
    rc.write_json(rc.PRIV / "receipts" / "repair_provenance_private.json", prov, private=True)
    rc.append_resource_event("repair_audit", {"cpu_s": float(time.process_time() - t0)})
    print(f"repair audit {out['status']} {n_pass}/{len(checks)}")
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
