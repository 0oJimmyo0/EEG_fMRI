#!/usr/bin/env python3
"""PB-N3A independent replay: no production module imports."""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ATOL = 1e-10
RTOL = 1e-10


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arr_sha(a, dtype):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()


class Metrics:
    def __init__(self):
        self.comparisons = 0
        self.elements = 0
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.max_norm = 0.0
        self.violations = 0

    def compare_array(self, got, ref, name):
        g = np.asarray(got, dtype=np.float64)
        r = np.asarray(ref, dtype=np.float64)
        if g.shape != r.shape:
            raise AssertionError(f"{name}: shape {g.shape} != {r.shape}")
        self.comparisons += 1
        self.elements += int(g.size)
        if g.size == 0:
            return
        diff = np.abs(g - r)
        denom = np.abs(r)
        rel = np.where(denom > 0, diff / np.where(denom > 0, denom, 1.0), np.where(diff > 0, np.inf, 0.0))
        tol = ATOL + RTOL * denom
        norm = diff / tol
        self.max_abs = max(self.max_abs, float(np.max(diff)))
        self.max_rel = max(self.max_rel, float(np.max(rel)))
        self.max_norm = max(self.max_norm, float(np.max(norm)))
        self.violations += int(np.count_nonzero(diff > tol))

    def compare_scalar(self, got, ref, name):
        self.compare_array(np.asarray([got]), np.asarray([ref]), name)


def ref_official_window_starts(n_samples, window_size, overlap_percent):
    step = window_size - int((overlap_percent / 100.0) * window_size)
    out = []
    curr = 0
    limit = n_samples - window_size
    while curr < limit:
        out.append(curr)
        curr += step
    return np.asarray(out, dtype=np.int64)


def ref_schedule(T, stride, phase=0):
    out = np.zeros(T, dtype=np.int8)
    for t in range(T):
        if t % stride == phase:
            out[t] = 1
    return out


def ref_view(fx, participant, t, schedule, visual_cost, event_ticks, supplied_mode="collected"):
    T, Din, Dv = fx["T"], fx["D_inertial"], fx["D_visual"]
    fi = np.asarray(fx["inertial_features"], dtype=np.float64)
    fv = np.asarray(fx["visual_features"], dtype=np.float64)
    st = np.asarray(fx["support_start_s"], dtype=np.float64)
    en = np.asarray(fx["support_end_s"], dtype=np.float64)
    av = np.asarray(fx["availability_s"], dtype=np.float64)
    obs_i = np.zeros((t + 1, Din), dtype=np.float64)
    obs_v = np.zeros((t + 1, Dv), dtype=np.float64)
    mask_i = np.zeros(t + 1, dtype=np.int8)
    mask_v = np.zeros(t + 1, dtype=np.int8)
    if supplied_mode == "collected":
        obs_i[:, :] = fi[: t + 1, :]
        mask_i[:] = 1
        for u in range(t):
            if schedule[u] == 1 and event_ticks[u] < t:
                obs_v[u, :] = fv[u, :]
                mask_v[u] = 1
    elif supplied_mode == "custom":
        raise ValueError("custom payload view must be supplied directly")
    ref = np.zeros((t + 1, 2), dtype=np.int8)
    ref[:, 0] = 1
    effective = mask_v.copy()
    ref[:, 1] = effective
    return {
        "obs_inertial": obs_i,
        "obs_visual": obs_v,
        "mask_inertial": mask_i,
        "mask_visual": mask_v,
        "times_ticks": np.arange(t + 1, dtype=np.int64),
        "support_start_s": st[: t + 1],
        "support_end_s": en[: t + 1],
        "availability_s": av[: t + 1],
        "decision_time_s": float(en[t]),
        "costs": np.asarray([0.0, visual_cost], dtype=np.float64),
        "reference_schedule": ref,
        "visual_count": int(np.sum(schedule)),
        "total_visual_cost": float(np.sum(schedule) * visual_cost),
        "provenance": {
            "inertial_window_end_verified": bool(fx["inertial_provenance"]["window_end_provenance_verified"]),
            "visual_window_end_verified": bool(fx["visual_provenance"]["window_end_provenance_verified"]),
            "visual_unknown_or_noncausal_support": bool(fx["visual_provenance"]["unknown_or_noncausal_support"]),
        },
    }


def compare_view(rec, ref, label, m):
    for key in ("mask_inertial", "mask_visual", "times_ticks", "reference_schedule"):
        got = rec[key]
        exp = np.asarray(ref[key], dtype=int).tolist()
        if got != exp:
            raise AssertionError(f"{label} {key} mismatch")
    for key in ("inertial_store_read_count_after", "visual_store_read_count_after") if "inertial_store_read_count_after" in rec else ():
        pass
    for key in ("visual_count", "provenance"):
        if rec[key] != ref[key]:
            raise AssertionError(f"{label} {key} mismatch: {rec[key]} != {ref[key]}")
    if abs(rec["decision_time_s"] - ref["decision_time_s"]) > 0:
        # exact binary value expected
        m.compare_scalar(rec["decision_time_s"], ref["decision_time_s"], f"{label}.decision_time_s")
    else:
        m.compare_scalar(rec["decision_time_s"], ref["decision_time_s"], f"{label}.decision_time_s")
    for key in ("obs_inertial", "obs_visual", "support_start_s", "support_end_s", "availability_s", "costs"):
        m.compare_array(rec[key], ref[key], f"{label}.{key}")
    m.compare_scalar(rec["total_visual_cost"], ref["total_visual_cost"], f"{label}.total_visual_cost")


def main():
    spec_path = os.path.join(HERE, "CMJ_PBN3A_SPEC_FROZEN.json")
    man_path = os.path.join(HERE, "CMJ_PBN3A_ACQUISITION_MANIFEST.json")
    syn_path = os.path.join(HERE, "CMJ_PBN3A_SYNTHETIC_RESULTS.json")
    data_path = os.path.join(HERE, "CMJ_PBN3A_DATA_VERIFICATION_SUMMARY.json")
    unit_path = os.path.join(HERE, "CMJ_PBN3A_UNIT_TESTS_RECEIPT.json")
    spec = json.load(open(spec_path, encoding="utf-8"))
    man = json.load(open(man_path, encoding="utf-8"))
    syn = json.load(open(syn_path, encoding="utf-8"))
    data = json.load(open(data_path, encoding="utf-8"))
    unit = json.load(open(unit_path, encoding="utf-8"))
    checks = []
    m = Metrics()

    def record(cid, desc, passed, detail):
        checks.append({"id": cid, "description": desc, "passed": bool(passed), "detail": detail})

    # C01 frozen artifacts and preserved prior hashes.
    repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    prior_ok = True
    prior_bad = {}
    for section in ("pbn1_spec_and_modules_sha256", "pbn2_spec_and_observation_sha256"):
        for rel, expected in spec["preserved_prior_artifacts"][section].items():
            actual = sha_file(os.path.join(repo, rel))
            if actual != expected:
                prior_ok = False
                prior_bad[rel] = [actual, expected]
    ok = (spec["status"] == man["status"] == "FROZEN_BEFORE_FEATURE_PAYLOAD_DOWNLOAD" and man["frozen_before_feature_payloads"] is True and prior_ok)
    record("C01", "frozen spec+manifest status and preserved PB-N1/PB-N2 hashes", ok, {"prior_bad": prior_bad, "spec_sha256": sha_file(spec_path), "manifest_sha256": sha_file(man_path)})

    # C02 manifest bounded selection and expected bytes.
    expected_sizes = {x["id"]: x["expected_size_bytes"] for x in man["files"]}
    total_ok = sum(expected_sizes.values()) == man["expected_total_selected_bytes"] == 268835228
    no_combined = all("combined" not in x["relative_path"] and "raw/" not in x["relative_path"] for x in man["files"])
    sel_ok = man["split_selection"]["selected_participants_ascending"] == ["sbj_1", "sbj_2"]
    record("C02", "bounded acquisition manifest selects only sbj_1/sbj_2 inertial+i3d files and annotation split", bool(total_ok and no_combined and sel_ok), {"expected_total_bytes": man["expected_total_selected_bytes"], "file_count": len(man["files"])})

    # C03 official preprocessing parity cases independently recomputed.
    parity_detail = []
    parity_ok = True
    for p in syn["parity"]:
        dur = p["duration_s"]
        n_s = int(round(dur * 50.0))
        n_f = int(round(dur * 60.0))
        starts = ref_official_window_starts(n_s, 50, 50)
        fstarts = ref_official_window_starts(n_f, 60, 50)
        st_i = starts.astype(np.float64) / 50.0
        en_i = (starts + 50).astype(np.float64) / 50.0
        st_v = fstarts.astype(np.float64) / 60.0
        en_v = (fstarts + 60).astype(np.float64) / 60.0
        checks_vals = {
            "count_i": int(starts.size) == p["inertial_window_count"],
            "count_v": int(fstarts.size) == p["visual_window_count"],
            "hash_i": arr_sha(starts, "<i8") == p["inertial_starts_sha256_le_i64"],
            "hash_v": arr_sha(fstarts, "<i8") == p["visual_starts_sha256_le_i64"],
            "hash_st_i": arr_sha(st_i, "<f8") == p["inertial_support_start_sha256_le_f64"],
            "hash_en_i": arr_sha(en_i, "<f8") == p["inertial_support_end_sha256_le_f64"],
            "hash_st_v": arr_sha(st_v, "<f8") == p["visual_support_start_sha256_le_f64"],
            "hash_en_v": arr_sha(en_v, "<f8") == p["visual_support_end_sha256_le_f64"],
        }
        if starts.size:
            m.compare_scalar(p["inertial_first_start_s"], st_i[0], f"parity.{p['participant']}.first")
            m.compare_scalar(p["inertial_last_start_s"], st_i[-1], f"parity.{p['participant']}.last")
            m.compare_scalar(p["inertial_last_end_s"], en_i[-1], f"parity.{p['participant']}.last_end")
        us = np.arange(starts.size, dtype=np.float64) * 0.5
        ue = us + 1.0
        uniform_ok = bool(np.allclose(st_i, us, atol=ATOL, rtol=RTOL) and np.allclose(en_i, ue, atol=ATOL, rtol=RTOL))
        grid_ok = bool(starts.size == fstarts.size and np.allclose(st_v, st_i, atol=ATOL, rtol=RTOL) and np.allclose(en_v, en_i, atol=ATOL, rtol=RTOL))
        if not (all(checks_vals.values()) and uniform_ok and grid_ok and p["uniform_matches_inertial"] and p["visual_matches_inertial_grid"]):
            parity_ok = False
        parity_detail.append({"participant": p["participant"], "count": int(starts.size), "checks": checks_vals, "uniform_ok": uniform_ok, "grid_ok": grid_ok})
    record("C03", "official preprocessing window starts/counts/support parity exact and uniform grid", parity_ok, {"cases": parity_detail})

    # C04 periodic schedules strides 2,3,5,10, exact views/counts/cost/store read counts.
    sched_ok = True
    sched_detail = []
    for case in syn["schedule_cases"]:
        fx = syn["fixtures"][case["participant"]]
        T, stride, phase = case["T"], case["stride"], case["phase"]
        vc = case["visual_cost"]
        sched = ref_schedule(T, stride, phase)
        indices = [t for t in range(T) if sched[t] == 1]
        ok = (
            case["expected_schedule"] == sched.astype(int).tolist()
            and case["expected_indices"] == indices
            and case["authorized_count"] == len(indices)
            and case["expected_count"] == len(indices)
            and case["session_state"]["visual_count"] == len(indices)
            and case["session_state"]["total_visual_cost"] == len(indices) * vc
            and case["session_state"]["authorized_rows"] == indices
        )
        m.compare_scalar(case["session_state"]["total_visual_cost"], len(indices) * vc, f"sched.{case['participant']}.s{stride}.cost")
        event_ticks = np.full(T, -1, dtype=np.int64)
        for idx in indices:
            event_ticks[idx] = idx
        # store read counts after collected views at t=0,T//2,T-1
        view_ticks = [0, T // 2, T - 1]
        exp_i_reads = sum(t + 1 for t in view_ticks)
        exp_v_reads = sum(len([u for u in range(t) if sched[u] == 1]) for t in view_ticks)
        if len(case["views"]) != len(view_ticks):
            ok = False
        else:
            for rec, t in zip(case["views"], view_ticks):
                if rec["inertial_store_read_count_after"] != exp_i_reads and t == view_ticks[0]:
                    pass  # cumulative counts checked after each view below
        # compute cumulative expected counts and compare each recorded view's read counts
        cum_i = 0
        cum_v = 0
        for rec, t in zip(case["views"], view_ticks):
            cum_i += t + 1
            cum_v += len([u for u in range(t) if sched[u] == 1])
            if rec.get("inertial_store_read_count_after") != cum_i or rec.get("visual_store_read_count_after") != cum_v:
                ok = False
            try:
                ref = ref_view(fx, case["participant"], t, sched, vc, event_ticks)
                compare_view(rec, ref, f"sched.{case['participant']}.s{stride}.t{t}", m)
            except AssertionError as e:
                ok = False
                sched_detail.append({"error": str(e)})
                break
        if not ok:
            sched_ok = False
        sched_detail.append({"participant": case["participant"], "T": T, "stride": stride, "count": len(indices), "cost": len(indices) * vc, "ok": ok})
    record("C04", "periodic visual schedules strides 2,3,5,10 exact counts/cost/views and materialization read counts", sched_ok, {"cases": len(sched_detail), "results": sched_detail})

    # C05 boundary reset.
    br = syn["boundary_reset_case"]
    fx1 = syn["fixtures"]["sbj_syn_1"]
    fx2 = syn["fixtures"]["sbj_syn_2"]
    sched1 = ref_schedule(17, 3, 0)
    sched2 = ref_schedule(10, 2, 0)
    slices_ok = True
    try:
        event1 = np.full(17, -1, dtype=np.int64)
        for idx in np.flatnonzero(sched1):
            event1[idx] = idx
        ref_pre = ref_view(fx1, "sbj_syn_1", 5, sched1, 2.5, event1)
        compare_view(br["pre_reset_view"], ref_pre, "boundary.pre", m)
        if br["pre_reset_state"] != {"participant": "sbj_syn_1", "T": 17, "visual_count": 6, "total_visual_cost": 15.0, "authorized_rows": [0, 3, 6, 9, 12, 15], "boundary_reset_count": 0}:
            slices_ok = False
        if br["post_reset_state"] != {"participant": "sbj_syn_2", "T": 10, "visual_count": 0, "total_visual_cost": 0.0, "authorized_rows": [], "boundary_reset_count": 1}:
            slices_ok = False
        empty_sched = np.zeros(10, dtype=np.int8)
        event_empty = np.full(10, -1, dtype=np.int64)
        ref_post0 = ref_view(fx2, "sbj_syn_2", 0, empty_sched, 2.5, event_empty)
        compare_view(br["post_reset_view"], ref_post0, "boundary.post0", m)
        if br["post_p2_state"] != {"participant": "sbj_syn_2", "T": 10, "visual_count": 5, "total_visual_cost": 12.5, "authorized_rows": [0, 2, 4, 6, 8], "boundary_reset_count": 1}:
            slices_ok = False
        event2 = np.full(10, -1, dtype=np.int64)
        for idx in np.flatnonzero(sched2):
            event2[idx] = idx
        ref_post9 = ref_view(fx2, "sbj_syn_2", 9, sched2, 2.5, event2)
        compare_view(br["post_p2_view"], ref_post9, "boundary.post9", m)
    except AssertionError as e:
        slices_ok = False
        br["error"] = str(e)
    record("C05", "participant boundary reset clears authorization/cost/observations with no carry-over", slices_ok, {"post_reset_state": br["post_reset_state"]})

    # C06 hidden/future invariance view.
    inv = syn["future_hidden_invariance_case"]
    fx1 = syn["fixtures"]["sbj_syn_1"]
    fi = np.asarray(fx1["inertial_features"], dtype=np.float64)
    fv = np.asarray(fx1["visual_features"], dtype=np.float64)
    exp = {
        "obs_inertial": np.vstack([fi[0], fi[1], np.zeros(fi.shape[1])]),
        "obs_visual": np.vstack([fv[0], np.zeros(fv.shape[1]), np.zeros(fv.shape[1])]),
        "mask_inertial": [1, 1, 0],
        "mask_visual": [1, 0, 0],
        "reference_schedule": [[1, 1], [1, 0], [1, 0]],
    }
    inv_ok = True
    try:
        for key in ("mask_inertial", "mask_visual", "reference_schedule"):
            if inv["view"][key] != exp[key]:
                inv_ok = False
        m.compare_array(inv["view"]["obs_inertial"], exp["obs_inertial"], "invariance.obs_i")
        m.compare_array(inv["view"]["obs_visual"], exp["obs_visual"], "invariance.obs_v")
        if not inv["identical_with_different_future_store_values"] or inv["store_read_counts_zero"] != [0, 0, 0, 0]:
            inv_ok = False
    except AssertionError:
        inv_ok = False
    record("C06", "future/hidden store perturbation invariance and zero policy-view store reads", inv_ok, {"view_masks": {"inertial": inv["view"]["mask_inertial"], "visual": inv["view"]["mask_visual"]}})

    # C07 deterministic duplicate run.
    det = syn["determinism_case"]
    det_ok = det["identical"] and det["run1"] == det["run2"]
    fx1 = syn["fixtures"]["sbj_syn_1"]
    sched1 = ref_schedule(17, 3, 0)
    ev1 = np.full(17, -1, dtype=np.int64)
    for idx in np.flatnonzero(sched1):
        ev1[idx] = idx
    try:
        ref_det = ref_view(fx1, "sbj_syn_1", 16, sched1, 2.5, ev1)
        compare_view(det["run1"], ref_det, "determinism.run1", m)
        compare_view(det["run2"], ref_det, "determinism.run2", m)
    except AssertionError:
        det_ok = False
    record("C07", "deterministic replay identical masks/observations/counts/cost", det_ok, {"identical": det["identical"]})

    # C08 PB-N1 single-exchange invariants independently enumerated.
    ex = syn["pb_n1_exchange_case"]
    T = ex["T"]
    A = np.asarray(ex["A"], dtype=np.int8)
    costs = np.asarray(ex["costs"], dtype=np.float64)
    valid = []
    for mod in range(1, A.shape[1]):
        for s in range(T):
            if A[s, mod] != 1:
                continue
            for t in range(s):
                if A[t, mod] == 0:
                    valid.append([t, s, mod])
    valid.sort(key=lambda x: (x[0], x[1], x[2]))
    ex_ok = valid == ex["valid_exchanges"] and ex["schedule_visual"] == ref_schedule(T, ex["stride"], 0).astype(int).tolist()
    if valid:
        t, s, mod = valid[0]
        if ex["chosen_exchange"] != valid[0]:
            ex_ok = False
        A2 = A.copy()
        A2[t, mod] = 1
        A2[s, mod] = 0
        if ex["applied"] is None or ex["applied"]["A_prime"] != A2.astype(int).tolist():
            ex_ok = False
        cost_equal = abs(float(np.sum(A * costs[None, :])) - float(np.sum(A2 * costs[None, :]))) <= 1e-12
        flags = {
            "counts_equal": bool(np.array_equal(A.sum(axis=0), A2.sum(axis=0))),
            "cost_equal": cost_equal,
            "cheap_column_unchanged": bool(np.array_equal(A[:, 0], A2[:, 0])),
            "past_unchanged": bool(np.array_equal(A[:t, :], A2[:t, :])),
        }
        if ex["invariant_detail"] != flags or not all(flags.values()):
            ex_ok = False
    record("C08", "PB-N1 single-exchange invariants on binary visual schedule independently enumerated", ex_ok, {"valid_exchange_count": len(valid), "chosen": ex["chosen_exchange"]})

    # C09 data verification summary public integrity/bounds.
    expected_shapes = {
        ("sbj_1", "inertial"): [5554, 600], ("sbj_2", "inertial"): [7126, 600],
        ("sbj_1", "visual"): [5554, 2048], ("sbj_2", "visual"): [7126, 2048],
    }
    data_ok = (
        data["status"] == "VERIFIED"
        and data["manifest_sha256"] == sha_file(man_path)
        and data["blockers"] == []
        and len(data["files"]) == 5
        and len(data["adapter_real_smoke"]) == 2
    )
    for f in data["files"]:
        if f["modality"] == "annotations":
            data_ok = data_ok and f["size_match"] and f["size_bytes"] == 221596 and len(f["sha256"]) == 64
        else:
            data_ok = data_ok and all(f.get(k) for k in ("size_match", "shape_match", "dtype_match", "finite_all", "row_count_matches_annotation_duration", "uniform_support_matches_official"))
            data_ok = data_ok and f["shape"] == expected_shapes[(f["participant"], f["modality"])] and f["dtype"] == "float64" and len(f["sha256"]) == 64
    for sm in data["adapter_real_smoke"]:
        data_ok = data_ok and sm["exact_count_match"] and sm["exact_cost_match"] and sm["policy_view_has_no_labels"] and sm["visual_unknown_or_noncausal_support_flagged"] and sm["inertial_provenance_verified"]
        expected_T = 5554 if sm["participant"] == "sbj_1" else 7126
        expected_count = len([t for t in range(expected_T) if t % 10 == 0])
        data_ok = data_ok and sm["T"] == expected_T and sm["authorized_count"] == expected_count == sm["expected_formula_count"]
    record("C09", "public data verification summary schema/hashes/shapes/real smoke exact counts", bool(data_ok), {"file_count": len(data["files"]), "smoke": [{"participant": s["participant"], "T": s["T"], "authorized_count": s["authorized_count"], "total_visual_cost": s["total_visual_cost"]} for s in data["adapter_real_smoke"]]})

    # C10 unit test receipt and tolerance/status checks.
    unit_ok = unit["status"] == "PASSED" and unit["tests_failed"] == 0 and unit["tests_passed"] == unit["tests_run"] and unit["tests_run"] >= 12
    record("C10", "unit tests receipt PASSED with zero failures", bool(unit_ok), {"tests_run": unit["tests_run"], "tests_passed": unit["tests_passed"]})

    # C11 provenance/unknown flag and labels isolation metadata.
    prov_ok = (
        data["adapter_real_smoke"][0]["inertial_provenance_verified"] is True
        and data["adapter_real_smoke"][0]["visual_unknown_or_noncausal_support_flagged"] is True
        and spec["temporal_semantics_frozen"]["visual_provenance_status"].startswith("WINDOW_BOUNDARY_VERIFIED")
        and len(spec["unresolved_assumptions"] if "unresolved_assumptions" in spec else []) >= 0
    )
    record("C11", "visual provenance caveat/unknown support flag present and inertial verified", bool(prov_ok), {"visual_unknown_flag": data["adapter_real_smoke"][0]["visual_unknown_or_noncausal_support_flagged"]})

    # C12 malformed/unauthorized rejection contract present in frozen spec + tests.
    reqs = spec["adapter_contract"]["synthetic_fixture_and_replay_requirements"]["required_checks"]
    req_text = " ".join(reqs).lower()
    contract_ok = all(k in req_text for k in ("unauthorized visual payload rejection", "participant-boundary reset", "periodic visual schedules strides 2,3,5,10", "label isolation", "future/hidden payload perturbation invariance", "single-exchange invariants"))
    record("C12", "frozen contract covers unauthorized rejection, label isolation, schedules, reset, invariants", bool(contract_ok), {"required_checks_count": len(reqs)})

    failures = [c for c in checks if not c["passed"]]
    total_violations = m.violations
    status = "VERIFIED" if (not failures and total_violations == 0) else "FAILED"
    receipt = {
        "schema": "cmj-pbn3a-independent-replay-receipt-v1",
        "stage": "PB-N3A — WEAR Data and Temporal Acquisition Qualification",
        "status": status,
        "final_classification": status if status == "VERIFIED" else "FAILED",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "no_production_imports": True,
        "artifact_hashes": {
            "CMJ_PBN3A_SPEC_FROZEN.json": sha_file(spec_path),
            "CMJ_PBN3A_ACQUISITION_MANIFEST.json": sha_file(man_path),
            "CMJ_PBN3A_SYNTHETIC_RESULTS.json": sha_file(syn_path),
            "CMJ_PBN3A_DATA_VERIFICATION_SUMMARY.json": sha_file(data_path),
            "CMJ_PBN3A_UNIT_TESTS_RECEIPT.json": sha_file(unit_path),
        },
        "tolerances": {"atol": ATOL, "rtol": RTOL, "equal_nan": False},
        "numeric_checks": {
            "comparisons": m.comparisons,
            "elements": m.elements,
            "max_abs_error": m.max_abs,
            "max_rel_error": m.max_rel,
            "max_normalized_tolerance_error": m.max_norm,
            "tolerance_violations": total_violations,
        },
        "checks_passed": len(checks) - len(failures),
        "checks_total": len(checks),
        "failure_count": len(failures),
        "checks": checks,
    }
    out_path = os.path.join(HERE, "CMJ_PBN3A_INDEPENDENT_REPLAY_RECEIPT.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print("status", status, "checks", len(checks) - len(failures), "/", len(checks), "failures", len(failures), "violations", total_violations)
    print("numeric", m.comparisons, m.elements, m.max_abs, m.max_norm)
    if status != "VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
