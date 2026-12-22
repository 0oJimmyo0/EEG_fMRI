#!/usr/bin/env python3
"""Generate deterministic synthetic PB-N3A production outputs for independent replay."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)
if os.path.join(PARENT, "pbn1") not in sys.path:
    sys.path.insert(0, os.path.join(PARENT, "pbn1"))

from pbn3a_wear_data import (  # noqa: E402
    ProcessedFeatureStore,
    SupportMetadata,
    official_window_starts,
    support_from_window_starts,
    uniform_support,
)
from pbn3a_wear_adapter import (  # noqa: E402
    AcquisitionSession,
    UNAVAILABLE,
    periodic_visual_indices,
    periodic_visual_schedule,
)
import pbn1_schedule  # noqa: E402


def arr_sha(a: np.ndarray, dtype: str) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()


def make_fixture(participant: str, T: int, Din: int, Dv: int):
    st, en = uniform_support(T, window_duration_s=1.0, stride_s=0.5, start_offset_s=0.0)
    avail_i = en.copy()
    avail_v = en.copy()
    sup_i = SupportMetadata(st, en, avail_i, True, False)
    sup_v = SupportMetadata(st, en, avail_v, True, True)
    rows = np.arange(T, dtype=np.float64)[:, None]
    cols_i = np.arange(Din, dtype=np.float64)[None, :]
    cols_v = np.arange(Dv, dtype=np.float64)[None, :]
    if participant == "sbj_syn_1":
        fi = 100.0 * rows + 0.25 * cols_i + 0.1
        fv = 1000.0 * rows - 0.5 * cols_v + 0.125
    else:
        fi = -7.0 * rows + 1.5 * cols_i + 3.0
        fv = 11.0 * rows + 0.75 * cols_v - 2.0
    return (
        ProcessedFeatureStore(participant, "inertial", fi.astype(np.float64), sup_i),
        ProcessedFeatureStore(participant, "visual", fv.astype(np.float64), sup_v),
    )


def view_record(session: AcquisitionSession, t: int, payloads=None):
    if payloads is None:
        payloads = session.collect_authorized_payloads(t)
    v = session.build_policy_view(t, payloads)
    return {
        "t": int(v["t"]),
        "obs_inertial": np.asarray(v["obs"]["inertial"]).tolist(),
        "obs_visual": np.asarray(v["obs"]["visual"]).tolist(),
        "mask_inertial": np.asarray(v["mask"]["inertial"]).astype(int).tolist(),
        "mask_visual": np.asarray(v["mask"]["visual"]).astype(int).tolist(),
        "times_ticks": np.asarray(v["times_ticks"]).astype(int).tolist(),
        "support_start_s": np.asarray(v["support_start_s"]).tolist(),
        "support_end_s": np.asarray(v["support_end_s"]).tolist(),
        "availability_s": np.asarray(v["availability_s"]).tolist(),
        "decision_time_s": float(v["decision_time_s"]),
        "costs": np.asarray(v["costs"]).tolist(),
        "reference_schedule": np.asarray(v["reference_schedule"]).astype(int).tolist(),
        "visual_count": int(v["visual_count"]),
        "total_visual_cost": float(v["total_visual_cost"]),
        "provenance": dict(v["provenance"]),
    }


def main():
    out_path = os.path.join(HERE, "CMJ_PBN3A_SYNTHETIC_RESULTS.json")
    fixtures = {}
    for participant, T, Din, Dv in (("sbj_syn_1", 17, 3, 4), ("sbj_syn_2", 10, 2, 3)):
        si, sv = make_fixture(participant, T, Din, Dv)
        fixtures[participant] = {
            "T": T,
            "D_inertial": Din,
            "D_visual": Dv,
            "inertial_features": si.features.tolist(),
            "visual_features": sv.features.tolist(),
            "support_start_s": si.support_start_s.tolist(),
            "support_end_s": si.support_end_s.tolist(),
            "availability_s": si.earliest_availability_s.tolist(),
            "inertial_provenance": {
                "window_end_provenance_verified": si.window_end_provenance_verified,
                "unknown_or_noncausal_support": si.unknown_or_noncausal_support,
            },
            "visual_provenance": {
                "window_end_provenance_verified": sv.window_end_provenance_verified,
                "unknown_or_noncausal_support": sv.unknown_or_noncausal_support,
            },
        }

    # Official preprocessing parity summaries.
    parity = []
    for pid, duration_s in (("sbj_1", 2778.0), ("sbj_2", 3564.0), ("sbj_syn_1", 8.5), ("sbj_syn_2", 5.0)):
        n_samples = int(round(duration_s * 50.0))
        starts = official_window_starts(n_samples, 50, 50)
        starts_s = starts.astype(np.float64) / 50.0
        st_i, en_i = support_from_window_starts(starts_s, 50.0 / 50.0)
        n_frames = int(round(duration_s * 60.0))
        fstarts = official_window_starts(n_frames, 60, 50)
        fstarts_s = fstarts.astype(np.float64) / 60.0
        st_v, en_v = support_from_window_starts(fstarts_s, 60.0 / 60.0)
        u_st, u_en = uniform_support(int(starts.size), 1.0, 0.5, 0.0)
        parity.append({
            "participant": pid,
            "duration_s": duration_s,
            "n_samples_50hz": n_samples,
            "n_frames_60fps": n_frames,
            "inertial_window_count": int(starts.size),
            "visual_window_count": int(fstarts.size),
            "inertial_starts_sha256_le_i64": arr_sha(starts, "<i8"),
            "visual_starts_sha256_le_i64": arr_sha(fstarts, "<i8"),
            "inertial_support_start_sha256_le_f64": arr_sha(st_i, "<f8"),
            "inertial_support_end_sha256_le_f64": arr_sha(en_i, "<f8"),
            "visual_support_start_sha256_le_f64": arr_sha(st_v, "<f8"),
            "visual_support_end_sha256_le_f64": arr_sha(en_v, "<f8"),
            "inertial_first_start_s": float(st_i[0]) if st_i.size else None,
            "inertial_last_start_s": float(st_i[-1]) if st_i.size else None,
            "inertial_last_end_s": float(en_i[-1]) if en_i.size else None,
            "visual_first_start_s": float(st_v[0]) if st_v.size else None,
            "visual_last_start_s": float(st_v[-1]) if st_v.size else None,
            "visual_last_end_s": float(en_v[-1]) if en_v.size else None,
            "uniform_matches_inertial": bool(st_i.shape == fstarts_s.shape and np.allclose(st_i, u_st, atol=1e-10, rtol=1e-10) and np.allclose(en_i, u_en, atol=1e-10, rtol=1e-10)),
            "visual_matches_inertial_grid": bool(st_v.shape == st_i.shape and np.allclose(st_v, st_i, atol=1e-10, rtol=1e-10) and np.allclose(en_v, en_i, atol=1e-10, rtol=1e-10)),
        })

    schedule_cases = []
    visual_cost = 2.5
    for participant, T, Din, Dv in (("sbj_syn_1", 17, 3, 4), ("sbj_syn_2", 10, 2, 3)):
        for stride in (2, 3, 5, 10):
            si, sv = make_fixture(participant, T, Din, Dv)
            sess = AcquisitionSession(participant, si, sv, visual_cost=visual_cost)
            expected_sched = periodic_visual_schedule(T, stride, 0).astype(int).tolist()
            authorized_count = sess.authorize_periodic(stride, 0)
            expected_count = len([t for t in range(T) if t % stride == 0])
            views = []
            for t in (0, T // 2, T - 1):
                rec = view_record(sess, t)
                rec["inertial_store_read_count_after"] = si.read_count
                rec["visual_store_read_count_after"] = sv.read_count
                views.append(rec)
            schedule_cases.append({
                "participant": participant,
                "T": T,
                "stride": stride,
                "phase": 0,
                "visual_cost": visual_cost,
                "expected_schedule": expected_sched,
                "expected_indices": periodic_visual_indices(T, stride, 0).astype(int).tolist(),
                "authorized_count": int(authorized_count),
                "expected_count": int(expected_count),
                "session_state": sess.state_digest_fields(),
                "views": views,
            })

    # Participant-boundary reset and deterministic duplicate run.
    si1, sv1 = make_fixture("sbj_syn_1", 17, 3, 4)
    si2, sv2 = make_fixture("sbj_syn_2", 10, 2, 3)
    sess = AcquisitionSession("sbj_syn_1", si1, sv1, visual_cost=visual_cost)
    sess.authorize_periodic(3, 0)
    pre_reset_view = view_record(sess, 5)
    pre_reset_state = sess.state_digest_fields()
    sess.reset_participant("sbj_syn_2", si2, sv2, visual_cost=visual_cost)
    post_reset_state = sess.state_digest_fields()
    post_reset_view = view_record(sess, 0)
    sess.authorize_periodic(2, 0)
    post_p2_state = sess.state_digest_fields()
    post_p2_view = view_record(sess, 9)
    boundary_case = {
        "pre_reset_state": pre_reset_state,
        "pre_reset_view": pre_reset_view,
        "post_reset_state": post_reset_state,
        "post_reset_view": post_reset_view,
        "post_p2_state": post_p2_state,
        "post_p2_view": post_p2_view,
    }

    # Future/hidden invariance: different future visual values must not alter same supplied payload view.
    si_a, sv_a = make_fixture("sbj_syn_1", 17, 3, 4)
    si_b, sv_b = make_fixture("sbj_syn_1", 17, 3, 4)
    # Replace future visual rows in store b only for rows >=3; policy view never reads store.
    fv_b = np.array(sv_b.features, copy=True)
    fv_b[3:, :] = 999999.0
    sup_same = SupportMetadata(si_b.support_start_s, si_b.support_end_s, si_b.earliest_availability_s, True, False)
    sup_v_b = SupportMetadata(sv_b.support_start_s, sv_b.support_end_s, sv_b.earliest_availability_s, True, True)
    sv_b2 = ProcessedFeatureStore("sbj_syn_1", "visual", fv_b, sup_v_b)
    sess_a = AcquisitionSession("sbj_syn_1", si_a, sv_a, visual_cost=visual_cost)
    sess_b = AcquisitionSession("sbj_syn_1", si_b, sv_b2, visual_cost=visual_cost)
    sess_a.authorize_visual(0, 0)
    sess_b.authorize_visual(0, 0)
    payloads = {(0, 0): si_a.features[0], (1, 0): si_a.features[1], (0, 1): sv_a.features[0]}
    inv_a = sess_a.build_policy_view(2, payloads)
    inv_b = sess_b.build_policy_view(2, payloads)
    invariance_case = {
        "view": {
            "obs_inertial": inv_a["obs"]["inertial"].tolist(),
            "obs_visual": inv_a["obs"]["visual"].tolist(),
            "mask_inertial": inv_a["mask"]["inertial"].astype(int).tolist(),
            "mask_visual": inv_a["mask"]["visual"].astype(int).tolist(),
            "reference_schedule": inv_a["reference_schedule"].astype(int).tolist(),
        },
        "identical_with_different_future_store_values": bool(
            np.array_equal(inv_a["obs"]["inertial"], inv_b["obs"]["inertial"])
            and np.array_equal(inv_a["obs"]["visual"], inv_b["obs"]["visual"])
            and np.array_equal(inv_a["mask"]["inertial"], inv_b["mask"]["inertial"])
            and np.array_equal(inv_a["mask"]["visual"], inv_b["mask"]["visual"])
        ),
        "store_read_counts_zero": [int(si_a.read_count), int(sv_a.read_count), int(si_b.read_count), int(sv_b2.read_count)],
    }

    # PB-N1 single-exchange invariant generalization on binary schedule.
    T_ex = 17
    stride_ex = 3
    A1 = periodic_visual_schedule(T_ex, stride_ex, 0).astype(np.int8)
    A = np.column_stack([np.ones(T_ex, dtype=np.int8), A1])
    costs = [1.0, 4.0]
    valid = pbn1_schedule.enumerate_valid_exchanges(A, costs)
    chosen = valid[0] if valid else None
    applied = None
    invariant_detail = None
    if chosen is not None:
        t, s, m = chosen
        A2 = pbn1_schedule.apply_exchange(A, t, s, m, costs)
        applied = {"t": int(t), "s": int(s), "m": int(m), "A_prime": A2.astype(int).tolist()}
        invariant_detail = {
            "counts_equal": bool(np.array_equal(A.sum(axis=0), A2.sum(axis=0))),
            "cost_equal": bool(abs(pbn1_schedule.total_cost(A, costs) - pbn1_schedule.total_cost(A2, costs)) <= 1e-12),
            "cheap_column_unchanged": bool(np.array_equal(A[:, 0], A2[:, 0])),
            "past_unchanged": bool(np.array_equal(A[:t, :], A2[:t, :])),
        }
    exchange_case = {
        "T": T_ex,
        "stride": stride_ex,
        "schedule_visual": A1.astype(int).tolist(),
        "A": A.astype(int).tolist(),
        "costs": costs,
        "valid_exchanges": [[int(a), int(b), int(c)] for a, b, c in valid],
        "chosen_exchange": None if chosen is None else [int(x) for x in chosen],
        "applied": applied,
        "invariant_detail": invariant_detail,
    }

    # Determinism run: repeat schedule case sbj_syn_1 stride 3 exactly.
    si_d1, sv_d1 = make_fixture("sbj_syn_1", 17, 3, 4)
    si_d2, sv_d2 = make_fixture("sbj_syn_1", 17, 3, 4)
    s_d1 = AcquisitionSession("sbj_syn_1", si_d1, sv_d1, visual_cost=visual_cost)
    s_d2 = AcquisitionSession("sbj_syn_1", si_d2, sv_d2, visual_cost=visual_cost)
    s_d1.authorize_periodic(3, 0)
    s_d2.authorize_periodic(3, 0)
    det1 = view_record(s_d1, 16)
    det2 = view_record(s_d2, 16)
    determinism_case = {
        "run1": det1,
        "run2": det2,
        "identical": det1 == det2,
    }

    results = {
        "schema": "cmj-pbn3a-synthetic-results-v1",
        "stage": "PB-N3A — WEAR Data and Temporal Acquisition Qualification",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fixtures": fixtures,
        "parity": parity,
        "schedule_cases": schedule_cases,
        "boundary_reset_case": boundary_case,
        "future_hidden_invariance_case": invariance_case,
        "pb_n1_exchange_case": exchange_case,
        "determinism_case": determinism_case,
        "visual_cost_default": visual_cost,
        "tolerance": {"atol": 1e-10, "rtol": 1e-10, "equal_nan": False},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print("wrote", out_path, "bytes", os.path.getsize(out_path))


if __name__ == "__main__":
    main()
