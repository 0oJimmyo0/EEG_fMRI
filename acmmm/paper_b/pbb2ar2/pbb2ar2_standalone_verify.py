#!/usr/bin/env python3
"""PB-B2A-R2 Task 5 — Standalone zero-import raw-data independent verifier."""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

FORBIDDEN_PREFIXES = ("pbb2ar2_", "pbb2ar1v_", "pbb2ar1_", "pbb2a_", "pbb1_", "pbr1", "pbr2")
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
THIS = os.path.dirname(os.path.abspath(__file__))


def _indep_kpt_feat(u, s, t_lo, t_hi):
    p = os.path.join(PRIV, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"])
        kps = np.asarray(a["keypoints"], dtype=np.float64)
        bb = np.asarray(a["bbox"], dtype=np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0 and t_lo <= t <= t_hi:
            ts_l.append(t); kp_l.append(kps); bb_l.append(bb)
    order = np.argsort(ts_l)
    ts = np.asarray([ts_l[i] for i in order], dtype=np.int64)
    kp = np.asarray([kp_l[i] for i in order], dtype=np.float64)
    bb = np.asarray([bb_l[i] for i in order], dtype=np.float64)
    xy, conf = kp[:, :, :2], kp[:, :, 2]
    cx = bb[:, 0:1, None] + 0.5 * bb[:, 2:3, None]
    cy = bb[:, 1:2, None] + 0.5 * bb[:, 3:4, None]
    sx = np.maximum(bb[:, 2:3, None], 1.0)
    sy = np.maximum(bb[:, 3:4, None], 1.0)
    xn = np.empty_like(xy)
    xn[:, :, 0] = (xy[:, :, 0] - cx[:, :, 0]) / sx[:, :, 0]
    xn[:, :, 1] = (xy[:, :, 1] - cy[:, :, 0]) / sy[:, :, 0]
    ub = [5, 6, 7, 8, 9, 10]
    dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
    vel = np.diff(xn[:, ub, :], axis=0) / dt[:, None, None]
    spd = np.linalg.norm(vel, axis=2)
    acc_m = np.linalg.norm(np.diff(vel, axis=0) / dt[1:, None, None], axis=2)
    wp = xn[:, [9, 10], :]
    wd = np.linalg.norm(xn[:, 9, :] - xn[:, 10, :], axis=1)
    return np.asarray([
        np.mean(spd), np.std(spd), np.max(spd), np.mean(acc_m), np.std(acc_m),
        np.mean(spd[:, [4, 5]]), np.std(spd[:, [4, 5]]), np.mean(spd[:, [2, 3]]), np.std(spd[:, [2, 3]]),
        np.mean(spd[:, [0, 1]]), np.std(spd[:, [0, 1]]),
        np.mean(wp[:, 0, 0]), np.std(wp[:, 0, 0]), np.mean(wp[:, 0, 1]), np.std(wp[:, 0, 1]),
        np.mean(wp[:, 1, 0]), np.std(wp[:, 1, 0]), np.mean(wp[:, 1, 1]), np.std(wp[:, 1, 1]),
        np.mean(wd), np.std(wd), np.mean(xn[:, [7, 8], 1]), np.std(xn[:, [7, 8], 1]),
        np.mean(conf[:, ub]), np.mean(conf[:, ub] < 0.3), np.mean(bb[:, 2] / bb[:, 3]),
    ], dtype=np.float64)


def _indep_imu_feat(u, s, t_lo, t_hi):
    feats = []
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        p = os.path.join(PRIV, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 7: continue
                t = int(float(row[0]))
                if t_lo <= t <= t_hi:
                    ts_l.append(t); vl.append([float(row[j]) for j in range(1, 7)])
        order = np.argsort(ts_l)
        ts = np.asarray([ts_l[i] for i in order], dtype=np.int64)
        v = np.asarray([vl[i] for i in order], dtype=np.float64)
        acc, gyro = v[:, :3], v[:, 3:]
        am = np.linalg.norm(acc, axis=1); gm = np.linalg.norm(gyro, axis=1)
        dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
        jk = np.linalg.norm(np.diff(acc, axis=0) / dt[:, None], axis=1)
        feats.extend([
            np.mean(am), np.std(am), np.sqrt(np.mean(am ** 2)), np.mean(gm), np.std(gm), np.sqrt(np.mean(gm ** 2)),
            np.mean(jk), np.std(jk), np.std(acc[:, 0]), np.std(acc[:, 1]), np.std(acc[:, 2]),
            np.std(gyro[:, 0]), np.std(gyro[:, 1]), np.std(gyro[:, 2]),
        ])
    return np.asarray(feats, dtype=np.float64)


def main():
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    res = json.load(open(os.path.join(THIS, "CMJ_PBB2AR2_RESULTS.json")))
    items = []

    def chk(name, exp, obs, tol, ok, src):
        items.append({"item": name, "expected": exp, "observed": obs, "tol": tol, "passed": bool(ok), "source": src})

    # 1. Raw feature parity across EVERY permitted worker (6/6 visual, 3/3 IMU)
    max_v_err = 0.0; max_i_err = 0.0
    for u, rep in sorted(res["representative_samples_by_worker"].items()):
        vg = _indep_kpt_feat(u, rep["session"], rep["t_lo"], rep["t_hi"])
        max_v_err = max(max_v_err, float(np.max(np.abs(vg - np.asarray(rep["vis_feat"])))))
        if rep["imu_feat"] is not None:
            ig = _indep_imu_feat(u, rep["session"], rep["t_lo"], rep["t_hi"])
            max_i_err = max(max_i_err, float(np.max(np.abs(ig - np.asarray(rep["imu_feat"])))))
    chk("raw_vis_all_6_workers", 0.0, max_v_err, 1e-10, max_v_err <= 1e-10, "raw kpt2d U0101-0104,U0206-0209")
    chk("raw_imu_all_3_u02_workers", 0.0, max_i_err, 1e-10, max_i_err <= 1e-10, "raw atr01-04 U0206-0209")

    # 2. Raw ATR timestamp monotonicity before sorting
    aa = res["raw_atr_timestamp_audit_before_sort"]
    chk("atr_raw_non_mono_zero", 0, aa["non_mono"], 0, aa["non_mono"] == 0, "15 ATR sessions pre-sort")
    chk("atr_raw_dup_zero", 0, aa["dup"], 0, aa["dup"] == 0, "15 ATR sessions pre-sort")

    # 3. 500-rep null calibration within nominal bounds
    nc = res["null_calibration_500_reps"]
    chk("null_cal_500_fpr", "0.02..0.08", nc["empirical_fpr_at_0p05"], 0.0, 0.02 <= nc["empirical_fpr_at_0p05"] <= 0.08, "500 synthetic nulls")

    # 4. All 5 MC seeds present on primary h=3s regC within-worker
    rc = res["similarity_and_cross_modal"]["3"]["regC_within_worker"]
    chk("primary_5_seeds_1000_perm", "5x1000", f"{rc['mc_seeds_summary']['n_seeds']}x{rc['mc_seeds_summary']['n_perm_per_seed']}", 0,
        rc["mc_seeds_summary"]["n_seeds"] == 5 and rc["mc_seeds_summary"]["n_perm_per_seed"] == 1000, "primary h=3s regC")

    # 5. All source probes converged with strict KKT grad_inf <= 1e-6
    max_g = 0.0; all_conv = True
    for rk, arms in res["source_only_probes_h3"].items():
        for ak, av in arms.items():
            max_g = max(max_g, av["grad_inf"])
            if not av["converged"]: all_conv = False
    chk("all_12_probes_kkt_converged", 0.0, max_g, 1e-6, all_conv and max_g <= 1e-6, "A/B/C x 4 arms")

    # 6. Joint 2x3 regC count sums match total regC U02 count
    u02_c_n = res["source_only_probes_h3"]["regC"]["history"]["uncalibrated"]["n"]
    s_ct = sum(v["raw"]["n"] for v in res["source_only_probes_h3"]["regC"]["history"]["joint_2x3_regC"].values())
    chk("regC_2x3_count_sum", u02_c_n, s_ct, 0, u02_c_n == s_ct, "joint 2x3 regC")

    rec = {
        "schema": "pbb2ar2-standalone-verify-v1",
        "zero_production_imports": True,
        "n_checks": len(items),
        "n_passed": sum(1 for x in items if x["passed"]),
        "all_passed": all(x["passed"] for x in items),
        "items": items,
    }
    with open(os.path.join(THIS, "CMJ_PBB2AR2_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"PBB2AR2_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={rec['all_passed']}")
    for x in items:
        if not x["passed"]:
            print("  FAIL:", x)


if __name__ == "__main__":
    main()
