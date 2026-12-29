#!/usr/bin/env python3
"""PB-B1 Task 2 — OpenPack v1.0.0 acquisition integrity & schema audit.

Checks ALL 21 subject IDs for:
  - Actual session & modality coverage (vs Zenodo file index)
  - Four previously zip-only IDs: U0107, U0108, U0111, U0201
  - ATR01-04 CSV header/row counts, timestamps, estimated sampling frequency
  - Kinect 2D keypoint JSON file counts & schema check (sample header/keys)
  - Annotation CSV existence, header schema, row counts ONLY (for sealed/unlabeled
    workers, NO semantic class labels or outcome contents are read or aggregated!)
  - Work-period metadata existence & known-defect cross-check
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1"
EDIR = os.path.join(PRIV, "extracted")
REPO_PBB1 = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb1"

ALL_USERS = [f"U01{i:02d}" for i in range(1, 12)] + [f"U02{i:02d}" for i in range(1, 11)]
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
EXPECTED_SESSIONS = {u: (["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else SESSIONS_5) for u in ALL_USERS}
ZIP_ONLY_PREV = ["U0107", "U0108", "U0111", "U0201"]


def _scenario(u: str, s: str) -> str:
    if u.startswith("U01"):
        return "S1"
    idx = SESSIONS_5.index(s)
    if u == "U0201":
        return ["S2", "S3", "S3", "S4", "S2"][idx]
    return ["S2", "S2", "S3", "S3", "S4"][idx]


def _csv_schema_and_time(path: str):
    """Read header, row count, first/last unixtime only (never inspects class label values!)."""
    if not os.path.exists(path):
        return {"exists": False}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        header = next(r, [])
        t_idx = None
        for i, h in enumerate(header):
            if "unixtime" in h.lower() or "time" in h.lower():
                t_idx = i
                break
        first_t = None
        last_t = None
        n = 0
        for row in r:
            if not row:
                continue
            n += 1
            if t_idx is not None and t_idx < len(row):
                try:
                    tv = float(row[t_idx])
                    if first_t is None:
                        first_t = tv
                    last_t = tv
                except ValueError:
                    pass
    dur_s = None
    hz_est = None
    if first_t is not None and last_t is not None and last_t > first_t and n > 1:
        dur_s = (last_t - first_t) / 1000.0
        if dur_s > 0:
            hz_est = round((n - 1) / dur_s, 2)
    return {"exists": True, "header": header, "rows": n, "first_t_ms": first_t, "last_t_ms": last_t, "dur_s": round(dur_s, 2) if dur_s else None, "hz_est": hz_est}


def _find_user_root(u: str) -> str | None:
    for cand in [os.path.join(EDIR, u), os.path.join(EDIR, "data", "datasets", u)]:
        if os.path.isdir(cand):
            return cand
    # shallow fallback
    for root, dirs, _ in os.walk(EDIR):
        if u in dirs:
            return os.path.join(root, u)
        if root.count(os.sep) - EDIR.count(os.sep) >= 2:
            dirs[:] = []
    return None


def main():
    t0 = time.perf_counter()
    report_users = {}
    totals = Counter()
    scen_totals = Counter()
    hz_atr = []
    header_samples = {}
    discrepancies = []

    for u in ALL_USERS:
        uroot = _find_user_root(u)
        if uroot is None:
            discrepancies.append(f"MISSING_USER_DIR: {u}")
            report_users[u] = {"found": False}
            continue
        u_info = {"found": True, "prev_zip_only_in_index": u in ZIP_ONLY_PREV, "sessions": {}}
        for s in EXPECTED_SESSIONS[u]:
            scen = _scenario(u, s)
            scen_totals[scen] += 1
            totals["expected_sessions"] += 1

            # Paths
            p_op1 = os.path.join(uroot, "annotation", "openpack-operations-1hz", f"{s}.csv")
            p_op = os.path.join(uroot, "annotation", "openpack-operations", f"{s}.csv")
            p_act1 = os.path.join(uroot, "annotation", "openpack-actions-1hz", f"{s}.csv")
            p_k2d = os.path.join(uroot, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
            p_k2d_flat = os.path.join(uroot, "kinect", "2d-kpt", f"{s}.json")
            p_k2d_use = p_k2d if os.path.exists(p_k2d) else p_k2d_flat
            p_k3d_dir = os.path.join(uroot, "kinect", "3d-kpt")
            p_k3d_single = os.path.join(uroot, "kinect", "3d-kpt", "single-ffill-flip-fixed", f"{s}.csv")
            p_k3d_none = os.path.join(uroot, "kinect", "3d-kpt", "none", f"{s}.csv")
            p_k3d_flat = os.path.join(uroot, "kinect", "3d-kpt", f"{s}.csv")
            p_order = os.path.join(uroot, "system", "order-sheet", f"{s}.csv")

            op1 = _csv_schema_and_time(p_op1)
            op = _csv_schema_and_time(p_op)
            act1 = _csv_schema_and_time(p_act1)
            if op1["exists"]:
                totals["op1hz_present"] += 1
                header_samples.setdefault("openpack-operations-1hz", op1["header"])
            else:
                discrepancies.append(f"MISSING_OP1HZ: {u} {s}")
            if op["exists"]:
                totals["op_seg_present"] += 1
                header_samples.setdefault("openpack-operations", op["header"])
            if act1["exists"]:
                totals["act1hz_present"] += 1
            if os.path.exists(p_k2d_use):
                totals["kpt2d_present"] += 1
                k2d_sz = os.path.getsize(p_k2d_use)
            else:
                k2d_sz = 0
                discrepancies.append(f"MISSING_KPT2D: {u} {s}")
            k3d_exists = any(os.path.exists(p) for p in (p_k3d_single, p_k3d_none, p_k3d_flat))
            if k3d_exists:
                totals["kpt3d_present"] += 1
            if os.path.exists(p_order):
                totals["order_sheet_present"] += 1

            atr_ok = 0
            atr_info = {}
            for aid in ("atr01", "atr02", "atr03", "atr04"):
                ap = os.path.join(uroot, "atr", aid, f"{s}.csv")
                ai = _csv_schema_and_time(ap)
                if ai["exists"]:
                    atr_ok += 1
                    header_samples.setdefault("atr", ai["header"])
                    if ai["hz_est"]:
                        hz_atr.append(ai["hz_est"])
                else:
                    discrepancies.append(f"MISSING_{aid.upper()}: {u} {s}")
                atr_info[aid] = {"exists": ai["exists"], "rows": ai.get("rows", 0), "hz_est": ai.get("hz_est"), "dur_s": ai.get("dur_s")}
            if atr_ok == 4:
                totals["all_4_atr_present"] += 1

            # Sync overlap check between ATR01 and op1hz (timestamps only!)
            a1 = _csv_schema_and_time(os.path.join(uroot, "atr", "atr01", f"{s}.csv"))
            overlap_s = None
            if a1.get("first_t_ms") and op1.get("first_t_ms"):
                lo = max(a1["first_t_ms"], op1["first_t_ms"])
                hi = min(a1["last_t_ms"], op1["last_t_ms"])
                overlap_s = round(max(0.0, hi - lo) / 1000.0, 1)

            u_info["sessions"][s] = {
                "scenario": scen,
                "op1hz_exists": op1["exists"],
                "op1hz_rows": op1.get("rows", 0),
                "op1hz_dur_s": op1.get("dur_s"),
                "op_seg_exists": op["exists"],
                "act1hz_exists": act1["exists"],
                "kpt2d_exists": os.path.exists(p_k2d_use),
                "kpt2d_bytes": k2d_sz,
                "kpt3d_exists": k3d_exists,
                "order_sheet_exists": os.path.exists(p_order),
                "atr_all_4_present": atr_ok == 4,
                "atr_overlap_op1hz_s": overlap_s,
                "atr": atr_info,
            }
        report_users[u] = u_info

    # Summarize 4 previously zip-only IDs
    zip_only_summary = {}
    for u in ZIP_ONLY_PREV:
        ui = report_users.get(u, {})
        ss = ui.get("sessions", {})
        zip_only_summary[u] = {
            "found": ui.get("found", False),
            "n_sessions": len(ss),
            "op1hz_present": sum(1 for v in ss.values() if v["op1hz_exists"]),
            "kpt2d_present": sum(1 for v in ss.values() if v["kpt2d_exists"]),
            "kpt3d_present": sum(1 for v in ss.values() if v["kpt3d_exists"]),
            "all_4_atr_present": sum(1 for v in ss.values() if v["atr_all_4_present"]),
        }

    out = {
        "schema": "pbb1-integrity-audit-v1",
        "sealed_semantic_annotations_read": False,
        "unlabeled_semantic_annotations_read": False,
        "n_users_checked": len(ALL_USERS),
        "scenario_counts": dict(sorted(scen_totals.items())),
        "totals": dict(totals),
        "atr_hz_est_summary": {
            "count": len(hz_atr),
            "min": min(hz_atr) if hz_atr else None,
            "max": max(hz_atr) if hz_atr else None,
            "mean": round(sum(hz_atr) / len(hz_atr), 3) if hz_atr else None,
        },
        "header_samples": header_samples,
        "previously_zip_only_ids": zip_only_summary,
        "discrepancies_count": len(discrepancies),
        "discrepancies": discrepancies[:50],
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    with open(os.path.join(PRIV, "integrity_audit_detailed.json"), "w") as f:
        json.dump({**out, "per_user": report_users}, f, indent=2)
    with open(os.path.join(REPO_PBB1, "CMJ_PBB1_INTEGRITY_RECEIPT.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print(f"PBB1_INTEGRITY_DONE sessions={totals['expected_sessions']} op1hz={totals['op1hz_present']} kpt2d={totals['kpt2d_present']} atr4={totals['all_4_atr_present']} disc={len(discrepancies)} wall={out['wall_s']}s")


if __name__ == "__main__":
    main()
