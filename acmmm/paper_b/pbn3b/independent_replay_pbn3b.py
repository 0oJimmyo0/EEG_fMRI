#!/usr/bin/env python3
"""Independent PB-N3B replay (no production imports)."""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ATOL = 1e-10
RTOL = 1e-10


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def win_count(dur):
    n = int(round(dur * 50.0))
    step = 25
    c = 0
    cur = 0
    while cur < n - 50:
        c += 1
        cur += step
    return c


def main():
    spec_path = os.path.join(HERE, "CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json")
    man_path = os.path.join(HERE, "CMJ_PBN3B_ACQUISITION_MANIFEST.json")
    chk_path = os.path.join(HERE, "CMJ_PBN3B_CHECKLIST.json")
    data_path = os.path.join(HERE, "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json")
    test_path = os.path.join(HERE, "CMJ_PBN3B_UNIT_TESTS_RECEIPT.json")
    spec = json.load(open(spec_path)); man = json.load(open(man_path))
    chk = json.load(open(chk_path)); data = json.load(open(data_path)); test = json.load(open(test_path))
    checks = []

    def rec(cid, desc, passed, detail):
        checks.append({"id": cid, "description": desc, "passed": bool(passed), "detail": detail})

    hashes_ok = (
        chk["frozen_hashes"]["CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json"] == sha(spec_path)
        and chk["frozen_hashes"]["CMJ_PBN3B_ACQUISITION_MANIFEST.json"] == sha(man_path)
    )
    rec("B01", "frozen campaign spec and acquisition manifest hashes bound in checklist", hashes_ok and spec["status"] == "FROZEN_BEFORE_PREDICTIVE_SCORING" and man["status"] == "FROZEN_BEFORE_FEATURE_PAYLOAD_DOWNLOAD", {"spec_sha256": sha(spec_path), "manifest_sha256": sha(man_path)})

    groups = spec["groups"]
    allp = sorted(sum(groups.values(), []), key=lambda s: int(s.split("_")[1]))
    expected_p = [f"sbj_{i}" for i in range(1, 18)]
    group_ok = allp == expected_p and len(set(allp)) == 17
    rot_ok = True
    for k, r in enumerate(spec["rotations"]):
        ev = set(groups["G" + str(k)]); pf = set(groups["G" + str((k + 1) % 4)])
        bt = set(groups["G" + str((k + 2) % 4)] + groups["G" + str((k + 3) % 4)])
        rot_ok = rot_ok and ev.isdisjoint(pf) and ev.isdisjoint(bt) and pf.isdisjoint(bt) and (ev | pf | bt) == set(expected_p)
        rot_ok = rot_ok and r["evaluation"] == "G" + str(k) and r["policy_fit"] == "G" + str((k + 1) % 4)
    rec("B02", "four groups partition 17 development participants and rotations isolate roles", group_ok and rot_ok, {"groups": groups})

    sel = man["selected_participants_acquire_ascending"]
    files = man["files"]
    man_ok = (
        sel == [f"sbj_{p}" for p in range(3, 18)] and len(files) == 30
        and sum(f["expected_size_bytes"] for f in files) == man["expected_total_feature_bytes"] == 1922473024
        and all("sbj_0" not in f["relative_path"] and "combined" not in f["relative_path"] and "raw/" not in f["relative_path"] for f in files)
        and all("sbj_1" in str(man["reused_read_only"]["participants"]) and "sbj_2" in str(man["reused_read_only"]["participants"]) for _ in [0])
    )
    rec("B03", "bounded acquisition manifest: sbj_3..17 individual inertial/I3D only; sbj_1/2 reused read-only", man_ok, {"new_bytes": man["expected_total_feature_bytes"], "file_count": len(files)})

    data_ok = data["status"] == "VERIFIED" and data["feature_file_count"] == 34 and len(data["files"]) == 34
    data_ok = data_ok and not data["sbj0_feature_access_or_presence"] and data["pb_n3a_read_only_files_unchanged"]
    support_ok = True
    shape_ok = True
    for f in data["files"]:
        wc = win_count(float(f["annotation_duration_s"]))
        T = int(f["shape"][0])
        dim = 600 if f["modality"] == "inertial" else 2048
        shape_ok = shape_ok and wc == T and f["shape"][1] == dim and f["dtype"] == "float64" and f["finite_all"]
        end_last = 0.5 * (T - 1) + 1.0
        support_ok = support_ok and abs(end_last - float(f["nominal_support_end_last_s"])) <= ATOL + RTOL * abs(end_last)
    rec("B04", "all 34 feature files independently verify window counts, dimensions, dtype, finiteness and nominal support", data_ok and shape_ok and support_ok, {"feature_file_count": len(data["files"]), "total_bytes_all_17": data["total_feature_bytes_all_17"]})

    label_rule = spec["data"]["label_rule"]
    acq = spec["data"]["acquisition_wrappers"]
    contract_ok = (
        "half-open [start,end)" in label_rule["activity_rule"]
        and "midpoint" in label_rule["activity_rule"]
        and "reject conflicting overlapping" in label_rule["overlap_rule"]
        and "labels never passed" in label_rule["label_isolation"]
        and acq["current_row_only"] is True and acq["retrospective_acquisition_allowed"] is False and acq["pb_n3a_modified"] is False
    )
    rec("B05", "label midpoint/half-open/conflict/label-isolation and current-row-only no-retrospective contract frozen", contract_ok, {"acquisition_rule": acq["authorization_rule"]})

    unit_ok = test["status"] == "PASSED" and test["tests_failed"] == 0 and test["tests_passed"] == test["tests_run"] == 7
    rec("B06", "PB-N3B unit tests receipt PASSED 7/7", unit_ok, {"tests_run": test["tests_run"], "tests_passed": test["tests_passed"]})

    # PB-N3A frozen public artifacts unchanged against its verification receipt.
    n3a_dir = os.path.abspath(os.path.join(HERE, "..", "pbn3a"))
    n3a_rec = json.load(open(os.path.join(n3a_dir, "CMJ_PBN3A_VERIFICATION_RECEIPT.json")))
    bad = {}
    for fn, h in n3a_rec["code_and_artifact_hashes"].items():
        p = os.path.join(n3a_dir, fn)
        if not os.path.isfile(p) or sha(p) != h:
            bad[fn] = h
    rec("B07", "PB-N3A public frozen artifacts unchanged byte-for-byte", not bad, {"bad": bad})

    failures = [c for c in checks if not c["passed"]]
    status = "VERIFIED" if not failures else "FAILED"
    receipt = {
        "schema": "cmj-pbn3b-independent-replay-receipt-v1",
        "stage": "PB-N3B — Development cohort",
        "status": status,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "no_production_imports": True,
        "artifact_hashes": {"CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json": sha(spec_path), "CMJ_PBN3B_ACQUISITION_MANIFEST.json": sha(man_path), "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json": sha(data_path), "CMJ_PBN3B_UNIT_TESTS_RECEIPT.json": sha(test_path)},
        "tolerances": {"atol": ATOL, "rtol": RTOL, "equal_nan": False},
        "checks_passed": len(checks) - len(failures),
        "checks_total": len(checks),
        "failure_count": len(failures),
        "checks": checks,
    }
    with open(os.path.join(HERE, "CMJ_PBN3B_INDEPENDENT_REPLAY_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    print("STATUS", status, "checks", receipt["checks_passed"], "/", receipt["checks_total"])
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
