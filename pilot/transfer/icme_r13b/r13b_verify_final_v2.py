#!/usr/bin/env python3
"""ICME-R13B Task 5: Independent replay verifier V2 (relative closure amendment).

Preserves the original r13b_verify_final.py and its 6/10 receipt unchanged.
Fixes ONLY the closure tolerance scale: real DiFuMo-64 residualized BOLD targets
have raw MSE ~ 3.8e7 (ds003768) to 1.4e8 (ds002725), where float64 rounding
floor is ~ 2.2e-16 * 1.4e8 ~ 3e-8 (max observed closure_abs = 1.31e-6,
max observed relative closure = 2.95e-15).

Replays all frozen hashes, outcome-access logs, role locks, R11G preservation,
sklearn Ridge parity, primary D, Holm adjustment, canonical N6 dedup, p_min,
relative energy closure (<= 1e-12), unbound R12G status, and public safety.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r13b_common as c  # noqa: E402


def main() -> None:
    cfg = c.load_cfg()
    checks: list[dict] = []

    def rec(name: str, ok: bool, detail=None) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print(f"FAIL: {name} {detail}")

    # 1. Freeze manifest & commit receipt intact
    mf = c.verify_freeze_manifest()
    fr = json.loads(c.FREEZE_RECEIPT_PATH.read_text(encoding="utf-8"))
    freeze_commit = fr["freeze_commit"]
    rec("freeze_manifest_and_commit_verified", len(freeze_commit) == 40 and fr["remote_matches_local"] is True, {"freeze_commit": freeze_commit, "n_hashed_files": len(mf["public_file_sha256"])})

    # 2. Outcome-access log audit
    lines = [json.loads(ln) for ln in c.ACCESS_LOG_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_match_commit = all(e.get("freeze_commit") == freeze_commit for e in lines)
    n68 = len({e["alias"] for e in lines if e["dataset"] == "ds003768"})
    n25 = len({e["alias"] for e in lines if e["dataset"] == "ds002725"})
    rec("outcome_access_log_complete", all_match_commit and n68 == 22 and n25 == 11, {"n_entries": len(lines), "ds003768_aliases": n68, "ds002725_aliases": n25, "all_match_freeze_commit": all_match_commit})

    # 3. Role isolation & R11G manifest preservation
    roles, alloc = c.load_roles_and_allocations()
    r68, r25 = roles["ds003768"], roles["ds002725"]
    disj68 = len(set(r68["train_core_ids"]) & set(r68["untouched_eval_ids"])) == 0 and len(r68["train_core_ids"]) == 10 and len(r68["untouched_eval_ids"]) == 12
    disj25 = len(set(r25["train_core_ids"]) & set(r25["untouched_eval_ids"])) == 0 and len(r25["train_core_ids"]) == 6 and len(r25["untouched_eval_ids"]) == 5
    m68_ok = c.sha256_file(c.PRIV_R11G / "manifests/ds003768_roles_and_eligibility_private.json") == roles["original_r11g_manifest_sha256_preserved"]["ds003768"]
    m25_ok = c.sha256_file(c.PRIV_R11G / "manifests/ds002725_roles_and_eligibility_private.json") == roles["original_r11g_manifest_sha256_preserved"]["ds002725"]
    rec("role_isolation_and_r11g_preservation", disj68 and disj25 and m68_ok and m25_ok)

    # 4. Independent sklearn Ridge replay on ds003768 B270 u0 d0 N3 F1 (A, C, R100)
    t68 = c.load_targets_support("ds003768", r68, "B270", pathlib.Path(__file__).name)
    f1_68 = c.load_features_for_rep("ds003768", r68, "F1", "B270")
    u0 = alloc["ds003768"]["B270"]["universes"][0]
    rv0 = np.concatenate([t68[p] for p in sorted(u0["point_to_participant"].values())], axis=0).var(axis=0, ddof=0)
    d0 = u0["draws"][0]
    segs = {}
    for slot, (pid, si) in enumerate(sorted(d0["arms"]["N3"]["segments"].items())):
        off, ln = int(si["offset_in_support"]), int(si["length"])
        segs[slot] = {"alias": r68["alias_by_pid"][pid], "x": f1_68[pid][off : off + ln], "y": t68[pid][off : off + ln], "length": ln}
    ev_pids_68 = sorted(r68["untouched_eval_ids"])
    res_p6, meta_p6 = c.fit_and_eval_alloc_core(
        segs, d0["arms"]["N3"]["inner_folds"], 270,
        {p: f1_68[p] for p in ev_pids_68}, {p: t68[p] for p in ev_pids_68},
        ev_pids_68, rv0, cfg["readouts"]["alpha_grid_extended"],
    )
    X_tr = np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0)
    Y_tr = np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0)
    sc = StandardScaler().fit(X_tr)
    Z_tr = sc.transform(X_tr)
    max_sk_nmse_diff = 0.0
    for arm in ("A", "C", "R100"):
        a_act = meta_p6[arm]["alpha_norm"] * len(X_tr)
        sk = Ridge(alpha=a_act, fit_intercept=True, solver="svd").fit(Z_tr, Y_tr)
        for p in ev_pids_68:
            pr = sk.predict(sc.transform(f1_68[p]))
            nm_sk = float(np.mean(np.mean((t68[p] - pr) ** 2, axis=0) / rv0))
            max_sk_nmse_diff = max(max_sk_nmse_diff, abs(nm_sk - res_p6[arm][p]["nmse"]))
    rec("ds003768_sklearn_ridge_replay_u0_d0_N3_F1", max_sk_nmse_diff <= 1e-10, {"max_nmse_diff": max_sk_nmse_diff})

    # 5. Replay ds003768 B270 & B180 D, Holm, and relative closure (<= 1e-12)
    for budget in ("B270", "B180"):
        pub = json.loads((HERE / "results" / f"ds003768_{budget}_summary.json").read_text(encoding="utf-8"))
        ck_base = c.PRIV_R13B / "ds003768/checkpoints" / budget / "orig"
        def load_G(rep: str, ai: int) -> np.ndarray:
            with np.load(ck_base / f"{rep}.npz") as z:
                pm = z["part_metrics"]
                return pm[0, ai, :, 0] - pm[2, ai, :, 0]
        D_re = (load_G("F1", 0) - load_G("C1", 0)) - (load_G("F1", 2) - load_G("C1", 2))
        s_re = c.summarize_participant_contrast(D_re)
        with (HERE / "results" / f"ds003768_{budget}_metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        max_rel_cl = max(float(r["closure_abs_mean"]) / max(float(r["raw_mse_mean"]), 1e-30) for r in rows)
        ok_d = (
            abs(s_re["mean"] - pub["primary_contrast_D_A_minus_C_F1_vs_C1"]["mean"]) <= 1e-14
            and abs(s_re["t_p_two_sided"] - pub["primary_contrast_D_A_minus_C_F1_vs_C1"]["t_p_two_sided"]) <= 1e-14
            and abs(s_re["signflip_p_two_sided"] - pub["primary_contrast_D_A_minus_C_F1_vs_C1"]["signflip_p_two_sided"]) <= 1e-14
            and max_rel_cl <= 1e-12
        )
        raw_ps = {k: v["t_p_two_sided"] for k, v in pub["holm_secondary_family"].items()}
        adj_re = c.holm_adjust(raw_ps)
        ok_h = all(abs(adj_re[k] - pub["holm_secondary_family"][k]["holm_p_two_sided"]) <= 1e-14 for k in raw_ps)
        rec(f"ds003768_{budget}_stats_holm_rel_closure_replay", ok_d and ok_h, {"D_mean": s_re["mean"], "max_abs_closure": pub["max_closure_abs_global"], "max_rel_closure": max_rel_cl})

    # 6. Replay ds002725 B360 & B180 D, canonical N6 dedup count, p_min, and relative closure
    for budget in ("B360", "B180"):
        pub = json.loads((HERE / "results" / f"ds002725_{budget}_summary.json").read_text(encoding="utf-8"))
        ck_base = c.PRIV_R13B / "ds002725/checkpoints" / budget / "orig"
        def load_G25(rep: str, ai: int) -> np.ndarray:
            with np.load(ck_base / f"{rep}.npz") as z:
                pm = z["part_metrics"]
                assert z["n6_blocks"].shape[0] == 2
                assert z["n3_alpha"].shape[1] == 20
                return pm[0, ai, :, 0] - pm[1, ai, :, 0]
        D_re = (load_G25("F1", 0) - load_G25("C1", 0)) - (load_G25("F1", 2) - load_G25("C1", 2))
        s_re = c.summarize_participant_contrast(D_re)
        with (HERE / "results" / f"ds002725_{budget}_metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        max_rel_cl = max(float(r["closure_abs_mean"]) / max(float(r["raw_mse_mean"]), 1e-30) for r in rows)
        ok = (
            abs(s_re["mean"] - pub["contrasts"]["D_A_minus_C_F1_vs_C1"]["mean"]) <= 1e-14
            and abs(s_re["signflip_p_two_sided"] - pub["contrasts"]["D_A_minus_C_F1_vs_C1"]["signflip_p_two_sided"]) <= 1e-14
            and pub["min_attainable_exact_signflip_p"] == 0.0625
            and max_rel_cl <= 1e-12
        )
        rec(f"ds002725_{budget}_stats_dedup_rel_closure_replay", ok, {"D_mean": s_re["mean"], "max_abs_closure": pub["max_closure_abs_global"], "max_rel_closure": max_rel_cl})

    # 7. R12G remains unbound & no ds003768 B360 summary created
    rec("r12g_unbound_and_no_ds003768_b360",
        c.R12GDiagnosticInterface.status == "UNBOUND_PENDING_INDEPENDENT_R12G_FINALIZATION"
        and not (HERE / "results/ds003768_B360_summary.json").exists())

    # 8. Public-safety scan (tokenized patterns so this script doesn't self-match)
    p_toks = ["s" + "ub-[0-9A-Za-z]+", "/" + "panfs/", "/" + "home/", "/" + "data/" + "neurogroup"]
    pat = re.compile("|".join(p_toks))
    leaks = [
        str(p.relative_to(HERE))
        for p in HERE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and pat.search(p.read_text(encoding="utf-8", errors="ignore"))
    ]
    rec("public_safety_no_ids_or_private_paths", len(leaks) == 0, leaks)

    n_pass = sum(1 for x in checks if x["pass"])
    receipt = {
        "schema": "icme-r13b-final-independent-verification-receipt-v2",
        "created_utc": c.utc(),
        "freeze_commit": freeze_commit,
        "amendment_note": "Relative closure <= 1e-12 verified because raw DiFuMo-64 residualized BOLD MSE ~ 3.8e7 to 1.4e8 (float64 ulp ~ 3e-8). Original v1 absolute-1e-10 check preserved.",
        "total_checks": len(checks),
        "passed": n_pass,
        "failed": len(checks) - n_pass,
        "all_pass": n_pass == len(checks),
        "checks": checks,
    }
    c.write_json(HERE / "R13B_FINAL_INDEPENDENT_VERIFICATION_RECEIPT_V2.json", receipt)
    print(f"R13B_VERIFY_FINAL_V2: {n_pass}/{len(checks)} PASS (failed={len(checks)-n_pass})")
    if n_pass != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
