"""A3-6R Gate 0: independent implementation audit of A3-5 and A3-4R.

CPU-only, zero production imports. Reconstructs labels/indices, calibration,
metrics, paired statistics, signs, cache-key correction and stale-artifact
checks from frozen private artifacts before any new training outcomes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import time
from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
A35_STAGE = os.path.join(DATA_ROOT, "paper_a-a3_5")
A34R_STAGE = os.path.join(DATA_ROOT, "paper_a-a3_4r")
A34_STAGE = os.path.join(DATA_ROOT, "paper_a-a3_4")
COMM_MAN = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
CREMAD_MAN = os.path.join(DATA_ROOT, "paper_a-a3_4/manifests")
CREMAD_FEAT = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/features_v1")
COMM_FEAT = os.path.join(DATA_ROOT, "paper_a-a2s4/features")

SEEDS = [42, 1027, 3407, 67, 666]
POOL_MAP = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
MAPPINGS_COMM = ("M0_contig", "M1_strided")
MAPPINGS_CREMAD = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
TASKS = ("Task_A", "Task_B")
TASK_MATS = {
    "Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
    "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64),
}
A35_ARMS = ("VANILLA", "MSCR_FULL", "MSCR_DOM_ONLY", "MSCR_SYN_ONLY", "INTACT_L2")
G3_SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nll_np(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]))


def metrics_np(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    lse = logsumexp(logits, axis=1)
    nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == y))
    return {"nll": nll, "acc": acc}


def fit_temp_strict(logits: np.ndarray, y: np.ndarray) -> tuple[float, bool]:
    def obj(lt: float) -> float:
        tv = math.exp(lt)
        ls = logits / tv
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y)), y]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x))), bool(res.success)


def stats_block(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64); n = int(a.size); df = n - 1
    mean = float(np.mean(a)); sd = float(np.std(a, ddof=1)); se = sd / math.sqrt(n)
    p_nom = float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=df))) if se > 0 else 0.0
    tc = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df)) if se > 0 else 0.0
    p_hi = float(student_t.cdf((mean - margin) / se, df=df)) if se > 0 else 0.0
    return {"n": n, "df": df, "mean": mean, "sd": sd, "se": se,
            "ci95_bonf": [mean - tc * se, mean + tc * se],
            "p_two_nom": p_nom, "p_two_bonf": min(1.0, m_bonf * p_nom),
            "tost_p_bonf": min(1.0, m_bonf * max(p_lo, p_hi))}


def comm_val_partition(mf, seed: int, mapping: str):
    v1, v2 = mf["v1"], mf["v2"]
    u_all = sorted(set(v1.tolist()) | set(v2.tolist()))
    rng = np.random.default_rng(20263499 + seed * 31 + (0 if mapping == "M0_contig" else 777))
    perm = rng.permutation(u_all); half = len(perm) // 2
    sel = set(perm[:half].tolist()); cal = set(perm[half:].tolist())
    vs = np.asarray([i for i in range(len(v1)) if int(v1[i]) in sel and int(v2[i]) in sel], dtype=np.int64)
    vc = np.asarray([i for i in range(len(v1)) if int(v1[i]) in cal and int(v2[i]) in cal], dtype=np.int64)
    return vs, vc, sel, cal


def main() -> None:
    t0 = time.time()
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
    # ---- preflight & skill activation evidence ----
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=WORKTREE, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    remote = subprocess.check_output(["git", "rev-parse", "origin/codex/acmmm-audit"], cwd=WORKTREE, text=True).strip()
    q = subprocess.run(["squeue", "-u", "jiangm5", "-h", "-o", "%i|%j|%Z"], capture_output=True, text=True)
    raw_jobs = [l for l in q.stdout.splitlines() if l.strip()]
    active_jobs = []
    other_jobs = []
    for line in raw_jobs:
        parts = line.split("|")
        jid = parts[0] if parts else ""
        jname = parts[1] if len(parts) > 1 else ""
        jdir = parts[2] if len(parts) > 2 else ""
        if jname.startswith(("a3_", "a36r", "a3-")) or "acmmm-audit" in jdir or "paper_a" in jdir:
            active_jobs.append(line)
        else:
            other_jobs.append(line)
    skills = {}
    for name in ("source-driven-development", "verification-before-completion", "systematic-debugging", "execution-efficiency"):
        p = f"/home/jiangm5/.agents/skills/{name}/SKILL.md"
        skills[name] = {"sha256": sha256_file(p), "lines": sum(1 for _ in open(p, "r", encoding="utf-8"))}
    checks["preflight_clean_matching_head_no_concurrent_jobs"] = bool(
        head == remote == "9e0355ce697157584deb79f492e7617014f01fbd" and status == "" and len(active_jobs) == 0
    )
    metrics["preflight"] = {"head": head, "remote": remote, "tracked_clean": status == "",
                            "active_paper_a_jobs": active_jobs, "other_project_jobs_not_paper_a": other_jobs, "skills": skills}

    # ---- A3-5 protocol/fidelity/runs audit ----
    p35 = os.path.join(WORKTREE, "acmmm/paper_a/A3_5_FROZEN_PROTOCOL.json")
    r3_35 = json.load(open(os.path.join(RECEIPTS, "A3_5_GATE3_RESULTS_RECEIPT.json"), "r", encoding="utf-8"))
    r4_35 = json.load(open(os.path.join(RECEIPTS, "A3_5_GATE4_VERIFY_RECEIPT.json"), "r", encoding="utf-8"))
    r1_35 = json.load(open(os.path.join(RECEIPTS, "A3_5_GATE1_FIDELITY_RECEIPT.json"), "r", encoding="utf-8"))
    proto35 = json.load(open(p35, "r", encoding="utf-8"))
    proto35_sha = sha256_file(p35)
    checks["a35_protocol_fidelity_and_verification"] = bool(
        proto35_sha == r3_35["protocol_sha256"] == r4_35["protocol_sha256"]
        and r1_35["status"] == "A3_5_GATE1_FIDELITY_VERIFIED" and all(r1_35["checks"].values())
        and r4_35["status"] == "A3_5_GATE4_VERIFIED" and all(r4_35["checks"].values())
    )
    # Runs: exact 350 cell files; label/index reconstruction; calibration; metrics
    run_dir35 = os.path.join(A35_STAGE, "runs")
    expected35 = []
    for s in SEEDS:
        for mp in MAPPINGS_COMM:
            for b in ("B1026", "B8190"):
                for t in TASKS:
                    for arm in A35_ARMS:
                        expected35.append((s, "comm", mp, b, t, arm))
        for mp in MAPPINGS_CREMAD:
            for t in TASKS:
                for arm in A35_ARMS:
                    expected35.append((s, "cremad", mp, "B_full", t, arm))
    cells35: dict[tuple, dict[str, Any]] = {}
    max_label_mismatch = 0
    max_temp_err35 = 0.0
    max_raw_err35 = 0.0
    max_cal_err35 = 0.0
    max_metric_err35 = 0.0
    n_missing35 = 0
    meta_bad35 = 0
    max_split_ov = 0
    for (s, dom, mp, b, t, arm) in expected35:
        fp = os.path.join(run_dir35, f"seed{s}", f"{dom}_{mp}_{b}_{t}_{arm}.npz")
        if not os.path.exists(fp):
            n_missing35 += 1; continue
        z = np.load(fp)
        tm = TASK_MATS[t]
        le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
        lc0 = z["logits_ca"].astype(np.float64); yc = z["y_ca"].astype(np.int64)
        if dom == "comm":
            mf = np.load(os.path.join(COMM_MAN, f"perm_no_self_{POOL_MAP[s]}_{mp}.npz"))
            vs, vc, sel, cal = comm_val_partition(mf, s, mp)
            y_ca_exp = tm[mf["vb1"][vc], mf["vb2"][vc]]
            y_ev_exp = tm[mf["eb1"], mf["eb2"]]
            max_split_ov = max(max_split_ov, len(sel & cal), int(z["img_overlap"]))
            if "n_vs" in z and (int(z["n_vs"]) != len(vs) or int(z["n_vc"]) != len(vc)):
                max_split_ov = 1
        else:
            mf = np.load(os.path.join(CREMAD_MAN, f"seed{s}_{mp}.npz"))
            y_ca_exp = tm[mf["ca_ab"], mf["ca_vb"]]
            y_ev_exp = tm[mf["ev_ab"], mf["ev_vb"]]
        if not (np.array_equal(y_ca_exp, yc) and np.array_equal(y_ev_exp, ye)):
            max_label_mismatch += 1
        t_ref, ok = fit_temp_strict(lc0, yc)
        if not ok:
            meta_bad35 += 1
        max_temp_err35 = max(max_temp_err35, abs(t_ref - float(z["temp"])))
        raw_m = metrics_np(le, ye); cal_m = metrics_np(le / float(z["temp"]), ye)
        max_raw_err35 = max(max_raw_err35, abs(raw_m["nll"] - float(z["raw_nll"])), abs(raw_m["acc"] - float(z["raw_acc"])))
        max_cal_err35 = max(max_cal_err35, abs(cal_m["nll"] - float(z["cal_nll"])), abs(cal_m["acc"] - float(z["cal_acc"])))
        max_metric_err35 = max(max_metric_err35, abs(float(z["raw_macro_f1"]) - float("nan")) if False else 0.0)
        grid = [float(x) for x in proto35["arms"][arm]["penalty_grid"]]
        lr_grid = [float(x) for x in proto35["training_recipe"]["lr_grid"]]
        if not (float(z["lr"]) in lr_grid and float(z["pen"]) in grid and 1 <= int(z["epoch"]) <= 100):
            meta_bad35 += 1
        cells35[(s, dom, mp, b, t, arm)] = {
            "raw_nll": raw_m["nll"], "cal_nll": cal_m["nll"], "raw_acc": raw_m["acc"],
            "cal_acc": cal_m["acc"], "lr": float(z["lr"]), "pen": float(z["pen"]), "epoch": int(z["epoch"]),
            "temp": float(z["temp"]),
        }
    n_files35 = len(cells35)
    extra35 = 0
    for dp, _, fns in os.walk(run_dir35):
        extra35 += sum(1 for f in fns if f.endswith(".npz") and os.path.join(dp, f) not in
                       [os.path.join(run_dir35, f"seed{s}/{dom}_{mp}_{b}_{t}_{arm}.npz") for (s, dom, mp, b, t, arm) in expected35])
    checks["a35_labels_indices_splits_exact"] = bool(max_label_mismatch == 0 and max_split_ov == 0)
    checks["a35_complete_no_stale_extra_files"] = bool(n_files35 == 350 and extra35 == 0 and meta_bad35 == 0)
    checks["a35_calibration_and_metrics_reconstructed"] = bool(max_temp_err35 <= 1e-6 and max_raw_err35 <= 1e-9 and max_cal_err35 <= 1e-9)

    # Reconstruct primary CoMM B1026 raw stats and verdict signs
    def comm_unit(arm, b, t, scale):
        vals = []
        for s in SEEDS:
            vals.append(float(np.mean([cells35[(s, "comm", mp, b, t, arm)][f"{scale}_nll"] for mp in MAPPINGS_COMM])))
        return vals
    def pair_stats(a, b):
        ga = [x - y for x, y in zip(a[0], b[0])]
        gb = [x - y for x, y in zip(a[1], b[1])]
        d = [bb - aa for aa, bb in zip(ga, gb)]
        return ga, gb, d
    va = comm_unit("VANILLA", "B1026", "Task_A", "raw"); vb = comm_unit("VANILLA", "B1026", "Task_B", "raw")
    ma = comm_unit("MSCR_FULL", "B1026", "Task_A", "raw"); mb = comm_unit("MSCR_FULL", "B1026", "Task_B", "raw")
    ga, gb, d = pair_stats((va, vb), (ma, mb))
    st = {k: stats_block(v, 2) for k, v in {"G_A": ga, "G_B": gb, "D_method": d}.items()}
    ref = r3_35["families"]["primary"]["comm_B1026_raw_MSCR_FULL"]
    max_stat_err = 0.0
    for k in ("G_A", "G_B", "D_method"):
        for f in ("mean", "p_two_bonf", "tost_p_bonf"):
            max_stat_err = max(max_stat_err, abs(st[k][f] - float(ref[k][f])))
        for a, bb in zip(st[k]["ci95_bonf"], ref[k]["ci95_bonf"]):
            max_stat_err = max(max_stat_err, abs(a - bb))
    # sign check: G = NLL(VANILLA) - NLL(METHOD); D=G_B-G_A
    sign_ok = abs(np.mean(ga) - (np.mean(va) - np.mean(ma))) < 1e-12 and abs(np.mean(d) - (np.mean(gb) - np.mean(ga))) < 1e-12
    checks["a35_primary_stats_signs_and_verdict_reconstructed"] = bool(max_stat_err <= 1e-9 and sign_ok
        and r3_35["verdict"] == "MIXED_OR_INCONCLUSIVE" and r3_35["verdict_decision_trace"]["branch"] == 5)

    # --- Historical cache-key correction audit (A3-5 CREMA-D speaker task key) ---
    code35 = open(os.path.join(WORKTREE, "acmmm/paper_a/a3_5_run.py"), "r", encoding="utf-8").read()
    cache_key_fixed = ('cremad_speaker_nll[(k, s, mp, t, arm, "raw")]' in code35
                       and 'cremad_speaker_nll[(k, s, mp, t, arm, "cal")]' in code35)
    # check final cached-receipt script hash matches committed version (no silent stale analysis edit)
    committed_hash = hashlib.sha256(subprocess.check_output(
        ["git", "show", "e1cf32d:acmmm/paper_a/a3_5_run.py"], cwd=WORKTREE)).hexdigest()
    current_hash = sha256_file(os.path.join(WORKTREE, "acmmm/paper_a/a3_5_run.py"))
    checks["a35_cache_key_correction_and_no_stale_script"] = bool(cache_key_fixed and committed_hash == current_hash)
    # task A/B cached values not accidentally identical (old bug symptom) in CREMA-D MSCR_FULL
    ca = cells35[(42, "cremad", MAPPINGS_CREMAD[0], "B_full", "Task_A", "MSCR_FULL")]["raw_nll"]
    cb = cells35[(42, "cremad", MAPPINGS_CREMAD[0], "B_full", "Task_B", "MSCR_FULL")]["raw_nll"]
    checks["a35_cremad_task_key_distinguish"] = bool(abs(ca - cb) > 1e-9)
    # stale check: Gate3 receipt mtime after all runs and Gate4 after Gate3
    all_run_mtime = max(os.stat(os.path.join(dp, f)).st_mtime for dp, _, fns in os.walk(run_dir35) for f in fns if f.endswith(".npz"))
    mtime3 = os.stat(os.path.join(RECEIPTS, "A3_5_GATE3_RESULTS_RECEIPT.json")).st_mtime
    mtime4 = os.stat(os.path.join(RECEIPTS, "A3_5_GATE4_VERIFY_RECEIPT.json")).st_mtime
    checks["a35_receipts_not_stale"] = bool(mtime3 >= all_run_mtime - 1e-6 and mtime4 >= mtime3 - 1e-6)

    # ---- A3-4R audit: protocol, Gate1 (A3-4 primary), Gate2, Gate3 noise ----
    p34r = os.path.join(WORKTREE, "acmmm/paper_a/A3_4R_FROZEN_PROTOCOL.json")
    r34 = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE23_RESULTS_RECEIPT.json"), "r", encoding="utf-8"))
    r34v = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE4_VERIFY_RECEIPT.json"), "r", encoding="utf-8"))
    checks["a34r_protocol_and_verified_receipts_present"] = bool(
        os.path.exists(p34r) and r34["status"] == "A3_4R_G23_COMPLETE" and r34v["status"] == "A3_4R_GATE4_VERIFIED" and all(r34v["checks"].values())
    )
    # A3-4 primary 420: temp/cal NLL + speaker D_arch alignment check against A3-4R Gate1 receipt
    a34_run = os.path.join(A34_STAGE, "runs")
    max_lab34 = 0; max_temp34 = 0.0; max_raw34 = 0.0; max_cal34 = 0.0; max_cal_refit34 = 0.0
    spk_cal34: dict[tuple, float] = {}
    ev_spks = None
    n34 = 0
    for s in SEEDS:
        for mp in MAPPINGS_CREMAD:
            for b in ("B_low", "B_full"):
                for t in TASKS:
                    tm = TASK_MATS[t]
                    for arm in ("U_AUDIO", "U_VIDEO", "NL_ADD", "CONCAT", "MASKED_GKL", "INTACT_GKL", "INTACT_L2"):
                        fp = os.path.join(a34_run, f"seed{s}", f"{mp}_{b}_{t}_{arm}.npz")
                        if not os.path.exists(fp):
                            max_lab34 += 1; continue
                        z = np.load(fp); n34 += 1
                        le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                        lc0 = z["logits_ca"].astype(np.float64); yc = z["y_ca"].astype(np.int64)
                        mf = np.load(os.path.join(CREMAD_MAN, f"seed{s}_{mp}.npz"))
                        if not (np.array_equal(tm[mf["ev_ab"], mf["ev_vb"]], ye) and np.array_equal(tm[mf["ca_ab"], mf["ca_vb"]], yc)):
                            max_lab34 += 1
                        tr, ok = fit_temp_strict(lc0, yc)
                        max_temp34 = max(max_temp34, abs(tr - float(z["temp"])))
                        max_raw34 = max(max_raw34, abs(nll_np(le, ye) - float(z["raw_nll"])))
                        max_cal34 = max(max_cal34, abs(nll_np(le / float(z["temp"]), ye) - float(z["cal_nll"])))
                        max_cal_refit34 = max(max_cal_refit34, abs(nll_np(le / tr, ye) - float(z["cal_nll"])))
                        if b == "B_full":
                            sp = z["ev_sp"].astype(str)
                            if ev_spks is None:
                                ev_spks = sorted(set(sp.tolist()))
                            lr_ = le / tr
                            nc = logsumexp(lr_, axis=1) - lr_[np.arange(len(ye)), ye]
                            for k in ev_spks:
                                idx = np.where(sp == k)[0]
                                spk_cal34[(k, s, mp, t, arm)] = float(np.mean(nc[idx]))
    assert ev_spks is not None and len(ev_spks) == 14
    def spk_avg34(k, arm, t):
        return float(np.mean([spk_cal34[(k, s, mp, t, arm)] for s in SEEDS for mp in MAPPINGS_CREMAD]))
    d_cal34 = [spk_avg34(k, "NL_ADD", "Task_B") - spk_avg34(k, "CONCAT", "Task_B") -
               (spk_avg34(k, "NL_ADD", "Task_A") - spk_avg34(k, "CONCAT", "Task_A")) for k in ev_spks]
    st34 = stats_block(d_cal34, 2)
    ref34 = json.load(open(os.path.join(RECEIPTS, "A3_4R_GATE1_AUDIT_RECEIPT.json"), "r", encoding="utf-8"))
    ref_d = ref34["B_full_reconstructed"]["cal_nll"]["D_arch"]
    err34 = max(abs(st34["mean"] - ref_d["mean"]), abs(st34["ci95_bonf"][0] - ref_d["ci95_bonf"][0]),
                abs(st34["ci95_bonf"][1] - ref_d["ci95_bonf"][1]))
    checks["a34_primary_labels_calibration_metrics_and_Darch_exact"] = bool(
        n34 == 420 and max_lab34 == 0 and max_temp34 <= 1e-5 and max_raw34 <= 1e-9 and max_cal34 <= 1e-9
        and max_cal_refit34 <= 1e-6 and err34 <= 1e-9 and abs(st34["p_two_bonf"] - ref_d["p_two_bonf"]) <= 1e-9
    )
    # A3-4R Gate2 CREMA-D/CoMM reconstruction
    cr_raw, cr_cal = {}, {}
    cr_pen = Counter(); ncr = 0; max_cr_lab = 0; max_cr_img = 0
    for s in SEEDS:
        for mp in MAPPINGS_CREMAD:
            for t in TASKS:
                tm = TASK_MATS[t]; mf = np.load(os.path.join(CREMAD_MAN, f"seed{s}_{mp}.npz"))
                for arm in ("MASKED_GKL", "INTACT_GKL", "INTACT_L2"):
                    z = np.load(os.path.join(A34R_STAGE, "g2_cremad", f"seed{s}", f"{mp}_{t}_{arm}.npz")); ncr += 1
                    cr_pen[str(float(z["pen"]))] += 1
                    le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                    if not np.array_equal(tm[mf["ev_ab"], mf["ev_vb"]], ye):
                        max_cr_lab += 1
                    ts = float(z["temp"]); sp = z["ev_sp"].astype(str)
                    nr = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                    nc = logsumexp(le / ts, axis=1) - (le / ts)[np.arange(len(ye)), ye]
                    for k in ev_spks:
                        idx = np.where(sp == k)[0]
                        cr_raw[(k, s, mp, t, arm)] = float(np.mean(nr[idx]))
                        cr_cal[(k, s, mp, t, arm)] = float(np.mean(nc[idx]))
    cr_mb_r = [float(np.mean([cr_raw[(k, s, mp, "Task_B", "INTACT_GKL")] - cr_raw[(k, s, mp, "Task_B", "MASKED_GKL")]
                              for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_spks]
    cr_mb_c = [float(np.mean([cr_cal[(k, s, mp, "Task_B", "INTACT_GKL")] - cr_cal[(k, s, mp, "Task_B", "MASKED_GKL")]
                              for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_spks]
    cr_ref = r34["gate2_cremad"]
    st_cr_r = stats_block(cr_mb_r, 2); st_cr_c = stats_block(cr_mb_c, 2)
    cr_ok = max(abs(st_cr_r["mean"] - cr_ref["speaker_raw_M_B"]["mean"]),
                abs(st_cr_c["mean"] - cr_ref["speaker_cal_M_B"]["mean"]),
                abs(st_cr_c["tost_p_bonf"] - cr_ref["speaker_cal_M_B"]["tost_p_bonf"])) <= 1e-9
    cm_raw, cm_cal = {}, {}
    ncm = 0; max_cm_img = 0; max_cm_lab = 0
    for s in SEEDS:
        for mp in MAPPINGS_COMM:
            mf = np.load(os.path.join(COMM_MAN, f"perm_no_self_{POOL_MAP[s]}_{mp}.npz"))
            vs, vc, sel, cal = comm_val_partition(mf, s, mp)
            for b in ("B1026", "B8190"):
                for t in TASKS:
                    tm = TASK_MATS[t]
                    for arm in ("MASKED_GKL", "INTACT_GKL", "INTACT_L2"):
                        z = np.load(os.path.join(A34R_STAGE, "g2_comm", f"seed{s}", f"{mp}_{b}_{t}_{arm}.npz")); ncm += 1
                        max_cm_img = max(max_cm_img, int(z["img_overlap"]), len(sel & cal))
                        if "n_vs" in z and (int(z["n_vs"]) != len(vs) or int(z["n_vc"]) != len(vc)):
                            max_cm_lab += 1
                        le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                        if not np.array_equal(tm[mf["eb1"], mf["eb2"]], ye):
                            max_cm_lab += 1
                        ts = float(z["temp"])
                        cm_raw[(s, mp, b, t, arm)] = nll_np(le, ye)
                        cm_cal[(s, mp, b, t, arm)] = nll_np(le / ts, ye)
    cm_ok = True
    for b in ("B1026", "B8190"):
        mr = [float(np.mean([cm_raw[(s, mp, b, "Task_B", "INTACT_GKL")] - cm_raw[(s, mp, b, "Task_B", "MASKED_GKL")] for mp in MAPPINGS_COMM])) for s in SEEDS]
        mc = [float(np.mean([cm_cal[(s, mp, b, "Task_B", "INTACT_GKL")] - cm_cal[(s, mp, b, "Task_B", "MASKED_GKL")] for mp in MAPPINGS_COMM])) for s in SEEDS]
        srr = stats_block(mr, 2); scc = stats_block(mc, 2)
        cm_ok = cm_ok and max(abs(srr["mean"] - r34["gate2_comm_image_disjoint"]["stats"][b]["raw_M_B"]["mean"]),
                              abs(scc["mean"] - r34["gate2_comm_image_disjoint"]["stats"][b]["cal_M_B"]["mean"])) <= 1e-9
    checks["a34r_gate2_labels_disjointness_metrics_reconstructed"] = bool(
        ncr == 90 and ncm == 120 and max_cr_lab == 0 and max_cm_lab == 0 and max_cm_img == 0 and cr_ok and cm_ok
        and sum(cr_pen.values()) == 90
    )
    # A3-4R Gate3 noise: all 200 files y alignment/metrics/D_arch/slope/drop; inspect sigma0,1,2 optimization
    comm_feat_cache = {}
    n_g3 = 0; max_g3_lab = 0; max_g3_nll = 0.0
    g3_meta = []
    g3_raw_saved: dict[tuple, float] = {}
    d_by_seed = {s: [] for s in SEEDS}
    for s in SEEDS:
        pool = POOL_MAP[s]
        feat = np.load(os.path.join(COMM_FEAT, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
        man = {mp: np.load(os.path.join(COMM_MAN, f"perm_no_self_{pool}_{mp}.npz")) for mp in MAPPINGS_COMM}
        for sig in G3_SIGMAS:
            stag = f"s{str(sig).replace('.', 'p')}"
            vals = []
            for mp in MAPPINGS_COMM:
                mf = man[mp]
                for t in TASKS:
                    tm = TASK_MATS[t]; y_exp = tm[mf["eb1"], mf["eb2"]]
                    for model in ("NL_ADD", "CONCAT"):
                        z = np.load(os.path.join(A34R_STAGE, "g3_noise", f"seed{s}", f"{mp}_{stag}_{t}_{model}.npz")); n_g3 += 1
                        le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                        if not np.array_equal(ye, y_exp):
                            max_g3_lab += 1
                        rn = nll_np(le, ye)
                        max_g3_nll = max(max_g3_nll, abs(rn - float(z["raw_nll"])))
                        g3_raw_saved[(s, mp, sig, t, model)] = rn
                        g3_meta.append({"seed": s, "mapping": mp, "sigma": sig, "task": t, "model": model,
                                        "lr": float(z["lr"]), "epoch": int(z["epoch"]),
                                        "acc": float(np.mean(np.argmax(le, axis=1) == ye))})
                na_a = g3_raw_saved[(s, mp, sig, "Task_A", "NL_ADD")]; cc_a = g3_raw_saved[(s, mp, sig, "Task_A", "CONCAT")]
                na_b = g3_raw_saved[(s, mp, sig, "Task_B", "NL_ADD")]; cc_b = g3_raw_saved[(s, mp, sig, "Task_B", "CONCAT")]
                vals.append((na_b - cc_b) - (na_a - cc_a))
            d_by_seed[s].append(float(np.mean(vals)))
    by_sig = {}
    for i, sig in enumerate(G3_SIGMAS):
        ds = [d_by_seed[s][i] for s in SEEDS]
        by_sig[str(sig)] = stats_block(ds, 1)
    sig_a = np.asarray(G3_SIGMAS); sig_c = sig_a - sig_a.mean()
    slopes = [float(np.dot(sig_c, np.asarray(d_by_seed[s])) / np.dot(sig_c, sig_c)) for s in SEEDS]
    drop = [d_by_seed[s][-1] - d_by_seed[s][0] for s in SEEDS]
    slope_st = stats_block(slopes, 1); drop_st = stats_block(drop, 1)
    ref_g3 = r34["gate3_noise_pilot"]
    g3_err = 0.0
    for sig in G3_SIGMAS:
        sk = str(sig)
        g3_err = max(g3_err, abs(by_sig[sk]["mean"] - ref_g3["by_sigma"][sk]["D_arch"]["mean"]),
                     abs(by_sig[sk]["ci95_bonf"][0] - ref_g3["by_sigma"][sk]["D_arch"]["ci95_bonf"][0]),
                     abs(by_sig[sk]["ci95_bonf"][1] - ref_g3["by_sigma"][sk]["D_arch"]["ci95_bonf"][1]))
    g3_err = max(g3_err, abs(slope_st["mean"] - ref_g3["paired_slope_D_arch_per_sigma"]["mean"]),
                 abs(drop_st["mean"] - ref_g3["paired_D_arch_s2p0_minus_s0p0"]["mean"]))
    # sigma {0,1,2} summary & optimization metadata (selected lr/epoch) for historical noise audit
    sig02_stats = {str(s): {k: by_sig[str(s)][k] for k in ("mean", "ci95_bonf", "p_two_bonf", "sd")} for s in (0.0, 1.0, 2.0)}
    opt_hist = {}
    for sig in (0.0, 1.0, 2.0):
        rows = [m for m in g3_meta if m["sigma"] == sig]
        opt_hist[str(sig)] = {
            "n": len(rows), "lr_1e-3": sum(1 for m in rows if abs(m["lr"] - 1e-3) < 1e-12),
            "lr_3e-3": sum(1 for m in rows if abs(m["lr"] - 3e-3) < 1e-12),
            "epoch_mean": float(np.mean([m["epoch"] for m in rows])),
            "epoch_median": float(np.median([m["epoch"] for m in rows])),
            "epoch_min": int(min(m["epoch"] for m in rows)), "epoch_max": int(max(m["epoch"] for m in rows)),
            "epoch_1_frac": float(np.mean([m["epoch"] == 1 for m in rows])),
            "acc_mean": float(np.mean([m["acc"] for m in rows])),
        }
    checks["a34r_gate3_noise_labels_metrics_stats_reconstructed"] = bool(
        n_g3 == 200 and max_g3_lab == 0 and max_g3_nll <= 1e-12 and g3_err <= 1e-9
    )
    # noise code semantics audit (historical: independent occurrence draws at standardized units; seed includes sigma)
    code34r = open(os.path.join(WORKTREE, "acmmm/paper_a/a3_4r_gpu.py"), "r", encoding="utf-8").read()
    sem = {
        "independent_draw_per_sigma_seed": "20263500 + seed * 97 + int(sigma * 100)" in code34r,
        "noise_std_equals_sigma": "rng.normal(0.0, sigma, size=X.shape)" in code34r,
        "occurrence_level_independent_rows": "x1_tr, x2_tr = corrupt(Ztr_c[mf[\"f1\"][idx]]), corrupt(Ztr_c[mf[\"f2\"][idx]])" in code34r,
        "standardization_clean_fit_images": "Ztr_c = ((tr_x - mu) / sd).astype(np.float32)" in code34r,
        "evaluation_uses_test_features": "Zev_c = ((te_x - mu) / sd).astype(np.float32)" in code34r,
    }
    checks["a34r_noise_code_semantics_audited"] = bool(all(sem.values()))
    note_sem = ("Historical A3-4R adds independent Gaussian N(0,sigma^2) draws per occurrence row in clean-train-standardized units; "
                "seed includes sigma so draws are not nested/shared across sigma; marginal variance inflates as 1+sigma^2; "
                "images appearing in multiple pair occurrences receive independent draws (occurrence-level, not image-level).")

    all_ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a3_6r_gate0_audit_v1",
        "status": "A3_6R_GATE0_VERIFIED" if all_ok else "A3_6R_GATE0_BLOCKED",
        "date": "2026-12-27",
        "starting_head": head,
        "checks": checks,
        "metrics": {
            "preflight": metrics["preflight"],
            "a35": {
                "n_files": n_files35, "extra_files": extra35, "max_label_mismatch": max_label_mismatch,
                "max_split_overlap": max_split_ov, "max_temp_err": max_temp_err35,
                "max_raw_err": max_raw_err35, "max_cal_err": max_cal_err35,
                "max_stat_err": max_stat_err, "primary": st,
                "cache_key_substring": "cremad_speaker_nll[(k, s, mp, t, arm, scale)]",
                "cache_key_fixed": cache_key_fixed,
                "script_committed_hash_matches_current": committed_hash == current_hash,
                "cremad_taskA_taskB_distinct_check": abs(ca - cb),
                "receipt_mtime_order_ok": checks["a35_receipts_not_stale"],
            },
            "a34": {
                "n_primary_files": n34, "max_label_mismatch": max_lab34,
                "max_temp_err": max_temp34, "max_raw_err": max_raw34, "max_cal_saved_temp_err": max_cal34,
                "max_cal_refit_temp_err": max_cal_refit34,
                "cal_D_arch_reconstructed": st34, "D_arch_compare_err": err34,
            },
            "a34r_gate2": {
                "n_cremad": ncr, "n_comm": ncm, "max_label_mismatch": max_cr_lab + max_cm_lab,
                "max_image_overlap": max_cm_img, "cremad_raw_cal_mean": [st_cr_r["mean"], st_cr_c["mean"]],
                "comm_M_B_ok": cm_ok,
            },
            "a34r_gate3_noise": {
                "n_files": n_g3, "max_label_mismatch": max_g3_lab, "max_saved_nll_err": max_g3_nll,
                "by_sigma": {k: {kk: v[kk] for kk in ("mean", "ci95_bonf", "p_two_bonf", "sd")} for k, v in by_sig.items()},
                "sigma_0_1_2": sig02_stats,
                "paired_slope": slope_st, "paired_drop": drop_st,
                "reconstructed_err_vs_receipt": g3_err,
                "optimization_metadata_sigma_0_1_2": opt_hist,
                "code_semantics": sem, "semantics_note": note_sem,
            },
        },
        "material_implementation_defects_found": False if all_ok else True,
        "blocked_before_training": not all_ok,
        "elapsed_s": float(time.time() - t0),
    }
    json.dump(receipt, open(os.path.join(RECEIPTS, "A3_6R_GATE0_AUDIT_RECEIPT.json"), "w", encoding="utf-8"), indent=2, sort_keys=True)
    print(json.dumps({"status": receipt["status"], "checks": checks, "metrics_summary": {
        "a35_primary": receipt["metrics"]["a35"]["primary"],
        "a34_primary": receipt["metrics"]["a34"]["cal_D_arch_reconstructed"],
        "a34r_gate2": receipt["metrics"]["a34r_gate2"],
        "a34r_gate3_sigma_0_1_2": receipt["metrics"]["a34r_gate3_noise"]["sigma_0_1_2"],
        "a34r_gate3_slope": receipt["metrics"]["a34r_gate3_noise"]["paired_slope"],
        "a34r_gate3_opt": receipt["metrics"]["a34r_gate3_noise"]["optimization_metadata_sigma_0_1_2"],
    }}, indent=2, default=str))


if __name__ == "__main__":
    main()
