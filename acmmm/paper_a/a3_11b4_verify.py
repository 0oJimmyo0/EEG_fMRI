"""A3-11B4 independent zero-import verifier: reconstructs dev labels from raw alignments.zip,
verifies nesting, metrics, primary gates, replays, and rejects 7 actual corrupted inputs."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
import zipfile

import numpy as np
from scipy.stats import rankdata

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
B4 = os.path.join(DATA, "paper_a-a3_11b4")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

BUDGETS = ["B60", "B120", "B240", "B480"]
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
NLL_EPS = 1e-12


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def speaker_macro(y: np.ndarray, s: np.ndarray, spks: np.ndarray) -> dict:
    per = {}
    for sp in sorted(set(str(x) for x in spks), key=lambda x: int(x[1:])):
        m = np.array([str(x) == sp for x in spks])
        ym, sm = y[m], s[m]
        p = 1.0 / (1.0 + np.exp(-np.clip(sm, -50.0, 50.0)))
        pc = np.clip(p, NLL_EPS, 1.0 - NLL_EPS)
        nll = float(np.mean(-(ym * np.log(pc) + (1 - ym) * np.log(1 - pc))))
        pos = ym == 1
        ranks = rankdata(sm)
        auroc = float((ranks[pos].sum() - int(pos.sum()) * (int(pos.sum()) + 1) / 2.0) / (int(pos.sum()) * int((~pos).sum())))
        per[sp] = {"auroc": auroc, "u": float(math.log(2.0) - nll)}
    return {k: float(np.mean([v[k] for v in per.values()])) for k in ("auroc", "u")}


def verify_bundle(proto: dict, man: dict, train_rcpt: dict, logits: dict, ext_rep: dict, tr_rep: dict, exp_cmd: np.ndarray, exp_col: np.ndarray) -> dict:
    dev_spks = set(proto["roles"]["dev_speakers"])
    eval_spks = set(proto["roles"]["sealed_eval_speakers"])
    for s in set(str(x) for x in logits["dev_spk"]):
        if s in eval_spks:
            raise ValueError("eval_speaker_leak")
        if s not in dev_spks:
            raise ValueError("wrong_speaker_role")

    if not (np.array_equal(logits["dev_cmd_mismatch"], exp_cmd) and np.array_equal(logits["dev_col_mismatch"], exp_col)):
        raise ValueError("label_reconstruction_mismatch")

    # Verify exact nesting B60 subset B120 subset B240 subset B480
    invs = man["inventories"]
    for a, b in (("B60", "B120"), ("B120", "B240"), ("B240", "B480")):
        if invs[b][: len(invs[a])] != invs[a]:
            raise ValueError("nesting_violation")

    max_err = 0.0
    for bk in BUDGETS:
        for group_key, prefix in (("sched_a_fixed_pca", f"sA_fix_{bk}"), ("sched_b_fixed_pca", f"sB_fix_{bk}"), ("sched_a_refit_pca", f"sA_ref_{bk}")):
            grp = train_rcpt[group_key][bk]
            for target in TARGETS:
                y = logits[f"dev_{target}"]
                sp = logits["dev_spk"]
                for arm in ("ADD2", "FUSE2"):
                    aurocs, us = [], []
                    for seed in SEEDS:
                        arr = logits[f"{prefix}__{arm}__{target}__seed{seed}__dv"]
                        if not np.isfinite(arr).all():
                            raise ValueError("nonfinite_logits_error")
                        m = speaker_macro(y, arr, sp)
                        aurocs.append(m["auroc"]); us.append(m["u"])
                    got = grp["targets"][target][arm]
                    err = max(abs(got["dev_auroc"] - float(np.mean(aurocs))), abs(got["dev_u"] - float(np.mean(us))))
                    max_err = max(max_err, err)
                    if err > 1e-10:
                        raise ValueError("metric_mismatch")
                f2, a2 = grp["targets"][target]["FUSE2"], grp["targets"][target]["ADD2"]
                exp_pass = (f2["dev_auroc"] >= 0.80) and ((f2["dev_auroc"] - a2["dev_auroc"]) >= 0.10) and (f2["dev_u"] > 0.0)
                if grp["gates"][target]["primary_pass"] != exp_pass:
                    raise ValueError("gate_decision_mismatch")

    if ext_rep["max_abs_diff_audio"] > 1e-5 or ext_rep["max_abs_diff_video"] > 1e-5 or tr_rep["max_abs_diff"] > 1e-5:
        raise ValueError("replay_determinism_mismatch")

    return {"max_metric_err": max_err, "ext_replay_audio": ext_rep["max_abs_diff_audio"], "ext_replay_video": ext_rep["max_abs_diff_video"], "tr_replay": tr_rep["max_abs_diff"]}


def main() -> None:
    t0 = time.time()
    proto = json.load(open(os.path.join(P, "A3_11B4_FROZEN_PROTOCOL.json")))
    man = json.load(open(os.path.join(B4, "nested_inventories_b4_v1.json")))
    train_rcpt = json.load(open(os.path.join(R, "A3_11B4_TRAIN_RECEIPT.json")))
    ext_rep = json.load(open(os.path.join(R, "A3_11B4_EXTRACT_REPLAY_RECEIPT.json")))
    tr_rep = json.load(open(os.path.join(R, "A3_11B4_TRAIN_REPLAY_RECEIPT.json")))
    logits_path = os.path.join(B4, "runs", "all_logits_b4_private.npz")
    assert sha256_file(logits_path) == train_rcpt["private_logits_sha256"]
    z = np.load(logits_path, allow_pickle=False)
    logits = {k: z[k].copy() for k in z.files}

    # Independently rebuild dev labels from raw alignments.zip (zero production imports!)
    m2a = man["media_to_align_map"]
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    amap = {(next(p for p in m.filename.split("/") if p.startswith("s") and p[1:].isdigit()), os.path.splitext(os.path.basename(m.filename))[0]): m
            for m in zf.infolist() if not m.is_dir() and "__MACOSX" not in m.filename and m.filename.endswith(".align")}
    def cc(mspk, code):
        ws = [ln.split()[2] for ln in zf.read(amap[(m2a[mspk], code)]).decode().strip().splitlines() if len(ln.split())==3 and ln.split()[2] not in ("sil","sp")]
        return ws[0], ws[1]
    y_cmd, y_col = [], []
    for blk in man["dev_blocks"]:
        s = blk["spk"]; c0, c1 = blk["cmd_pair"]; k0, k1 = blk["col_pair"]
        C = [[blk["cells"][f"{c}_{k}"][0]["code"], blk["cells"][f"{c}_{k}"][1]["code"]] for c in (c0, c1) for k in (k0, k1)]
        def add(a, v):
            ac, ak = cc(s, a); vc, vk = cc(s, v); y_cmd.append(int(ac != vc)); y_col.append(int(ak != vk))
        for ci in range(4): add(C[ci][0], C[ci][1]); add(C[ci][1], C[ci][0])
        for (i, j) in [(0, 3), (1, 2)]:
            for ri in (0, 1): add(C[i][ri], C[j][ri]); add(C[j][ri], C[i][ri])
        for (i, j) in [(0, 1), (2, 3)]:
            for ri in (0, 1): add(C[i][ri], C[j][ri]); add(C[j][ri], C[i][ri])
        for (i, j) in [(0, 2), (1, 3)]:
            for ri in (0, 1): add(C[i][ri], C[j][ri]); add(C[j][ri], C[i][ri])
    zf.close()
    exp_cmd, exp_col = np.array(y_cmd, dtype=np.int64), np.array(y_col, dtype=np.int64)

    stats = verify_bundle(proto, man, train_rcpt, logits, ext_rep, tr_rep, exp_cmd, exp_col)

    eval_spk0 = proto["roles"]["sealed_eval_speakers"][0]
    mutations = []
    def run_mut(name, expected, fn):
        pr_c, mn_c, tr_c, lg_c, er_c, trr_c = copy.deepcopy(proto), copy.deepcopy(man), copy.deepcopy(train_rcpt), {k: v.copy() for k, v in logits.items()}, copy.deepcopy(ext_rep), copy.deepcopy(tr_rep)
        fn(pr_c, mn_c, tr_c, lg_c, er_c, trr_c)
        try:
            verify_bundle(pr_c, mn_c, tr_c, lg_c, er_c, trr_c, exp_cmd, exp_col)
            mutations.append({"mutation": name, "expected_reason": expected, "rejected": False, "actual_reason": None, "exact_reason_ok": False})
        except ValueError as e:
            act = str(e)
            mutations.append({"mutation": name, "expected_reason": expected, "rejected": True, "actual_reason": act, "exact_reason_ok": act == expected})

    run_mut("eval_speaker_injected", "eval_speaker_leak", lambda pr, mn, tr, lg, er, trr: lg["dev_spk"].__setitem__(0, eval_spk0))
    run_mut("flipped_label", "label_reconstruction_mismatch", lambda pr, mn, tr, lg, er, trr: lg["dev_cmd_mismatch"].__setitem__(0, 1 - int(lg["dev_cmd_mismatch"][0])))
    run_mut("broken_nesting", "nesting_violation", lambda pr, mn, tr, lg, er, trr: mn["inventories"]["B120"].reverse())
    run_mut("nan_logit_injected", "nonfinite_logits_error", lambda pr, mn, tr, lg, er, trr: lg["sA_fix_B480__FUSE2__col_mismatch__seed42__dv"].__setitem__(0, np.nan))
    run_mut("metric_tampered", "metric_mismatch", lambda pr, mn, tr, lg, er, trr: tr["sched_a_fixed_pca"]["B480"]["targets"]["col_mismatch"]["FUSE2"].__setitem__("dev_auroc", 0.99))
    run_mut("gate_tampered", "gate_decision_mismatch", lambda pr, mn, tr, lg, er, trr: tr["sched_a_fixed_pca"]["B480"]["gates"]["col_mismatch"].__setitem__("primary_pass", not tr["sched_a_fixed_pca"]["B480"]["gates"]["col_mismatch"]["primary_pass"]))
    run_mut("replay_drift_injected", "replay_determinism_mismatch", lambda pr, mn, tr, lg, er, trr: trr.__setitem__("max_abs_diff", 1e-2))

    all_ok = all(m["rejected"] and m["exact_reason_ok"] for m in mutations)
    out = {
        "schema_version": "paper_a_a3_11b4_verify_receipt_v1",
        "status": "A3_11B4_VERIFY_VERIFIED" if all_ok else "A3_11B4_VERIFY_FAILED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "zero_production_imports": True,
        "private_logits_sha256_verified": True,
        "stats": stats,
        "n_mutations_tested": len(mutations),
        "all_mutations_rejected_for_exact_reason": all_ok,
        "mutations": mutations,
    }
    out_rcpt = os.path.join(R, "A3_11B4_VERIFY_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (status={out['status']}, max_metric_err={stats['max_metric_err']:.2e}, all_mut_ok={all_ok})")


if __name__ == "__main__":
    main()
