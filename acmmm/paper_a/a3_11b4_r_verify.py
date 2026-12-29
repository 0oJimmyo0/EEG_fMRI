"""A3-11B4-R independent zero-import verifier: raw labels, factorial metrics, gates,
OOF temperature re-solve, replay check, and 7 exact-reason corrupted-input rejections."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
import zipfile

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B4 = os.path.join(DATA, "paper_a-a3_11b4")
B4R = os.path.join(DATA, "paper_a-a3_11b4_r")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

BUDGETS = ["B60", "B120", "B240", "B480"]
TARGETS = ["cmd_mismatch", "col_mismatch"]
SEEDS = [42, 1027, 3407, 67, 666]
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


def fit_temp(y: np.ndarray, s: np.ndarray) -> float:
    y, s = y.astype(np.float64), s.astype(np.float64)
    def nll_t(lt: float) -> float:
        t = math.exp(lt); z = np.clip(s / t, -50.0, 50.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
    return float(math.exp(minimize_scalar(nll_t, bounds=(-3.0, 4.0), method="bounded").x))


def verify_bundle(proto: dict, rcpt: dict, logits: dict, rep: dict, exp_cmd: np.ndarray, exp_col: np.ndarray) -> dict:
    dev_spks = set(proto["roles"]["dev_speakers"])
    eval_spks = set(proto["roles"]["sealed_eval_speakers"])
    for s in set(str(x) for x in logits["dev_spk"]):
        if s in eval_spks:
            raise ValueError("eval_speaker_leak")
        if s not in dev_spks:
            raise ValueError("wrong_speaker_role")
    if not (np.array_equal(logits["dev_cmd_mismatch"], exp_cmd) and np.array_equal(logits["dev_col_mismatch"], exp_col)):
        raise ValueError("label_reconstruction_mismatch")

    max_err = 0.0
    for bk in BUDGETS:
        for key in ("raw_pca__row_shuffle", "raw_pca__complete_block", "post_pca_std__row_shuffle", "post_pca_std__complete_block"):
            grp = rcpt["factorial_2x2"][bk][key]
            for target in TARGETS:
                y, sp = logits[f"dev_{target}"], logits["dev_spk"]
                for arm in ("ADD2", "FUSE2"):
                    aucs, us = [], []
                    for seed in SEEDS:
                        arr = logits[f"{bk}__{key}__{arm}__{target}__seed{seed}__dv"]
                        if not np.isfinite(arr).all():
                            raise ValueError("nonfinite_logits_error")
                        m = speaker_macro(y, arr, sp)
                        aucs.append(m["auroc"]); us.append(m["u"])
                    got = grp["targets"][target][arm]
                    err = max(abs(got["dev_auroc"] - float(np.mean(aucs))), abs(got["dev_u"] - float(np.mean(us))))
                    max_err = max(max_err, err)
                    if err > 1e-10:
                        raise ValueError("metric_mismatch")
                f2, a2 = grp["targets"][target]["FUSE2"], grp["targets"][target]["ADD2"]
                exp_pass = (f2["dev_auroc"] >= 0.80) and ((f2["dev_auroc"] - a2["dev_auroc"]) >= 0.10) and (f2["dev_u"] > 0.0)
                if grp["gates"][target]["primary_pass"] != exp_pass:
                    raise ValueError("gate_decision_mismatch")

    # Re-solve scalar temperature from saved OOF logits
    max_t_err = 0.0
    for target in TARGETS:
        yf = logits[f"fit_b480_{target}"]
        for si, seed in enumerate(SEEDS):
            ts = fit_temp(yf, logits[f"oof__{target}__seed{seed}"])
            got_t = rcpt["loso_oof_calibration_secondary"][target]["temperatures_per_seed"][si]
            max_t_err = max(max_t_err, abs(ts - got_t))
            if abs(ts - got_t) > 1e-6:
                raise ValueError("temperature_mismatch")

    if rep["max_abs_diff"] > 1e-5:
        raise ValueError("replay_determinism_mismatch")

    return {"max_metric_err": max_err, "max_temp_err": max_t_err, "replay_max_abs_diff": rep["max_abs_diff"]}


def main() -> None:
    t0 = time.time()
    proto = json.load(open(os.path.join(P, "A3_11B4_R_FROZEN_PROTOCOL.json")))
    man = json.load(open(os.path.join(B4, "nested_inventories_b4_v1.json")))
    rcpt = json.load(open(os.path.join(R, "A3_11B4_R_RECEIPT.json")))
    rep = json.load(open(os.path.join(R, "A3_11B4_R_REPLAY_RECEIPT.json")))
    lp = os.path.join(B4R, "runs", "all_logits_b4r_private.npz")
    assert sha256_file(lp) == rcpt["private_logits_sha256"]
    z = np.load(lp, allow_pickle=False)
    logits = {k: z[k].copy() for k in z.files}

    # Zero-import raw dev label reconstruction
    m2a = man["media_to_align_map"]
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    amap = {(next(p for p in m.filename.split("/") if p.startswith("s") and p[1:].isdigit()), os.path.splitext(os.path.basename(m.filename))[0]): m
            for m in zf.infolist() if not m.is_dir() and "__MACOSX" not in m.filename and m.filename.endswith(".align")}
    def cc(mspk, code):
        ws = [ln.split()[2] for ln in zf.read(amap[(m2a[mspk], code)]).decode().strip().splitlines() if len(ln.split())==3 and ln.split()[2] not in ("sil","sp")]
        return ws[0], ws[1]
    yc, yk = [], []
    for blk in man["dev_blocks"]:
        s = blk["spk"]; c0, c1 = blk["cmd_pair"]; k0, k1 = blk["col_pair"]
        C = [[blk["cells"][f"{c}_{k}"][0]["code"], blk["cells"][f"{c}_{k}"][1]["code"]] for c in (c0, c1) for k in (k0, k1)]
        def add(a, v):
            ac, ak = cc(s, a); vc, vk = cc(s, v); yc.append(int(ac != vc)); yk.append(int(ak != vk))
        for ci in range(4): add(C[ci][0], C[ci][1]); add(C[ci][1], C[ci][0])
        for (i, j) in [(0, 3), (1, 2)]:
            for ri in (0, 1): add(C[i][ri], C[j][ri]); add(C[j][ri], C[i][ri])
        for (i, j) in [(0, 1), (2, 3)]:
            for ri in (0, 1): add(C[i][ri], C[j][ri]); add(C[j][ri], C[i][ri])
        for (i, j) in [(0, 2), (1, 3)]:
            for ri in (0, 1): add(C[i][ri], C[j][ri]); add(C[j][ri], C[i][ri])
    zf.close()
    exp_cmd, exp_col = np.array(yc, dtype=np.int64), np.array(yk, dtype=np.int64)

    stats = verify_bundle(proto, rcpt, logits, rep, exp_cmd, exp_col)

    eval_spk0 = proto["roles"]["sealed_eval_speakers"][0]
    mutations = []
    def run_mut(name, exp, fn):
        pc, rc, lc, rpc = copy.deepcopy(proto), copy.deepcopy(rcpt), {k: v.copy() for k, v in logits.items()}, copy.deepcopy(rep)
        fn(pc, rc, lc, rpc)
        try:
            verify_bundle(pc, rc, lc, rpc, exp_cmd, exp_col)
            mutations.append({"mutation": name, "expected_reason": exp, "rejected": False, "actual_reason": None, "exact_reason_ok": False})
        except ValueError as e:
            act = str(e)
            mutations.append({"mutation": name, "expected_reason": exp, "rejected": True, "actual_reason": act, "exact_reason_ok": act == exp})

    run_mut("eval_speaker_injected", "eval_speaker_leak", lambda p, r, l, rp: l["dev_spk"].__setitem__(0, eval_spk0))
    run_mut("flipped_label", "label_reconstruction_mismatch", lambda p, r, l, rp: l["dev_cmd_mismatch"].__setitem__(0, 1 - int(l["dev_cmd_mismatch"][0])))
    run_mut("nan_logit_injected", "nonfinite_logits_error", lambda p, r, l, rp: l["B480__raw_pca__complete_block__FUSE2__cmd_mismatch__seed42__dv"].__setitem__(0, np.nan))
    run_mut("metric_tampered", "metric_mismatch", lambda p, r, l, rp: r["factorial_2x2"]["B480"]["raw_pca__complete_block"]["targets"]["cmd_mismatch"]["FUSE2"].__setitem__("dev_auroc", 0.99))
    run_mut("gate_tampered", "gate_decision_mismatch", lambda p, r, l, rp: r["factorial_2x2"]["B480"]["raw_pca__complete_block"]["gates"]["cmd_mismatch"].__setitem__("primary_pass", True))
    run_mut("temperature_tampered", "temperature_mismatch", lambda p, r, l, rp: r["loso_oof_calibration_secondary"]["cmd_mismatch"]["temperatures_per_seed"].__setitem__(0, 1.234))
    run_mut("replay_drift_injected", "replay_determinism_mismatch", lambda p, r, l, rp: rp.__setitem__("max_abs_diff", 1e-2))

    all_ok = all(m["rejected"] and m["exact_reason_ok"] for m in mutations)
    out = {
        "schema_version": "paper_a_a3_11b4_r_verify_receipt_v1",
        "status": "A3_11B4_R_VERIFY_VERIFIED" if all_ok else "A3_11B4_R_VERIFY_FAILED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "zero_production_imports": True,
        "private_logits_sha256_verified": True,
        "stats": stats,
        "n_mutations_tested": len(mutations),
        "all_mutations_rejected_for_exact_reason": all_ok,
        "mutations": mutations,
    }
    with open(os.path.join(R, "A3_11B4_R_VERIFY_RECEIPT.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"Wrote A3_11B4_R_VERIFY_RECEIPT.json (status={out['status']}, max_metric_err={stats['max_metric_err']:.2e}, max_temp_err={stats['max_temp_err']:.2e}, all_mut_ok={all_ok})")


if __name__ == "__main__":
    main()
