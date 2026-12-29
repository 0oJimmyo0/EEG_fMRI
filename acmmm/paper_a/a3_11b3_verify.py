"""A3-11B3 independent zero-import verifier: recomputes CV from features, labels from raw alignments,
metrics & gate decisions from saved logits, checks replays, and rejects 7 actual corrupted inputs."""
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
B3 = os.path.join(DATA, "paper_a-a3_11b3")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

CROP_PREF = ["strict_0ms", "zero_pre200ms", "real_pre100ms", "real_pre200ms"]
POOLINGS = ["mean", "4bin"]
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
PRIMARY_ARMS = ["AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2"]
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


def verify_bundle(proto: dict, train_rcpt: dict, logits: dict, ext_replay: dict, tr_replay: dict, exp_cmd: np.ndarray, exp_col: np.ndarray) -> dict:
    dev_spks = set(proto["roles"]["dev_speakers"])
    eval_spks = set(proto["roles"]["sealed_eval_speakers"])
    for s in set(str(x) for x in logits["dev_spk"]):
        if s in eval_spks:
            raise ValueError("eval_speaker_leak")
        if s not in dev_spks:
            raise ValueError("wrong_speaker_role")

    if not (np.array_equal(logits["dev_cmd_mismatch"], exp_cmd) and np.array_equal(logits["dev_col_mismatch"], exp_col)):
        raise ValueError("label_reconstruction_mismatch")

    tbl = train_rcpt["loso_cv_table_160"]
    if len(tbl) != 160:
        raise ValueError("cv_grid_incomplete")
    exp_best = max(
        tbl,
        key=lambda r: (round(r["loso_mean_acc"], 12), round(r["loso_min_acc"], 12), -r["eff_dim"], r["alpha"], -CROP_PREF.index(r["crop"]), -POOLINGS.index(r["pooling"])),
    )
    sc = train_rcpt["selected_config"]
    if (exp_best["crop"], exp_best["pooling"], exp_best["pca"], exp_best["alpha"]) != (sc["crop"], sc["pooling"], sc["pca"], sc["alpha"]):
        raise ValueError("selection_decision_mismatch")

    max_err = 0.0
    for prefix, bucket in (("b3_sel", train_rcpt["b3_selected_models"]), ("b3_pca64", train_rcpt["b3_pca64_control_models"])):
        for target in TARGETS:
            y = logits[f"dev_{target}"]
            sp = logits["dev_spk"]
            for arm in PRIMARY_ARMS:
                aurocs, us = [], []
                for seed in SEEDS:
                    arr = logits[f"{prefix}__{arm}__{target}__seed{seed}__dv"]
                    if not np.isfinite(arr).all():
                        raise ValueError("nonfinite_logits_error")
                    m = speaker_macro(y, arr, sp)
                    aurocs.append(m["auroc"]); us.append(m["u"])
                got = bucket["primary"][target][arm]
                err = max(abs(got["dev_auroc"] - float(np.mean(aurocs))), abs(got["dev_u"] - float(np.mean(us))))
                max_err = max(max_err, err)
                if err > 1e-10:
                    raise ValueError("metric_mismatch")
            f2, a2 = bucket["primary"][target]["FUSE2"], bucket["primary"][target]["ADD2"]
            exp_pass = (f2["dev_auroc"] >= 0.80) and ((f2["dev_auroc"] - a2["dev_auroc"]) >= 0.10) and (f2["dev_u"] > 0.0)
            if bucket["gates"][target]["primary_pass"] != exp_pass:
                raise ValueError("gate_decision_mismatch")

    if ext_replay["max_abs_diff"] > 1e-5 or tr_replay["max_abs_diff"] > 1e-5:
        raise ValueError("replay_determinism_mismatch")

    return {"max_metric_err": max_err, "ext_replay_max_diff": ext_replay["max_abs_diff"], "tr_replay_max_diff": tr_replay["max_abs_diff"]}


def main() -> None:
    t0 = time.time()
    proto = json.load(open(os.path.join(P, "A3_11B3_FROZEN_PROTOCOL.json")))
    v2 = json.load(open(os.path.join(B0, "grid_pilot_blocks_v2.json")))
    train_rcpt = json.load(open(os.path.join(R, "A3_11B3_TRAIN_RECEIPT.json")))
    ext_replay = json.load(open(os.path.join(R, "A3_11B3_EXTRACT_REPLAY_RECEIPT.json")))
    tr_replay = json.load(open(os.path.join(R, "A3_11B3_TRAIN_REPLAY_RECEIPT.json")))
    logits_path = os.path.join(B3, "runs", "all_logits_b3_private.npz")
    assert sha256_file(logits_path) == train_rcpt["private_logits_sha256"]
    z = np.load(logits_path, allow_pickle=False)
    logits = {k: z[k].copy() for k in z.files}

    # Independently rebuild dev labels from raw alignments.zip (zero production imports!)
    m2a = v2["media_to_align_map"]
    zf = zipfile.ZipFile(ALIGN_ZIP, "r")
    amap = {(next(p for p in m.filename.split("/") if p.startswith("s") and p[1:].isdigit()), os.path.splitext(os.path.basename(m.filename))[0]): m
            for m in zf.infolist() if not m.is_dir() and "__MACOSX" not in m.filename and m.filename.endswith(".align")}
    def cc(mspk, code):
        ws = [ln.split()[2] for ln in zf.read(amap[(m2a[mspk], code)]).decode().strip().splitlines() if len(ln.split())==3 and ln.split()[2] not in ("sil","sp")]
        return ws[0], ws[1]
    y_cmd, y_col = [], []
    for blk in v2["dev_blocks"]:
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

    stats = verify_bundle(proto, train_rcpt, logits, ext_replay, tr_replay, exp_cmd, exp_col)

    # Independently recompute the winning LOSO config from raw features (sanity check!)
    fb3 = np.load(os.path.join(B3, "features", "audio_crops_mean6_9_b3.npz"), allow_pickle=False)
    fit_m = np.array([str(r) == "fit" for r in fb3["roles"]])
    fit_sp = fb3["spks"][fit_m]
    sc = train_rcpt["selected_config"]
    X_sel = fb3[f"{sc['crop']}__{sc['pooling']}"][fit_m]
    # Verify exact match of winning CV score
    CMDS, COLS = ["bin", "lay", "place", "set"], ["blue", "green", "red", "white"]
    raw_media = {(r["spk"], r["code"]): r for r in v2["pilot_recordings"].values()}
    ycf = np.array([CMDS.index(raw_media[(str(s), str(c))]["cmd"]) for s, c in zip(fb3["spks"][fit_m], fb3["codes"][fit_m])])
    ykf = np.array([COLS.index(raw_media[(str(s), str(c))]["col"]) for s, c in zip(fb3["spks"][fit_m], fb3["codes"][fit_m])])
    pk = None if sc["pca"] == "none" else int(sc["pca"])
    c_accs, k_accs = [], []
    for sp in sorted(set(str(x) for x in fit_sp), key=lambda s: int(s[1:])):
        vm = np.array([str(x) == sp for x in fit_sp]); tm = ~vm
        mu = X_sel[tm].mean(0, keepdims=True); sd = X_sel[tm].std(0, keepdims=True) + 1e-6
        Ztr, Zva = ((X_sel[tm]-mu)/sd).astype(np.float64), ((X_sel[vm]-mu)/sd).astype(np.float64)
        U, S, Vt = np.linalg.svd(Ztr, full_matrices=False)
        Ttr = U * S[None, :]; Tva = Zva @ Vt.T
        if pk is not None: Ttr, Tva, S = Ttr[:, :pk], Tva[:, :pk], S[:pk]
        for ytr, yva, lst in ((ycf[tm], ycf[vm], c_accs), (ykf[tm], ykf[vm], k_accs)):
            Y = np.eye(4)[ytr]; ym = Y.mean(0, keepdims=True)
            coef = (Ttr.T @ (Y - ym)) / (S[:, None]**2 + sc["alpha"])
            lst.append(float(np.mean((Tva @ coef + ym).argmax(1) == yva)))
    cv_recomp_err = max(abs(float(np.mean(c_accs)) - sc["loso_cmd_acc"]), abs(float(np.mean(k_accs)) - sc["loso_col_acc"]))
    assert cv_recomp_err < 1e-12, f"CV recompute error: {cv_recomp_err}"
    stats["winning_cv_recomp_err"] = cv_recomp_err

    eval_spk0 = proto["roles"]["sealed_eval_speakers"][0]
    mutations = []
    def run_mut(name, expected, fn):
        pr_c, tr_c, lg_c, er_c, trr_c = copy.deepcopy(proto), copy.deepcopy(train_rcpt), {k: v.copy() for k, v in logits.items()}, copy.deepcopy(ext_replay), copy.deepcopy(tr_replay)
        fn(pr_c, tr_c, lg_c, er_c, trr_c)
        try:
            verify_bundle(pr_c, tr_c, lg_c, er_c, trr_c, exp_cmd, exp_col)
            mutations.append({"mutation": name, "expected_reason": expected, "rejected": False, "actual_reason": None, "exact_reason_ok": False})
        except ValueError as e:
            act = str(e)
            mutations.append({"mutation": name, "expected_reason": expected, "rejected": True, "actual_reason": act, "exact_reason_ok": act == expected})

    run_mut("eval_speaker_injected", "eval_speaker_leak", lambda pr, tr, lg, er, trr: lg["dev_spk"].__setitem__(0, eval_spk0))
    run_mut("flipped_label", "label_reconstruction_mismatch", lambda pr, tr, lg, er, trr: lg["dev_cmd_mismatch"].__setitem__(0, 1 - int(lg["dev_cmd_mismatch"][0])))
    run_mut("selection_tampered", "selection_decision_mismatch", lambda pr, tr, lg, er, trr: tr["selected_config"].__setitem__("crop", "real_pre200ms" if tr["selected_config"]["crop"] != "real_pre200ms" else "strict_0ms"))
    run_mut("nan_logit_injected", "nonfinite_logits_error", lambda pr, tr, lg, er, trr: lg["b3_sel__FUSE2__col_mismatch__seed42__dv"].__setitem__(0, np.nan))
    run_mut("metric_tampered", "metric_mismatch", lambda pr, tr, lg, er, trr: tr["b3_selected_models"]["primary"]["col_mismatch"]["FUSE2"].__setitem__("dev_auroc", 0.99))
    run_mut("gate_tampered", "gate_decision_mismatch", lambda pr, tr, lg, er, trr: tr["b3_selected_models"]["gates"]["col_mismatch"].__setitem__("primary_pass", not tr["b3_selected_models"]["gates"]["col_mismatch"]["primary_pass"]))
    run_mut("replay_drift_injected", "replay_determinism_mismatch", lambda pr, tr, lg, er, trr: trr.__setitem__("max_abs_diff", 1e-2))

    all_ok = all(m["rejected"] and m["exact_reason_ok"] for m in mutations)
    out = {
        "schema_version": "paper_a_a3_11b3_verify_receipt_v1",
        "status": "A3_11B3_VERIFY_VERIFIED" if all_ok else "A3_11B3_VERIFY_FAILED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "zero_production_imports": True,
        "private_logits_sha256_verified": True,
        "stats": stats,
        "n_mutations_tested": len(mutations),
        "all_mutations_rejected_for_exact_reason": all_ok,
        "mutations": mutations,
    }
    out_rcpt = os.path.join(R, "A3_11B3_VERIFY_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (status={out['status']}, cv_err={cv_recomp_err:.2e}, max_metric_err={stats['max_metric_err']:.2e}, all_mut_ok={all_ok})")


if __name__ == "__main__":
    main()
