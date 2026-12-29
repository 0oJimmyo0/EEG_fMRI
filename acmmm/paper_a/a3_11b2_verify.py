"""A3-11B2 independent zero-import verification & corruption-injection suite."""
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
B2 = os.path.join(DATA, "paper_a-a3_11b2")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

NLL_EPS = 1e-12
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
PRIMARY_ARMS = ["AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2"]
LAYER_PREF = ["mean6_9", "L9", "L6", "L12", "L3"]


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
        acc = float(np.mean((p >= 0.5).astype(np.int64) == ym))
        pos = ym == 1
        ranks = rankdata(sm)
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        auroc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
        per[sp] = {"auroc": auroc, "acc": acc, "nll": nll, "u": float(math.log(2.0) - nll)}
    return {k: float(np.mean([v[k] for v in per.values()])) for k in ("auroc", "acc", "nll", "u")}


def verify_bundle(proto: dict, train_rcpt: dict, logits: dict, ext_replay: dict, tr_replay: dict) -> dict:
    dev_spks = set(proto["roles"]["dev_speakers"])
    eval_spks = set(proto["roles"]["sealed_eval_speakers"])
    for s in set(str(x) for x in logits["dev_spk"]):
        if s in eval_spks:
            raise ValueError("eval_speaker_leak")
        if s not in dev_spks:
            raise ValueError("wrong_speaker_role")

    # Verify deterministic LOSO selection from cv_table_75
    tbl = train_rcpt["loso_cv_table_75"]
    if len(tbl) != 75:
        raise ValueError("cv_grid_incomplete")
    exp_best = max(
        tbl,
        key=lambda r: (
            round(r["loso_mean_acc"], 12),
            round(r["loso_min_acc"], 12),
            -r["dim"],
            r["alpha"],
            -LAYER_PREF.index(r["layer"]),
        ),
    )
    if (exp_best["layer"], exp_best["pooling"], exp_best["alpha"]) != (
        train_rcpt["selected_audio_config"]["layer"],
        train_rcpt["selected_audio_config"]["pooling"],
        train_rcpt["selected_audio_config"]["alpha"],
    ):
        raise ValueError("selection_decision_mismatch")

    max_err = 0.0
    for prefix, bucket in (("corr_b1", train_rcpt["corrected_b1_baseline"]), ("b2_sel", train_rcpt["b2_selected_models"])):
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
                    aurocs.append(m["auroc"])
                    us.append(m["u"])
                got = bucket["primary"][target][arm]
                err = max(abs(got["dev_auroc"] - float(np.mean(aurocs))), abs(got["dev_u"] - float(np.mean(us))))
                max_err = max(max_err, err)
                if err > 1e-10:
                    raise ValueError("metric_mismatch")
            f2 = bucket["primary"][target]["FUSE2"]
            a2 = bucket["primary"][target]["ADD2"]
            exp_pass = (f2["dev_auroc"] >= 0.80) and ((f2["dev_auroc"] - a2["dev_auroc"]) >= 0.10) and (f2["dev_u"] > 0.0)
            if bucket["gates"][target]["primary_pass"] != exp_pass:
                raise ValueError("gate_decision_mismatch")

    if ext_replay["max_abs_diff"] > 1e-5 or tr_replay["max_abs_diff"] > 1e-5:
        raise ValueError("replay_determinism_mismatch")

    return {"max_metric_err": max_err, "ext_replay_max_diff": ext_replay["max_abs_diff"], "tr_replay_max_diff": tr_replay["max_abs_diff"]}


def main() -> None:
    t0 = time.time()
    proto = json.load(open(os.path.join(P, "A3_11B2_FROZEN_PROTOCOL.json")))
    train_rcpt = json.load(open(os.path.join(R, "A3_11B2_TRAIN_RECEIPT.json")))
    ext_replay = json.load(open(os.path.join(R, "A3_11B2_EXTRACT_REPLAY_RECEIPT.json")))
    tr_replay = json.load(open(os.path.join(R, "A3_11B2_TRAIN_REPLAY_RECEIPT.json")))
    logits_path = os.path.join(B2, "runs", "all_logits_b2_private.npz")
    assert sha256_file(logits_path) == train_rcpt["private_logits_sha256"]
    z = np.load(logits_path, allow_pickle=False)
    logits = {k: z[k].copy() for k in z.files}

    stats = verify_bundle(proto, train_rcpt, logits, ext_replay, tr_replay)

    eval_spk0 = proto["roles"]["sealed_eval_speakers"][0]
    mutations = []

    def run_mut(name: str, expected: str, fn):
        pr_c, tr_c, lg_c, er_c, trr_c = (
            copy.deepcopy(proto),
            copy.deepcopy(train_rcpt),
            {k: v.copy() for k, v in logits.items()},
            copy.deepcopy(ext_replay),
            copy.deepcopy(tr_replay),
        )
        fn(pr_c, tr_c, lg_c, er_c, trr_c)
        try:
            verify_bundle(pr_c, tr_c, lg_c, er_c, trr_c)
            mutations.append({"mutation": name, "expected_reason": expected, "rejected": False, "actual_reason": None, "exact_reason_ok": False})
        except ValueError as e:
            act = str(e)
            mutations.append({"mutation": name, "expected_reason": expected, "rejected": True, "actual_reason": act, "exact_reason_ok": act == expected})

    run_mut("eval_speaker_injected", "eval_speaker_leak", lambda pr, tr, lg, er, trr: lg["dev_spk"].__setitem__(0, eval_spk0))
    run_mut("selection_tampered", "selection_decision_mismatch", lambda pr, tr, lg, er, trr: tr["selected_audio_config"].__setitem__("layer", "L3" if tr["selected_audio_config"]["layer"] != "L3" else "L12"))
    run_mut("nan_logit_injected", "nonfinite_logits_error", lambda pr, tr, lg, er, trr: lg["b2_sel__FUSE2__col_mismatch__seed42__dv"].__setitem__(0, np.nan))
    run_mut("metric_tampered", "metric_mismatch", lambda pr, tr, lg, er, trr: tr["b2_selected_models"]["primary"]["col_mismatch"]["FUSE2"].__setitem__("dev_auroc", 0.99))
    run_mut("gate_tampered", "gate_decision_mismatch", lambda pr, tr, lg, er, trr: tr["b2_selected_models"]["gates"]["col_mismatch"].__setitem__("primary_pass", not tr["b2_selected_models"]["gates"]["col_mismatch"]["primary_pass"]))
    run_mut("replay_drift_injected", "replay_determinism_mismatch", lambda pr, tr, lg, er, trr: trr.__setitem__("max_abs_diff", 1e-2))
    run_mut("cv_grid_truncated", "cv_grid_incomplete", lambda pr, tr, lg, er, trr: tr["loso_cv_table_75"].pop())

    all_ok = all(m["rejected"] and m["exact_reason_ok"] for m in mutations)
    out = {
        "schema_version": "paper_a_a3_11b2_verify_receipt_v1",
        "status": "A3_11B2_VERIFY_VERIFIED" if all_ok else "A3_11B2_VERIFY_FAILED",
        "date": "2026-12-29",
        "elapsed_s": round(time.time() - t0, 2),
        "zero_production_imports": True,
        "private_logits_sha256_verified": True,
        "stats": stats,
        "n_mutations_tested": len(mutations),
        "all_mutations_rejected_for_exact_reason": all_ok,
        "mutations": mutations,
    }
    out_rcpt = os.path.join(R, "A3_11B2_VERIFY_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (status={out['status']}, max_metric_err={stats['max_metric_err']:.2e}, all_mut_ok={all_ok})")


if __name__ == "__main__":
    main()
