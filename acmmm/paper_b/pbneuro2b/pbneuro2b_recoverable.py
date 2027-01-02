#!/usr/bin/env python3
"""PB-NEURO-2B Part 1: Recoverable error analysis on existing 1A/1B predictions."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro2b_common as C  # noqa: E402
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402

PAIRS = (
    ("MLP", "GRU"),
    ("MLP", "TCN"),
    ("legacy", "GRU"),
    ("legacy", "TCN"),
)


def _bucket_stats(c_ok, h_ok, mask):
    n = int(np.sum(mask))
    if n == 0:
        return {"n_epochs": 0, "both_correct": 0, "c_only_correct": 0, "h_only_correct": 0,
                "both_wrong": 0, "disagree": 0, "h_acc": None, "c_acc": None, "oracle_acc": None,
                "recoverable_frac_of_h_errors": None}
    bc = int(np.sum(c_ok & h_ok & mask))
    co = int(np.sum(c_ok & (~h_ok) & mask))
    ho = int(np.sum((~c_ok) & h_ok & mask))
    bw = int(np.sum((~c_ok) & (~h_ok) & mask))
    h_err = co + bw
    return {
        "n_epochs": n,
        "both_correct": bc,
        "c_only_correct": co,
        "h_only_correct": ho,
        "both_wrong": bw,
        "h_acc": float((bc + ho) / n),
        "c_acc": float((bc + co) / n),
        "oracle_acc": float((bc + ho + co) / n),
        "recoverable_frac_of_h_errors": float(co / h_err) if h_err > 0 else None,
    }


def analyze_pair_split(c_arm: str, h_arm: str, split: str, ids, offsets, labels, onsets):
    run_keys = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]
    trans_mask, stable_mask, valid_prev = C.epoch_stability_masks(labels, onsets, offsets)
    N = int(labels.shape[0])
    prev_y = np.full(N, -1, dtype=np.int64)
    prev_y[1:] = labels[:-1]
    boot_idx = A.make_bootstrap_indices(n=len(offsets) - 1, reps=C.BOOTSTRAP_REPS, seed=C.BOOTSTRAP_SEED)

    h_f1 = {}
    c_f1 = {}
    ora_f1 = {}
    ora_acc = {}
    h_acc = {}
    c_acc = {}

    overall_list = []
    disagree_tot = 0
    by_stability = {"stable": [], "transition": [], "other_boundary": []}
    other_bnd_mask = (~stable_mask) & (~trans_mask)
    by_stage = {st: [] for st in C.STAGE_CODES}
    pair_keys = [f"{a}->{b}" for a in C.STAGE_CODES for b in C.STAGE_CODES]
    by_tp = {pk: {"n_epochs": 0, "both_correct": 0, "c_only_correct": 0, "h_only_correct": 0,
                  "both_wrong": 0, "disagree": 0, "h_incorrect_persistence": 0,
                  "recoverable_incorrect_persistence": 0, "other_recoverable_error": 0,
                  "unrecoverable_incorrect_persistence": 0, "other_unrecoverable_error": 0}
             for pk in pair_keys}
    persist_summary = []

    for ck, ps in run_keys:
        pC = B.load_probs_for_arm(c_arm, ck, ps, split)
        pH = B.load_probs_for_arm(h_arm, ck, ps, split)
        predC = np.argmax(pC, axis=1).astype(np.int64)
        predH = np.argmax(pH, axis=1).astype(np.int64)
        c_ok = (predC == labels)
        h_ok = (predH == labels)
        # Oracle hard-switch: retain H on ties (switch only when C is right and H is wrong)
        pred_ora = np.where(c_ok & (~h_ok), predC, predH)
        dis = (predC != predH)
        disagree_tot += int(np.sum(dis))

        ov = _bucket_stats(c_ok, h_ok, np.ones(N, dtype=bool))
        ov["disagree"] = int(np.sum(dis))
        overall_list.append(ov)

        for name, m in (("stable", stable_mask), ("transition", trans_mask), ("other_boundary", other_bnd_mask)):
            d = _bucket_stats(c_ok, h_ok, m)
            d["disagree"] = int(np.sum(dis & m))
            by_stability[name].append(d)

        for ci, st in enumerate(C.STAGE_CODES):
            m = (labels == ci)
            d = _bucket_stats(c_ok, h_ok, m)
            d["disagree"] = int(np.sum(dis & m))
            by_stage[st].append(d)

        # Persistence vs other errors on valid stage-change epochs
        t_idx = trans_mask & valid_prev
        h_ip = t_idx & (predH == prev_y)
        rec_ip = h_ip & c_ok
        other_rec = t_idx & (~h_ok) & (~h_ip) & c_ok
        unrec_ip = h_ip & (~c_ok)
        other_unrec = t_idx & (~h_ok) & (~h_ip) & (~c_ok)
        persist_summary.append({
            "transition_epochs": int(np.sum(t_idx)),
            "h_errors": int(np.sum(t_idx & (~h_ok))),
            "h_incorrect_persistence": int(np.sum(h_ip)),
            "recoverable_incorrect_persistence": int(np.sum(rec_ip)),
            "other_recoverable_error": int(np.sum(other_rec)),
            "unrecoverable_incorrect_persistence": int(np.sum(unrec_ip)),
            "other_unrecoverable_error": int(np.sum(other_unrec)),
        })

        # Transition pairs (all valid consecutive 30s edges)
        ve = np.flatnonzero(valid_prev)
        for t in ve:
            a = int(prev_y[t])
            b = int(labels[t])
            pk = f"{C.STAGE_CODES[a]}->{C.STAGE_CODES[b]}"
            d = by_tp[pk]
            d["n_epochs"] += 1
            co_t = bool(c_ok[t])
            ho_t = bool(h_ok[t])
            if co_t and ho_t:
                d["both_correct"] += 1
            elif co_t and not ho_t:
                d["c_only_correct"] += 1
            elif not co_t and ho_t:
                d["h_only_correct"] += 1
            else:
                d["both_wrong"] += 1
            if bool(dis[t]):
                d["disagree"] += 1
            if a != b:
                is_ip = (int(predH[t]) == a)
                if is_ip:
                    d["h_incorrect_persistence"] += 1
                    if co_t:
                        d["recoverable_incorrect_persistence"] += 1
                    else:
                        d["unrecoverable_incorrect_persistence"] += 1
                elif not ho_t:
                    if co_t:
                        d["other_recoverable_error"] += 1
                    else:
                        d["other_unrecoverable_error"] += 1

        # Participant-level F1 / acc
        mh, _ = B.per_participant_hard_metrics(predH, pH, labels, offsets, onsets)
        mc, _ = B.per_participant_hard_metrics(predC, pC, labels, offsets, onsets)
        mo, _ = B.per_participant_hard_metrics(pred_ora, pH, labels, offsets, onsets)
        h_f1[(ck, ps)] = mh["primary_subject_macro_f1"]
        c_f1[(ck, ps)] = mc["primary_subject_macro_f1"]
        ora_f1[(ck, ps)] = mo["primary_subject_macro_f1"]
        h_acc[(ck, ps)] = mh["accuracy"]
        c_acc[(ck, ps)] = mc["accuracy"]
        ora_acc[(ck, ps)] = mo["accuracy"]

    def mean_dicts(lst):
        out = {}
        for k in lst[0].keys():
            vals = [x[k] for x in lst if x[k] is not None]
            out[k] = float(np.mean(vals)) if vals else None
        return out

    n_runs = len(run_keys)
    tp_out = {}
    for pk, d in by_tp.items():
        n_m = d["n_epochs"] / n_runs
        tp_out[pk] = {k: float(v / n_runs) for k, v in d.items()}
        tp_out[pk]["oracle_gain_rate"] = float(d["c_only_correct"] / d["n_epochs"]) if d["n_epochs"] > 0 else None
        tp_out[pk]["h_err_count_mean"] = float((d["c_only_correct"] + d["both_wrong"]) / n_runs)
        tp_out[pk]["is_stage_change"] = (pk.split("->")[0] != pk.split("->")[1])
        tp_out[pk]["mean_n_epochs"] = n_m

    ps_agg = mean_dicts(persist_summary)
    h_err_t = ps_agg["h_errors"]
    ps_agg["recoverable_ip_frac_of_h_errors"] = (
        float(ps_agg["recoverable_incorrect_persistence"] / h_err_t) if h_err_t > 0 else None
    )
    ps_agg["other_recoverable_frac_of_h_errors"] = (
        float(ps_agg["other_recoverable_error"] / h_err_t) if h_err_t > 0 else None
    )
    ps_agg["unrecoverable_ip_frac_of_h_errors"] = (
        float(ps_agg["unrecoverable_incorrect_persistence"] / h_err_t) if h_err_t > 0 else None
    )

    return {
        "pair": f"{c_arm}_vs_{h_arm}",
        "C_arm": c_arm,
        "H_arm": h_arm,
        "split": split,
        "n_runs": n_runs,
        "n_participants": len(ids),
        "n_epochs": N,
        "participant_metrics": {
            "H_primary_f1": B.summarize_values(run_keys, h_f1, boot_idx),
            "C_primary_f1": B.summarize_values(run_keys, c_f1, boot_idx),
            "oracle_primary_f1": B.summarize_values(run_keys, ora_f1, boot_idx),
            "oracle_minus_H_f1": B.summarize_contrast(run_keys, ora_f1, h_f1, boot_idx),
            "H_accuracy": B.summarize_values(run_keys, h_acc, boot_idx),
            "C_accuracy": B.summarize_values(run_keys, c_acc, boot_idx),
            "oracle_accuracy": B.summarize_values(run_keys, ora_acc, boot_idx),
            "oracle_minus_H_accuracy": B.summarize_contrast(run_keys, ora_acc, h_acc, boot_idx),
        },
        "overall_mean_per_run": mean_dicts(overall_list),
        "by_stability_mean_per_run": {k: mean_dicts(v) for k, v in by_stability.items()},
        "by_stage_mean_per_run": {k: mean_dicts(v) for k, v in by_stage.items()},
        "transition_persistence_breakdown_mean_per_run": ps_agg,
        "by_transition_pair_mean_per_run": tp_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO2B_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    t0 = time.time()
    C.verify_protocol_2b(Path(args.protocol))
    ids = A.split_subject_ids()
    res = {
        "schema": "pbneuro2b-recoverable-analysis-v1",
        "generated_utc": C.utcnow(),
        "pairs": [f"{c}_vs_{h}" for c, h in PAIRS],
        "oracle_tie_rule": "retain H on ties (switch to C only when C correct and H wrong)",
        "splits": {},
    }
    stage_rows = []
    tp_rows = []
    stab_rows = []
    for split in ("validation", "dev_test"):
        offsets = A.load_offsets_and_counts(split, ids[split])[2]
        labels = A.load_concat_labels(split, ids[split]).astype(np.int64)
        onsets = A.load_onsets_concat(split, ids[split])
        res["splits"][split] = {}
        for c_arm, h_arm in PAIRS:
            d = analyze_pair_split(c_arm, h_arm, split, ids[split], offsets, labels, onsets)
            pkey = f"{c_arm}_vs_{h_arm}"
            res["splits"][split][pkey] = d
            for st, sv in d["by_stage_mean_per_run"].items():
                stage_rows.append({"split": split, "pair": pkey, "stage": st, **sv})
            for sn, sv in d["by_stability_mean_per_run"].items():
                stab_rows.append({"split": split, "pair": pkey, "stability": sn, **sv})
            for pk, tv in d["by_transition_pair_mean_per_run"].items():
                tp_rows.append({"split": split, "pair": pkey, "transition_pair": pk, **tv})
            pm = d["participant_metrics"]
            print(
                f"[recoverable {split} {pkey}] H_f1={pm['H_primary_f1']['point']:.4f} "
                f"C_f1={pm['C_primary_f1']['point']:.4f} ora_f1={pm['oracle_primary_f1']['point']:.4f} "
                f"delta={pm['oracle_minus_H_f1']['delta']:+.4f}",
                flush=True,
            )

    C.PUBLIC_OUT.mkdir(parents=True, exist_ok=True)
    (C.PUBLIC_OUT / "PB_NEURO2B_RECOVERABLE_RESULTS.json").write_text(json.dumps(res, indent=2))
    for fname, rows in (
        ("PB_NEURO2B_RECOVERABLE_STAGE_TABLE.csv", stage_rows),
        ("PB_NEURO2B_RECOVERABLE_STABILITY_TABLE.csv", stab_rows),
        ("PB_NEURO2B_RECOVERABLE_TRANSITION_TABLE.csv", tp_rows),
    ):
        with open(C.PUBLIC_OUT / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    (C.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "receipts" / "recoverable_receipt.json").write_text(json.dumps({
        "schema": "pbneuro2b-recoverable-receipt-v1",
        "protocol_sha256": C.sha256_file(Path(args.protocol)),
        "elapsed_s": float(time.time() - t0),
    }, indent=2))
    print(json.dumps({"status": "RECOVERABLE_COMPLETE", "elapsed_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()
