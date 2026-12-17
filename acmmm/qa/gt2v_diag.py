"""GT-2-V: Development-only transfer observability diagnostic (Task C) & corrected comparison (Task D)."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from acmmm.qa.gt1_benchmark import require_official_kd
from acmmm.qa.gt1_reference import summarize_paired_differences
from acmmm.qa.gt2_mosi_data import (
    GT2_SEEDS,
    MOSI_RAW_PATH,
    MOSISplit,
    _extract_valid_instances,
    _std_fit_apply,
    aggregate_segment_probs,
    segment_metrics,
)
from acmmm.qa.gt2_runner import build_gt2_teacher_targets, build_mosi_teacher_bank, create_mosi_label_budget
from acmmm.qa.gt2v_repair import (
    FROZEN_WEIGHT_DECAY,
    _predict_probs,
    train_student_ce_repaired,
    train_student_hard_repaired,
    train_student_soft_kd_repaired,
)


def load_mosi_internal_dev_splits(path: Path = MOSI_RAW_PATH) -> dict[str, MOSISplit]:
    """Split official mosi_raw['train'] ONLY into 4 video-disjoint sets (valid & test untouched)."""
    with open(path, "rb") as f:
        raw = pickle.load(f)
    train_raw = raw["train"]
    train_vids = sorted({str(x).split("[")[0] for x in train_raw["id"]})

    t_vids = {v for i, v in enumerate(train_vids) if (i % 10) in (0, 1, 2, 3, 4)}
    s_vids = {v for i, v in enumerate(train_vids) if (i % 10) in (5, 6, 7)}
    d_all = [v for i, v in enumerate(train_vids) if (i % 10) in (8, 9)]
    sel_vids = {v for j, v in enumerate(d_all) if j % 2 == 0}
    diag_vids = {v for j, v in enumerate(d_all) if j % 2 == 1}

    assert len(t_vids & s_vids) == 0 and len(t_vids & sel_vids) == 0 and len(t_vids & diag_vids) == 0
    assert len(s_vids & sel_vids) == 0 and len(s_vids & diag_vids) == 0 and len(sel_vids & diag_vids) == 0

    sp_t = _extract_valid_instances(train_raw, t_vids, "teacher_train", seg_offset=0)
    off1 = int(sp_t.seg_id.max()) + 1
    sp_s = _extract_valid_instances(train_raw, s_vids, "student_train", seg_offset=off1)
    off2 = int(sp_s.seg_id.max()) + 1
    sp_sel = _extract_valid_instances(train_raw, sel_vids, "dev_sel", seg_offset=off2)
    off3 = int(sp_sel.seg_id.max()) + 1
    sp_diag = _extract_valid_instances(train_raw, diag_vids, "dev_diag", seg_offset=off3)
    return {"teacher_train": sp_t, "student_train": sp_s, "dev_sel": sp_sel, "dev_diag": sp_diag}


def _per_class_err(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "err_cls0": float(np.mean(y_pred[y_true == 0] != 0)),
        "err_cls1": float(np.mean(y_pred[y_true == 1] != 1)),
    }


def run_task_c_observability(splits: dict[str, MOSISplit]) -> dict[str, Any]:
    """Development-only transfer observability diagnostic on dev_diag and unlabeled student_train."""
    t_sp, s_sp, sel_sp, diag_sp = (
        splits["teacher_train"], splits["student_train"], splits["dev_sel"], splits["dev_diag"]
    )
    xt_tr, xt_s, xt_sel, xt_diag = _std_fit_apply(t_sp.x_text, s_sp.x_text, sel_sp.x_text, diag_sp.x_text)
    xa_s, xa_sel, xa_diag = _std_fit_apply(s_sp.x_audio, sel_sp.x_audio, diag_sp.x_audio)

    # Teacher readouts: inst_lr, seg_lr, inst_mlp, seg_mlp
    t_inst_lr = LogisticRegression(C=0.1, max_iter=1000).fit(xt_tr, t_sp.y_inst)
    _, seg_xt_tr = aggregate_segment_probs(xt_tr, t_sp.seg_id)
    _, seg_xt_diag = aggregate_segment_probs(xt_diag, diag_sp.seg_id)
    t_seg_lr = LogisticRegression(C=0.1, max_iter=1000).fit(seg_xt_tr, t_sp.seg_y)

    t_inst_mlp, _ = train_student_ce_repaired(
        xt_tr, t_sp.y_inst, np.ones(len(t_sp.y_inst), dtype=bool),
        xt_sel, sel_sp.seg_id, sel_sp.seg_y, seed=0, weight_decay=FROZEN_WEIGHT_DECAY,
    )
    _, seg_xt_sel = aggregate_segment_probs(xt_sel, sel_sp.seg_id)
    t_seg_mlp, _ = train_student_ce_repaired(
        seg_xt_tr, t_sp.seg_y, np.ones(len(t_sp.seg_y), dtype=bool),
        seg_xt_sel, np.arange(len(sel_sp.seg_y)), sel_sp.seg_y, seed=0, weight_decay=FROZEN_WEIGHT_DECAY,
    )

    def _eval_inst_and_seg(probs_i: np.ndarray, sp: MOSISplit) -> dict[str, Any]:
        pi_pred = probs_i.argmax(axis=1)
        _, seg_p = aggregate_segment_probs(probs_i, sp.seg_id)
        sp_pred = seg_p.argmax(axis=1)
        return {
            "inst_acc": float(accuracy_score(sp.y_inst, pi_pred)),
            "inst_bacc": float(balanced_accuracy_score(sp.y_inst, pi_pred)),
            "seg_acc": float(accuracy_score(sp.seg_y, sp_pred)),
            "seg_bacc": float(balanced_accuracy_score(sp.seg_y, sp_pred)),
            "seg_err": _per_class_err(sp.seg_y, sp_pred),
        }

    t_diag_probs = {
        "inst_lr": t_inst_lr.predict_proba(xt_diag),
        "inst_mlp": _predict_probs(t_inst_mlp, xt_diag),
    }
    t_seg_lr_p = t_seg_lr.predict_proba(seg_xt_diag)
    t_seg_mlp_p = _predict_probs(t_seg_mlp, seg_xt_diag)

    teacher_obs = {
        "inst_lr": _eval_inst_and_seg(t_diag_probs["inst_lr"], diag_sp),
        "inst_mlp": _eval_inst_and_seg(t_diag_probs["inst_mlp"], diag_sp),
        "seg_lr": {
            "seg_acc": float(accuracy_score(diag_sp.seg_y, t_seg_lr_p.argmax(axis=1))),
            "seg_bacc": float(balanced_accuracy_score(diag_sp.seg_y, t_seg_lr_p.argmax(axis=1))),
            "seg_err": _per_class_err(diag_sp.seg_y, t_seg_lr_p.argmax(axis=1)),
        },
        "seg_mlp": {
            "seg_acc": float(accuracy_score(diag_sp.seg_y, t_seg_mlp_p.argmax(axis=1))),
            "seg_bacc": float(balanced_accuracy_score(diag_sp.seg_y, t_seg_mlp_p.argmax(axis=1))),
            "seg_err": _per_class_err(diag_sp.seg_y, t_seg_mlp_p.argmax(axis=1)),
        },
    }

    # Student 100% full-train readouts on dev_diag
    s_inst_lr = LogisticRegression(C=0.1, max_iter=1000).fit(xa_s, s_sp.y_inst)
    _, seg_xa_s = aggregate_segment_probs(xa_s, s_sp.seg_id)
    _, seg_xa_sel = aggregate_segment_probs(xa_sel, sel_sp.seg_id)
    _, seg_xa_diag = aggregate_segment_probs(xa_diag, diag_sp.seg_id)
    s_seg_lr = LogisticRegression(C=0.1, max_iter=1000).fit(seg_xa_s, s_sp.seg_y)
    s_inst_mlp, _ = train_student_ce_repaired(
        xa_s, s_sp.y_inst, np.ones(len(s_sp.y_inst), dtype=bool),
        xa_sel, sel_sp.seg_id, sel_sp.seg_y, seed=0, weight_decay=FROZEN_WEIGHT_DECAY,
    )
    s_seg_mlp, _ = train_student_ce_repaired(
        seg_xa_s, s_sp.seg_y, np.ones(len(s_sp.seg_y), dtype=bool),
        seg_xa_sel, np.arange(len(sel_sp.seg_y)), sel_sp.seg_y, seed=0, weight_decay=FROZEN_WEIGHT_DECAY,
    )
    s_seg_lr_p = s_seg_lr.predict_proba(seg_xa_diag)
    s_seg_mlp_p = _predict_probs(s_seg_mlp, seg_xa_diag)
    student_full_obs = {
        "inst_lr": _eval_inst_and_seg(s_inst_lr.predict_proba(xa_diag), diag_sp),
        "inst_mlp": _eval_inst_and_seg(_predict_probs(s_inst_mlp, xa_diag), diag_sp),
        "seg_lr": {
            "seg_acc": float(accuracy_score(diag_sp.seg_y, s_seg_lr_p.argmax(axis=1))),
            "seg_bacc": float(balanced_accuracy_score(diag_sp.seg_y, s_seg_lr_p.argmax(axis=1))),
            "seg_err": _per_class_err(diag_sp.seg_y, s_seg_lr_p.argmax(axis=1)),
        },
        "seg_mlp": {
            "seg_acc": float(accuracy_score(diag_sp.seg_y, s_seg_mlp_p.argmax(axis=1))),
            "seg_bacc": float(balanced_accuracy_score(diag_sp.seg_y, s_seg_mlp_p.argmax(axis=1))),
            "seg_err": _per_class_err(diag_sp.seg_y, s_seg_mlp_p.argmax(axis=1)),
        },
    }

    # Teacher-student agreement on dev_diag (MLP segment predictions)
    _, t_seg_p_from_inst = aggregate_segment_probs(t_diag_probs["inst_mlp"], diag_sp.seg_id)
    _, s_seg_p_from_inst = aggregate_segment_probs(_predict_probs(s_inst_mlp, xa_diag), diag_sp.seg_id)
    t_pred_d = t_seg_p_from_inst.argmax(axis=1)
    s_pred_d = s_seg_p_from_inst.argmax(axis=1)
    ts_agreement_dev_diag = float(np.mean(t_pred_d == s_pred_d))

    # Post-training diagnostic on 80% unlabeled student_train pool across 5 seeds
    t_unlab_probs = _predict_probs(t_inst_mlp, xt_s)
    empty_conf_counts = {"tau_0.55": 0, "tau_0.65": 0}
    pseudo_diag = []
    for seed in GT2_SEEDS:
        b = create_mosi_label_budget(s_sp, frac=0.20, seed=seed)
        u_mask = ~b.inst_labeled_mask
        u_probs = t_unlab_probs[u_mask]
        u_y = s_sp.y_inst[u_mask]
        u_pred = u_probs.argmax(axis=1)
        u_conf = u_probs.max(axis=1)
        corr = u_pred == u_y
        # Segment-level teacher pseudo accuracy on unlabeled segments
        u_seg_mask = ~b.seg_labeled_mask
        _, seg_tp = aggregate_segment_probs(t_unlab_probs, s_sp.seg_id)
        seg_pred = seg_tp[u_seg_mask].argmax(axis=1)
        seg_y_u = s_sp.seg_y[u_seg_mask]
        pseudo_diag.append({
            "inst_acc": float(np.mean(corr)),
            "inst_bacc": float(balanced_accuracy_score(u_y, u_pred)),
            "seg_acc": float(np.mean(seg_pred == seg_y_u)),
            "seg_bacc": float(balanced_accuracy_score(seg_y_u, seg_pred)),
            "conf_correct": float(u_conf[corr].mean()),
            "conf_wrong": float(u_conf[~corr].mean()),
            "acc_conf_ge_065": float(np.mean(corr[u_conf >= 0.65])) if np.any(u_conf >= 0.65) else None,
            "acc_conf_ge_080": float(np.mean(corr[u_conf >= 0.80])) if np.any(u_conf >= 0.80) else None,
        })
        # Check student labeled_only empty confidence frequency on unlabeled pool
        m_stu, _ = train_student_ce_repaired(
            xa_s, b.y_inst_visible, b.inst_labeled_mask, xa_sel, sel_sp.seg_id, sel_sp.seg_y,
            seed=300 + seed, weight_decay=1e-2,
        )
        stu_c = _predict_probs(m_stu, xa_s)[u_mask].max(axis=1)
        if not np.any(stu_c >= 0.55):
            empty_conf_counts["tau_0.55"] += 1
        if not np.any(stu_c >= 0.65):
            empty_conf_counts["tau_0.65"] += 1

    return {
        "splits": {k: {"n_inst": len(v.y_inst), "n_seg": len(v.seg_y), "n_vid": len(np.unique(v.seg_video_id))} for k, v in splits.items()},
        "teacher_dev_diag": teacher_obs,
        "student_full_dev_diag": student_full_obs,
        "ts_agreement_dev_diag": ts_agreement_dev_diag,
        "unlabeled_teacher_pseudo_mean": {
            k: float(np.mean([x[k] for x in pseudo_diag if x[k] is not None]))
            for k in pseudo_diag[0]
        },
        "empty_conf_counts_wd1e2_5seeds": empty_conf_counts,
    }


def run_task_d_corrected_comparison(splits: dict[str, MOSISplit]) -> dict[str, Any]:
    """Minimal corrected transfer comparison on internal dev_diag split (20% budget, 5 seeds)."""
    t_sp, s_sp, sel_sp, diag_sp = (
        splits["teacher_train"], splits["student_train"], splits["dev_sel"], splits["dev_diag"]
    )
    official_kd_fn = require_official_kd()
    xt_tr, xt_s, xt_sel, _ = _std_fit_apply(t_sp.x_text, s_sp.x_text, sel_sp.x_text, diag_sp.x_text)
    t_mean = t_sp.x_text.mean(axis=0, keepdims=True)
    t_std = np.maximum(t_sp.x_text.std(axis=0, keepdims=True), 1e-6)
    teacher_model, _ = train_student_ce_repaired(
        xt_tr, t_sp.y_inst, np.ones(len(t_sp.y_inst), dtype=bool),
        xt_sel, sel_sp.seg_id, sel_sp.seg_y, seed=0, weight_decay=FROZEN_WEIGHT_DECAY,
    )

    xa_s, xa_sel, xa_diag = _std_fit_apply(s_sp.x_audio, sel_sp.x_audio, diag_sp.x_audio)
    _, seg_xa_s = aggregate_segment_probs(xa_s, s_sp.seg_id)
    _, seg_xa_sel = aggregate_segment_probs(xa_sel, sel_sp.seg_id)
    _, seg_xa_diag = aggregate_segment_probs(xa_diag, diag_sp.seg_id)

    results: dict[str, Any] = {}
    for corr in (0.0, 0.50):
        c_key = f"{corr:.2f}"
        per_seed = []
        for seed in GT2_SEEDS:
            budget = create_mosi_label_budget(s_sp, frac=0.20, seed=seed)
            bank = build_mosi_teacher_bank(s_sp, condition="cross_segment_mismatch", corruption_rate=corr, seed=seed)
            targets = build_gt2_teacher_targets(teacher_model, t_mean, t_std, bank, seed)
            unlab_mask = ~budget.inst_labeled_mask

            row: dict[str, dict[str, float]] = {}

            def _eval_mod(name: str, mod: Any, sel_bacc: float, seg_pooled: bool = False) -> None:
                if seg_pooled:
                    sp_p = _predict_probs(mod, seg_xa_diag)
                    bacc = float(balanced_accuracy_score(diag_sp.seg_y, sp_p.argmax(axis=1)))
                    f1 = float(f1_score(diag_sp.seg_y, sp_p.argmax(axis=1), average="macro"))
                else:
                    m = segment_metrics(_predict_probs(mod, xa_diag), diag_sp.seg_id, diag_sp.seg_y)
                    bacc, f1 = m["bacc"], m["macro_f1"]
                row[name] = {"sel_bacc": sel_bacc, "diag_bacc": bacc, "diag_f1": f1}

            # Student baselines
            m_lab, sb_lab = train_student_ce_repaired(
                xa_s, budget.y_inst_visible, budget.inst_labeled_mask, xa_sel, sel_sp.seg_id, sel_sp.seg_y, seed=300 + seed
            )
            _eval_mod("labeled_only", m_lab, sb_lab)

            best_sb, best_m = -1.0, m_lab
            for eps in (0.1, 0.2):
                mod, sb = train_student_ce_repaired(
                    xa_s, budget.y_inst_visible, budget.inst_labeled_mask, xa_sel, sel_sp.seg_id, sel_sp.seg_y,
                    seed=300 + seed, label_smoothing=eps,
                )
                if sb > best_sb:
                    best_sb, best_m = sb, mod
            _eval_mod("labeled_only_ls", best_m, best_sb)

            stu_probs = _predict_probs(m_lab, xa_s)
            stu_pseudo = stu_probs.argmax(axis=1).astype(np.int64)
            stu_conf = stu_probs.max(axis=1)
            best_sb, best_m = -1.0, m_lab
            for tau in (0.55, 0.65):
                conf_u = unlab_mask & (stu_conf >= tau)
                for alpha in (0.25, 0.50, 0.75):
                    mod, sb, _ = train_student_hard_repaired(
                        xa_s, budget.y_inst_visible, budget.inst_labeled_mask, conf_u, stu_pseudo,
                        xa_sel, sel_sp.seg_id, sel_sp.seg_y, alpha=alpha, seed=300 + seed,
                    )
                    if sb > best_sb:
                        best_sb, best_m = sb, mod
            _eval_mod("self_training", best_m, best_sb)

            seg_pseudo_stu = np.zeros_like(stu_pseudo)
            for s in np.unique(bank.segment_ptr):
                ms = bank.segment_ptr == s
                seg_pseudo_stu[ms] = int(stu_probs[ms].mean(axis=0).argmax())
            best_sb, best_m = -1.0, m_lab
            for alpha in (0.25, 0.50, 0.75):
                mod, sb, _ = train_student_hard_repaired(
                    xa_s, budget.y_inst_visible, budget.inst_labeled_mask, unlab_mask, seg_pseudo_stu,
                    xa_sel, sel_sp.seg_id, sel_sp.seg_y, alpha=alpha, seed=300 + seed,
                )
                if sb > best_sb:
                    best_sb, best_m = sb, mod
            _eval_mod("student_event_pseudo", best_m, best_sb)

            seg_y_vis = np.where(budget.seg_labeled_mask, s_sp.seg_y, -1)
            m_agg, sb_agg = train_student_ce_repaired(
                seg_xa_s, seg_y_vis, budget.seg_labeled_mask, seg_xa_sel, np.arange(len(sel_sp.seg_y)), sel_sp.seg_y,
                seed=300 + seed,
            )
            _eval_mod("supervised_event_agg", m_agg, sb_agg, seg_pooled=True)

            # Strongest dev_sel-selected nonprivileged student baseline
            stu_cands = ("labeled_only", "labeled_only_ls", "self_training", "student_event_pseudo", "supervised_event_agg")
            best_stu_name = max(stu_cands, key=lambda nm: row[nm]["sel_bacc"])
            row["strongest_student"] = dict(row[best_stu_name])

            # Teacher transfer (matched unlab_mask!)
            pseudo_ev = targets["event_level"].argmax(axis=1).astype(np.int64)
            best_sb, best_m = -1.0, m_lab
            for alpha in (0.25, 0.50, 0.75):
                mod, sb, _ = train_student_hard_repaired(
                    xa_s, budget.y_inst_visible, budget.inst_labeled_mask, unlab_mask, pseudo_ev,
                    xa_sel, sel_sp.seg_id, sel_sp.seg_y, alpha=alpha, seed=300 + seed,
                )
                if sb > best_sb:
                    best_sb, best_m = sb, mod
            _eval_mod("event_level_hard", best_m, best_sb)

            for nm, t_log in (
                ("exact_pair_soft", targets["exact_pair"]),
                ("event_level_soft", targets["event_level"]),
                ("shuffled_event_teacher", targets["shuffled_event"]),
            ):
                best_sb, best_m = -1.0, m_lab
                for alpha in (0.25, 0.50, 0.75):
                    mod, sb = train_student_soft_kd_repaired(
                        xa_s, budget.y_inst_visible, budget.inst_labeled_mask, unlab_mask, t_log,
                        xa_sel, sel_sp.seg_id, sel_sp.seg_y, alpha=alpha, seed=300 + seed, official_kd_fn=official_kd_fn,
                    )
                    if sb > best_sb:
                        best_sb, best_m = sb, mod
                _eval_mod(nm, best_m, best_sb)

            # Prespecified segment-level teacher/student diagnostic variant
            uniq_s = np.unique(s_sp.seg_id)
            seg_t_logits = np.stack([targets["event_level"][s_sp.seg_id == s][0] for s in uniq_s], axis=0)
            best_sb, best_m = -1.0, m_agg
            for alpha in (0.25, 0.50, 0.75):
                mod, sb = train_student_soft_kd_repaired(
                    seg_xa_s, seg_y_vis, budget.seg_labeled_mask, ~budget.seg_labeled_mask, seg_t_logits,
                    seg_xa_sel, np.arange(len(sel_sp.seg_y)), sel_sp.seg_y,
                    alpha=alpha, seed=300 + seed, official_kd_fn=official_kd_fn,
                )
                if sb > best_sb:
                    best_sb, best_m = sb, mod
            _eval_mod("seg_pooled_event_soft", best_m, best_sb, seg_pooled=True)

            per_seed.append(row)

        agg = {}
        for m in per_seed[0]:
            vals = [r[m]["diag_bacc"] for r in per_seed]
            f1s = [r[m]["diag_f1"] for r in per_seed]
            agg[m] = {
                "bacc_mean": float(np.mean(vals)),
                "bacc_sd": float(np.std(vals, ddof=1)),
                "f1_mean": float(np.mean(f1s)),
                "per_seed": vals,
            }
        results[c_key] = {"summary": agg, "per_seed": per_seed}

    # Reference gate diffs on p=0.50
    s50 = results["0.50"]["summary"]
    g1 = summarize_paired_differences(s50["event_level_soft"]["per_seed"], s50["strongest_student"]["per_seed"])
    g2 = summarize_paired_differences(s50["event_level_soft"]["per_seed"], s50["exact_pair_soft"]["per_seed"])
    g3 = summarize_paired_differences(s50["event_level_soft"]["per_seed"], s50["shuffled_event_teacher"]["per_seed"])
    return {"conditions": results, "ref_gates_050": {"g1_vs_student": g1, "g2_vs_exact": g2, "g3_vs_shuffled": g3}}


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    splits = load_mosi_internal_dev_splits()
    task_c = run_task_c_observability(splits)
    task_d = run_task_d_corrected_comparison(splits)
    elapsed = float(time.perf_counter() - t0)
    out_p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt2v-results/gt2v_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": elapsed, "task_c": task_c, "task_d": task_d}, indent=2))
    print(f"[GT-2-V] Complete in {elapsed:.2f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
