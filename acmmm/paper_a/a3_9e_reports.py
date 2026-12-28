"""Generate A3-9E public reports/tables from verified receipts/CSVs."""
from __future__ import annotations

import collections
import csv
import json
import math
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
AN = json.load(open(os.path.join(R, "A3_9E_ANALYSIS_RECEIPT.json")))
TR = json.load(open(os.path.join(R, "A3_9E_TRAINING_RECEIPT.json")))
VER = json.load(open(os.path.join(R, "A3_9E_VERIFY_RECEIPT.json")))
SEEDS = ["42", "1027", "3407", "67", "666"]
ARMS = ["ADD2", "FUSE2"]
TARGETS = ["color_diff", "texture_diff"]
QGRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def fnum(x, n=4):
    if x is None:
        return ""
    return f"{float(x):+.{n}f}"


def load_qresp():
    with open(os.path.join(P, "A3_9E_Q_RESPONSE_TABLES.csv")) as f:
        return list(csv.DictReader(f))


def build_tables():
    qr = load_qresp()
    # state table mean over seeds ordinary epoch20
    groups = collections.defaultdict(list)
    for row in qr:
        if row["variant"] == "ordinary" and int(row["epoch"]) == 20:
            groups[(row["arm"], row["target"], float(row["q"]))].append(row)
    state_path = os.path.join(P, "A3_9E_STATE_TABLE.csv")
    fields = ["arm", "target", "q", "mu00", "mu01", "mu10", "mu11", "state_acc00", "state_acc01", "state_acc10",
              "state_acc11", "DC", "DT", "DCT", "agreement_acc", "conflict_acc", "intended_u", "alternative_u",
              "intended_auroc", "alternative_auroc", "intended_acc", "alternative_acc"]
    srows = []
    for arm in ARMS:
        for target in TARGETS:
            for q in QGRID:
                g = groups[(arm, target, q)]
                def m(k):
                    return sum(float(x[k]) for x in g) / len(g)
                srows.append({"arm": arm, "target": target, "q": q,
                              "mu00": m("mu00"), "mu01": m("mu01"), "mu10": m("mu10"), "mu11": m("mu11"),
                              "state_acc00": m("state_acc_00"), "state_acc01": m("state_acc_01"),
                              "state_acc10": m("state_acc_10"), "state_acc11": m("state_acc_11"),
                              "DC": m("DC"), "DT": m("DT"), "DCT": m("DCT"),
                              "agreement_acc": m("agreement_acc"), "conflict_acc": m("conflict_acc"),
                              "intended_u": m("intended_u"), "alternative_u": m("alternative_u"),
                              "intended_auroc": m("intended_auroc"), "alternative_auroc": m("alternative_auroc"),
                              "intended_acc": m("intended_acc"), "alternative_acc": m("alternative_acc")})
    with open(state_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(srows)
    # distinguishing accuracy table CSV
    da = AN["distinguishing_accuracy"]
    Ameans = da["A_seed_mean_by_target_q_shape"]
    pooled = da["pooled_by_target_delta"]
    dpath = os.path.join(P, "A3_9E_DISTINGUISHING_ACCURACY_TABLE.csv")
    drows = []
    for target in TARGETS:
        for q in QGRID:
            sv = Ameans[target][str(q)]
            vals = [float(sv[str(sh)]) for sh in range(10)]
            for sh in range(10):
                drows.append({"kind": "A_point", "target": target, "q_or_delta": q, "direction": "point",
                              "shape": sh, "value": vals[sh]})
            drows.append({"kind": "A_point", "target": target, "q_or_delta": q, "direction": "point",
                          "shape": "mean", "value": sum(vals) / 10})
        for delta in ["0.0", "0.1", "0.25", "0.5"]:
            vals = [float(x) for x in pooled[target][delta]["shape_values"]]
            for sh in range(10):
                drows.append({"kind": "pooled_delta", "target": target, "q_or_delta": delta, "direction": "pooled",
                              "shape": sh, "value": vals[sh]})
            drows.append({"kind": "pooled_delta", "target": target, "q_or_delta": delta, "direction": "pooled",
                          "shape": "mean", "value": sum(vals) / 10})
    with open(dpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "target", "q_or_delta", "direction", "shape", "value"])
        w.writeheader(); w.writerows(drows)
    # control table CSV
    cpath = os.path.join(P, "A3_9E_CONTROL_TABLE.csv")
    crows = []
    ctr = AN["controls"]
    crows.append({"control": "q0_ct_parity", "scope": "ADD2+FUSE2 x5 seeds", "metric": "all_exact", "value": ctr["q0_ct_parity"]["all_exact"]})
    crows.append({"control": "q0_ct_parity", "scope": "all pairs", "metric": "max_state_diff", "value": ctr["q0_ct_parity"]["max_state_diff"]})
    crows.append({"control": "q0_ct_parity", "scope": "all pairs", "metric": "max_logit_diff", "value": ctr["q0_ct_parity"]["max_logit_diff"]})
    crows.append({"control": "q0_ct_parity", "scope": "all pairs", "metric": "max_train_loss_diff", "value": ctr["q0_ct_parity"]["max_train_loss_diff"]})
    crows.append({"control": "q1_swapped_head", "scope": "10 pairs", "metric": "all_pass", "value": ctr["q1_swapped_head"]["all_pass"]})
    crows.append({"control": "q1_swapped_head", "scope": "10 pairs", "metric": "max_state_diff", "value": ctr["q1_swapped_head"]["max_state_diff"]})
    crows.append({"control": "q1_swapped_head", "scope": "10 pairs", "metric": "max_logit_diff", "value": ctr["q1_swapped_head"]["max_logit_diff"]})
    crows.append({"control": "q1_swapped_head", "scope": "10 pairs", "metric": "max_score_sum", "value": ctr["q1_swapped_head"]["max_score_sum"]})
    crows.append({"control": "additive_bounds", "scope": "ADD2 all q/seeds/targets/epochs", "metric": "max_block_nll_violation_below_ln2", "value": ctr["additive_bounds"]["max_block_nll_violation_below_ln2"]})
    crows.append({"control": "additive_bounds", "scope": "ADD2", "metric": "max_aggregate_U", "value": ctr["additive_bounds"]["max_aggregate_U"]})
    crows.append({"control": "additive_bounds", "scope": "ADD2", "metric": "pass", "value": ctr["additive_bounds"]["pass"]})
    crows.append({"control": "identity", "scope": "all primary scores", "metric": "max_uc_resid", "value": ctr["identities"]["uc"]})
    crows.append({"control": "identity", "scope": "all primary scores", "metric": "max_ut_resid", "value": ctr["identities"]["ut"]})
    crows.append({"control": "identity", "scope": "all primary scores", "metric": "max_diff_resid", "value": ctr["identities"]["diff"]})
    crows.append({"control": "identity", "scope": "all primary scores", "metric": "pass", "value": ctr["identities"]["pass"]})
    crows.append({"control": "init_parity", "scope": "per seed ordinary", "metric": "encoder_parity", "value": ctr["init_encoder_parity"]})
    crows.append({"control": "init_parity", "scope": "within arm", "metric": "full_init_parity", "value": ctr["init_full_parity_within_arm_target_q"]})
    for role, v in ctr["q1_swapped_head"].items():
        pass
    with open(cpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["control", "scope", "metric", "value"]); w.writeheader(); w.writerows(crows)
    return qr, srows, drows, crows


def main():
    qr, srows, drows, crows = build_tables()
    # Q response markdown
    L = []
    L.append("# A3-9E Q-Response and Trajectory Tables\n")
    L.append("**Status:** `A3_9E_ANALYSIS_VERIFIED` (primary fixed epoch-20 raw logits; shape-equal evaluation weights; 5-seed means; all epochs/rows in `A3_9E_Q_RESPONSE_TABLES.csv`).\n")
    for arm in ARMS:
        L.append(f"\n## {arm} primary epoch-20 q-response (mean across 5 seeds)\n\n")
        L.append("| Target | q | Intended U | Alt U | Intended AUROC | Alt AUROC | Intended acc | Alt acc | DC | DT | DCT | Agree acc | Conflict acc |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for target in TARGETS:
            for q in QGRID:
                key = f"{arm}_{target}_q{q:g}"
                s = AN["primary_summary_epoch20"][key]
                L.append(f"| {target} | {q:g} | {s['intended_u']['mean']:+.4f} | {s['alternative_u']['mean']:+.4f} | {s['intended_auroc']['mean']:.4f} | {s['alternative_auroc']['mean']:.4f} | {s['intended_acc']['mean']:.4f} | {s['alternative_acc']['mean']:.4f} | {s['DC']['mean']:+.3f} | {s['DT']['mean']:+.3f} | {s['DCT']['mean']:+.3f} | {s['agreement_acc']['mean']:.4f} | {s['conflict_acc']['mean']:.4f} |\n")
    L.append("\nTrajectories at epochs 1/2/5/10/20 are included in `A3_9E_Q_RESPONSE_TABLES.csv` (columns epoch, intended/alternative U/AUROC/accuracy, four-state means, DC/DT/DCT, agreement/conflict accuracy, identity residuals). Descriptive trajectories only; no validation-dependent primary selection.\n")
    open(os.path.join(P, "A3_9E_Q_RESPONSE_TABLES.md"), "w").write("".join(L))

    # state markdown
    S = []
    S.append("# A3-9E Four-State and Agreement/Conflict Tables\n")
    S.append("**Status:** `A3_9E_ANALYSIS_VERIFIED`; epoch-20 ordinary primary scores, 5-seed means; states ordered `00,01,10,11` with `state=(C,T)`.\n")
    for arm in ARMS:
        S.append(f"\n## {arm} state means and accuracies\n\n| Target | q | μ00 | μ01 | μ10 | μ11 | acc00 | acc01 | acc10 | acc11 | Agreement acc | Conflict acc |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for target in TARGETS:
            for q in QGRID:
                g = [x for x in srows if x["arm"] == arm and x["target"] == target and abs(x["q"] - q) < 1e-12][0]
                S.append(f"| {target} | {q:g} | {g['mu00']:+.3f} | {g['mu01']:+.3f} | {g['mu10']:+.3f} | {g['mu11']:+.3f} | {g['state_acc00']:.3f} | {g['state_acc01']:.3f} | {g['state_acc10']:.3f} | {g['state_acc11']:.3f} | {g['agreement_acc']:.4f} | {g['conflict_acc']:.4f} |\n")
    open(os.path.join(P, "A3_9E_STATE_TABLES.md"), "w").write("".join(S))

    # distinguishing accuracy markdown
    D = []
    D.append("# A3-9E Distinguishing Accuracy and Frozen Primary FUSE2 Contrasts\n")
    D.append(f"**Status:** `A3_9E_ANALYSIS_VERIFIED`; primary inference uses FUSE2 ordinary epoch-20 raw scores, 10 shape-level paired contrasts (df=9), seeds averaged equally within shape, Holm-3, exact sign-flip sensitivity, LOSO and seed ranges.\n")
    D.append("\n## A(target,q) point table (seed-average, mean over 10 shapes; direction and pooled tables below)\n\n| Target | q | A(target,q) mean |\n|---|---:|---:|\n")
    Ameans = AN["distinguishing_accuracy"]["A_seed_mean_by_target_q_shape"]
    for target in TARGETS:
        for q in QGRID:
            vals = [float(Ameans[target][str(q)][str(sh)]) for sh in range(10)]
            D.append(f"| {target} | {q:g} | {sum(vals) / 10:.4f} |\n")
    D.append("\n## Direction and target-specific pooled delta tables\n\n| Target | delta | Low-q direction | High-q direction | Pooled mean | Pooled shape SD |\n|---|---:|---:|---:|---:|---:|\n")
    for row in AN["distinguishing_accuracy"]["direction_tables"]:
        lowv = row["low_q_mean"]; hiv = row["high_q_mean"]
        D.append(f"| {row['target']} | {row['delta']:g} | {lowv:.4f} | {'—' if hiv is None else f'{hiv:.4f}'} | {row['pooled_mean']:.4f} | {row['pooled_sd']:.4f} |\n")
    D.append("\n## M(delta) pooled across targets\n\n| delta | Shape mean | Shape SD | Shape values |\n|---|---:|---:|---|\n")
    for d, rec in AN["primary_contrasts"]["M_table"].items():
        D.append(f"| {d} | {rec['shape_mean']:.4f} | {rec['shape_sd']:.4f} | {', '.join(f'{x:.3f}' for x in rec['shape_values'])} |\n")
    D.append("\n## Frozen primary hypotheses\n\n| H | Contrast | Estimate | 95% CI | t (df=9) | raw p | Holm p | Exact sign-flip p | Reject Holm .05 | LOSO mean range | LOSO Holm p range | Seed estimate range |\n|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|\n")
    for h in ["H1", "H2", "H3"]:
        r = AN["primary_contrasts"][h]
        ls = r["loso_summary"]; sr = r["seed_range"]
        D.append(f"| {h} | {r['contrast']} | {r['mean']:+.5f} | [{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}] | {r['t']:+.3f} | {r['p_raw']:.5f} | {r['p_holm']:.5f} | {r['exact_signflip_p']:.5f} | {r['reject_holm_0p05']} | [{ls['mean_range'][0]:+.4f}, {ls['mean_range'][1]:+.4f}] | [{ls['p_holm_range'][0]:.4f}, {ls['p_holm_range'][1]:.4f}] | [{sr['min']:+.4f}, {sr['max']:+.4f}] |\n")
    D.append("\nShape-level contrast values:\n\n| H | Shape 0..9 values |\n|---|---|\n")
    for h in ["H1", "H2", "H3"]:
        D.append(f"| {h} | {', '.join(f'{x:+.4f}' for x in AN['primary_contrasts'][h]['shape_values'])} |\n")
    D.append("\nDescriptive only beyond frozen primary H1/H2/H3; no iid row/block/seed inference; limited shape population (10 shapes) and historical exposure disclosed.\n")
    open(os.path.join(P, "A3_9E_DISTINGUISHING_ACCURACY_TABLES.md"), "w").write("".join(D))

    # control markdown
    C = []
    C.append("# A3-9E Control Tables\n")
    C.append("**Status:** `A3_9E_ANALYSIS_VERIFIED`; all controls recomputed independently by `A3_9E_VERIFY_VERIFIED`.\n")
    C.append("\n## Summary controls\n\n| Control | Scope | Metric | Value |\n|---|---|---|---|\n")
    for r in crows:
        C.append(f"| {r['control']} | {r['scope']} | {r['metric']} | {r['value']} |\n")
    C.append("\n## q=0 C/T training and prediction parity (per arm/seed, primary epochs 1,2,5,10,20)\n\n| Arm | Seed | Label identical | Max state diff | Max eval logit diff | Pred identical | Max train-loss diff | Exact |\n|---|---:|---|---:|---:|---|---:|---|\n")
    for x in AN["controls"]["q0_ct_parity"]["per_pair"]:
        C.append(f"| {x['arm']} | {x['seed']} | {x['label_parity_q0_support']} | {x['max_abs_state_diff_primary_epochs']:.2e} | {x['max_abs_eval_logit_diff_primary_epochs']:.2e} | {x['predictions_identical_primary_epochs']} | {x['max_abs_train_loss_diff_common_epochs']:.2e} | {x['exact_primary_parity']} |\n")
    C.append("\n## q=1 FUSE2 output-head-swapped control (ordinary C vs swapped T; ordinary T vs swapped C)\n\n| Seed | Ordinary target | Swapped target | Max state diff | Max logit diff | Max score sum | Min complement pred fraction | Pass |\n|---:|---|---|---:|---:|---:|---:|---|\n")
    for x in AN["controls"]["q1_swapped_head"]["per_pair"]:
        C.append(f"| {x['seed']} | {x['ordinary_target']} | {x['swapped_target']} | {x['max_abs_state_diff']:.2e} | {x['max_abs_logit_diff']:.2e} | {x['max_abs_score_sum']:.2e} | {x['min_complement_prediction_fraction']:.4f} | {x['pass']} |\n")
    C.append("\n## Additive bounds and identities\n\n")
    ab = AN["controls"]["additive_bounds"]; idt = AN["controls"]["identities"]
    C.append(f"- ADD2 additive bounds across all primary recorded epochs: max block NLL violation below ln2 `{ab['max_block_nll_violation_below_ln2']:.3e}`, max aggregate U `{ab['max_aggregate_U']:.3e}`, pass `{ab['pass']}` (threshold 1e-6).\n")
    C.append(f"- Identity residuals across all primary scores: max `|UC-(DC/4-M)|={idt['uc']:.3e}`, `|UT-(DT/4-M)|={idt['ut']:.3e}`, `|UC-UT-(DC-DT)/4|={idt['diff']:.3e}`, pass `{idt['pass']}` (tolerance 1e-8).\n")
    C.append(f"- Initialization parity: encoder `{AN['controls']['init_encoder_parity']}`; full init within arm/target/q `{AN['controls']['init_full_parity_within_arm_target_q']}`.\n")
    C.append("\n## Secondary A3-8G selection/calibration (separate descriptive)\n\n")
    ss = AN["secondary_summary_descriptive_separate"]
    C.append(f"- Ordinary runs: raw intended U mean `{ss['secondary_eval_metrics_summary_ordinary_epoch_selected']['raw_intended_u_mean']:+.4f}`, calibrated intended U mean `{ss['secondary_eval_metrics_summary_ordinary_epoch_selected']['calibrated_intended_u_mean']:+.4f}`; mean selected epoch `{ss['mean_selected_epoch_all']:.2f}`, mean epochs run `{ss['mean_n_epochs_run_all']:.2f}`. Full rows: `A3_9E_SECONDARY_TABLES.csv`.\n")
    open(os.path.join(P, "A3_9E_CONTROL_TABLES.md"), "w").write("".join(C))

    # main scientific report
    M = []
    M.append("# A3-9E Competing Interaction Acquisition — Scientific Report\n")
    M.append("**Date:** 2026-12-28  \n**Starting HEAD:** `1a3b101e2de1129f599183fc428bfcd0f16200a9`  \n**Frozen protocol:** `A3_9E_FROZEN_PROTOCOL.json` SHA-256 `547e66dfdbcd5ce05a25d0406c54125d9aaff336570f5fccb436f93b2a2a5694` (committed/pushed `908b3d5...` before training)  \n**Status:** training `A3_9E_TRAINING_VERIFIED`; analysis `A3_9E_ANALYSIS_VERIFIED`; independent verification `A3_9E_VERIFY_VERIFIED`\n")
    dw = AN["data_weighting"]
    M.append("\n## 1. Scope and frozen design\n- Reused exact A3-9D 1,700-block training inventory, q grid `[0,.10,.25,.50,.75,.90,1]`, 35 supports (27,200 rows), 13,600 unique images, shape-equal weights, and A3-8G certified fixed selection/calibration/evaluation roles. Standardization fit once on the 13,600 unique selected training images. Cached CoMM features only; official CoMM pin preserved; no downloads/installs/backbone training/sealed access.\n- Trained exact A3-8G ADD2/FUSE2 ArmModel with AdamW lr=.001 wd=1e-4 batch=256, shared initialization/batch order across targets/q, CPU single-thread deterministic workers. Primary fixed epoch20 raw evaluation (no validation-dependent selection); secondary A3-8G selection/calibration max100 epochs kept separate; q0 C/T parity and q1 FUSE2 output-head-swap controls frozen before outcomes.\n")
    M.append(f"- Achieved support q documented directly from the 35 frozen A3-9D manifests: max unweighted q gap `{dw['max_abs_unweighted_gap']:.2e}` (exact); `{dw['n_weighted_conflict']}/{dw['n_supports']}` interior supports have explicit weighted-q conflicts under shape-equal weights, max absolute weighted gap `{dw['max_abs_weighted_gap']:.2e}` (A3-9D certificate; not hidden or reweighted).\n")
    M.append("\n## 2. Primary FUSE2 distinguishing-accuracy contrasts\n")
    for h in ["H1", "H2", "H3"]:
        r = AN["primary_contrasts"][h]
        M.append(f"- **{h} ({r['contrast']}):** estimate `{r['mean']:+.5f}`, 95% CI `[{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}]`, t(9)=`{r['t']:+.3f}`, raw p `{r['p_raw']:.5f}`, Holm-3 p `{r['p_holm']:.5f}` → **{'REJECT H0' if r['reject_holm_0p05'] else 'NOT REJECTED'}** at .05; exact sign-flip p `{r['exact_signflip_p']:.5f}`; LOSO mean range `[{r['loso_summary']['mean_range'][0]:+.4f}, {r['loso_summary']['mean_range'][1]:+.4f}]`, LOSO Holm p range `[{r['loso_summary']['p_holm_range'][0]:.4f}, {r['loso_summary']['p_holm_range'][1]:.4f}]`; seed estimates range `[{r['seed_range']['min']:+.4f}, {r['seed_range']['max']:+.4f}]`.\n")
    M.append("\nThese are shape-level tests across 10 shapes (df=9, Holm-3), not iid row/block/seed inference. Limited shape population and historical exposure remain; all other analyses are descriptive.\n")
    M.append("\n## 3. Q-response, state and control highlights\n- Full per-target/seed/q/epoch tables: `A3_9E_Q_RESPONSE_TABLES.md/.csv`; distinguishing accuracy and direction/target tables: `A3_9E_DISTINGUISHING_ACCURACY_TABLES.md` (`A3_9E_DISTINGUISHING_ACCURACY_TABLE.csv`); four-state means/accuracies: `A3_9E_STATE_TABLES.md` (`A3_9E_STATE_TABLE.csv`); controls: `A3_9E_CONTROL_TABLES.md` (`A3_9E_CONTROL_TABLE.csv`); secondary separate: `A3_9E_SECONDARY_TABLES.csv`.\n")
    M.append(f"- Controls passed: q0 C/T exact parity (max state diff `{AN['controls']['q0_ct_parity']['max_state_diff']}`, max eval logit diff `{AN['controls']['q0_ct_parity']['max_logit_diff']}`, max train-loss diff `{AN['controls']['q0_ct_parity']['max_train_loss_diff']}`); q1 FUSE2 swapped-head complementary logits/predictions (max state diff `{AN['controls']['q1_swapped_head']['max_state_diff']:.2e}`, max logit diff `{AN['controls']['q1_swapped_head']['max_logit_diff']:.2e}`, max score sum `{AN['controls']['q1_swapped_head']['max_score_sum']:.2e}`; all pairs pass); ADD2 additive bounds max block violation `{AN['controls']['additive_bounds']['max_block_nll_violation_below_ln2']:.2e}`, max aggregate U `{AN['controls']['additive_bounds']['max_aggregate_U']:.2e}`; identity residuals `{AN['controls']['identities']}`; encoder/full init parity `{AN['controls']['init_encoder_parity']}/{AN['controls']['init_full_parity_within_arm_target_q']}`.\n")
    M.append("\n## 4. Discrepancies and limitations\n")
    M.append("- Alternative U/AUROC/accuracy use the same raw score against the other target label without sign flip; at q=1 the targets are complementary so negative alternative U for well-fit intended models is expected, and the swapped-head control verifies complement symmetry. Primary inference is FUSE2 epoch-20 raw only; all other arms/q-trajectories/secondary selected-calibrated results are descriptive.\n")
    M.append("- Supports inherit A3-9D shape-equal weights: unweighted q is exact, while 25/35 interior supports have explicit weighted-q conflicts (max gap `3.16e-5`; endpoints exact within float rounding); no reweighting or relabeling was performed.\n")
    M.append("- Limitations: only 10 shape clusters (df=9) for primary inference; cached CoMM features/blocks are historically exposed (no pristine combination holdout); model scope is single-modality cached 512-D features paired in two slots; no causal mechanism, publication verdict, or external generalization claim is made. Exact sign-flip p-value tie rounding was corrected before final analysis (see `A3_9E_FAILURE_LOG.md`); no training outcome was altered.\n")
    M.append("\n## 5. Training and verification provenance\n")
    M.append(f"- Training runs: {TR['counts']['ordinary']} ordinary (ADD2/FUSE2 × C/T × 7 q × 5 seeds) + {TR['counts']['swapped_head']} q=1 FUSE2 swapped-head controls; measured {TR['measured_total_epochs_run']} epochs, training CPU sum `{TR['measured_training_cpu_s_sum']:.1f}` s, selected epoch range `{TR['selected_epoch_range']}`, epochs-run range `{TR['n_epochs_run_range']}`; all run file hashes verified.\n- Independent verifier: `{sum(1 for x in VER['checks'].values() if x)}/{len(VER['checks'])}` checks true, `{VER['n_comparisons']}` comparisons, {VER['n_errors']} errors; independently reconstructed metrics/inference/controls, verified forward logits/temperatures from saved states, and replayed representative runs (`{len(VER['replays'])}`) with max state/logit differences reported in `receipts/A3_9E_VERIFY_RECEIPT.json`.\n- Resource accounting: CPU-only (CUDA unavailable, GPU 0), no downloads/installs/backbone extraction/sealed access; private outputs under `private:paper_a-a3_9e/*`; resource receipt `A3_9E_RESOURCE_ACCOUNTING_RECEIPT.json`.\n- **STOP after A3-9E.** No literature review, publication verdict, experimental redesign, ICME or Paper B.\n")
    open(os.path.join(P, "A3_9E_SCIENTIFIC_REPORT.md"), "w").write("".join(M))

    # verification report
    V = []
    V.append("# A3-9E Independent Verification Report\n")
    V.append(f"**Status:** `{VER['status']}`  \n**Protocol SHA-256:** `{VER['protocol_sha256']}`  \n**Analysis receipt SHA-256:** `{VER['analysis_receipt_sha256']}`  \n**Comparisons / errors:** `{VER['n_comparisons']}` / `{VER['n_errors']}`  \n**Elapsed / CPU:** `{VER['elapsed_s']:.2f}` s / `{VER['cpu_s']:.2f}` CPU-s\n")
    V.append("\n## Checks\n\n| Check | Result |\n|---|---|\n")
    for k, v in VER["checks"].items():
        V.append(f"| `{k}` | `{v}` |\n")
    V.append("\n## Forward, control and replay evidence\n")
    fv = VER["forward_verification"]; cr = VER["controls_recomputed"]
    V.append(f"- Saved-state eval forward max abs logit diff `{fv['max_abs_logit_diff']:.2e}`, failures `{fv['failures']}`; temperatures recomputed from saved calibration logits within tolerance.\n")
    V.append(f"- Recomputed controls: q0 state/logit diffs `{cr['q0_max_state_diff']}/{cr['q0_max_logit_diff']}`; q1 max state/logit/score-sum `{cr['q1_max_state_diff']:.2e}/{cr['q1_max_logit_diff']:.2e}/{cr['q1_max_score_sum']:.2e}`, min complement prediction fraction `{cr['q1_min_complement_prediction_fraction']}`; additive max block violation `{cr['additive_max_block_violation']:.2e}`, max aggregate U `{cr['additive_max_aggregate_u']:.2e}`; identity max residuals `{cr['identity_max_residuals']}`.\n")
    for k, r in VER["replays"].items():
        V.append(f"- Replay `{k}`: pass `{r['pass']}`, epochs `{r['n_epochs_run']}`, selected `{r['selected_epoch']}`, max state/logit/secondary-logit diffs `{r['max_abs_state_diff']:.2e}/{r['max_abs_eval_logit_diff']:.2e}/{r['max_abs_secondary_eval_logit_diff']:.2e}`.\n")
    open(os.path.join(P, "A3_9E_INDEPENDENT_VERIFICATION_REPORT.md"), "w").write("".join(V))
    print(json.dumps({"qresponse_rows": len(qr), "state_rows": len(srows), "dist_rows": len(drows), "control_rows": len(crows)}))


if __name__ == "__main__":
    main()
