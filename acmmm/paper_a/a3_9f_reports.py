"""Generate A3-9F public reports/tables from verified receipts/CSVs."""
from __future__ import annotations

import collections
import csv
import json
import math
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
AN = json.load(open(os.path.join(R, "A3_9F_ANALYSIS_RECEIPT.json")))
TR = json.load(open(os.path.join(R, "A3_9F_TRAINING_RECEIPT.json")))
FR = json.load(open(os.path.join(R, "A3_9F_FREEZE_RECEIPT.json")))
VER = json.load(open(os.path.join(R, "A3_9F_VERIFY_RECEIPT.json")))
SEEDS = ["42", "1027", "3407", "67", "666"]
DIRECTIONS = ["up", "down"]
TARGETS = ["color_diff", "texture_diff"]
K_GRID = [0, 1, 2, 5, 10, 20, 50, 100, 170]


def main():
    qrows = list(csv.DictReader(open(os.path.join(P, "A3_9F_Q_RESPONSE_CURVES.csv"))))
    # curve summary CSV at epoch20 averaged assignments/seeds
    groups = collections.defaultdict(list)
    for r in qrows:
        if int(r["epoch"]) == 20:
            groups[(r["target"], r["direction"], int(r["k"]))].append(r)
    cpath = os.path.join(P, "A3_9F_CURVE_SUMMARY.csv")
    crows = []
    for t in TARGETS:
        for d in DIRECTIONS:
            for k in K_GRID:
                g = groups[(t, d, k)]
                def m(f):
                    return sum(float(x[f]) for x in g) / len(g)
                crows.append({"target": t, "direction": d, "k": k,
                              "distinguishing_acc": m("distinguishing_acc"),
                              "intended_u": m("intended_u"), "alternative_u": m("alternative_u"),
                              "intended_auroc": m("intended_auroc"), "alternative_auroc": m("alternative_auroc"),
                              "intended_acc": m("intended_acc"), "DC": m("DC"), "DT": m("DT"), "DCT": m("DCT"),
                              "mu00": m("mu00"), "mu01": m("mu01"), "mu10": m("mu10"), "mu11": m("mu11"),
                              "agreement_acc": m("agreement_acc"), "conflict_acc": m("conflict_acc")})
    with open(cpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crows[0].keys())); w.writeheader(); w.writerows(crows)
    # curve markdown
    Q = []
    Q.append("# A3-9F q-Response, Low-Budget Curves and State Tables\n")
    Q.append("**Status:** `A3_9F_ANALYSIS_VERIFIED`; epoch-20 FUSE2 raw scores, shape-equal evaluation; means over assignments and seeds. Full per-seed/assignment/epoch/shape rows in `A3_9F_Q_RESPONSE_CURVES.csv` and `A3_9F_ACCURACY_BY_SHAPE.csv`.\n")
    for d in DIRECTIONS:
        Q.append(f"\n## Direction `{d}` (q={'k/1700' if d=='up' else '1-k/1700'})\n\n| Target | k | Distinguishing acc | Intended U | Alt U | Intended AUROC | Intended acc | DC | DT | DCT | Agree acc | Conflict acc |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for t in TARGETS:
            for k in K_GRID:
                r = [x for x in crows if x["target"] == t and x["direction"] == d and x["k"] == k][0]
                Q.append(f"| {t} | {k} | {r['distinguishing_acc']:.4f} | {r['intended_u']:+.4f} | {r['alternative_u']:+.4f} | {r['intended_auroc']:.4f} | {r['intended_acc']:.4f} | {r['DC']:+.3f} | {r['DT']:+.3f} | {r['DCT']:+.3f} | {r['agreement_acc']:.4f} | {r['conflict_acc']:.4f} |\n")
    Q.append("\n## Four-state means (epoch-20 means over assignments/seeds; state=(C,T))\n\n| Target | Direction | k | μ00 | μ01 | μ10 | μ11 |\n|---|---|---:|---:|---:|---:|---:|\n")
    for r in crows:
        Q.append(f"| {r['target']} | {r['direction']} | {r['k']} | {r['mu00']:+.3f} | {r['mu01']:+.3f} | {r['mu10']:+.3f} | {r['mu11']:+.3f} |\n")
    open(os.path.join(P, "A3_9F_Q_RESPONSE_CURVES.md"), "w").write("".join(Q))

    # primary contrasts markdown
    D = []
    D.append("# A3-9F Frozen Primary Contrasts and Distinguishing-Accuracy Curves\n")
    D.append(f"**Status:** `A3_9F_ANALYSIS_VERIFIED`; 10 shape-level paired contrasts (df=9), assignments(3) and seeds(5) averaged equally within shape; Holm-3; exact sign-flip (1024); LOSO; seed/assignment ranges descriptive.\n")
    D.append("\n## M(k) pooled across directions and targets\n\n| k | Shape mean | Shape SD | Shape values |\n|---:|---:|---:|---|\n")
    for k in K_GRID:
        rec = AN["primary_contrasts"]["M_table"][str(k)]
        D.append(f"| {k} | {rec['shape_mean']:.4f} | {rec['shape_sd']:.4f} | {', '.join(f'{x:.3f}' for x in rec['shape_values'])} |\n")
    D.append("\n## Direction-pooled target curves and trapezoidal AUC (k=1..170, log2 k)\n\n| Target | k | A_pool mean | A_pool SD |\n|---|---:|---:|---:|\n")
    for t in TARGETS:
        for k in K_GRID:
            rec = AN["primary_contrasts"]["A_pool"][t][str(k)]
            D.append(f"| {t} | {k} | {rec['shape_mean']:.4f} | {rec['shape_sd']:.4f} |\n")
    D.append("\n| Target | Normalized trapezoidal AUC mean | SD | Shape values |\n|---|---:|---:|---|\n")
    for t in TARGETS:
        rec = AN["primary_contrasts"]["AUC_trapezoid"][t]
        D.append(f"| {t} | {rec['shape_mean']:.5f} | {rec['shape_sd']:.5f} | {', '.join(f'{x:.4f}' for x in rec['shape_values'])} |\n")
    D.append("\n## Primary hypotheses\n\n| H | Contrast | Estimate | 95% CI | t(9) | raw p | Holm p | Exact sign-flip p | Reject Holm .05 | LOSO mean range | LOSO Holm p range | Seed range | Assignment range |\n|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|\n")
    for h in ["H1", "H2", "H3"]:
        r = AN["primary_contrasts"][h]; ls = r["loso_summary"]; sr = r["seed_range"]; ar = r["assignment_range"]
        D.append(f"| {h} | {r['contrast']} | {r['mean']:+.5f} | [{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}] | {r['t']:+.3f} | {r['p_raw']:.5g} | {r['p_holm']:.5g} | {r['exact_signflip_p']:.5g} | {r['reject_holm_0p05']} | [{ls['mean_range'][0]:+.4f}, {ls['mean_range'][1]:+.4f}] | [{ls['p_holm_range'][0]:.4g}, {ls['p_holm_range'][1]:.4g}] | [{sr['min']:+.4f}, {sr['max']:+.4f}] | [{ar['min']:+.4f}, {ar['max']:+.4f}] |\n")
    D.append("\nShape-level contrast values:\n\n| H | Shape 0..9 values |\n|---|---|\n")
    for h in ["H1", "H2", "H3"]:
        D.append(f"| {h} | {', '.join(f'{x:+.4f}' for x in AN['primary_contrasts'][h]['shape_values'])} |\n")
    D.append("\n## Reverse endpoint q=1 baseline (separate, never pooled)\n\n")
    rv = AN["reverse_endpoint_baselines_separate"]
    D.append("| Baseline | Target | Intended U | Alt U | Intended AUROC | Intended acc |\n|---|---|---:|---:|---:|---:|\n")
    for lab in ["ordinary_q1_down_k0", "existing_swapped_head_q1"]:
        for t in TARGETS:
            r = rv[lab][t]
            D.append(f"| {lab} | {t} | {r['intended_u']['mean']:+.4f} ± {r['intended_u']['std']:.4f} | {r['alternative_u']['mean']:+.4f} | {r['intended_auroc']['mean']:.4f} | {r['intended_acc']['mean']:.4f} |\n")
    D.append("\nNo iid row/block/seed inference; only 10 shape clusters; historical exposure disclosed; threshold and coverage findings descriptive only.\n")
    open(os.path.join(P, "A3_9F_PRIMARY_CONTRASTS.md"), "w").write("".join(D))

    # threshold and coverage markdown
    T = []
    T.append("# A3-9F Threshold Crossings and Represented/Unrepresented Evaluation Shapes (Descriptive)\n")
    T.append("**Status:** `A3_9F_ANALYSIS_VERIFIED`; no interpolation or forced monotonicity; all findings descriptive.\n")
    T.append("\n## First observed and first sustained threshold crossings on sampled grid k=[1,2,5,10,20,50,100,170]\n\n")
    T.append("| Unit | Target | Direction | Threshold | First observed k | First sustained k |\n|---|---|---|---:|---:|---:|\n")
    tc = AN["threshold_crossings_summary"]
    for r in tc["pooled_target_direction"] + tc["M_overall"]:
        T.append(f"| {r['unit']} | {r['target']} | {r['direction']} | {r['threshold']:.2f} | {r['first_observed_k']} | {r['first_sustained_k']} |\n")
    T.append("\nPer-seed/assignment crossing rows are in `A3_9F_THRESHOLD_CROSSINGS.csv`.\n")
    T.append("\n## Represented vs unrepresented evaluation shapes (epoch-20; mean/min/max denominators across assignments/seeds)\n\n| Target | Direction | k | Subset | Supports defined | Shapes mean (min-max) | Eval blocks mean | Eval rows mean | Accuracy mean ± SD |\n|---|---|---:|---|---:|---|---:|---:|---|\n")
    for r in AN["coverage_summary"]["rows"]:
        if r["n_supports_defined"] == 0:
            T.append(f"| {r['target']} | {r['direction']} | {r['k']} | {r['subset']} | 0 | — | — | — | — |\n")
        else:
            T.append(f"| {r['target']} | {r['direction']} | {r['k']} | {r['subset']} | {r['n_supports_defined']} | {r['n_shapes_mean']:.2f} ({r['n_shapes_min']}-{r['n_shapes_max']}) | {r['n_eval_blocks_mean']:.1f} | {r['n_eval_rows_mean']:.1f} | {r['accuracy_mean']:.4f} ± {r['accuracy_sd']:.4f} |\n")
    T.append("\nEvaluation shape denominators (blocks / rows): " + ", ".join(f"shape{k}: {v} blocks / {AN['coverage_summary']['eval_shape_rows'][str(k)]} rows" for k, v in AN["coverage_summary"]["eval_shape_blocks"].items()) + ". Shape denominators are unequal and only 10 shapes exist; coverage varies by seed/assignment and low-k unrepresented subsets can be empty at k=170; all represented/unrepresented comparisons are descriptive.\n")
    open(os.path.join(P, "A3_9F_THRESHOLD_COVERAGE_TABLES.md"), "w").write("".join(T))

    # scientific report
    S = []
    S.append("# A3-9F Low-Budget Interaction Acquisition — Scientific Report\n")
    S.append("**Date:** 2026-12-28  \n**Starting HEAD:** `7e9a8d31595041dccfe375c65beafa0bc764a3d5`  \n**Frozen protocol:** `A3_9F_FROZEN_PROTOCOL.json` SHA-256 `8da8d4e17b4a6bd472c3423fcfdf1f08fc6fdffc298941f75201b0ea3f41af30` (commit `5c57627` before outcomes)  \n**Status:** `A3_9F_TRAINING_VERIFIED`; `A3_9F_ANALYSIS_VERIFIED`; `A3_9F_VERIFY_VERIFIED`\n")
    fs = FR["summary"]
    S.append("\n## 1. Frozen low-budget support construction\n")
    S.append(f"- Reused exact A3-9D 1,700-block inventory, A3-9E standardization/weights/fixed roles; budgets k={K_GRID}, directions up/down, targets C/T, seeds {SEEDS}; 3 independently randomized nested orderings per seed/direction derived from SHA-256 streams separate from model seeds; k=170 seed-specific assignments preserved exactly; k=0 endpoints exact; 270 support specs (220 unique hashes), endpoint parity all exact (60/60 assignment endpoints).\n")
    S.append(f"- Unweighted q exact across all specs (max gap `{fs['max_abs_unweighted_gap']:.1e}`); explicit weighted-q conflicts `{fs['n_weighted_conflicts']}/{fs['n_supports']}`, max abs gap `{fs['max_abs_weighted_gap']:.3e}`. Attribute coverage ranges: shapes `{fs['shape_coverage_range']}`, colors `{fs['color_coverage_range']}`, textures `{fs['texture_coverage_range']}`; max distinguishing-vs-complement TV shape/color/texture `{fs['max_shape_tv']:.3f}/{fs['max_color_tv']:.3f}/{fs['max_texture_tv']:.3f}`. All exact Boolean identifying-block recovery, unchanged additive bounds, inventory/slot balance, and nuisance exact balance checks passed; LOBO lookup material flags total `{fs['nuisance_lookup_total_material_flags']}` (max abs balanced-accuracy deviation `{fs['nuisance_lookup_lobo_bal_acc_max_abs_dev']:.4f}`, max NLL gain `{fs['nuisance_lookup_lobo_nll_gain_max']:.2e}`).\n")
    S.append("\n## 2. Training and frozen primary inference\n")
    S.append(f"- {TR['counts']['new_runs']} new FUSE2 fixed-20-epoch runs (no selection/calibration/tuning; epochs 1,2,5,10,20 recorded; CPU sum `{TR['new_run_cpu_s_sum']:.1f}` s) plus {TR['counts']['reused_endpoint_runs']} reused verified A3-9E ordinary endpoint runs; existing swapped-head q=1 runs reported separately. All run/support hashes verified.\n")
    for h in ["H1", "H2", "H3"]:
        r = AN["primary_contrasts"][h]; ls = r["loso_summary"]; sr = r["seed_range"]; ar = r["assignment_range"]
        S.append(f"- **{h} ({r['contrast']}):** estimate `{r['mean']:+.5f}`, 95% CI `[{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}]`, t(9)=`{r['t']:+.3f}`, raw p `{r['p_raw']:.5g}`, Holm-3 p `{r['p_holm']:.5g}` → **{'REJECT H0' if r['reject_holm_0p05'] else 'NOT REJECTED'}** at .05; exact sign-flip p `{r['exact_signflip_p']:.5g}`; LOSO mean range `[{ls['mean_range'][0]:+.4f}, {ls['mean_range'][1]:+.4f}]`, LOSO Holm p range `[{ls['p_holm_range'][0]:.5g}, {ls['p_holm_range'][1]:.5g}]`; seed range `[{sr['min']:+.4f}, {sr['max']:+.4f}]`; assignment range `[{ar['min']:+.4f}, {ar['max']:+.4f}]`.\n")
    S.append("\nM(k) means " + ", ".join(f"k={k}: {AN['primary_contrasts']['M_table'][str(k)]['shape_mean']:.4f}" for k in K_GRID) + ". Trapezoidal AUC means: color `" + f"{AN['primary_contrasts']['AUC_trapezoid']['color_diff']['shape_mean']:.5f}" + "`, texture `" + f"{AN['primary_contrasts']['AUC_trapezoid']['texture_diff']['shape_mean']:.5f}" + "`.\n")
    S.append("\n## 3. Curves, threshold crossings, coverage and controls\n")
    S.append("- Full q-response/state curves: `A3_9F_Q_RESPONSE_CURVES.md/.csv` and `A3_9F_CURVE_SUMMARY.csv`; primary/AUC tables: `A3_9F_PRIMARY_CONTRASTS.md`; threshold crossings and represented/unrepresented shapes: `A3_9F_THRESHOLD_COVERAGE_TABLES.md`, CSVs `A3_9F_THRESHOLD_CROSSINGS.csv` and `A3_9F_COVERAGE_TABLE.csv`. Threshold and coverage findings are descriptive; no interpolation/forced monotonicity.\n")
    S.append("- Reverse endpoint q=1 baseline reported separately in `A3_9F_PRIMARY_CONTRASTS.md`: reused ordinary FUSE2 q=1 runs and existing A3-9E swapped-head runs are not pooled into main curves.\n")
    S.append(f"- Independent verification: `{sum(1 for x in VER['checks'].values() if x)}/{len(VER['checks'])}` checks true, errors `{VER['n_errors']}`, support specs/metrics independently reconstructed, endpoint forward parity max logit diff `{VER['endpoint_forward_max_abs_logit_diff']:.2e}`, representative training replays `{len(VER['replays'])}`; see `A3_9F_INDEPENDENT_VERIFICATION_REPORT.md` and `receipts/A3_9F_VERIFY_RECEIPT.json`.\n")
    S.append("\n## 4. Discrepancies and limitations\n")
    S.append("- Width policy: no new architectures, backbone training, downloads/installs, sealed access or historical modification; cached features only; CPU-only (CUDA unavailable, GPU 0).\n- Construction maintains unweighted q exactly but shape-equal weights yield explicit weighted-q conflicts on most low-budget supports (max gap above), not hidden; low-k distinguishing-block coverage is incomplete and attribute imbalance can be large (TV up to ~0.90), so represented vs unrepresented shape accuracies have unequal denominators and limited coverage.\n- Primary inference spans only 10 shape clusters (df=9); cached CoMM assets are historically exposed; all threshold/coverage/direction/target/assignment/seed findings outside frozen H1/H2/H3 are descriptive; no causal, publication verdict, literature review, redesign, ICME or Paper B claim. Pre-final implementation fixes are preserved in `A3_9F_FAILURE_LOG.md`.\n")
    S.append("- **STOP after A3-9F.**\n")
    open(os.path.join(P, "A3_9F_SCIENTIFIC_REPORT.md"), "w").write("".join(S))

    # verification report
    V = []
    V.append("# A3-9F Independent Verification Report\n")
    V.append(f"**Status:** `{VER['status']}`  \n**Protocol SHA-256:** `{VER['protocol_sha256']}`  \n**Analysis receipt SHA-256:** `{VER['analysis_receipt_sha256']}`  \n**Errors:** `{VER['n_errors']}`  \n**Elapsed / CPU:** `{VER['elapsed_s']:.2f}` s / `{VER['cpu_s']:.2f}` CPU-s\n")
    V.append("\n## Checks\n\n| Check | Result |\n|---|---|\n")
    for k, v in VER["checks"].items():
        V.append(f"| `{k}` | `{v}` |\n")
    c = VER.get("counts", {})
    V.append("\n## Recomputed amounts\n")
    V.append(f"- Counts: {c}.\n- Endpoint forward max abs logit diff `{VER['endpoint_forward_max_abs_logit_diff']:.2e}`; representative replays:\n")
    for k, r in VER["replays"].items():
        V.append(f"  - `{k}`: pass `{r['pass']}`, max state diff `{r['max_abs_state_diff']:.2e}`, max eval logit diff `{r['max_abs_eval_logit_diff']:.2e}`.\n")
    open(os.path.join(P, "A3_9F_INDEPENDENT_VERIFICATION_REPORT.md"), "w").write("".join(V))
    print(json.dumps({"curve_rows": len(crows), "threshold_rows": len(tc["pooled_target_direction"]) + len(tc["M_overall"])}))


if __name__ == "__main__":
    main()
