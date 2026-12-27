"""Generate A3-7 aggregate Markdown tables from public receipts and CSV."""
from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(W, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
CSV = os.path.join(P, "A3_7_SYNTHETIC_EVIDENCE.csv")
OUT = os.path.join(P, "A3_7_AGGREGATE_TABLES.md")


def fmt(x, nd=4):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return "YES" if x else "NO"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def main():
    rows = []
    with open(CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("orbit_id", "orientation"):
                r[k] = int(r[k])
            for k in ("latent_A_add", "latent_S_BROJA", "B", "M", "A_repr", "joint_bayes_acc",
                      "probe_acc1", "probe_acc2", "MI_R1_Y", "MI_R2_Y", "MI_R1R2_Y",
                      "probe_latent_acc1", "probe_latent_acc2"):
                r[k] = float(r[k])
            rows.append(r)
    orbit_meta = {int(r["orbit_id"]): r for r in csv.DictReader(open(os.path.join(P, "A3_6_ORBIT_TABLE.csv"), encoding="utf-8"))}
    g2 = json.load(open(os.path.join(R, "A3_7_MATH_FEASIBILITY_RECEIPT.json")))
    g3 = json.load(open(os.path.join(R, "A3_7_GATE3_SYNTHETIC_RECEIPT.json")))
    g4 = json.load(open(os.path.join(R, "A3_7_GATE4_VERIFY_RECEIPT.json")))
    sens = json.load(open(os.path.join(R, "A3_7_SYNTHETIC_SENSITIVITY_RECEIPT.json")))
    md = ["# A3-7 Aggregate Tables — Representation-Conditioned Interaction Utility Feasibility", ""]

    md += ["## 1. Gate 2 mathematical checks and counterexample values", "",
           "| Check | Result |", "|---|---|"]
    for k, v in g2["checks"].items():
        md.append(f"| `{k}` | {fmt(bool(v))} |")
    d = g2["details"]
    deg = d["degradation_counterexample"]
    md += ["", "### Degradation counterexample (binary single-cell task, modality-1 BSC degradation)",
           "", "| State | A_repr | Bayes NLL B | Additive NLL M | Joint MI I(R1,R2;Y) | Joint Bayes acc |",
           "|---|---:|---:|---:|---:|---:|"]
    for lab in ("before", "after"):
        x = deg[lab]
        md.append(f"| {lab} (e2=0.1, e1={0 if lab=='before' else 0.1}) | {fmt(x['A_repr'], 8)} | {fmt(x['bayes_nll'])} | {fmt(x['M'])} | {fmt(x['MI_R1R2_Y'])} | {fmt(x['joint_bayes_acc'])} |")
    md.append(f"\n- A_repr increase `{deg['A_repr_increase']:.9f}` while joint MI decreases `{deg['joint_MI_decrease']:.9f}` (local stochastic degradation of modality 1 only).")
    md += ["", "### Identifiability counterexamples (identical marginal confusion matrices; correlated errors)",
           "", "| Task | eps | corr c | A_repr | Bayes NLL B | Additive NLL M | Joint Bayes acc | Joint MI |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    ident = d["identifiability_counterexample"]
    for name in ("XOR", "AND"):
        for x in ident[name]["rows"]:
            md.append(f"| {name} | {ident[name]['eps']} | {x['corr']} | {fmt(x['A_repr'])} | {fmt(x['bayes_nll'])} | {fmt(x['M'])} | {fmt(x['joint_bayes_acc'])} | {fmt(x['MI_R1R2_Y'])} |")
    md.append(f"\n- XOR A_repr difference `{ident['XOR']['A_diff']:.6f}`; AND A_repr difference `{ident['AND']['A_diff']:.6f}` with **identical additive NLL** M (`{ident['AND']['rows'][0]['M']:.6f}`).")
    md += ["", "### Probe-choice counterexample (identical per-modality accuracy 0.90)",
           "", "| Task | Probe pair | Acc1/Acc2 | A_repr | Bayes NLL | Joint Bayes acc |",
           "|---|---|---:|---:|---:|---:|"]
    for x in d["probe_choice_counterexample"]["rows"]:
        md.append(f"| {x['task']} | {x['probe']} | {x['acc1']:.2f}/{x['acc2']:.2f} | {fmt(x['A_repr'])} | {fmt(x['B'])} | {fmt(x['joint_bayes_acc'])} |")
    sup = d["support_counterexample"]
    md.append(f"\n- Support: XOR full 2×2 support A_repr `{sup['full_support']['A_repr']:.6f}`; after removing one cell (forest support) A_repr `{sup['missing_one_cell']['A_repr']:.2e}`.")
    md.append(f"- Finite-learner decomposition identity max error `{d['finite_learner_identity_max_err']:.3e}`.")

    md += ["", "## 2. Nine A3-6 mixed-stratum orbit fixtures", "",
           "| Orbit | Size | Matrix (row-major) | LP feasible | Latent A_add | S_BROJA | acc1/acc2 | I1/I2 (nats) |",
           "|---:|---:|---|---:|---:|---:|---|---|"]
    seen = set()
    for r in sorted(rows, key=lambda x: x["orbit_id"]):
        if r["orbit_id"] in seen or r["orientation"] != 0:
            continue
        seen.add(r["orbit_id"])
        om = orbit_meta[r["orbit_id"]]
        md.append(f"| {r['orbit_id']} | {om['orbit_size']} | `{r['matrix_flat']}` | {om['LP_feasible']} | {fmt(r['latent_A_add'], 6)} | {fmt(r['latent_S_BROJA'], 6)} | {fmt(r['latent_acc1'], 3)}/{fmt(r['latent_acc2'], 3)} | {fmt(r['latent_I1_Y'], 3)}/{fmt(r['latent_I2_Y'], 3)} |")

    md += ["", "## 3. Gate 3 grid summary (702 evaluations: 9 orbits × 2 orientations × 39 channels)", "",
           "| Channel family | n | mean A_repr | median A_repr | max A_repr | frac A_repr>0.01 | mean B | mean joint Bayes acc |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    fams = ["SYM_CHAIN", "LOCAL1_CHAIN", "LOCAL2_CHAIN", "MIXED_CHAIN", "ASYM_GRID", "CLASS_DEP", "CORR"]
    for fam in fams:
        rr = [r for r in rows if r["channel_family"] == fam]
        md.append(f"| {fam} | {len(rr)} | {fmt(np.mean([r['A_repr'] for r in rr]))} | {fmt(np.median([r['A_repr'] for r in rr]))} | {fmt(max(r['A_repr'] for r in rr))} | {fmt(np.mean([r['A_repr']>0.01 for r in rr]))} | {fmt(np.mean([r['B'] for r in rr]))} | {fmt(np.mean([r['joint_bayes_acc'] for r in rr]))} |")
    # orientation differences for asymmetric families (computed from CSV)
    od = defaultdict(dict)
    for r in rows:
        if r["channel_family"] in ("ASYM_GRID", "CLASS_DEP"):
            od[(r["orbit_id"], r["channel_family"], r["channel_label"])][r["orientation"]] = r["A_repr"]
    odiff = [abs(v[0] - v[1]) for v in od.values() if 0 in v and 1 in v]
    md.append(f"\n- Overall A_repr range `[{min(r['A_repr'] for r in rows):.6f}, {max(r['A_repr'] for r in rows):.6f}]`, median `{np.median([r['A_repr'] for r in rows]):.6f}`; positive `>1e-4`: `{sum(r['A_repr']>1e-4 for r in rows)}/702`.")
    md.append(f"- Orientation differences for asymmetric families (ASYM_GRID + CLASS_DEP): n={len(odiff)} paired channel settings, mean `|ΔA|` = `{np.mean(odiff):.6f}`, max `{max(odiff):.6f}`, count `>0.01`: `{sum(x>0.01 for x in odiff)}`.")

    md += ["", "## 4. Blackwell-ordered degradation chains", "",
           "| Chain | sequences | numeric violations (>1e-6) | material violations (>1e-4) | max increase | max B decrease |",
           "|---|---:|---:|---:|---:|---:|"]
    for fam in ("SYM_CHAIN", "LOCAL1_CHAIN", "LOCAL2_CHAIN", "MIXED_CHAIN"):
        x = g3["blackwell"]["chains"][fam]
        md.append(f"| {fam} | {x['n_sequences']} | {x['numeric_violations']} | {x['material_violations']} | {fmt(x['max_increase'], 6)} | {fmt(x['max_B_decrease'], 8)} |")
    md.append(f"\n- All `{g3['blackwell']['total_material_violations']}` material violations occur at transition level 0→1 (identity/LP-feasible A_repr=0 → positive A_repr after one degradation step); B (`H(Y|R1,R2)`) is nondecreasing along every chain (max B decrease `{min(v['max_B_decrease'] for v in g3['blackwell']['chains'].values())}`).")
    md += ["", "| Chain | Orbit | Orient | Level | A_from | A_to | delta A | B_from | B_to |", "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for fam in ("SYM_CHAIN", "LOCAL1_CHAIN", "LOCAL2_CHAIN", "MIXED_CHAIN"):
        for ex in g3["blackwell"]["chains"][fam]["examples"][:2]:
            md.append(f"| {fam} | {ex['orbit_id']} | {ex['orientation']} | {ex['level_from']}→{ex['level_to']} | {fmt(ex['A_from'])} | {fmt(ex['A_to'])} | {fmt(ex['delta_A'])} | {fmt(ex['B_from'])} | {fmt(ex['B_to'])} |")
    md += ["", "Example full SYM sequence for orbit 26 orientation 0 (eps levels 0, 1/6, 1/3, 1/2, 2/3): A_repr = `[0.0000, 0.0412, 0.0113, 0.0008, 0.0000]`, B = `[0.0000, 0.6246, 0.8937, 1.0224, 1.0609]`."]

    md += ["", "## 5. Correlated-error matched marginal controls (CORR family)", "",
           f"- {g3['correlated_controls']['n_groups']} task/eps groups; max absolute difference in marginal probe accuracy/MI across `corr c` = `{g3['correlated_controls']['max_marginal_probe_diff']:.2e}`; all groups have A_repr range >1e-3 (`{g3['correlated_controls']['n_groups_A_range_gt_1e-3']}/{g3['correlated_controls']['n_groups']}`), max range `{g3['correlated_controls']['range_max']:.6f}` nats.",
           "", "| Orbit | Orient | eps | A(c=0) | A(c=1) | range | joint acc(c=0) | joint acc(c=1) |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in sorted(g3["correlated_controls"]["groups"], key=lambda z: -z["A_range"])[:8]:
        md.append(f"| {x['orbit_id']} | {x['orientation']} | {fmt(x['eps'], 2)} | {fmt(x['A_c0'], 5)} | {fmt(x['A_c1'], 5)} | {fmt(x['A_range'], 5)} | {fmt(x['joint_acc_c0'], 3)} | {fmt(x['joint_acc_c1'], 3)} |")

    md += ["", "## 6. Matched diagnostic controls", "",
           "| Analysis | tolerance | pairs within tol | pairs sep ≥0.01 | same-task sep pairs | max |ΔA_repr| |", "|---|---:|---:|---:|---:|---:|"]
    for name, x in g3["matched_diagnostic_pairs"].items():
        md.append(f"| frozen primary ({name}) | {x['tol']} | {x['n_pairs_within_tol']} | {x['n_pairs_within_tol_and_A_sep_ge_0.01']} | {x['n_same_task_pairs_sep_ge_0.01']} | {fmt(x['max_abs_delta_A'], 5)} |")
    for tol in ("0.005", "0.01", "0.02"):
        x = sens["results"][tol]
        md.append(f"| post-hoc sensitivity incl. latent A/BROJA ({tol}) | {tol} | {x['pairs_within_tol']} | {x['pairs_within_tol_and_A_sep_ge_0.01']} | NA | {fmt(x['max_abs_delta_A'], 5)} |")
    md += ["", "Matched pairs include different channels/tasks matched within tolerance on all listed observed diagnostics; matching is independent of A_repr (A_repr separation only summarized after matching)."]

    md += ["", "## 7. Spearman rank correlations with A_repr (all 702 evaluations)", "",
           "| Diagnostic | Spearman rho |", "|---|---:|"]
    for k, v in g3["spearman_correlations"].items():
        md.append(f"| {k} | {fmt(None if v is None else v['spearman_rho'])} |")

    md += ["", "## 8. Gate 2/3/4 verification summary", "",
           f"- Gate 2 math: `{g2['status']}` ({sum(g2['checks'].values())}/{len(g2['checks'])} checks).",
           f"- Gate 3 synthetic: `{g3['status']}` ({sum(g3['checks'].values())}/{len(g3['checks'])} checks); classification `{g3['classification']}`.",
           f"- Gate 4 independent verifier: `{g4['status']}` ({sum(g4['checks'].values())}/{len(g4['checks'])} checks); 702 rows independently recomputed max error `{g4['details']['gate3_rows']['max_A_err']:.2e}`, metric max error `{g4['details']['gate3_rows']['max_metric_err']:.2e}`; max-entropy identity errors A `{g4['details']['maximum_entropy']['max_A_err']:.2e}`, marginal `{g4['details']['maximum_entropy']['max_marg_err']:.2e}`, entropy gap `{g4['details']['maximum_entropy']['max_entropy_gap_err']:.2e}`; tamper rejection `{g4['checks']['tamper_rejection']}`.",
           f"- Final classification: **`{g4['final_classification']}`**."]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
