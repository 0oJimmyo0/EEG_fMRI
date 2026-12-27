"""A3-6R aggregate table generator (Markdown + CSV) from verified receipts."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from typing import Any

import numpy as np

W = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit"
P = os.path.join(W, "acmmm/paper_a")
R = os.path.join(P, "receipts")


def load(name):
    fp = os.path.join(R, name)
    return json.load(open(fp)) if os.path.exists(fp) else {}


def fmt(x, nd=4):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return "YES" if x else "NO"
    if isinstance(x, int):
        return str(x)
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def ci(d, nd=4):
    c = d.get("ci95_bonf") or d.get("ci95_nominal")
    return f"[{fmt(c[0], nd)}, {fmt(c[1], nd)}]" if c else "NA"


def main():
    rows = []

    def add(section, key, metric, value):
        rows.append({"section": section, "key": key, "metric": metric, "value": "" if value is None else str(value)})

    g2 = load("A3_6R_GATE2_DIAGNOSTICS_RECEIPT.json")
    g2ck = load("A3_6R_GATE2_CHECKPOINT_RECEIPT.json")
    g3 = load("A3_6R_GATE3_RECOVERY_RECEIPT.json")
    g4 = load("A3_6R_GATE4_NOISE_RECEIPT.json")
    md = ["# A3-6R Aggregate Tables", ""]

    # -------- Gate 2
    md += ["## Gate 2 — utilization diagnostics & replay parity", ""]
    if g2:
        p = g2.get("parity", {})
        md.append(f"- Plain replay metric/logit max err: `{p.get('max_plain_metric_err')}`; instrumented replay max err: `{p.get('max_replay_metric_err')}`; epoch/lr/pen mismatches: `{p.get('n_epoch_lr_pen_mismatches')}`.")
        rp = p.get("response_scale_parity", {})
        md.append(f"- Penalty-response parity at historical scale: `{rp.get('n_checked')}/20`, max err `{rp.get('max_err')}`, mismatches `{len(rp.get('mismatches', []))}`.")
        add("gate2", "parity", "max_plain_err", p.get("max_plain_metric_err"))
        add("gate2", "parity", "max_replay_err", p.get("max_replay_metric_err"))
        add("gate2", "parity", "response_checked", rp.get("n_checked"))
        md += ["", "### Penalty-response curves", "",
               "| Domain | Task | Scale | n | mean val_sel NLL | mean raw NLL | mean acc | mean ep | ep1 frac | mean gate | hinge active frac | train total |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in g2.get("penalty_response_curves", []):
            md.append(f"| {r['domain']} | {r['task']} | {r['scale']} | {r['n']} | {fmt(r['mean_val_nll'])} | {fmt(r['mean_raw_nll'])} | {fmt(r['mean_acc'])} | {fmt(r['mean_epoch'])} | {fmt(r['epoch1_frac'])} | {fmt(r['mean_gate'])} | {fmt(r['mean_hinge_active_frac'])} | {fmt(r['mean_train_total_loss'])} |")
            add("gate2_response", f"{r['domain']}|{r['task']}|{r['scale']}", "mean_val_nll", r["mean_val_nll"])
            add("gate2_response", f"{r['domain']}|{r['task']}|{r['scale']}", "mean_raw_nll", r["mean_raw_nll"])
            add("gate2_response", f"{r['domain']}|{r['task']}|{r['scale']}", "mean_epoch", r["mean_epoch"])
            add("gate2_response", f"{r['domain']}|{r['task']}|{r['scale']}", "mean_gate", r["mean_gate"])
            add("gate2_response", f"{r['domain']}|{r['task']}|{r['scale']}", "mean_hinge_active_frac", r["mean_hinge_active_frac"])
        # selected-epoch replay diagnostic means
        md += ["", "### Historical selected-epoch training diagnostics (replay; mean over cells)", "",
               "| Group | n | epoch | gate mean | gate >0.5 frac | hinge active | grad dom/task | grad syn/task | cos task-dom | cos task-syn | update fusion | update other | leak max |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        agg = defaultdict(lambda: defaultdict(list))
        for k, v in g2.get("replay_summary", {}).items():
            row = v.get("selected_row")
            if not row:
                continue
            parts = k.split("_")
            dom = parts[2]
            task = "_".join(parts[3:])
            g = f"{dom}_{task}"
            agg[g]["epoch"].append(row.get("epoch"))
            for kk in ("train_gate_mean", "train_gate_gt_half_frac", "train_syn_active_frac",
                       "ratio_dom_to_task_fusion", "ratio_syn_to_task_fusion",
                       "cos_task_dom_fusion", "cos_task_syn_fusion",
                       "param_update_fusion_norm", "param_update_other_norm", "fsr_grad_outside_fusion_max"):
                agg[g][kk].append(row.get(kk))
        for g, d in sorted(agg.items()):
            md.append(f"| {g} | {len(d['epoch'])} | {fmt(np.mean(d['epoch']))} | {fmt(np.mean(d['train_gate_mean']))} | {fmt(np.mean(d['train_gate_gt_half_frac']))} | {fmt(np.mean(d['train_syn_active_frac']))} | {fmt(np.mean(d['ratio_dom_to_task_fusion']))} | {fmt(np.mean(d['ratio_syn_to_task_fusion']))} | {fmt(np.mean(d['cos_task_dom_fusion']))} | {fmt(np.mean(d['cos_task_syn_fusion']))} | {fmt(np.mean(d['param_update_fusion_norm']))} | {fmt(np.mean(d['param_update_other_norm']))} | {fmt(np.max(d['fsr_grad_outside_fusion_max']), 12)} |")
            add("gate2_epochdiag", g, "gate_mean", float(np.mean(d["train_gate_mean"])))
            add("gate2_epochdiag", g, "hinge_active_frac", float(np.mean(d["train_syn_active_frac"])))
            add("gate2_epochdiag", g, "ratio_dom_to_task", float(np.mean(d["ratio_dom_to_task_fusion"])))
            add("gate2_epochdiag", g, "ratio_syn_to_task", float(np.mean(d["ratio_syn_to_task_fusion"])))
            add("gate2_epochdiag", g, "cos_task_dom", float(np.mean(d["cos_task_dom_fusion"])))
            add("gate2_epochdiag", g, "cos_task_syn", float(np.mean(d["cos_task_syn_fusion"])))
            add("gate2_epochdiag", g, "leak_max", float(np.max(d["fsr_grad_outside_fusion_max"])))
        # batch sensitivity
        if g2.get("batch_variants"):
            md += ["", "### Batch-order / batch-size diagnostic variants (seed42, historical lr/pen)", "",
                   "| Cell | variant | epoch | raw NLL | raw acc | delta raw NLL vs base |", "|---|---|---:|---:|---:|---:|"]
            for k, v in sorted(g2["batch_variants"].items()):
                md.append(f"| {k.rsplit('_', 1)[0]} | {k.rsplit('_', 1)[-1]} | {v['epoch']} | {fmt(v['raw_nll'])} | {fmt(v['raw_acc'])} | {fmt(v['delta_raw_nll_vs_fixed_lr_pen_replay'])} |")
                add("gate2_batch", k, "delta_raw_nll", v["delta_raw_nll_vs_fixed_lr_pen_replay"])
        if g2.get("per_batch_dispersion"):
            md += ["", "### Per-batch coefficient of variation (all epochs)", "",
                   "| Cell | n batches | CV train loss | CV gate | CV grad task | CV grad dom | CV grad syn | CV update fusion |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for k, v in sorted(g2["per_batch_dispersion"].items()):
                md.append(f"| {k} | {v['n_batches']} | {fmt(v['cv_train_total_loss'])} | {fmt(v['cv_gate_mean'])} | {fmt(v['cv_grad_task_fusion_norm'])} | {fmt(v['cv_grad_dom_fusion_norm'])} | {fmt(v['cv_grad_syn_fusion_norm'])} | {fmt(v['cv_param_update_fusion_norm'])} |")
    if g2ck:
        md += ["", "### Checkpoint diagnostics (frozen selected checkpoints; clean features)", "",
               "| Cell | selected epoch | val_sel gate | val_cal gate | eval gate | val_sel hinge | val_cal hinge | eval hinge | eval NLL | replay logit err |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, v in sorted(g2ck.get("summary", {}).items()):
            md.append(f"| {k} | {v['selected_epoch']} | {fmt(v['vs_gate'])} | {fmt(v['vc_gate'])} | {fmt(v['ev_gate'])} | {fmt(v['vs_syn_active_frac'])} | {fmt(v['vc_syn_active_frac'])} | {fmt(v['ev_syn_active_frac'])} | {fmt(v['ev_nll'])} | {v['replay_logit_max_err']:.2e} |")
            add("gate2_checkpoint", k, "ev_gate", v["ev_gate"])
            add("gate2_checkpoint", k, "ev_hinge", v["ev_syn_active_frac"])
            add("gate2_checkpoint", k, "vs_gate", v["vs_gate"])
            add("gate2_checkpoint", k, "vc_gate", v["vc_gate"])
        md.append(f"- Checkpoint verification: `{g2ck.get('status')}`, files `{g2ck.get('n_files')}/20`, max replay logit err `{g2ck.get('max_replay_logit_err')}`.")

    # -------- Gate 3
    md += ["", "## Gate 3 — controlled recovery (all new arms)", ""]
    if g3:
        md.append(f"- Status: `{g3.get('status')}`; new files `{g3.get('counts', {}).get('new_files')}/350`; restricted-7 parity: `{g3.get('grid_limitation_decision', {}).get('r7_parity')}`.")
        md.append(f"- Decisions: gate-underutilization `{g3.get('gate_underutilization_decision', {}).get('verdict')}`; grid limitation `{g3.get('grid_limitation_decision', {}).get('verdict')}`; routing/schedule `{g3.get('routing_schedule_decision', {}).get('verdict')}`; calibration `{g3.get('calibration_check', {}).get('verdict')}`; optimization `{g3.get('optimization_degradation', {}).get('verdict')}`.")
        md += ["", "| Family | Contrast | mean | Bonf 95% CI | p_two_bonf | TOST p_bonf | equiv |",
               "|---|---|---:|---|---:|---:|---|"]
        for fam, d in g3.get("families", {}).items():
            for c in d["contrasts"]:
                s = c["stats"]
                md.append(f"| {fam} | {c['label']} | {fmt(s['mean'])} | {ci(s)} | {fmt(s['p_two_bonf'])} | {fmt(s['tost_p_bonf'])} | {fmt(s['equiv_bonf'])} |")
                add("gate3_family", f"{fam}|{c['label']}", "mean", s["mean"])
                add("gate3_family", f"{fam}|{c['label']}", "ci95_bonf", ci(s))
                add("gate3_family", f"{fam}|{c['label']}", "p_two_bonf", s["p_two_bonf"])
                add("gate3_family", f"{fam}|{c['label']}", "tost_p_bonf", s["tost_p_bonf"])
        md += ["", "### Selection diagnostics (new arms; primary cells)", "",
               "| Group | n | mean ep | median ep | ep1 frac | lr dist | scale>=32 frac | pen mode |",
               "|---|---:|---:|---:|---:|---|---:|---|"]
        for k, v in sorted(g3.get("selection_diagnostics", {}).items()):
            pm = max(v["pen_dist"].items(), key=lambda kv: kv[1]) if v["pen_dist"] else ("NA", 0)
            md.append(f"| {k} | {v['n']} | {fmt(v['epoch_mean'])} | {fmt(v['epoch_median'])} | {fmt(v['epoch1_frac'])} | {v['lr_dist']} | {fmt(v['scale_ge32_frac'])} | {pm[0]} ({pm[1]}) |")
            add("gate3_selection", k, "epoch_mean", v["epoch_mean"])
            add("gate3_selection", k, "epoch_median", v["epoch_median"])
            add("gate3_selection", k, "epoch1_frac", v["epoch1_frac"])
            add("gate3_selection", k, "scale_ge32_frac", v["scale_ge32_frac"])
        md += ["", "### Grid scale >= 32 selection frequencies", "", "| Arm | Domain/budget | frac >=32 |", "|---|---|---:|"]
        for k, v in sorted(g3.get("grid_limitation_decision", {}).get("selected_scale_ge32_frac", {}).items()):
            md.append(f"| {k.split('_')[0]}_{k.split('_')[1] if k.split('_')[1] != 'SHARED' else ''} | {'_'.join(k.split('_')[2:])} | {fmt(v)} |")
        md += ["", "### Calibration check", ""]
        for r in g3.get("calibration_check", {}).get("significant_raw_recovery_contrasts", []):
            md.append(f"- {r['family']} [{r['arm']} {r['kind']}]: raw mean `{fmt(r['raw_mean'])}` p_bonf `{fmt(r['raw_p_two_bonf'])}`; cal mean `{fmt(r['cal_stats']['mean'])}` p_bonf `{fmt(r['cal_stats']['p_two_bonf'])}`.")
        md += ["", "### Optimization/convergence groups triggering threshold", ""]
        for g in g3.get("optimization_degradation", {}).get("groups", []):
            if g.get("triggers_degradation"):
                md.append(f"- {g['group']}: n={g['n']} mean_ep={fmt(g['epoch_mean'])} median_ep={fmt(g['epoch_median'])} ep1_frac={fmt(g['epoch1_frac'])} lr={g.get('lr_dist', 'NA')}")
                add("gate3_opt_trigger", g["group"], "epoch1_frac", g["epoch1_frac"])
                add("gate3_opt_trigger", g["group"], "median_epoch", g["epoch_median"])

    # -------- Gate 4
    md += ["", "## Gate 4 — noise sensitivity (historical preservation + controlled semantics)", ""]
    if g4:
        md.append(f"- Status: `{g4.get('status')}`; parity `{g4.get('parity_HIST_REPLAY')}`; counts `{g4.get('counts', {}).get('new_files')}/360`.")
        md += ["", "### D_arch and slopes by condition (raw NLL; seed-level df=4; nominal 95% CI in summaries)", "",
               "| Condition | D_arch sigma0 | D_arch sigma1 | D_arch sigma2 | slope sigma{0,1,2} | drop sigma2-sigma0 |",
               "|---|---:|---:|---:|---:|---:|"]
        for cond in ("HIST", "OCC_SHARED", "IMG_SHARED", "STDVAR"):
            s = g4.get("summaries", {}).get(cond, {})
            if not s:
                continue
            def m(k):
                d = s[k]; return f"{fmt(d['mean'])} {ci(d, 4) if False else ''} p_bonf={fmt(d['p_two_bonf'])}"
            md.append(f"| {cond} | {m('D_sigma0.0')} | {m('D_sigma1.0')} | {m('D_sigma2.0')} | {m('slope_012')} | {m('drop_2_0')} |")
            for k in ("D_sigma0.0", "D_sigma1.0", "D_sigma2.0", "slope_012", "drop_2_0"):
                d = s[k]
                add("gate4_summary", f"{cond}|{k}", "mean", d["mean"])
                add("gate4_summary", f"{cond}|{k}", "ci95_nominal", str(d["ci95_nominal"]))
                add("gate4_summary", f"{cond}|{k}", "p_two_bonf", d["p_two_bonf"])
        hs = g4.get("summaries", {}).get("HIST", {})
        if hs.get("slope_full_5sigma"):
            md.append(f"- Historical full 5-sigma slope `{fmt(hs['slope_full_5sigma']['mean'])}` (nominal CI `{hs['slope_full_5sigma']['ci95_nominal']}`, p_bonf `{fmt(hs['slope_full_5sigma']['p_two_bonf'])}`); full drop `{fmt(hs['drop_2_0_full']['mean'])}`.")
            add("gate4_summary", "HIST|slope_full_5sigma", "mean", hs["slope_full_5sigma"]["mean"])
            add("gate4_summary", "HIST|drop_2_0_full", "mean", hs["drop_2_0_full"]["mean"])
        md += ["", "### F10/F11 noise families", "",
               "| Family | Contrast | mean | Bonf 95% CI | p_two_bonf | TOST p_bonf | equiv |",
               "|---|---|---:|---|---:|---:|---|"]
        for fam, d in g4.get("families", {}).items():
            for c in d["contrasts"]:
                s = c["stats"]
                md.append(f"| {fam} | {c['label']} | {fmt(s['mean'])} | {ci(s)} | {fmt(s['p_two_bonf'])} | {fmt(s['tost_p_bonf'])} | {fmt(s['equiv_bonf'])} |")
                add("gate4_family", f"{fam}|{c['label']}", "mean", s["mean"])
                add("gate4_family", f"{fam}|{c['label']}", "ci95_bonf", ci(s))
                add("gate4_family", f"{fam}|{c['label']}", "p_two_bonf", s["p_two_bonf"])
                add("gate4_family", f"{fam}|{c['label']}", "tost_p_bonf", s["tost_p_bonf"])
        ad = g4.get("attenuation_decision", {})
        md += ["", f"- Attenuation decision: `{ad}`"]
        md += ["", "### Accuracy / optimization by condition and sigma", "",
               "| Condition | Group | n | mean raw acc | mean ep | ep1 frac | lr dist | mean train-val NLL gap |",
               "|---|---|---:|---:|---:|---:|---|---:|"]
        for cond, gd in g4.get("accuracy_and_optimization", {}).items():
            for key, v in gd.items():
                md.append(f"| {cond} | {key} | {v['n']} | {fmt(v['mean_raw_acc'])} | {fmt(v['mean_epoch'])} | {fmt(v['epoch1_frac'])} | {v['lr_dist']} | {fmt(v['mean_train_val_nll_gap'])} |")
                add("gate4_acc_opt", f"{cond}|{key}", "mean_raw_acc", v["mean_raw_acc"])
                add("gate4_acc_opt", f"{cond}|{key}", "epoch1_frac", v["epoch1_frac"])
                add("gate4_acc_opt", f"{cond}|{key}", "mean_epoch", v["mean_epoch"])

    # write
    md_path = os.path.join(P, "A3_6R_AGGREGATE_TABLES.md")
    csv_path = os.path.join(P, "A3_6R_AGGREGATE_TABLES.csv")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["section", "key", "metric", "value"])
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", md_path, csv_path, "rows", len(rows))


if __name__ == "__main__":
    main()
