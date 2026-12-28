"""Generate A3-9A public markdown tables/ledger from the verified audit receipt."""
from __future__ import annotations

import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
AUD = os.path.join(R, "A3_9A_AUDIT_RECEIPT.json")
st = json.load(open(AUD))


def val(x):
    if isinstance(x, float):
        return f"{x:.6g}"
    if isinstance(x, (dict, list)):
        return json.dumps(x, sort_keys=True)
    return str(x)


def write_claims():
    lines = ["# A3-9A Claim-to-Evidence Ledger", "",
             f"**Audit receipt:** `receipts/A3_9A_AUDIT_RECEIPT.json` ({st['status']}); {len(st['claim_ledger'])} entries. "
             "Each entry lists exact evidence paths, population, estimand, estimate, uncertainty, controls, qualification/correction, and independent audit verification.", ""]
    for e in st["claim_ledger"]:
        lines += [f"## {e['id']} — {e['stage']}", "",
                  f"- **Claim:** {e['claim']}",
                  f"- **Evidence paths:** " + "; ".join(f"`{p}`" for p in e["evidence_paths"]),
                  f"- **Population:** {e['population']}",
                  f"- **Estimand:** {e['estimand']}",
                  f"- **Estimate:** `{val(e['estimate'])}`",
                  f"- **Uncertainty:** {e['uncertainty']}",
                  f"- **Controls:** {e['controls']}",
                  f"- **Qualification / correction:** {e['qualification_or_correction']}",
                  f"- **Audit verification:** {val(e['audit_verification'])}", ""]
    open(os.path.join(P, "A3_9A_CLAIM_EVIDENCE_LEDGER.md"), "w").write("\n".join(lines) + "\n")


def write_boolean_diffs():
    B = st["boolean_functions"]["recon"]
    D = st["a3_8f_g_differences"]["recon"]
    lines = ["# A3-9A Boolean Function Enumeration and A3-8F/G Differences", "",
             "**Audit receipt:** `receipts/A3_9A_AUDIT_RECEIPT.json`; no training or new scoring.", "",
             "## 1. All 16 Boolean functions of (color_diff, texture_diff)", "",
             "State order `00,01,10,11`; truth table bits are function values at those states.", "",
             "| Truth | Name | Compat color support | Compat texture support | Compat pooled support | Compat full color | Compat full texture | Compat both full | Acc color | Acc texture | Mean acc |",
             "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|"]
    for r in B["rows"]:
        lines.append(f"| `{r['truth_table']}` | {r['name']} | {r['compatible_A3_8F_color_support']} | {r['compatible_A3_8F_texture_support']} | {r['compatible_A3_8F_pooled_support']} | {r['compatible_fully_crossed_color_target']} | {r['compatible_fully_crossed_texture_target']} | {r['compatible_fully_crossed_both_targets_same_function']} | {r['fully_crossed_color_accuracy']:.3f} | {r['fully_crossed_texture_accuracy']:.3f} | {r['fully_crossed_mean_accuracy']:.3f} |")
    amb = B["ambiguity"]
    lines += ["", "### Exact compatibility sets", ""]
    for k, v in B["sets"].items():
        lines.append(f"- **{k}** ({len(v)}): " + ", ".join(f"`{x}`" for x in v))
    lines += ["", "### AND/XNOR ambiguity and shared bounds", "",
              f"- AND truth `{amb['AND_truth']}` and XNOR truth `{amb['XNOR_truth']}` both fit A3-8F pooled support; they agree on states 01/10/11 and differ only on state 00 (absent from A3-8F). Pooled support compatible functions = {amb['pooled_support_count']}: {amb['pooled_support_functions']}.",
              f"- Full cross-target compatibility: color target only `color_diff` (0011), texture target only `texture_diff` (0101), same function for both = 0 functions.",
              f"- Max deterministic shared mean accuracy across the two fully crossed targets over all 16 functions = **{amb['max_shared_boolean_mean_accuracy']}**, attained by {amb['functions_attaining_max_75pct']}.",
              f"- Shared probabilistic mean NLL lower bound = **{amb['shared_probabilistic_min_mean_nll']:.12f}** = ln2/2 (`{amb['shared_probabilistic_ceiling_ln2_over_2']:.12f}`); shared mean utility ceiling = ln2/2.",
              f"- Historical A3-8F supports verified from manifests: {B['historical_rows']} rows, conjunction errors {B['historical_conjunction_errors']}; observed color labels {B['observed_color_label_map']}, texture labels {B['observed_texture_label_map']}; A3-8G block state counts {B['G_state_counts']}.",
              f"- Frozen A3-8F shared checkpoints on A3-8G blocks (from frozen receipt, no new scoring): {json.dumps(st['boolean_functions']['A3_8G_frozen_shared'], sort_keys=True)}", "",
              "## 2. Factual A3-8F vs A3-8G differences", "",
              "| Dimension | A3-8F | A3-8G |", "|---|---|---|",
              f"| Image inventory | Shared content cache 25,999 images; roles {D['image_inventory']['original_role_counts']}; used images by role {D['image_inventory']['A3_8F_images_by_role']}; {D['image_inventory']['A3_8F_rectangles_by_role']} rectangles | Same 25,999-image cache; used images by role {D['image_inventory']['A3_8G_images_by_role']}; {D['image_inventory']['A3_8G_blocks_by_role']} blocks |",
              f"| Role image overlap | A3-8F vs A3-8G within role: {D['image_inventory']['image_overlap_A3_8F_vs_A3_8G_within_role']}, total {D['image_inventory']['image_overlap_total']} | same |",
              f"| Standardization | fit unique images {D['image_inventory']['A3_8F_standardization_unique_fit_images']} | fit unique images {D['image_inventory']['A3_8G_standardization_unique_fit_images']}; mu max diff {D['image_inventory']['standardization_mu_max_abs_diff']:.6g}, sd max diff {D['image_inventory']['standardization_sd_max_abs_diff']:.6g} |",
              f"| Support / rows | {D['support_and_rows']['A3_8F_layout']}; total rows {D['support_and_rows']['A3_8F_total_rows']}, eval rows {D['support_and_rows']['A3_8F_eval_rows']} | {D['support_and_rows']['A3_8G_layout']}; total rows {D['support_and_rows']['A3_8G_total_rows']}, eval rows per target {D['support_and_rows']['A3_8G_eval_rows']} |",
              f"| Architecture | {D['architecture_and_supervision']['architecture']} | same |",
              f"| Supervision / models | {D['architecture_and_supervision']['A3_8F_supervision']}; {D['architecture_and_supervision']['A3_8F_models']} | {D['architecture_and_supervision']['A3_8G_supervision']}; {D['architecture_and_supervision']['A3_8G_models']} |",
              f"| Optimization | {D['optimization_and_budget']['protocol_hyperparameters']} | same |",
              f"| Budget / selected | candidates {D['optimization_and_budget']['A3_8F_candidates']}, selected {D['optimization_and_budget']['A3_8F_selected']}, summary {D['optimization_and_budget']['A3_8F_selected_summary']}, training elapsed {D['optimization_and_budget']['A3_8F_training_receipt_elapsed_s']} | candidates {D['optimization_and_budget']['A3_8G_candidates']}, selected {D['optimization_and_budget']['A3_8G_selected']}, summary {D['optimization_and_budget']['A3_8G_selected_summary']}, training elapsed {D['optimization_and_budget']['A3_8G_training_receipt_elapsed_s']} |",
              f"| Evaluation / endpoints | {D['evaluation_and_endpoints']['A3_8F_eval']}; verdict {D['evaluation_and_endpoints']['A3_8F_verdict']} | {D['evaluation_and_endpoints']['A3_8G_eval']}; verdict {D['evaluation_and_endpoints']['A3_8G_verdict']} |",
              "", "## 3. Reusable artifacts for a matched factorial experiment (inventory only; experiment NOT executed)", "",
              "| Path | Artifact | Bytes/files/hash |", "|---|---|---|"]
    for a in D["reusable_artifacts_for_matched_factorial"]:
        meta = a.get("bytes") or a.get("files") or a.get("sha256")
        lines.append(f"| `{a['path']}` | {a['artifact']} | {meta} |")
    open(os.path.join(P, "A3_9A_BOOLEAN_FUNCTIONS_AND_DIFFERENCES.md"), "w").write("\n".join(lines) + "\n")


def write_comparison():
    stages = st["stages"]
    lines = ["# A3-9A Consolidated Comparison Tables and Reconstruction Summary", "",
             f"**Audit status:** `{st['status']}`; starting HEAD `{st['starting_head']}`; CPU-only read-only audit; no training/new scoring/downloads/installs/sealed access.", "",
             "## 1. Stage contracts and verification status", "",
             "| Stage | Protocol file | SHA-256 (prefix) | Frozen seeds | Verification receipt status | Checks | Tampers | Audit reconstruction |",
             "|---|---|---|---|---|---:|---:|---|"]
    for s in "ABCDEFG":
        c = st["contracts"][s]
        lines.append(f"| {s} | `{c['protocol_path']}` | `{str(c['protocol_sha256'])[:12]}` | exact `{c['seeds_exact']}` | {c.get('verify_status')} | {c['verify_check_count']} | {c.get('tamper_count')} | `{stages[s]['all_ok']}` |")
    lines += ["", "## 2. Reconstructed headline results by stage", "",
              "| Stage | Key reconstructed results |", "|---|---|"]
    A = stages["A"]["recon"]; B = stages["B"]["recon"]; C = stages["C"]["recon"]; D = stages["D"]["recon"]
    E = stages["E"]["recon"]; F = stages["F"]["recon"]; G = stages["G"]["recon"]
    lines.append(f"| A3-8A | Support {A['support_info']['CACHED19_count']} cells (A3P14 {A['support_info']['A3P14_count']}); omitted {A['support_info']['missing_from_A3P14']}; LP seven/direct decisions matched 9/9 supports×tasks; uniform binary additive NLL {val(A['additive_nll'])}; strata maps {A['n_maps']} / feasible pairs {A['feasible_map_pairs']} / equal {A['equal_map_pairs']} / best min {A['best_min_count']} |")
    bpc = B["primary_contrasts"]
    lines.append(f"| A3-8B | ADD2−ADD7 mean {bpc['ADD2_minus_ADD7']['mean']:.6f} CI {val([round(x,6) for x in bpc['ADD2_minus_ADD7']['ci95_bonf']])} p_bonf {bpc['ADD2_minus_ADD7']['p_dir_bonf']:.4g} decision {bpc['ADD2_minus_ADD7']['decision']}; ADD2−ADD7_BIN {bpc['ADD2_minus_ADD7_BIN']['mean']:.6f} {bpc['ADD2_minus_ADD7_BIN']['decision']}; ADD7_BIN−ADD7 {bpc['ADD7_BIN_minus_ADD7']['mean']:.6f} {bpc['ADD7_BIN_minus_ADD7']['decision']}; shortcut acc {B['shortcut']['same_speaker_rule_acc']:.4f} vs best model {B['shortcut']['best_model_acc']:.4f} |")
    cm = C["metrics"]
    lines.append(f"| A3-8C | Primary quartets {C['manifest_stats']['primary']['quartets']}; witness {val(C['witness'])}; frozen A3-8B raw NLL " + "; ".join(f"{a} {cm[a+'_primary']['metrics']['raw']['nll']['mean']:.3f}" for a in ["ADD2","ADD7","ADD7_BIN","FUSE2","FUSE7"]) + " |")
    dm = D["metrics"]
    lines.append("| A3-8D | Primary raw U: " + "; ".join(f"{a} {dm[a]['raw']['u']['mean']:.4f}" + (f" ({dm[a]['raw']['u'].get('decision')})" if dm[a]['raw']['u'].get('decision') else "") for a in ["ADD2","ADD7","ADD7_BIN","FUSE2","FUSE7"]) + f"; ADD2 bound cells {D['add2_bounds']['n_speaker_role_seed']} violations {D['add2_bounds']['violations']} max U {D['add2_bounds']['max_u']:.3g} |")
    lines.append(f"| A3-8E | Random2000 max identity err {E['random2000']['max_identity_err']:.3g}; max D-pattern err {E['random2000']['max_D_pattern_err']:.3g}; additive max |C| {E['random2000']['additive_C_max']:.3g}, max U {E['random2000']['additive_max_U']:.6g}, min NLL {E['random2000']['additive_min_nll']:.6f}; fixtures {val(E['fixtures'])} |")
    fp = F["primary"]
    lines.append(f"| A3-8F | Raw U color {fp['color']['mean']:.6f} p_bonf {fp['color'].get('p_dir_bonf', fp['color'].get('p_bonf'))} decision {fp['color']['decision']}; texture {fp['texture']['mean']:.6f} p_bonf {fp['texture'].get('p_dir_bonf', fp['texture'].get('p_bonf'))} decision {fp['texture']['decision']}; ADD2 max |C| {F['add2']['max_abs_Cq']:.3g}, max group U {F['add2']['max_group_U']:.3g}; all 484 eval rects / 7,744 rows |")
    gm = G["primary"]
    lines.append(f"| A3-8G | P1 color U {gm['color_diff']['mean']:.6f} p_bonf {gm['color_diff']['p_dir_bonf']:.3g} {gm['color_diff']['decision']}; P2 texture U {gm['texture_diff']['mean']:.6f} p_bonf {gm['texture_diff']['p_dir_bonf']:.3g} {gm['texture_diff']['decision']}; P3 mean {gm['mean_above_ceiling']['mean']:.6f} p_bonf {gm['mean_above_ceiling']['p_dir_bonf']:.3g} {gm['mean_above_ceiling']['decision']}; reciprocal FUSE2 raw " + "; ".join(f"{t} U {G['reciprocal'][t]['raw']['u']:.4f} AUROC {G['reciprocal'][t]['raw']['auroc']:.4f}" for t in ["color_diff","texture_diff"]) + " |")
    lines += ["", "## 3. A3-8B primary/fusion contrasts reconstructed", "",
              "| Contrast | Mean | Bonferroni CI | p_two_bonf | Decision |", "|---|---:|---|---:|---|"]
    for k, c in stages["B"]["comparisons"].items():
        if k == "shortcut" or not isinstance(c, dict) or not isinstance(c.get("recomputed"), dict):
            continue
        rc = c["recomputed"]
        pval = rc.get("p_two_bonf", rc.get("p_dir_bonf"))
        lines.append(f"| {k} | {rc.get('mean'):.6f} | {val(rc.get('ci95_bonf'))} | {pval if pval is not None else float('nan'):.4g} | {rc.get('decision')} |")
    lines += ["", "## 4. Claim-to-evidence ledger", "",
              f"See `A3_9A_CLAIM_EVIDENCE_LEDGER.md` ({len(st['claim_ledger'])} entries, exact evidence paths/populations/estimands/uncertainty/controls/qualifications).", "",
              "## 5. Boolean functions and 8F/G differences", "",
              "See `A3_9A_BOOLEAN_FUNCTIONS_AND_DIFFERENCES.md` (all 16 Boolean functions, compatibility sets, AND/XNOR ambiguity, shared bounds, factual differences and reusable-artifact inventory).", "",
              "## 6. Discrepancies / unsupported-claim scopes", "",
              f"See `A3_9A_DISCREPANCIES_AND_UNSUPPORTED_CLAIMS.md` ({len(st['discrepancies'])} entries)."]
    open(os.path.join(P, "A3_9A_COMPARISON_TABLES.md"), "w").write("\n".join(lines) + "\n")


def write_discrepancies():
    st_disc = st["discrepancies"]
    lines = ["# A3-9A Discrepancies and Claim Qualifications", "",
             f"**Audit receipt:** `receipts/A3_9A_AUDIT_RECEIPT.json`; {len(st_disc)} entries. No literature/novelty/publication verdict or research redesign.", ""]
    for d in st_disc:
        lines += [f"## {d['id']} — {d['stage']} ({d['type']})", "",
                  d["description"], "",
                  "- **Evidence:** " + "; ".join(f"`{p}`" for p in d["evidence"]),
                  f"- **Status / resolution:** {d['status']}", ""]
    open(os.path.join(P, "A3_9A_DISCREPANCIES_AND_UNSUPPORTED_CLAIMS.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    write_claims(); write_boolean_diffs(); write_comparison(); write_discrepancies()
    print("wrote A3-9A markdown reports")
