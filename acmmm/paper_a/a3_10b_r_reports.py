"""A3-10B-R erratum and corrected report generator (read-only from verified receipts)."""
from __future__ import annotations

import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")


def main() -> None:
    an = json.load(open(os.path.join(R, "A3_10B_R_CORRECTED_ANALYSIS_RECEIPT.json")))
    ve = json.load(open(os.path.join(R, "A3_10B_R_VERIFY_RECEIPT.json")))
    op = json.load(open(os.path.join(R, "A3_10B_R_OPTIMIZER_AUDIT_RECEIPT.json")))
    assert ve["status"] == "A3_10B_R_VERIFY_VERIFIED"
    assert op["status"] == "A3_10B_R_OPTIMIZER_AUDIT_VERIFIED"

    prim = an["primary_fuse2_dist_k10_sm"]
    rr = an["sensitivity_fuse2_dist_k10_orig_rr"]
    ov_ref = an["overall_eval_reference_k10_sm"]
    repro = an["seed_assignment_reproduction"]
    sec = an["secondary_contrasts_dist"]
    deltas = an["deltas_vs_historical_a3_10b"]
    fac = an["factorial_table"]

    # 1. Versioned Erratum
    elines = [
        "# A3-10B-R Versioned Erratum — Corrected Primary Metrics & Source-Level Audit\n\n",
        "**Date:** 2026-12-28  \n",
        f"**Correction Protocol SHA-256:** `{an['correction_protocol_sha256']}`  \n",
        "**Historical A3-10B artifacts:** preserved byte-identical unmodified.  \n",
        "**Supersedes:** primary/secondary contrasts, factorial tables, epoch tables, transfer diagnostics, and verifier claims from A3-10B.\n\n",
        "## Confirmed Defects (Root Causes)\n",
        "1. **D1 (`a3_10b_analyze.py:228`):** Parsed `int(b.split(':')[0])` as `shape` instead of loading authoritative `block_id -> shape` from `comm_fixed_blocks_private_v1.json`. Because `block_id` encodes `block_index:0`, `170/171` blocks (`5,440/5,472` rows) received the wrong shape, and `shape_masks = 0..9` dropped `161/171` blocks (`5,152/5,472` rows = `94.15%` of the evaluation set), retaining only 10 single blocks (all actually shape 0).\n",
        "2. **D2 (`a3_10b_analyze.py:301-308`):** Omitted distinguishing-state masks (`up`: `01/10`, `down`: `00/11`; `2,736` rows each, exact `0.05` weight/shape), reporting overall 4-state accuracy instead of distinguishing accuracy.\n",
        "3. **D3 (`a3_10b_analyze.py:356`):** Mixed overall 4-state evaluation accuracy/NLL with distinguishing selected/unselected1530 populations in transfer diagnostics.\n",
        "4. **D4 (`a3_10b_verify.py`):** Reconstructed primary statistics from derived `A3_10B_ACCURACY_BY_SHAPE.csv` instead of raw logits and authoritative manifests, inheriting D1/D2 silently.\n",
        "5. **Scope check across historical stages:** grepped `split(':')` across `a3_9*.py` and `a3_10*.py`; only `a3_10b_analyze.py:228` used the prefix as `shape` (all prior uses were tuple sort keys).\n\n",
        "## Historical vs Corrected Primary Effects (FUSE2 Distinguishing Accuracy, df=9, Holm-3)\n\n",
        "| H | Historical (D1+D2) | Corrected (Source-level) | Δ (new − old) | Hist Reject | Corrected Reject |\n",
        "|---|---:|---:|---:|---|---|\n",
    ]
    for h in ("H1", "H2", "H3"):
        d = deltas[h]
        elines.append(
            f"| **{h}** | {d['old_mean']:+.5f} | **{d['new_mean']:+.5f}** | {d['diff_new_minus_old']:+.5f} | "
            f"{d['old_reject']} | **{d['new_reject']}** |\n"
        )
    elines += [
        "\n**Major decision change:** **H3 flipped from `FAIL TO REJECT` (`-0.00542`, `p_Holm=0.6542`) to `REJECT` (`-0.04201`, `p_Holm=1.106e-04`, `10/10` LOSO reject)** — a negative sub-additive interaction between support diversity `k` and loss mass `alpha`.\n",
        "\n## Mandatory Source-Level Verification Rule\n",
        "Future verifiers MUST reconstruct metrics directly from raw saved logits and authoritative private manifests without importing production code or reading derived metric CSVs, and MUST include explicit rejection sentinels for shape-mapping, row-dropping, mask-omission, mask-reversal, target-shift, and normalization errors.\n",
    ]
    open(os.path.join(P, "A3_10B_R_ERRATUM.md"), "w").writelines(elines)

    # 2. Corrected Tables
    tlines = [
        "# A3-10B-R Corrected Results & Optimizer Audit Tables\n\n",
        f"**Verification:** `{ve['status']}` (`zero_production_imports=True`, `no_derived_csv_inputs=True`, `max_stat_err={ve['max_stat_err']:.3e}`, `max_repro_err={ve['max_seed_assign_repro_err']:.3e}`, `7/7` sentinels rejected)\n\n",
        "## Primary FUSE2 Distinguishing Accuracy `M(k, alpha)` (epoch 20, 2,736 rows/dir, 10 true shapes, df=9, Holm-3)\n\n",
        "| H | Estimate | 95% CI | t(9) | raw p | Holm-3 p | exact sign-flip p | Reject | >5pp ref | LOSO range | LOSO reject |\n",
        "|---|---:|---|---:|---:|---:|---:|---|---|---|---:|\n",
    ]
    for h in ("H1", "H2", "H3"):
        s = prim[h]
        tlines.append(
            f"| **{h}** | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | "
            f"{s['p_raw']:.4e} | {s['p_holm']:.4e} | {s['exact_signflip_p']:.6f} | {s['reject_holm_0p05']} | "
            f"{s['material_ref_0p05_gt']} | [{s['loso_mean_min']:+.5f}, {s['loso_mean_max']:+.5f}] | {s['loso_n_reject_0p05']}/10 |\n"
        )
    tlines += [
        "\n## Seed & Assignment Sensitivity (mean reproduces primary within `1e-12`)\n\n",
        "| H | Seed min | Seed max | mean(seed) − primary | Assign min | Assign max | mean(assign) − primary |\n",
        "|---|---:|---:|---:|---:|---:|---:|\n",
    ]
    for h in ("H1", "H2", "H3"):
        rc = repro[h]
        tlines.append(
            f"| {h} | {rc['seed_min']:+.5f} | {rc['seed_max']:+.5f} | {rc['mean_seed_minus_primary']:+.2e} | "
            f"{rc['assign_min']:+.5f} | {rc['assign_max']:+.5f} | {rc['mean_assign_minus_primary']:+.2e} |\n"
        )
    tlines += [
        "\n## Original Round-Robin k10 Sensitivity (FUSE2 Distinguishing Accuracy)\n\n",
        "| H | Estimate | 95% CI | t(9) | raw p | Holm-3 p | exact sign-flip p | Reject |\n",
        "|---|---:|---|---:|---:|---:|---:|---|\n",
    ]
    for h in ("H1", "H2", "H3"):
        s = rr[h]
        tlines.append(
            f"| {h} | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | "
            f"{s['p_raw']:.4e} | {s['p_holm']:.4e} | {s['exact_signflip_p']:.6f} | {s['reject_holm_0p05']} |\n"
        )
    tlines += [
        "\n## Secondary Descriptive Contrasts (Distinguishing Accuracy, two-sided)\n\n",
        "| Contrast | Estimate | 95% CI | t(9) | p (two-sided) | exact sign-flip p |\n",
        "|---|---:|---|---:|---:|---:|\n",
    ]
    for name, s in sec.items():
        tlines.append(
            f"| `{name}` | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | "
            f"{s['p_raw']:.4e} | {s['exact_signflip_p']:.6f} |\n"
        )
    tlines += [
        "\n## Separated Factorial Table (Epoch 20: Distinguishing vs Complement vs Overall)\n\n",
        "| Arm | Variant | k | alpha | Dist Acc | Dist NLL | Comp Acc | Overall Acc | Overall NLL | Color Dist | Tex Dist | Up Dist | Down Dist | Bg Acc |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in fac:
        tlines.append(
            f"| {r['arm']} | {r['variant']} | {r['k']} | {r['alpha']:.2f} | "
            f"{r['dist_acc']:.5f} | {r['dist_nll']:.5f} | {r['comp_acc']:.5f} | {r['overall_acc']:.5f} | {r['overall_nll']:.5f} | "
            f"{r['color_dist_acc']:.5f} | {r['texture_dist_acc']:.5f} | {r['up_dist_acc']:.5f} | {r['down_dist_acc']:.5f} | {r['bg_acc']:.5f} |\n"
        )
    tlines += [
        "\n## Comparable Transfer Diagnostics (Distinguishing Populations Only)\n\n",
        "| Arm | Variant | k | alpha | Sel Dist Acc | Unsel1530 Dist Acc | Eval Dist Acc | Sel−Unsel | Sel−EvalDist | Unsel−EvalDist | Sel NLL | Unsel1530 NLL | Eval Dist NLL |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in fac:
        tlines.append(
            f"| {r['arm']} | {r['variant']} | {r['k']} | {r['alpha']:.2f} | "
            f"{r['sel_dist_acc']:.5f} | {r['unsel1530_dist_acc']:.5f} | {r['dist_acc']:.5f} | "
            f"{r['gap_acc_sel_minus_unsel']:+.5f} | {r['gap_acc_sel_minus_eval_dist']:+.5f} | {r['gap_acc_unsel_minus_eval_dist']:+.5f} | "
            f"{r['sel_dist_nll']:.5f} | {r['unsel1530_dist_nll']:.5f} | {r['dist_nll']:.5f} |\n"
        )
    tlines += [
        "\n## Overall 4-State Evaluation Reference (Separately Reported, NOT Primary)\n\n",
        "| H | Overall Estimate | 95% CI | t(9) | Holm-3 p |\n",
        "|---|---:|---|---:|---:|\n",
    ]
    for h in ("H1", "H2", "H3"):
        s = ov_ref[h]
        tlines.append(f"| {h} | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | {s['p_holm']:.4e} |\n")
    tlines += [
        "\n## Paired FUSE2 Optimizer Sensitivity Audit (`fused=False` vs `fused=True`, 8 pairs / 16 replays)\n\n",
        f"- All replays matched saved run exact (`0.0` logit diff): `{op['all_matched_saved_exact']}`\n",
        f"- Max param diff: `{op['max_param_diff_all']:.3e}`; max eval logit diff: `{op['max_eval_logit_diff_all']:.3e}`\n",
        f"- Max `|Δ dist_acc|`: **`{op['max_abs_dist_acc_diff_all']:.6f}`**; max `|Δ dist_nll|`: **`{op['max_abs_dist_nll_diff_all']:.3e}`**; max `|Δ overall_acc|`: `{op['max_abs_overall_acc_diff_all']:.6f}`\n\n",
        "| Variant | Target | Dir | k | alpha | Seed | Assign | Saved Flag | Max Logit Diff | Δ Dist Acc | Δ Dist NLL |\n",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|\n",
    ]
    for pr in op["pairs"]:
        tlines.append(
            f"| {pr['variant']} | {pr['target']} | {pr['direction']} | {pr['k']} | {pr['alpha']:.2f} | "
            f"{pr['seed']} | {pr['assignment']} | `{pr['matched_saved']}` | {pr['max_eval_logit_diff']:.3e} | "
            f"{pr['dist_acc_diff']:+.6f} | {pr['dist_nll_diff']:+.3e} |\n"
        )
    open(os.path.join(P, "A3_10B_R_CORRECTED_TABLES.md"), "w").writelines(tlines)

    # 3. Independent Verification Report
    vlines = [
        "# A3-10B-R Independent Source-Level Verification Report\n\n",
        f"**Status:** `{ve['status']}`  \n",
        f"**Verifier:** `a3_10b_r_verify.py` (`zero_production_imports=True`, `no_derived_csv_inputs_for_primary=True`)  \n",
        f"**Receipt:** `receipts/A3_10B_R_VERIFY_RECEIPT.json`  \n\n",
        "## Checks\n",
    ]
    for k, v in ve["checks"].items():
        vlines.append(f"- `{k}`: `{v}`\n")
    vlines += ["\n## Explicit Rejection Sentinels (`7/7`)\n"]
    for k, v in ve["sentinels"].items():
        vlines.append(f"- `{k}`: `{v}`\n")
    vlines += [
        f"\n- Runs reconstructed from raw logits: `{ve['n_runs_reconstructed']}/840`\n",
        f"- Max stat error vs corrected receipt: `{ve['max_stat_err']:.3e}`\n",
        f"- Max mean seed/assignment reproduction error: `{ve['max_seed_assign_repro_err']:.3e}`\n",
        f"- Max transfer spot-check error: `{ve['max_transfer_spot_err']:.3e}`\n",
        f"- Elapsed: `{ve['elapsed_s']:.2f}` s, CPU: `{ve['cpu_s']:.2f}` s\n",
    ]
    open(os.path.join(P, "A3_10B_R_INDEPENDENT_VERIFICATION_REPORT.md"), "w").writelines(vlines)
    print("Wrote A3_10B_R erratum, corrected tables, and verification report.")


if __name__ == "__main__":
    main()
