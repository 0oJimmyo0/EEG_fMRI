"""A3-10B-U report generator (read-only from verified receipts)."""
from __future__ import annotations

import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")


def main() -> None:
    fr = json.load(open(os.path.join(R, "A3_10B_U_FREEZE_RECEIPT.json")))
    an = json.load(open(os.path.join(R, "A3_10B_U_ANALYSIS_RECEIPT.json")))
    ve = json.load(open(os.path.join(R, "A3_10B_U_VERIFY_RECEIPT.json")))
    assert ve["status"] == "A3_10B_U_VERIFY_VERIFIED"

    prim = an["primary_uniform"]
    rr = an["sensitivity_orig_rr"]
    vm = an["vs_mixed_a3_10b_r"]
    repro = an["seed_assignment_reproduction"]
    sec = an["secondary_contrasts"]
    ps = an["paired_214_summary"]
    fac = an["factorial_table"]

    lines = [
        "# A3-10B-U Scientific Report & Tables — Uniform `AdamW(fused=True)` Replication\n\n",
        f"**Date:** 2026-12-28 · **Protocol SHA-256:** `{fr['protocol_sha256']}`  \n",
        f"**Verification:** `{ve['status']}` (`zero_production_imports=True`, `no_derived_csv_inputs=True`, `max_stat_err={ve['max_stat_err']:.3e}`, `max_repro_err={ve['max_seed_assign_repro_err']:.3e}`, `7/7` sentinels rejected)  \n",
        f"**Resources:** `214` new runs (`266` reused hash-verified) = **`480` uniform `fused=True` FUSE2 runs**; new train CPU **`{an['new_train_cpu_core_hours']:.4f}` core-hours** / `3.0` cap.\n\n",
        "## Primary Uniform FUSE2 Distinguishing Effects (epoch 20, 10 true shapes, df=9, Holm-3)\n\n",
        "| H | Uniform Estimate | 95% CI | t(9) | raw p | Holm-3 p | exact sign-flip p | Reject | >5pp | LOSO range (reject) |\n",
        "|---|---:|---|---:|---:|---:|---:|---|---|---|\n",
    ]
    for h in ("H1", "H2", "H3"):
        s = prim[h]
        lines.append(
            f"| **{h}** | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | "
            f"{s['p_raw']:.4e} | {s['p_holm']:.4e} | {s['exact_signflip_p']:.6f} | {s['reject_holm_0p05']} | "
            f"{s['material_ref_0p05_gt']} | [{s['loso_mean_min']:+.5f}, {s['loso_mean_max']:+.5f}] ({s['loso_n_reject_0p05']}/10) |\n"
        )
    lines += [
        "\n## Uniform (`A3-10B-U`) vs Mixed (`A3-10B-R`)\n\n",
        "| H | Mixed A3-10B-R | Uniform A3-10B-U | Δ (Uniform − Mixed) | Mixed Reject | Uniform Reject |\n",
        "|---|---:|---:|---:|---|---|\n",
    ]
    for h in ("H1", "H2", "H3"):
        d = vm[h]
        lines.append(f"| **{h}** | {d['mixed_a3_10b_r']:+.5f} | **{d['uniform_a3_10b_u']:+.5f}** | {d['diff_uniform_minus_mixed']:+.6f} | {d['mixed_reject']} | {d['uniform_reject']} |\n")
    lines += [
        "\n## All 214 Paired Changes (`fused=True` − `fused=False`)\n\n",
        f"- Pairs with `|Δ dist_acc| > 1e-12`: `{ps['n_nonzero_dist_acc_diff']}/214`\n",
        f"- Max `|logit_diff|`: `{ps['max_abs_logit_diff']:.3e}`\n",
        f"- Mean `Δ dist_acc`: `{ps['mean_dist_acc_diff']:+.6f}` · Max `|Δ dist_acc|`: `{ps['max_abs_dist_acc_diff']:.6f}`\n",
        f"- Mean `Δ dist_nll`: `{ps['mean_dist_nll_diff']:+.3e}` · Max `|Δ dist_nll|`: `{ps['max_abs_dist_nll_diff']:.3e}`\n\n",
        "## Original Round-Robin k10 Sensitivity (Uniform `fused=True`)\n\n",
        "| H | Estimate | 95% CI | t(9) | Holm-3 p | exact sign-flip p | Reject |\n",
        "|---|---:|---|---:|---:|---:|---|\n",
    ]
    for h in ("H1", "H2", "H3"):
        s = rr[h]
        lines.append(f"| {h} | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | {s['p_holm']:.4e} | {s['exact_signflip_p']:.6f} | {s['reject_holm_0p05']} |\n")
    lines += [
        "\n## Seed & Assignment Ranges\n\n",
        "| H | Seed min | Seed max | mean(seed)−primary | Assign min | Assign max | mean(assign)−primary |\n",
        "|---|---:|---:|---:|---:|---:|---:|\n",
    ]
    for h in ("H1", "H2", "H3"):
        rc = repro[h]
        lines.append(f"| {h} | {rc['seed_min']:+.5f} | {rc['seed_max']:+.5f} | {rc['mean_seed_minus_primary']:+.2e} | {rc['assign_min']:+.5f} | {rc['assign_max']:+.5f} | {rc['mean_assign_minus_primary']:+.2e} |\n")
    lines += [
        "\n## Descriptive H1/H2/H3 by Direction\n\n",
        "| Direction | H1 | H2 | H3 |\n",
        "|---|---:|---:|---:|\n",
    ]
    for d in ("up", "down"):
        bd = an["by_direction_descriptive"][d]
        lines.append(f"| {d} | {bd['H1']['mean']:+.5f} | {bd['H2']['mean']:+.5f} | {bd['H3']['mean']:+.5f} |\n")
    lines += [
        "\n## Descriptive H1/H2/H3 by Recorded Epoch\n\n",
        "| Epoch | H1 | H2 | H3 |\n",
        "|---:|---:|---:|---:|\n",
    ]
    for ep in ("1", "2", "5", "10", "20"):
        be = an["by_epoch_descriptive"][ep]
        lines.append(f"| {ep} | {be['H1']['mean']:+.5f} | {be['H2']['mean']:+.5f} | {be['H3']['mean']:+.5f} |\n")
    lines += [
        "\n## Secondary Descriptive Contrasts\n\n",
        "| Contrast | Estimate | 95% CI | t(9) | p (two-sided) |\n",
        "|---|---:|---|---:|---:|\n",
    ]
    for name, s in sec.items():
        lines.append(f"| `{name}` | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | {s['p_raw']:.4e} |\n")
    lines += [
        "\n## Factorial & Comparable Transfer Table (Uniform `fused=True` FUSE2, Epoch 20)\n\n",
        "| Variant | k | alpha | Dist Acc | Dist NLL | Comp Acc | Comp NLL | Overall Acc | Sel Dist | Unsel1530 | Sel−Unsel | Sel−EvalDist | Unsel−EvalDist | Bg Acc |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in fac:
        lines.append(
            f"| {r['variant']} | {r['k']} | {r['alpha']:.2f} | {r['dist_acc']:.5f} | {r['dist_nll']:.5f} | "
            f"{r['comp_acc']:.5f} | {r['comp_nll']:.5f} | {r['overall_acc']:.5f} | {r['sel_dist_acc']:.5f} | "
            f"{r['unsel1530_dist_acc']:.5f} | {r['gap_acc_sel_minus_unsel']:+.5f} | {r['gap_acc_sel_minus_eval_dist']:+.5f} | "
            f"{r['gap_acc_unsel_minus_eval_dist']:+.5f} | {r['bg_acc']:.5f} |\n"
        )
    lines.append("\n**STOP after A3-10B-U.** No redesign, new experiments, ICME, or Paper B.\n")
    open(os.path.join(P, "A3_10B_U_SCIENTIFIC_REPORT.md"), "w").writelines(lines)
    print("Wrote A3_10B_U_SCIENTIFIC_REPORT.md")


if __name__ == "__main__":
    main()
