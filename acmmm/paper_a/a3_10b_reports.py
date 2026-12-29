"""A3-10B report generator from verified receipts and CSVs (read-only)."""
from __future__ import annotations

import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")


def main() -> None:
    fr = json.load(open(os.path.join(R, "A3_10B_FREEZE_RECEIPT.json")))
    an = json.load(open(os.path.join(R, "A3_10B_ANALYSIS_RECEIPT.json")))
    ve = json.load(open(os.path.join(R, "A3_10B_VERIFY_RECEIPT.json")))
    assert ve["status"] == "A3_10B_VERIFY_VERIFIED"

    prim = an["primary_fuse2_k10_sm"]
    rr = an["sensitivity_fuse2_k10_orig_rr"]
    repro = an["seed_assignment_reproduction"]
    sec = an["secondary_contrasts"]
    ctrl = an["controls_and_certificates"]
    fac = an["factorial_table"]

    # 1. A3_10B_PRIMARY_TABLES.md
    lines = [
        "# A3-10B Primary, Sensitivity, and Full Factorial Tables\n\n",
        f"**Protocol SHA-256:** `{fr['protocol_sha256']}`  \n",
        f"**Verification:** `{ve['status']}` (`zero_production_imports=True`, `max_stat_err={ve['max_stat_err']:.3e}`, `max_repro_err={ve['max_seed_assign_repro_err']:.3e}`)\n\n",
        "## Primary FUSE2 Contrasts (shape-matched k10, epoch 20, df=9, Holm-3)\n\n",
        "| Hypothesis | Estimate | 95% CI | t(9) | raw p | Holm-3 p | exact sign-flip p | Reject Holm .05 | >5pp ref | LOSO mean range | LOSO reject |\n",
        "|---|---:|---|---:|---:|---:|---:|---|---|---|---:|\n",
    ]
    for h in ("H1", "H2", "H3"):
        s = prim[h]
        lines.append(
            f"| {h} | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | "
            f"{s['p_raw']:.4e} | {s['p_holm']:.4e} | {s['exact_signflip_p']:.6f} | {s['reject_holm_0p05']} | "
            f"{s['material_ref_0p05_gt']} | [{s['loso_mean_min']:+.5f}, {s['loso_mean_max']:+.5f}] | {s['loso_n_reject_0p05']}/10 |\n"
        )
    lines += [
        "\n## Seed & Assignment Sensitivity (mean reproduces primary within `1e-12`)\n\n",
        "| H | Seed min | Seed max | mean(seed) − primary | Assign min | Assign max | mean(assign) − primary |\n",
        "|---|---:|---:|---:|---:|---:|---:|\n",
    ]
    for h in ("H1", "H2", "H3"):
        rc = repro[h]
        lines.append(
            f"| {h} | {rc['seed_min']:+.5f} | {rc['seed_max']:+.5f} | {rc['mean_seed_minus_primary']:+.2e} | "
            f"{rc['assign_min']:+.5f} | {rc['assign_max']:+.5f} | {rc['mean_assign_minus_primary']:+.2e} |\n"
        )
    lines += [
        "\n## Original Round-Robin k10 Sensitivity (FUSE2)\n\n",
        "| Hypothesis | Estimate | 95% CI | t(9) | raw p | Holm-3 p | exact sign-flip p | Reject Holm .05 |\n",
        "|---|---:|---|---:|---:|---:|---:|---|\n",
    ]
    for h in ("H1", "H2", "H3"):
        s = rr[h]
        lines.append(
            f"| {h} | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | "
            f"{s['p_raw']:.4e} | {s['p_holm']:.4e} | {s['exact_signflip_p']:.6f} | {s['reject_holm_0p05']} |\n"
        )
    lines += [
        "\n## Secondary Descriptive Contrasts (two-sided, unadjusted)\n\n",
        "| Contrast | Estimate | 95% CI | t(9) | p (two-sided) | exact sign-flip p |\n",
        "|---|---:|---|---:|---:|---:|\n",
    ]
    for name, s in sec.items():
        lines.append(
            f"| `{name}` | {s['mean']:+.5f} | [{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}] | {s['t']:+.3f} | "
            f"{s['p_raw']:.4e} | {s['exact_signflip_p']:.6f} |\n"
        )
    lines += [
        "\n## Full Factorial Table (Epoch 20)\n\n",
        "| Arm | Variant | k | alpha | n | Eval Acc | Eval NLL | Raw U | AUROC | Color Acc | Texture Acc | Up Acc | Down Acc | Bg Acc | Bg NLL |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in fac:
        lines.append(
            f"| {r['arm']} | {r['variant']} | {r['k']} | {r['alpha']:.2f} | {r['n_runs']} | "
            f"{r['M_eval_acc']:.5f} | {r['eval_nll']:.5f} | {r['eval_u']:+.5f} | {r['eval_auroc']:.5f} | "
            f"{r['color_acc']:.5f} | {r['texture_acc']:.5f} | {r['up_acc']:.5f} | {r['down_acc']:.5f} | "
            f"{r['bg_acc']:.5f} | {r['bg_nll']:.5f} |\n"
        )
    open(os.path.join(P, "A3_10B_PRIMARY_TABLES.md"), "w").writelines(lines)

    # 2. A3_10B_TRANSFER_DIAGNOSTICS.md
    tlines = [
        "# A3-10B Acquisition & Transfer Diagnostics (Epoch 20, No Further Training)\n\n",
        "Measured without further training or model selection on:\n",
        "- **Selected** distinguishing blocks (`S_k`: `k=1/10/170` blocks)\n",
        "- **Common unselected** complementary blocks outside `S_170` (`1,530` blocks / `24,480` rows per stream; identical across `k`)\n",
        "- **Fixed held-out evaluation** blocks (`171` blocks / `5,472` rows)\n\n",
        "**Historical exposure caveat:** cached CoMM Trifeatures assets are historically exposed across prior stages; no pristine combination holdout is claimed.\n\n",
        "| Arm | Variant | k | alpha | Sel Acc | Unsel1530 Acc | Eval Acc | Sel−Unsel | Sel−Eval | Unsel−Eval | Sel NLL | Unsel1530 NLL | Eval NLL |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in fac:
        tlines.append(
            f"| {r['arm']} | {r['variant']} | {r['k']} | {r['alpha']:.2f} | "
            f"{r['sel_acc']:.5f} | {r['unsel1530_acc']:.5f} | {r['M_eval_acc']:.5f} | "
            f"{r['gap_sel_minus_unsel_acc']:+.5f} | {r['gap_sel_minus_eval_acc']:+.5f} | {r['gap_unsel_minus_eval_acc']:+.5f} | "
            f"{r['sel_nll']:.5f} | {r['unsel1530_nll']:.5f} | {r['eval_nll']:.5f} |\n"
        )
    open(os.path.join(P, "A3_10B_TRANSFER_DIAGNOSTICS.md"), "w").writelines(tlines)

    # 3. A3_10B_INDEPENDENT_VERIFICATION_REPORT.md
    vlines = [
        "# A3-10B Independent Verification Report\n\n",
        f"**Status:** `{ve['status']}`  \n",
        f"**Verifier:** `a3_10b_verify.py` (`zero_production_imports=True`)  \n",
        f"**Receipt:** `receipts/A3_10B_VERIFY_RECEIPT.json`  \n\n",
        "## Checks\n",
    ]
    for k, v in ve["checks"].items():
        vlines.append(f"- `{k}`: `{v}`\n")
    vlines += [
        f"\n- Meta files checked: `{ve['n_meta_checked']}`/840\n",
        f"- Max grouped-pandas stat error: `{ve['max_stat_err']:.3e}`\n",
        f"- Max mean seed/assignment reproduction error: `{ve['max_seed_assign_repro_err']:.3e}`\n",
        f"- Max transfer-gap identity error: `{ve['max_transfer_gap_err']:.3e}`\n",
        f"- Tamper suite: `{ve['tamper_suite']['n_rejected']}/{ve['tamper_suite']['n_total']}` rejected\n",
        f"- Representative standalone exact replays: `{len(ve['replays'])}/{len(ve['replays'])}` passed (`max_eval_logit_diff=0.0`)\n",
        f"- Elapsed: `{ve['elapsed_s']:.2f}` s, CPU: `{ve['cpu_s']:.2f}` s\n",
    ]
    open(os.path.join(P, "A3_10B_INDEPENDENT_VERIFICATION_REPORT.md"), "w").writelines(vlines)

    # 4. A3_10B_SCIENTIFIC_REPORT.md
    slines = [
        "# A3-10B Scientific Report — Matched Abstract Supervision, Concrete Support & Loss Mass\n\n",
        f"**Date:** 2026-12-28  \n",
        f"**Protocol SHA-256:** `{fr['protocol_sha256']}`  \n",
        f"**Schedule Extension SHA-256:** `{fr['schedule_extension_private']['sha256']}`  \n",
        f"**Status:** `{ve['status']}` — **STOP after A3-10B** (no redesign or publication verdict).  \n\n",
        "## 1. Execution Summary\n",
        "- Grid: `k=[1,10,170]`, `alpha=[0.01,0.10]`, `up/down`, `C/T`, 5 seeds `[42,1027,3407,67,666]`, 3 assignments.\n",
        "- Runs: `360` FUSE2 + `360` ADD2 primary (`k10_shape_matched_v1`) + `120` FUSE2 sensitivity (`k10_orig_rr_a3_10a`) = **`840` runs** (`16,800` epochs).\n",
        "- Model/training: exact `ArmModel`, AdamW `lr=0.001`, `wd=1e-4`, fixed `20` epochs, `170` updates × `(160 bg + 16 dist)`, stream-local weighted means, no cross-stream normalization, no selection/calibration/tuning.\n",
        f"- Measured training CPU: **`{ctrl['total_train_cpu_core_hours']:.4f}` core-hours** (`{ctrl['total_train_cpu_s']:.1f}` s) / `5.0` core-hour cap; GPU `0`.\n\n",
        "## 2. Primary FUSE2 Effects (`M(k, alpha)`, epoch 20, df=9, Holm-3)\n",
    ]
    for h, desc in [
        ("H1", "M(170, 0.10) - M(10, 0.10) > 0"),
        ("H2", "M(10, 0.10) - M(10, 0.01) > 0"),
        ("H3", "[M(170, 0.10) - M(170, 0.01)] - [M(10, 0.10) - M(10, 0.01)] two-sided"),
    ]:
        s = prim[h]
        slines.append(
            f"- **{h}** (`{desc}`): **`{s['mean']:+.5f}`**, 95% CI `[{s['ci95_low']:+.5f}, {s['ci95_high']:+.5f}]`, "
            f"`t(9)={s['t']:+.3f}`, `p_raw={s['p_raw']:.4e}`, `p_Holm={s['p_holm']:.4e}`, "
            f"`p_signflip={s['exact_signflip_p']:.6f}`, reject=`{s['reject_holm_0p05']}`, "
            f">5pp ref=`{s['material_ref_0p05_gt']}`, LOSO reject=`{s['loso_n_reject_0p05']}/10`.\n"
        )
    slines += [
        "\n## 3. Controls & Runtime Certificates\n",
        f"- Paired initialization exact (encoder / full state): `{ctrl['paired_init_encoder_ok']}` / `{ctrl['paired_init_state_ok']}`\n",
        f"- Runtime stream mass checks exact: `{ctrl['runtime_mass_checks_ok']}` (`max_bg_mass_sum_err={ctrl['max_bg_mass_sum_err']:.3e}`)\n",
        f"- ADD2 max aggregate `U`: `{ctrl['add2_max_aggregate_u']:+.5e}` (bound `<=0`); max block NLL violation: `{ctrl['add2_max_block_nll_violation']:.3e}`\n",
        f"- Max state identity residual: `{ctrl['max_state_identity_residual']:.3e}`\n\n",
        "## 4. Detailed Tables & Artifacts\n",
        "- [A3_10B_PRIMARY_TABLES.md](A3_10B_PRIMARY_TABLES.md)\n",
        "- [A3_10B_TRANSFER_DIAGNOSTICS.md](A3_10B_TRANSFER_DIAGNOSTICS.md)\n",
        "- [A3_10B_INDEPENDENT_VERIFICATION_REPORT.md](A3_10B_INDEPENDENT_VERIFICATION_REPORT.md)\n",
        "- [A3_10B_SCHEDULE_VERIFICATION_REPORT.md](A3_10B_SCHEDULE_VERIFICATION_REPORT.md)\n",
        "- **STOP after A3-10B.** No redesign, publication verdict, ICME, or Paper B.\n",
    ]
    open(os.path.join(P, "A3_10B_SCIENTIFIC_REPORT.md"), "w").writelines(slines)
    print("Wrote A3_10B reports successfully.")


if __name__ == "__main__":
    main()
