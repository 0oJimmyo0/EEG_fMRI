"""Generate A3-9C concise public reports/tables/CSV from verified receipts."""
from __future__ import annotations

import csv
import json
import os

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
RES = os.path.join(R, "A3_9C_RESULTS_RECEIPT.json")
TRAIN = os.path.join(R, "A3_9C_TRAINING_RECEIPT.json")
VER = os.path.join(R, "A3_9C_VERIFY_RECEIPT.json")
DESIGNS = ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
PRIMARY = "unrestricted_intensity_slot_sentence"
SENSITIVITY = "xx_slot_sentence"
ARMS = ["ADD2", "FUSE2"]
SEEDS = [42, 1027, 3407, 67, 666]
Q = ["q0", "q0.1", "q0.25", "q0.5", "q0.75", "q0.9", "q1"]
QVAL = {"q0": 0.0, "q0.1": 0.1, "q0.25": 0.25, "q0.5": 0.5, "q0.75": 0.75, "q0.9": 0.9, "q1": 1.0}


def f(x, n=4):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        return f"{x:.{n}f}"
    return str(x)


def write_md(path, parts):
    open(path, "w").write("\n".join(x.rstrip("\n") for x in parts) + "\n")


def main():
    res = json.load(open(RES)); tr = json.load(open(TRAIN)); ver = json.load(open(VER))
    qt = res["q_response_tables"]
    # ---------- q-response tables + CSV
    lines = []
    lines.append("# A3-9C Q-Response, State and Secondary Tables\n")
    lines.append(f"**Status:** `{res['status']}` / `{ver['status']}`  \n**Protocol SHA-256:** `{res['protocol_sha256']}`  \n**Scope:** fixed-budget epoch-20 raw mismatch logits on fixed development assessment; equal-block evaluation (16 rows/block). Means and sample SD across 5 seeds.\n")
    lines.append("## Table 1. Fixed-budget evaluation q-response (primary + sensitivity designs, ADD2/FUSE2, seed mean ± SD)\n")
    lines.append("| Design | Arm | q | U_E | NLL_E | AUROC_E | Acc_E | U_S | NLL_S | U_1-S | DE_raw | DS_raw | DES_raw |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    csv_rows = []
    for d in DESIGNS:
        for arm in ARMS:
            for q in Q:
                t = qt[d][arm][q]
                def ms(k):
                    return f"{t[k]['mean']:.4f} ± {t[k]['std']:.4f}"
                lines.append(f"| {d} | {arm} | {QVAL[q]:g} | {ms('U_E')} | {ms('nll_E')} | {ms('auroc_E')} | {ms('acc_E')} | {ms('U_S')} | {ms('nll_S')} | {ms('U_1-S')} | {ms('DE_raw')} | {ms('DS_raw')} | {ms('DES_raw')} |\n")
                csv_rows.append({"design": d, "arm": arm, "q": QVAL[q], **{k: t[k]["mean"] for k in ["U_E", "nll_E", "auroc_E", "acc_E", "bal_acc_E", "U_S", "nll_S", "U_1-S", "nll_1-S", "auroc_S", "acc_S", "bal_acc_S", "DE_raw", "DS_raw", "DES_raw", "DE_half", "DS_half", "DES_half", "U_E_agreement", "U_E_conflict", "U_S_agreement", "U_S_conflict", "p_agreement", "p_conflict"]}, **{k + "_sd": t[k]["std"] for k in ["U_E", "nll_E", "auroc_E", "acc_E", "U_S", "NLL_S" if False else "nll_S", "DE_raw", "DS_raw", "DES_raw"]}})
    with open(os.path.join(P, "A3_9C_Q_RESPONSE_TABLES.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys())); w.writeheader(); w.writerows(csv_rows)
    lines.append("\n## Table 2. Fixed-budget state means (raw logits per state; seed mean ± SD) and predicted probabilities\n")
    lines.append("| Design | Arm | q | m00 | m01 | m10 | m11 | p00 | p01 | p10 | p11 | DE_raw | DS_raw | DES_raw |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for d in DESIGNS:
        for arm in ARMS:
            for q in Q:
                t = qt[d][arm][q]; st = t["state_table"]
                lines.append(f"| {d} | {arm} | {QVAL[q]:g} | " + " | ".join(f"{st[k]['m_raw_mean']:.4f} ± {st[k]['m_raw_std']:.4f}" for k in ["00", "01", "10", "11"]) + " | " + " | ".join(f"{st[k]['pred_p_mean']:.4f}" for k in ["00", "01", "10", "11"]) + f" | {t['DE_raw']['mean']:.4f} | {t['DS_raw']['mean']:.4f} | {t['DES_raw']['mean']:.4f} |\n")
    lines.append("\nEmpirical state frequencies are exactly 0.25/0.25/0.25/0.25 for every evaluation support by construction.\n")
    lines.append("\n## Table 3. Agreement (E=S states 00,11) vs conflict (E!=S states 01,10) performance (seed mean)\n")
    lines.append("| Design | Arm | q | U_E agree | U_E conflict | U_S agree | U_S conflict | Acc_E agree | Acc_E conflict | Acc_S agree | Acc_S conflict | mean p agree | mean p conflict |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for d in DESIGNS:
        for arm in ARMS:
            for q in Q:
                t = qt[d][arm][q]
                lines.append(f"| {d} | {arm} | {QVAL[q]:g} | {f(t['U_E_agreement']['mean'])} | {f(t['U_E_conflict']['mean'])} | {f(t['U_S_agreement']['mean'])} | {f(t['U_S_conflict']['mean'])} | {f(t['acc_E_agreement']['mean'])} | {f(t['acc_E_conflict']['mean'])} | {f(t['acc_S_agreement']['mean'])} | {f(t['acc_S_conflict']['mean'])} | {f(t['p_agreement']['mean'])} | {f(t['p_conflict']['mean'])} |\n")
    lines.append("\n## Table 4. Secondary continuation to epoch 100 with historical A3-8D source-select selection + source-assess temperature (descriptive, separate from fixed budget)\n")
    lines.append("| Design | Arm | q | selected epoch mean (min–max) | temperature mean (min–max) | raw U_E | calibrated U_E | calibrated NLL_E | calibrated AUROC_E | calibrated Acc_E |\n|---|---|---:|---|---:|---:|---:|---:|---:|---:|\n")
    for d in DESIGNS:
        for arm in ARMS:
            for q in Q:
                s = res["secondary_summary"][d][arm][q]
                lines.append(f"| {d} | {arm} | {QVAL[q]:g} | {s['selected_epoch_mean']:.2f} ({s['selected_epoch_min']}–{s['selected_epoch_max']}) | {s['temperature_mean']:.3f} ({s['temperature_min']:.3f}–{s['temperature_max']:.3f}) | {f(s['raw_U_E_mean'])} | {f(s['cal_U_E_mean'])} | {f(s['cal_NLL_E_mean'])} | {f(s['cal_AUROC_E_mean'])} | {f(s['cal_acc_E_mean'])} |\n")
    lines.append("\n## Table 5. Learning-curve checkpoints (seed mean; full epoch histories in private run metadata)\n")
    lines.append("| Design | Arm | q | epoch | train loss | select NLL |\n|---|---|---|---:|---:|---:|\n")
    for d in [PRIMARY]:
        for arm in ARMS:
            for q in ["q0", "q0.5", "q1"]:
                lc = res["learning_curves_summary"][d][arm][q]
                for i, ep in enumerate(lc["epochs"]):
                    if ep in [1, 2, 5, 10, 20, 50, 100]:
                        lines.append(f"| {d} | {arm} | {QVAL[q]:g} | {ep} | {lc['train_loss_mean'][i]:.4f} | {lc['select_nll_mean'][i]:.4f} |\n")
    write_md(os.path.join(P, "A3_9C_Q_RESPONSE_TABLES.md"), lines)

    # ---------- primary contrasts report + CSV
    lines = []
    lines.append("# A3-9C Primary Fixed-Budget FUSE2 Contrasts\n")
    lines.append(f"**Status:** `{res['status']}` / `{ver['status']}`  \n**Design:** primary `{PRIMARY}`; fixed-budget FUSE2 epoch-20 raw logits; evaluation `development_assess`; equal-block; G=14 evaluation speakers; delete-one-speaker jackknife t with df=G-1=13; Holm-3 one-sided.\n")
    lines.append("Definitions: H1 `DS(0)-DS(1)>0`; H2 `UE(0.5)-[UE(0)+UE(1)]/2>0`; H3 `UE(0.5)>0`. DS_raw from raw state means; UE=ln2-NLL_E block-equal. Primary inferential statistic uses full seed-averaged block contrast / delete-one-speaker jackknife SE; bias-corrected jackknife estimate also reported.\n")
    lines.append("\n## Primary design — inferential summary (Holm-3 one-sided alpha 0.05)\n")
    lines.append("| Hypothesis | Effect (full) | Jackknife SE | t (df=13) | raw one-sided p | Holm p | Reject Holm 0.05 | Bias-corrected jackknife effect | LOO range | Seed min–max | Positive blocks |\n|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|\n")
    for H in ["H1", "H2", "H3"]:
        c = res["primary_contrasts"]["contrasts"][H]; h = res["primary_contrasts"]["holm3"]
        lines.append(f"| {H} | {c['theta_full']:.6f} | {c['jackknife_se']:.6f} | {c['t_full']:.4f} | {c['p_one_sided']:.6f} | {h['holm_p'][H]:.6f} | {h['reject_0.05'][H]} | {c['theta_bias_corrected_jackknife']:.6f} | [{c['loo_min']:.6f}, {c['loo_max']:.6f}] | [{c['seed_min']:.6f}, {c['seed_max']:.6f}] | {c['block_positive_count']}/{res['primary_contrasts']['n_blocks']} |\n")
    lines.append("\n### Per-seed paired effects (seed mean over evaluation blocks)\n\n| Seed | H1 | H2 | H3 |\n|---:|---:|---:|---:|\n")
    for s in SEEDS:
        lines.append(f"| {s} | {res['primary_contrasts']['contrasts']['H1']['per_seed_effects'][str(s)]:.6f} | {res['primary_contrasts']['contrasts']['H2']['per_seed_effects'][str(s)]:.6f} | {res['primary_contrasts']['contrasts']['H3']['per_seed_effects'][str(s)]:.6f} |\n")
    lines.append("\n### Leave-one-speaker-out ranges (speaker indices anonymized 1..14; full values in receipt/private)\n\n| Hypothesis | LOO min (speaker idx) | LOO max (speaker idx) | LOO range | LOO values |\n|---|---:|---:|---:|---|\n")
    for H in ["H1", "H2", "H3"]:
        c = res["primary_contrasts"]["contrasts"][H]
        vals = ", ".join(f"{x:.4f}" for x in c["loo_speaker_values"])
        lines.append(f"| {H} | {c['loo_min']:.6f} ({c['loo_speaker_min_index']}) | {c['loo_max']:.6f} ({c['loo_speaker_max_index']}) | {c['loo_range']:.6f} | {vals} |\n")
    lines.append("\nInterpretation boundaries: none of H1/H2/H3 has Holm-adjusted one-sided p<0.05; H3 point estimate is strongly negative (fixed 20-epoch FUSE2 overfits/overconfidently miscalibrated). Small G=14 and dyadic/block dependence; rows, blocks and seeds are not treated as independent population units; LOO and seed ranges reported. Paired block-level values (seed-averaged) are in `A3_9C_PRIMARY_BLOCK_CONTRASTS.csv`; full per-seed block values are in the private analysis artifact.\n")
    # write block CSV primary + sensitivity descriptive
    with open(os.path.join(P, "A3_9C_PRIMARY_BLOCK_CONTRASTS.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["block_index", "H1_DS0_minus_DS1", "H2_UE05_minus_avg_UE0_UE1", "H3_UE05"])
        for i in range(res["primary_contrasts"]["n_blocks"]):
            w.writerow([i + 1] + [f"{res['primary_contrasts']['contrasts'][H]['block_seed_averaged'][i]:.10f}" for H in ["H1", "H2", "H3"]])
    lines.append("\n## Sensitivity design — descriptive contrasts only (no primary inference/Holm claim)\n")
    lines.append("| Hypothesis | Effect (full) | Jackknife SE | t (df=13) | raw one-sided p | Reject Holm 0.05 | Bias-corrected effect | LOO range | Seed min–max | Positive blocks |\n|---|---:|---:|---:|---:|---|---:|---|---|---:|\n")
    for H in ["H1", "H2", "H3"]:
        c = res["sensitivity_contrasts_descriptive"]["contrasts"][H]
        rej = res["sensitivity_contrasts_descriptive"]["holm3"]["reject_0.05"][H]
        lines.append(f"| {H} | {c['theta_full']:.6f} | {c['jackknife_se']:.6f} | {c['t_full']:.4f} | {c['p_one_sided']:.6f} | {rej} | {c['theta_bias_corrected_jackknife']:.6f} | [{c['loo_min']:.6f}, {c['loo_max']:.6f}] | [{c['seed_min']:.6f}, {c['seed_max']:.6f}] | {c['block_positive_count']}/{res['sensitivity_contrasts_descriptive']['n_blocks']} |\n")
    write_md(os.path.join(P, "A3_9C_PRIMARY_CONTRASTS_TABLE.md"), lines)

    # ---------- controls & discrepancies
    lines = []
    lines.append("# A3-9C Controls, Identities and Discrepancies\n")
    lines.append(f"**Status:** `{res['status']}` / `{ver['status']}`\n")
    lines.append("## 1. Identity verification and specification discrepancy\n")
    idr = res["identities"]
    lines.append(f"- Raw state means `m_es=mean(s|state)` and `DE=(m10+m11-m00-m01)/2`, `DS=(m01+m11-m00-m10)/2`, `DES=m11-m10-m01+m00`, with uniform fully crossed states p=1/4: exact algebra gives `UE-US=(m10-m01)/4=(DE_raw-DS_raw)/4`. Observed max abs residual `{idr['max_abs_residual_raw_div4']:.3e}` over all runs (tolerance `{idr['tolerance']}`) — **raw /4 identity holds**.\n- The requested identity `UE-US=(DE-DS)/2` **does not hold for raw-logit state means**: observed max abs residual `{idr['max_abs_residual_raw_requested_div2']:.3f}` (fails by exact factor 2); it holds for centered half-logit state means `m_half=m_raw/2`, max residual `{idr['max_abs_residual_half_div2']:.3e}`. This is recorded as a specification discrepancy; both raw and half-scaled state effects are saved in the receipt.\n")
    lines.append("## 2. ADD2 additive control\n")
    a = res["additive_ADD2_checks"]
    lines.append(f"- 70 ADD2 runs (2 designs × 7 q × 5 seeds, fixed budget epoch20): `UE` range [{a['min_UE']:.6f}, {a['max_UE']:.6f}] — **UE<=0 pass**; max |DE_raw|={a['max_abs_DE_raw']:.3e}, max |DS_raw|={a['max_abs_DS_raw']:.3e}, max |DES_raw|={a['max_abs_DES_raw']:.3e} (tolerance {a['tolerance']}) — **DE=DS=DES=0 within tolerance pass**; 0/70 violations. Half-scaled max effects also <=4.3e-9.\n")
    lines.append("## 3. Speaker positive control (FUSE2 predicting S, q=0.5 training supports, fixed 20-epoch protocol)\n")
    lines.append("| Design | Seed | Dev U_S | Dev NLL_S | Dev AUROC_S | Dev Acc_S | Dev BalAcc_S | Select U_S | Assess U_S |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for d in DESIGNS:
        for s in SEEDS:
            r = res["speaker_positive_control"]["per_seed_all_roles"][d][str(s)]["roles"]
            dev = r["development_assess"]
            lines.append(f"| {d} | {s} | {dev['U_S']:.4f} | {dev['nll_S']:.4f} | {dev['auroc_S']:.4f} | {dev['acc_S']:.4f} | {dev['bal_acc_S']:.4f} | {r['source_select']['U_S']:.4f} | {r['source_assess']['U_S']:.4f} |\n")
    lines.append("\n**Discrepancy/control finding:** the speaker positive control is **not positive**: dev U_S mean is negative (-0.0917 primary, -0.0836 sensitivity), AUROC_S is near chance (.5125/.5183), and accuracy_S ~.512; training overfits and returns overconfident raw logits. It fails to demonstrate speaker-mismatch learnability under the fixed 20-epoch budget; do not interpret as evidence of speaker-rule success.\n")
    lines.append("## 4. Fixed-budget overfitting / secondary separation\n")
    lines.append("- Fixed-budget FUSE2 at epoch 20 has tiny train losses and strongly overconfident/overfit development logits: primary-design UE(q=.5) = -0.9112 (seed range [-0.9635,-0.8355]), AUROC_E ~0.648; ADD2 is near chance with tiny logits (train loss ~0.697).\n- Secondary continuation to epoch 100 with historical A3-8D source-select selection chooses epoch 2 for FUSE2 in all design/q cells (primary raw UE 0.0226–0.0246; calibrated UE 0.0267–0.0283; AUROC_E ~0.648); ADD2 selects epochs ~40–66 and tiny-logit temperatures hit the logT=3 upper bound (T≈20.0855); secondary is descriptive and separate from fixed-budget primary inference. No post-hoc tuning.\n")
    lines.append("## 5. Other discrepancies / limitations\n")
    lines.append("- Primary fixed-budget H1/H2/H3 all fail Holm-3: H1 0.00357 (p .489, Holm .979); H2 0.00758 (p .286, Holm .859); H3 -0.9112 (p≈1, Holm 1; opposite-significant). H1/H2 seed ranges straddle zero; H3 negative in every seed and LOO range [-.951,-.843].\n- Sensitivity descriptive contrasts all non-significant (H1 .0221 p .409; H2 -.0031 p .586; H3 -.6369 p 1).\n- Small G=14 evaluation speakers and dyadic/shared-speaker block dependence; jackknife t reference is approximate; rows/blocks/seeds are not treated as independent population units; no row/block/seed iid inference.\n- Cached CREMA-D features historically exposed; no causal/model-learnability/publication claim. All non-primary comparisons descriptive; no post-hoc tuning.\n- Parallel training receipt race: one process log observed 149/150 runs briefly while another wrote final receipt; final training receipt has 150/150 complete runs and artifact hashes independently verified. No run/artifact lost.\n")
    write_md(os.path.join(P, "A3_9C_CONTROLS_AND_DISCREPANCIES.md"), lines)

    # ---------- scientific report
    lines = []
    lines.append("# A3-9C Controlled Interaction Learning Report\n")
    lines.append(f"**Date:** 2026-12-27  \n**Branch / starting HEAD:** `codex/acmmm-audit` / `f2085795174eaa73f0d0c1689a4476170a3fef9e`  \n**Frozen protocol SHA-256:** `{res['protocol_sha256']}` (committed before training at `b274f787...`)  \n**Status:** `A3_9C_ANALYSIS_VERIFIED` + `A3_9C_VERIFY_VERIFIED` (13/13 checks; 5/5 exact training replays 0.0; 12/12 tamper rejects)\n")
    lines.append("\n## 1. Setup and frozen protocol\n")
    lines.append("- Primary design `unrestricted_intensity_slot_sentence`; sensitivity `xx_slot_sentence`; exact A3-9B-R manifests, q grid `[0,.10,.25,.50,.75,.90,1]`, nested seed assignments and fixed fully crossed nontraining roles verified before training (preflight `A3_9C_PREFLIGHT_VERIFIED`).\n- 150 CPU-only runs: 140 main (2 designs × 2 arms ADD2/FUSE2 × 7 q × 5 seeds; E target, 100 epochs with epoch-20 fixed state and secondary historical selection/calibration) + 10 speaker positive control (FUSE2 predicting S at q=.5, both designs ×5 seeds, 20 epochs). A3-8B ArmModel reused; source_train-only standardization; paired initialization/minibatches across q within design; AdamW lr=.001, batch256, wd1e-4; no GPU/ downloads/installs/sealed.\n")
    lines.append("\n## 2. Fixed-budget q-response summary (full tables in `A3_9C_Q_RESPONSE_TABLES.md`)\n")
    lines.append("- ADD2 is additive/null everywhere: primary UE ~ -0.001, AUROC ~.50, DE=DS=DES≈0 (max 8.5e-9), secondary near chance; additive ceiling passed.\n- FUSE2 at epoch 20 is severely overfit/overconfident: primary UE from -0.975 (q0) to -0.863 (q1), AUROC_E ~.644–.650, accuracy ~.602–.609; sensitivity UE -0.619 to -0.653; FUSE2 fixed-budget raw utility is **negative**, not positive. Agreement/conflict and state tables show large positive DE_raw (~2.22 primary,1.84 sensitivity) and negative DS_raw (~-0.19..-0.36) with huge magnitude penalty; raw state-mean identity is exact at /4 convention (see controls/discrepancies).\n- Secondary (historical selection/calibration, clearly separate) selects epoch 2 for FUSE2 across all q/designs (primary raw UE .0226–.0246, calibrated UE .0267–.0283, AUROC_E ~.648); ADD2 selects late epochs with tiny logits and saturated temperature T≈20.0855. Selection/calibration do not rescue fixed-budget results; secondary only descriptive.\n")
    lines.append("\n## 3. Primary fixed-budget FUSE2 contrasts (primary design; Holm-3)\n")
    lines.append("| H | Full effect | Jackknife SE | t(df13) | raw one-sided p | Holm p | Reject 0.05 | LOO range | Seed range |\n|---|---:|---:|---:|---:|---:|---|---:|---|\n")
    for H in ["H1", "H2", "H3"]:
        c = res["primary_contrasts"]["contrasts"][H]; h = res["primary_contrasts"]["holm3"]["holm_p"][H]
        lines.append(f"| {H} | {c['theta_full']:.5f} | {c['jackknife_se']:.5f} | {c['t_full']:.3f} | {c['p_one_sided']:.4f} | {h:.4f} | {res['primary_contrasts']['holm3']['reject_0.05'][H]} | [{c['loo_min']:.4f},{c['loo_max']:.4f}] | [{c['seed_min']:.4f},{c['seed_max']:.4f}] |\n")
    lines.append("\nAll three primary hypotheses are **not supported** after Holm-3; H3 is strongly negative (opposite direction). Per-seed and per-block effects are in `A3_9C_PRIMARY_CONTRASTS_TABLE.md`/CSV and receipt; sensitivity descriptive contrasts likewise non-significant.\n")
    lines.append("\n## 4. Controls and discrepancies\n")
    lines.append("- ADD2 additive checks pass (UE≤0; DE=DS=DES=0 within 1e-4; actual max |contrast| 8.5e-9).\n- **Speaker positive control fails:** FUSE2 predicting S has negative dev U_S (-0.0917 primary / -0.0836 sensitivity), near-chance AUROC_S (.5125/.5183) and accuracy (.512) — no positive-control evidence of speaker-mismatch learnability under the fixed budget.\n- **Identity specification discrepancy:** with raw-logit state means, exact identity is `UE-US=(DE_raw-DS_raw)/4` (max residual 5.6e-16); the requested `/2` fails by factor 2 (max residual .665), while half-scaled state means satisfy `/2` (residual 5.6e-16). Both documented pre-outcome and verified.\n- Parallel receipt race observed in one process log (149 vs final150) resolved in final verified receipt; no artifact lost. Small G=14 and dyadic block dependence; no iid row/block/seed inference; no post-hoc tuning; cached features historically exposed.\n")
    lines.append("\n## 5. Verification and resources\n")
    lines.append("- Independent verifier `a3_9c_verify.py` (zero imports from training/analysis/report modules) passed **13/13 checks**, reconstructed all primary/secondary metrics and contrasts from saved logits, verified identities/ADD2/controls/Holm decisions, replayed **5 representative runs exactly (state/logit/history max abs diff 0.0)**, verified all saved artifact hashes/role isolation, and rejected **12/12 tamper mutations**. See `A3_9C_INDEPENDENT_VERIFICATION_REPORT.md` and `receipts/A3_9C_VERIFY_RECEIPT.json`.\n- CPU-only; GPU 0; no downloads/installs/sealed access. Private logits/checkpoints/histories/manifests under `private:paper_a-a3_9c/*`; public artifacts `A3_9C_FROZEN_PROTOCOL.json`, `A3_9C_PREFLIGHT_REPORT.md`, `A3_9C_SCIENTIFIC_REPORT.md`, `A3_9C_Q_RESPONSE_TABLES.md/.csv`, `A3_9C_PRIMARY_CONTRASTS_TABLE.md`, `A3_9C_PRIMARY_BLOCK_CONTRASTS.csv`, `A3_9C_CONTROLS_AND_DISCREPANCIES.md`, `A3_9C_INDEPENDENT_VERIFICATION_REPORT.md`, `A3_9C_FAILURE_LOG.md`, `a3_9c_*.py`, `receipts/A3_9C_*.json`. Resources: see `receipts/A3_9C_RESOURCE_ACCOUNTING_RECEIPT.json` (CPU ≤0.4/12 core-h conservative; GPU 0).\n")
    lines.append("\n**STOP after A3-9C.**\n")
    write_md(os.path.join(P, "A3_9C_SCIENTIFIC_REPORT.md"), lines)
    print("wrote A3-9C reports")


if __name__ == "__main__":
    main()
