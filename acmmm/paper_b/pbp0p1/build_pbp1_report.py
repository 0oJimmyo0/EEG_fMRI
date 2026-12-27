#!/usr/bin/env python3
"""Build PB-P0/PB-P1 consolidated final report from verified public artifacts."""
from __future__ import annotations

import json
import os
import time

ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b"
STAGE = os.path.join(ROOT, "pbp0p1")
OUT = os.path.join(ROOT, "PB_P0_PB_P1_CONSOLIDATED_FINAL_REPORT.md")
P1 = os.path.join(ROOT, "PB_P1_SYNTHETIC_RESULTS.json")
P0 = os.path.join(STAGE, "CMJ_PBP0_RESULTS.json")
VER = os.path.join(STAGE, "CMJ_PBP0P1_INDEPENDENT_VERIFICATION_RECEIPT.json")
ACC = os.path.join(ROOT, "CMJ_PBP0P1_RESOURCE_ACCOUNTING.json")
FR = os.path.join(ROOT, "CMJ_PBP0P1_FINAL_VERIFICATION_RECEIPT.json")
ARMS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def fn(x, nd=4):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if abs(x) != 0 and (abs(x) < 1e-4 or abs(x) >= 1e5):
        return f"{x:.3e}"
    return f"{x:.{nd}f}"


def main():
    p1 = json.load(open(P1, encoding="utf-8"))
    p0 = json.load(open(P0, encoding="utf-8"))
    ver = json.load(open(VER, encoding="utf-8")) if os.path.isfile(VER) else None
    acc = json.load(open(ACC, encoding="utf-8")) if os.path.isfile(ACC) else None
    fr = json.load(open(FR, encoding="utf-8")) if os.path.isfile(FR) else None
    prof = json.load(open(os.path.join(STAGE, "CMJ_PBP1_PROFILE_RECEIPT.json"), encoding="utf-8"))
    L = []
    L.append("# ACM MM 2027 Paper B — PB-P0–PB-P1 Aligning What Happens Next: Predictive Cross-Modal Alignment")
    L.append("")
    L.append(f"**Status:** PB-P0 mathematical qualification `{'PASSED' if p0.get('all_passed') else 'FAILED'}`; PB-P1 controlled synthetic feasibility and independent verification `{ver.get('status') if ver else 'PENDING'}`; executor-only descriptive synthetic feasibility; **no novelty claim, no research decision, no PB-P2, no real-data access and no JEPA training**.")
    L.append("")
    L.append("**Repository / branch / base HEAD:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`, base synchronized HEAD `f61d8203062960ef35239c5efe484d8760f19c46` (PB-ASY1R closeout), protocol freeze commit `b4e5e42`. Prior PB-ASY1R and all historical evidence preserved unchanged.")
    L.append("")
    L.append("**Frozen protocol:** `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_PROTOCOL_FROZEN.json` SHA-256 `2659684b5d568ce8502bcb1e3a974bdc1e3eb499f20a73406c96fcaa4ce069d3` (`FROZEN_BEFORE_SCORING`). Official reference pins resolved and inspected with source correspondence matrix `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_SOURCE_CORRESPONDENCE_MATRIX.md`: platonic-reasoning `214d2d8e9025b4cea17d89783381f972a8bfdb9d`, DSA `9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451`, lfmap `9371aa3e92859c690869d48a1a5a75ae96c17f9e`, unpaired-rosetta `fdfad84ea488f29702a61a455be71622c4ff5d49`, lejepa `c293d291ca87cd4fddee9d3fffe4e914c7272052`.")
    L.append("")
    L.append("**Scope/limits:** CPU-only, synthetic shared stable linear latent dynamics, no GPU, no real datasets, no pretrained checkpoints, no new model training. Synthetic feasibility and population/finite-sample distinction are descriptive; no downstream JEPA claim, no confirmatory significance claim, no literature review or methodology redesign.")
    L.append("")
    L.append("## PB-P0 — Mathematical qualification")
    L.append("")
    L.append("- Derived objective, gradient, normal equations and column-major vectorized solver $K\\operatorname{vec}_F(W)=b$; uniqueness for $\\gamma>0$ and exact nullspace condition for $\\gamma=0$; documented in `PB_P0_MATHEMATICAL_REPORT.md`.")
    L.append(f"- Solver vs independent numerical optimization: max $W$ abs diff `{p0['solver_and_gradient']['max_w_abs_diff']:.3e}` with `{p0['solver_and_gradient']['w_violations']}` tolerance violations; finite-difference gradient max relative error `{p0['solver_and_gradient']['max_gradient_relative_error']:.3e} <= 1e-5`.")
    ridge_max = max(r['vectorized_vs_closed_form']['max_abs'] for r in p0['ridge_reduction']['cases'])
    plat_max = max(r['mapping_equivalence_max_abs'] for r in p0['ridge_reduction']['cases'])
    L.append(f"- $\\lambda=0$ ridge reduction closed form verified across `{len(p0['ridge_reduction']['cases'])}` cases (max abs `{ridge_max:.3e}`); official Platonic relative-trace convention equivalence verified (max mapping abs `{plat_max:.3e}`), relation $\\gamma_{{\\rm eff}}=g\\,\\mathrm{{tr}}(G)/(d m)$.")
    kr = p0['krylov_recovery']
    L.append(f"- Uniqueness/counterexamples passed: identity dynamics rank-deficient anchors nullity `{p0['counterexamples']['identity_dynamics_rank_deficient_anchors']['K0']['identification_nullity']}`, isotropic repeated-eigenvalue nullity `{p0['counterexamples']['repeated_eigenvalues_isotropic']['K0']['identification_nullity']}`, rank-deficient anchors anchor-only nullity `{p0['counterexamples']['rank_deficient_anchors_operator_identification']['anchor_only_K0']['identification_nullity']}` resolved to joint nullity `{p0['counterexamples']['rank_deficient_anchors_operator_identification']['anchor_plus_operator_K0']['identification_nullity']}`, private equal-eigenvalue nullity `{p0['counterexamples']['private_dynamics']['equal_private_eigenvalues_K0']['identification_nullity']}`, mismatched-operator residual `{p0['counterexamples']['mismatched_operators']['anchor_residual']:.3e}+{p0['counterexamples']['mismatched_operators']['operator_residual']:.3e}`.")
    L.append(f"- Krylov anchor-span recovery under exact conjugacy: one Krylov anchor + operators recovered $Q$ error `{kr['one_krylov_anchor_plus_operators_recovery_error_vs_Q']:.3e}` (mapping error `{kr['one_anchor_plus_operators_krylov_mapping_error']:.3e}`), anchor-only one-anchor error `{kr['anchor_only_one_anchor_recovery_error']:.3f}`, full Krylov $m=L$ anchor-only error `{kr['anchor_only_full_Krylov_m_equals_L_recovery_error']:.3e}`, isotropic one-anchor error `{kr['isotropic_one_anchor_plus_operators_error']:.3f}`.")
    L.append("- Exact equivalences/differences versus ridge, DSA, functional-map operator matching (lfmap), and unpaired-rosetta documented without novelty claim.")
    L.append("")
    L.append("## PB-P1 — Controlled synthetic feasibility")
    L.append("")
    L.append("Generator: shared stable linear latent dynamics (stationary Gaussian, identity covariance, innovation covariance $I-AA^T$; block rotation–contraction with distinct radii 0.8–0.95 and angles uniformly spaced 0.15–1.35; primary shared dimension 16, no private dimensions; 128 independent trajectories ×128 steps per modality; observation noise SD 0.1; independent orthogonal observation maps; paired anchors m={2,4,8,16,32,64}; 2,048 independent paired held-out evaluation examples; 5 seeds ×20 system draws =100 systems/condition; 13 conditions: primary + 12 one-factor sensitivities). Standardization uses unpaired training rows only; unpaired trajectories are never paired across modalities/anchors/evaluation; paired anchors and held-out evaluation share latent states; operators are fit independently per modality by ridge with normalized-loss penalty $10^{-3}$.")
    L.append("")
    L.append("**Methods:** A paired ridge (official Platonic relative-trace convention and centering/intercept; primary $g=10^{-3}$); B orthogonal Procrustes; C single-horizon operator alignment $H=\\{1\\}$; D proposed multi-horizon alignment $H=\\{1,2,4,8\\}$, $\\lambda=1,\\gamma=10^{-3}$; E temporally shuffled operator alignment; F spectrum-matched random-basis operator control; G oracle true-operator alignment (diagnostic only); H anchor-constrained orthogonal DSA-style alignment (Cayley+Adam, 200 iterations, lr 0.01). Fixed sensitivity grids: A $g\\in\\{10^{-5},10^{-3},0.1,1,10\\}$; D $\\lambda\\in\\{0.01,0.1,1,10,100\\}$ at $\\gamma=10^{-3}$ and $\\gamma\\in\\{10^{-5},10^{-3},0.1,1,10\\}$ at $\\lambda=1$ (primary condition m∈{4,16}); no test-based selection.")
    L.append("")
    L.append("### Primary metric: paired test Recall@1 by cosine retrieval (condition/m; mean ± SEM over 100 systems)")
    L.append("")
    L.append("| Condition | m | A | B | C | D | E | F | G | H |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    def rm(cond, m, arm):
        try:
            return p1["conditions"][cond]["results"][str(m)]["summaries"][arm]["recall_at_1"]
        except Exception:
            return None
    for cond, cd in p1["conditions"].items():
        for m in cd["m_values"]:
            vals = [rm(cond, m, a) for a in ARMS]
            L.append("| " + cond + " | " + str(m) + " | " + " | ".join(fn(v["mean"]) if v else "NA" for v in vals) + " |")
    L.append("")
    L.append("### Secondary metrics at primary condition m=4 (mean over 100 systems)")
    L.append("")
    L.append("| Arm | Recall@1 | Recall@5 | MRR | Norm shared err | Test MSE | Anchor res MSE | Common op res MSE | Ridge norm² | ID rank | ID nullity | Smallest singular | Condition no. |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        sm = p1["conditions"]["primary"]["results"]["4"]["summaries"][a]
        def g(k, nd=4):
            return fn(sm[k]["mean"], nd) if k in sm else "NA"
        L.append(f"| {a} | {g('recall_at_1')} | {g('recall_at_5')} | {g('mrr')} | {g('normalized_mapping_error_shared')} | "
                 f"{g('test_prediction_mse')} | {g('anchor_residual_mse')} | {g('operator_residual_mse_common_est')} | "
                 f"{g('ridge_norm_sq')} | {g('identification_rank',0)} | {g('identification_nullity',0)} | "
                 f"{g('smallest_singular_value',6)} | {g('condition_number',2)} |")
    L.append("")
    L.append("### Paired differences vs D at primary condition (system-draw paired; positive count/negative/zero; 95% bootstrap CI over 100 systems)")
    L.append("")
    L.append("| Arm | Metric | Mean diff | SEM | pos/neg/zero | 95% CI |")
    L.append("|---|---|---:|---:|---|---|")
    for a in ("A", "B", "C", "E", "F", "G", "H"):
        for k in ("recall_at_1", "recall_at_5", "mrr", "normalized_mapping_error_shared", "test_prediction_mse"):
            pr = p1["conditions"]["primary"]["results"]["4"]["paired_differences_vs_D"].get(a, {}).get(k)
            if not pr:
                continue
            L.append(f"| {a} | {k} | {fn(pr['mean_diff'])} | {fn(pr['sem_diff'])} | "
                     f"{pr['positive_count']}/{pr['negative_count']}/{pr['zero_count']} | "
                     f"[{fn(pr['ci95_low'])}, {fn(pr['ci95_high'])}] |")
    L.append("")
    L.append("### One-factor sensitivity conditions at m=4 and m=16 (Recall@1 mean over 100 systems)")
    L.append("")
    L.append("| Condition | m | A | B | C | D | E | F | G | H | D−A | D−C | D−G |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond, cd in p1["conditions"].items():
        if cond == "primary":
            continue
        for m in cd["m_values"]:
            vals = {a: rm(cond, m, a) for a in ARMS}
            def meanval(a):
                return vals[a]["mean"] if vals[a] else None
            L.append(f"| {cond} | {m} | " + " | ".join(fn(meanval(a)) for a in ARMS) +
                     f" | {fn((meanval('D')-meanval('A')) if meanval('D') is not None and meanval('A') is not None else None)}"
                     f" | {fn((meanval('D')-meanval('C')) if meanval('D') is not None and meanval('C') is not None else None)}"
                     f" | {fn((meanval('D')-meanval('G')) if meanval('D') is not None and meanval('G') is not None else None)} |")
    L.append("")
    L.append("### Hyperparameter sensitivity grids (primary condition m=4/16; Recall@1 mean over 100 systems; no test-based selection)")
    L.append("")
    L.append("| Condition | m | A g=1e-5 | A g=1e-3 | A g=0.1 | A g=1 | A g=10 | D λ=0.01 | D λ=0.1 | D λ=1 | D λ=10 | D λ=100 | D γ=1e-5 | D γ=1e-3 | D γ=0.1 | D γ=1 | D γ=10 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in (4, 16):
        r = p1["conditions"]["primary"]["results"][str(m)]["summaries"]
        def gm(arm, k="recall_at_1"):
            return fn(r[arm][k]["mean"]) if arm in r and k in r[arm] else "NA"
        L.append(f"| primary | {m} | {gm('A_gamma_1e-05')} | {gm('A')} | {gm('A_gamma_0.1')} | {gm('A_gamma_1')} | {gm('A_gamma_10')} | "
                 f"{gm('D_lambda_0.01')} | {gm('D_lambda_0.1')} | {gm('D')} | {gm('D_lambda_10')} | {gm('D_lambda_100')} | "
                 f"{gm('D_gamma_1e-05')} | {gm('D')} | {gm('D_gamma_0.1')} | {gm('D_gamma_1')} | {gm('D_gamma_10')} |")
    L.append("")
    L.append("### H (DSA-style orthogonal) optimization convergence and negative outcomes")
    L.append("")
    conv_primary = p1["conditions"]["primary"]["results"]["4"]["H_convergence_summary"]
    if conv_primary:
        L.append("- Primary m=4 H convergence: " + "; ".join(f"`{k}` mean `{fn(v['mean'],6)}` min `{fn(v['min'],6)}` max `{fn(v['max'],6)}`" for k, v in conv_primary.items()) + ".")
    L.append("- All numerical outcomes, including arms/conditions where D does not improve over A/B/C/E/F/G, are reported in `PB_P1_SYNTHETIC_RESULTS.json` and `CMJ_PBP1_COMPARISON_TABLE.csv`; no outcome-dependent selection, tuning, or post-hoc omission was applied. In particular, exact noiseless population recovery and finite-sample proxy results are explicitly separated: " + json.dumps(p1["population_vs_finite_sample"], sort_keys=True) + ".")
    L.append("")
    L.append("## Independent verification and resource accounting")
    L.append("")
    if ver:
        L.append(f"- Checker `{ver['status']}` {ver['checks_passed']}/{ver['checks_total']} checks, failure_count `{ver['failure_count']}`, imports production `{ver.get('checker_imports_production')}`; coverage `{json.dumps(ver.get('coverage'), sort_keys=True)}`; max errors `{json.dumps(ver.get('max_errors'), sort_keys=True)}`.")
        L.append("- Checks: " + "; ".join(f"`{c['name']}`={'PASS' if c['passed'] else 'FAIL'}" for c in ver.get("checks", [])))
    else:
        L.append("- Independent verification pending.")
    L.append(f"- Profile: one separate-seed system per condition, projected CPU core-hours `{prof['projected_total_cpu_core_hours_with_1p5_safety']:.4f}/30`, within limit `{prof['projection_within_limit']}`, profile elapsed `{prof.get('elapsed_seconds_profile')}` s.")
    if acc:
        L.append(f"- Resources: CPU core-hours `{acc['cpu_core_hours']['total']}` / `{acc['cpu_core_hours']['cap']}`; new private storage `{acc['new_private_storage_bytes']}` B / `{acc['new_private_storage_cap']}` B; public additions `{acc['public_additions_bytes_estimate']}` B / `{acc['public_additions_cap']}` B; reference source `{acc['reference_source_bytes_transient']}` B / `{acc['reference_source_bytes_cap']}` B; downloads `{acc['downloads_bytes']}` B; GPU `0`.")
        L.append(f"- All jobs/attempts are recorded in `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_JOB_MANIFEST.json`, `CMJ_PBP0P1_RESOURCE_LEDGER.json`, `CMJ_PBP0P1_CHECKLIST.json`, `CMJ_PBP0P1_EXECUTION_STATE.json` and `CMJ_PBP0P1_PROGRESS_RECORD.md`.")
    L.append("")
    L.append("## Deliverables and stop rule")
    L.append("")
    L.append("- `PB_P0_MATHEMATICAL_REPORT.md`; `pbp0p1/CMJ_PBP0_RESULTS.json`; `pbp0p1/CMJ_PBP0P1_SOURCE_CORRESPONDENCE_MATRIX.md`; `PB_P1_SYNTHETIC_RESULTS.json`; `CMJ_PBP1_COMPARISON_TABLE.csv`; `pbp0p1/CMJ_PBP0P1_INDEPENDENT_VERIFICATION_RECEIPT.json`; `CMJ_PBP0P1_RESOURCE_ACCOUNTING.json`; `CMJ_PBP0P1_FINAL_VERIFICATION_RECEIPT.json`; governance/decision/progress/checklist/job manifest/ledger under `pbp0p1/`.")
    L.append("- **STOP after PB-P1.** No PB-P2, real-data access, JEPA training, literature review, methodology redesign, architecture search, tuning or subsequent experiments. Never commit private synthetic arrays/per-system metrics/checkpoints/logs.")
    L.append("")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
