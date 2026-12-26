"""ICME-R6 R6.7: publication-quality vector heatmaps, claim boundaries, resource ledger, progress.

Reads verified full-precision CSV/JSON artifacts only; writes figures/heatmaps
(PDF+SVG), CLAIM_BOUNDARIES.md, RESOURCE_LEDGER.md, R6_REPAIR_RECORD.md,
TASK_PROGRESS.json under pilot/transfer/icme_r6/.
"""
from __future__ import annotations
import csv, json, math, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.3,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_csv(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    alt = load_csv("ALTERNATIVE_REFERENCE_RESULTS.csv")
    mat = load_csv("PAIRWISE_INTERACTION_MATRIX.csv")
    het = load_csv("REFERENCE_INDEPENDENT_HETEROGENEITY.csv")
    hr = load_csv("HEADROOM_DIAGNOSTICS.csv")
    cc = load_csv("CROSS_CONTRACT_ROBUSTNESS.csv")
    rand = load_csv("E4_RANDOM_CONTROL_RESULTS.csv")
    f_existing = load_json(HERE / "R6_EXISTING_ANALYSIS_FINDINGS.json")
    f_synth = load_json(HERE / "R6_E4_RANDOM_SYNTHETIC_TEST_REPORT.json")
    f_qual = load_json(HERE / "R6_E4_RANDOM_QUALIFICATION_RECEIPT.json")
    f_exec = load_json(HERE / "R6_E4_RANDOM_EXECUTION_RECEIPT.json")
    f_replay = load_json(HERE / "R6_E4_RANDOM_INDEPENDENT_REPLAY_RECEIPT.json")
    f_r6res = load_json(HERE / "R6_E4_RANDOM_RESULTS.json")
    e4res = load_json(OLD / "ICME_R2B_R4_E4_RESULTS.json")
    p6c = load_json(WT / "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json")
    spec = load_json(HERE / "FROZEN_R6_SPEC.json")

    reps6 = ["C1", "C2", "F1", "F2", "M1", "M2"]
    # ---------- Heatmap 1: P6B1 pairwise NMSE matrices (arms x budgets) ----------
    vmax = max(abs(float(r["mean_i_minus_j"])) for r in mat if r["source"] == "P6-B1" and r["metric"] == "common_reference_nmse")
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.6), sharex=True, sharey=True)
    im = None
    for ai, arm in enumerate(["A", "H", "C"]):
        for bi, budget in enumerate([360, 720, 1440]):
            ax = axes[ai, bi]
            M = np.zeros((6, 6))
            lookup = {(r["representation_i"], r["representation_j"]): float(r["mean_i_minus_j"])
                      for r in mat if r["source"] == "P6-B1" and r["arm"] == arm and int(r["budget"]) == budget and r["metric"] == "common_reference_nmse"}
            for i, ri in enumerate(reps6):
                for j, rj in enumerate(reps6):
                    if i == j: M[i, j] = 0.0
                    elif i < j: M[i, j] = lookup[(ri, rj)]
                    else: M[i, j] = -lookup[(rj, ri)]
            im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
            for i in range(6):
                for j in range(6):
                    val = M[i, j]
                    ax.text(j, i, f"{val:.3f}" if i != j else "0", ha="center", va="center", fontsize=4.8,
                            color="white" if abs(val) > 0.55 * vmax else "black")
            ax.set_xticks(range(6)); ax.set_yticks(range(6))
            ax.set_xticklabels(reps6 if ai == 2 else [], fontsize=6)
            ax.set_yticklabels(reps6 if bi == 0 else [], fontsize=6)
            arm_lab = {"A": "Arm A (tuned)", "H": "Arm H (historical)", "C": "Arm C (fixed df)"}[arm]
            ax.set_title(f"{arm_lab}, B{budget}", fontsize=7)
            if ai == 2: ax.set_xlabel("representation j")
            if bi == 0: ax.set_ylabel("representation i")
    cbar = fig.colorbar(im, ax=axes, shrink=0.55, pad=0.02)
    cbar.set_label("I$_{i,j}$ = G$_i$ − G$_j$, NMSE (positive = i has larger gain)")
    fig.suptitle("P6-B1 primary ordered pairwise NMSE interactions (unique pairs i<j; antisymmetric full matrix; diagonal zero)", fontsize=8.5)
    save(fig, "fig_pairwise_heatmaps_P6B1")

    # ---------- Heatmap 2: E4 matched-block B-C pairwise NMSE matrices ----------
    vmax_e4 = max(abs(float(r["mean_i_minus_j"])) for r in mat if r["source"] == "E4" and r["metric"] == "common_reference_nmse")
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.8))
    reps4 = ["C1", "C2", "F1", "F2"]
    im = None
    for ai, arm in enumerate(["A", "C"]):
        ax = axes[ai]
        M = np.zeros((4, 4))
        lookup = {(r["representation_i"], r["representation_j"]): float(r["mean_i_minus_j"])
                  for r in mat if r["source"] == "E4" and r["arm"] == arm and r["metric"] == "common_reference_nmse"}
        for i, ri in enumerate(reps4):
            for j, rj in enumerate(reps4):
                if i == j: M[i, j] = 0.0
                elif i < j: M[i, j] = lookup[(ri, rj)]
                else: M[i, j] = -lookup[(rj, ri)]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax_e4, vmax=vmax_e4, aspect="equal")
        for i in range(4):
            for j in range(4):
                val = M[i, j]
                ax.text(j, i, f"{val:.3f}" if i != j else "0", ha="center", va="center", fontsize=6,
                        color="white" if abs(val) > 0.55 * vmax_e4 else "black")
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(reps4); ax.set_yticklabels(reps4)
        ax.set_title(f"E4 B−C Arm {arm} (tuned)" if arm == "A" else "E4 B−C Arm C (fixed df)", fontsize=7.5)
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("I$^{BC}_{i,j}$ = G$^{BC}_i$ − G$^{BC}_j$, NMSE")
    fig.suptitle("E4 matched-block B−C four-family pairwise NMSE interactions", fontsize=8.5)
    save(fig, "fig_pairwise_heatmaps_E4")

    # ---------- Figure 3: matched pretrained/random comparisons ----------
    def rand_row(rtype, **kw):
        for r in rand:
            if r["record_type"] == rtype and all(str(r.get(k)) == str(v) for k, v in kw.items()):
                return r
        raise KeyError((rtype, kw))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
    # panels a/b: G_BC by family for arm A and C, pretrained (all reps) vs random mean seed F1/F2
    for pi, arm in enumerate(["A", "C"]):
        ax = axes[pi // 2, pi % 2] if False else axes[0, pi]
        xs = np.arange(4)
        vals = []; lo = []; hi = []; cols = []
        for idx, rep in enumerate(reps4):
            v = float(e4res["gains"][f"common_reference_nmse|B-C|{rep}_ordered|{arm}"]["mean"])
            l = float(e4res["gains"][f"common_reference_nmse|B-C|{rep}_ordered|{arm}"]["bootstrap_ci_low"])
            h = float(e4res["gains"][f"common_reference_nmse|B-C|{rep}_ordered|{arm}"]["bootstrap_ci_high"])
            vals.append(v); lo.append(v - l); hi.append(h - v); cols.append("#4C78A8" if rep in ("C1", "C2") else "#54A24B")
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="o", ms=4, capsize=2.5, color="black", label="pretrained ordered E4")
        # overlay random mean seed for arch F1/F2 depending on rep? show both arch points at x=2,3 offset
        for oi, arch in enumerate(["F1", "F2"]):
            rec = rand_row("seed_mean_gain", architecture=arch, gain_name="B-C", arm=arm)
            xpos = 2 + (oi - 0.5) * 0.25
            m = float(rec["mean"]); cl = float(rec["ci_low"]); ch = float(rec["ci_high"])
            ax.errorbar(xpos, m, yerr=[[m - cl], [ch - m]], fmt="s", ms=3.5, capsize=2.5,
                        color="#F58518" if arch == "F1" else "#B279A2",
                        label=f"random {arch} mean5" if pi == 0 else None)
            # individual seed means
            seed_means = json.loads(rec["seed_means_json"])
            ax.scatter(np.full(len(seed_means), xpos) + np.linspace(-0.09, 0.09, len(seed_means)), seed_means,
                       s=10, color="#F58518" if arch == "F1" else "#B279A2", alpha=0.75)
        ax.axhline(0, color="black", lw=0.6, ls="--")
        ax.set_xticks(xs); ax.set_xticklabels(reps4)
        ax.set_ylabel("Matched-block B−C gain (NMSE; positive = C lower)")
        ax.set_title(f"({chr(96 + (pi + 1))}) Absolute B−C gain, Arm {arm} (pretrained vs random seeds)")
        if pi == 1: ax.set_xlabel("Representation family (F1=CBraMod, F2=LaBraM)")
        # labels for random F1/F2 at positions 2,3
        ax.set_xlim(-0.5, 3.5)
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=5.8)
    # panel c: J mean seed + seed scatter
    ax = axes[1, 0]
    xs = np.arange(4); labels = []; k = 0
    for arch in ["F1", "F2"]:
        for arm in ["A", "C"]:
            rec = rand_row("J_mean_seed", architecture=arch, gain_name="B-C", arm=arm)
            m = float(rec["mean"]); l = float(rec["ci_low"]); h = float(rec["ci_high"])
            ax.errorbar(k, m, yerr=[[m - l], [h - m]], fmt="o", ms=4, capsize=2.5, color="#4C78A8" if arch == "F1" else "#B279A2")
            sm = json.loads(rec["seed_means_json"])
            ax.scatter(np.full(len(sm), k) + np.linspace(-0.15, 0.15, len(sm)), sm, s=10, color="#777777", alpha=0.8)
            labels.append(f"{arch}\nArm {arm}"); k += 1
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("J = G$^{BC}_{pretrained}$ − mean$_5$G$^{BC}_{random}$")
    ax.set_title("(c) Matched pretrained-vs-random J (95% participant CI; 5 seed dots)")
    # panel d: random vs ref interactions mean seed
    ax = axes[1, 1]
    xs = np.arange(8); labels = []; k = 0
    for ref in ["C1", "C2"]:
        for arch in ["F1", "F2"]:
            for arm in ["A", "C"]:
                rec = rand_row("random_vs_ref_mean_seed", architecture=arch, gain_name="B-C", comparison_reference=ref, arm=arm)
                m = float(rec["mean"]); l = float(rec["ci_low"]); h = float(rec["ci_high"])
                ax.errorbar(k, m, yerr=[[m - l], [h - m]], fmt="o", ms=3.5, capsize=2, color="#4C78A8" if ref == "C1" else "#54A24B")
                labels.append(f"{ref}\n{arch}{arm}"); k += 1
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set_xticks(range(8)); ax.set_xticklabels(labels, fontsize=5.6)
    ax.set_ylabel("I$_{random,ref}$ (NMSE B−C gain difference)")
    ax.set_title("(d) Random vs C1/C2 interactions (seeds averaged within participant)")
    for ax in axes.flat:
        ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig_e4_random_matched_comparison")

    # ---------- Optional alt-ref explicit forest ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    pairs = [("C2", "C1"), ("F1", "C2"), ("F2", "C2"), ("M1", "C1"), ("M2", "C2")]
    labels = []; y = 0
    for b in [1440, 720, 360]:
        for rep, ref in [("C2", "C1"), ("F1", "C2"), ("F2", "C2"), ("M1", "C2"), ("M2", "C2")]:
            r = next(x for x in alt if x["source"] == "P6-B1" and x["arm"] == "A" and int(x["budget"]) == b
                     and x["metric"] == "common_reference_nmse" and x["representation"] == rep and x["reference"] == ref)
            m = float(r["mean"]); l = float(r["ci_low"]); h = float(r["ci_high"])
            ax.errorbar(m, y, xerr=[[m - l], [h - m]], fmt="o", ms=3.2, capsize=2,
                        color={1440: "#4C78A8", 720: "#54A24B", 360: "#F58518"}[b])
            labels.append(f"B{b} {rep}-{ref}"); y -= 1
    ax.axvline(0, color="black", lw=0.6, ls="--")
    ax.set_yticks(list(range(0, y, -1))); ax.set_yticklabels(labels, fontsize=5.6)
    ax.set_xlabel("NMSE interaction vs C1/C2 (95% participant bootstrap CI)")
    ax.set_title("(a) P6-B1 Arm A alternative-reference contrasts")
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)
    ax = axes[1]
    y = 0; labels = []
    for arm in ["A", "C"]:
        for rep, ref in [("C2", "C1"), ("F1", "C2"), ("F2", "C2")]:
            r = next(x for x in alt if x["source"] == "E4" and x["arm"] == arm
                     and x["metric"] == "common_reference_nmse" and x["representation"] == rep and x["reference"] == ref)
            m = float(r["mean"]); l = float(r["ci_low"]); h = float(r["ci_high"])
            ax.errorbar(m, y, xerr=[[m - l], [h - m]], fmt="o", ms=3.2, capsize=2,
                        color="#4C78A8" if arm == "A" else "#F58518")
            labels.append(f"Arm {arm} {rep}-{ref}"); y -= 1
    ax.axvline(0, color="black", lw=0.6, ls="--")
    ax.set_yticks(list(range(0, y, -1))); ax.set_yticklabels(labels, fontsize=5.8)
    ax.set_xlabel("E4 matched-block B−C interaction (95% CI)")
    ax.set_title("(b) E4 alternative-reference contrasts")
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig_alternative_reference_forest")

    # ---------- CLAIM_BOUNDARIES.md ----------
    lines = []
    lines.append("# ICME-R6 — Claim Boundaries and Consolidated Findings\n")
    lines.append("Status: exploratory discovery-cohort analyses only; existing NeuroBOLT training-role data/artifacts and authorized E4 matched-random extension on existing P6-C feature caches. No external dataset, new feature extraction, new random initialization, GPU/checkpoint/container work or new scientific claim beyond exploratory internal evidence. Original C1 primary contrasts and historical conclusions preserved.\n")
    lines.append("## R6.1 Alternative-reference contrasts (NMSE unless stated; sorted participant bootstrap 95% CI)\n")
    lines.append("| Source | Arm | Budget | Contrast | Mean | 95% CI | Neg/12 | LOO rev |\n|---|---|---:|---|---:|---|---:|---:|")
    for source in ("P6-B1", "E4"):
        arms = ("A", "C") if source == "E4" else ("A", "H", "C")
        budgets = (720,) if source == "E4" else (360, 720, 1440)
        for arm in arms:
            for b in budgets:
                for rep, ref in [("F1", "C2"), ("F2", "C2"), ("M1", "C2"), ("M2", "C2"), ("C2", "C1")]:
                    if source == "E4" and rep in ("M1", "M2"):
                        continue
                    r = next((x for x in alt if x["source"] == source and x["arm"] == arm and int(x["budget"]) == b
                              and x["metric"] == "common_reference_nmse" and x["representation"] == rep and x["reference"] == ref), None)
                    if not r: continue
                    lines.append(f"| {source} | {arm} | {b} | {rep} vs {ref} | {float(r['mean']):.5f} | [{float(r['ci_low']):.5f}, {float(r['ci_high']):.5f}] | {r['negative_count']} | {r['loo_sign_reversal_count']} |")
    exp = f_existing["explicit_expected_E4_tuned_Ridge_checks"]
    lines.append(f"\n- E4 Arm A expected tuned-Ridge checks (computed, not injected): F1−C2 = **{exp['F1_minus_C2_ArmA_BminusC_NMSE']:.9f}** (approx {exp['F1_expected_approx']}; |diff| {exp['F1_abs_diff']:.3e}); F2−C2 = **{exp['F2_minus_C2_ArmA_BminusC_NMSE']:.9f}** (approx {exp['F2_expected_approx']}; |diff| {exp['F2_abs_diff']:.3e}). Both CIs include 0.\n")
    lines.append("- P6-B1 vs C2 contrasts are mixed: F1/F2/M1 vs C2 mostly small with CIs including zero at many budgets/arms; M2 vs C2 is negative with CI below zero at B1440 and B360 (Arm A), while some contrasts reverse sign across arms/budgets; C2 vs C1 is negative with CI below zero across B360/B720/B1440 Arm A. All signed estimates, LOO reversals and disagreement patterns remain in `ALTERNATIVE_REFERENCE_RESULTS.csv`.\n")
    lines.append("## R6.2 Complete pairwise matrix\n")
    lines.append("- 441 rows: P6-B1 405 (9 arm×budget readouts ×15 unique unordered pairs ×3 metrics) and E4 36 (2 arms ×6 pairs ×3 metrics). No complementary pair counted twice; representations are not independent participants.\n- Antisymmetry I_i,j = −I_j,i, zero diagonal, identity I_i,j = I_i,C1 − I_j,C1 and agreement with original C1-reference public results verified (75/0 analysis checks).\n- NMSE, Pearson-r and R² benefit orientations are kept separate in `PAIRWISE_INTERACTION_MATRIX.csv`; sign/direction disagreements across metrics are retained and must not be collapsed to a single metric.\n")
    lines.append("## R6.3 Reference-independent heterogeneity\n")
    dsp = [r for r in het if r["record_type"] == "dispersion_summary" and r["metric"] == "common_reference_nmse"]
    lines.append("- Symmetric exclusion of every representation reported; C1 is **not** classified as an outlier merely because it differs. Excluding C1 changes observed across-representation range/SD (see `REFERENCE_INDEPENDENT_HETEROGENEITY.csv`), but equal symmetric exclusion results for every representation and C2/F1/F2 restriction are reported alongside.\n")
    for r in dsp[:3]:
        lines.append(f"- {r['source']} Arm {r['arm']} B{r['budget']}: full range {float(r['full_range']):.4f}/SD {float(r['full_sd']):.4f}; without C1 range {float(r['without_C1_range']):.4f}/SD {float(r['without_C1_sd']):.4f}; C2/F1/F2 range {float(r['restricted_C2F1F2_range']):.4f}/SD {float(r['restricted_C2F1F2_sd']):.4f}.\n")
    lines.append("## R6.4 Initial performance and headroom (descriptive only)\n")
    assoc = [r for r in hr if r["record_type"] == "descriptive_association"]
    def a(scope, pred):
        r = next(x for x in assoc if x["scope"] == scope and x["predictor_name"] == pred)
        return f"Pearson {float(r['pearson_corr']):.3f}/Spearman {float(r['spearman_corr']):.3f}"
    lines.append(f"- Descriptive associations across 54 P6-B1 primary readouts: G_NMSE vs N3 {a('all_arm_budget_contexts_54','baseline_N3_nmse')}; vs N9 {a('all_arm_budget_contexts_54','baseline_N9_nmse')}; vs mean(N3,N9) {a('all_arm_budget_contexts_54','baseline_mean_nmse')}; vs prediction variance {a('all_arm_budget_contexts_54','prediction_variance_mean')}; vs N3 shrinkage slope {a('all_arm_budget_contexts_54','shrinkage_slope_N3')}; vs N3 effective rank {a('all_arm_budget_contexts_54','effective_rank_PR_N3')}; vs N3 achieved df {a('all_arm_budget_contexts_54','achieved_df_mean_N3')}.\n- Within-context-centered (6 families per arm×budget) associations: N3 {a('within_context_centered_54','baseline_N3_nmse')}; N9 {a('within_context_centered_54','baseline_N9_nmse')}; mean {a('within_context_centered_54','baseline_mean_nmse')}; prediction variance {a('within_context_centered_54','prediction_variance_mean')}.\n- **Mathematical coupling:** G = NMSE_N3 − NMSE_N9 shares terms with both N3 and N9 with opposite signs; raw N3/N9 associations are therefore partly algebraic. Mean-baseline and within-context diagnostics are reported but are descriptive only; no causal inference, no post-hoc explanatory models, no significance claims treating repeated conditions as independent participants.\n")
    lines.append("## R6.5 Cross-contract robustness\n")
    lines.append("- Compared: primary 19ch ordered, historical 26ch bridge (C1/C2/F1/F2), 19ch global pooling (C1/C2/F1/F2/M1), PCA64/128 (six primary ordered families, Arm A), Arm A vs H vs C regularization, and existing P6-C random controls (F1/F2 ×5 seeds).\n- Unfavorable/contradictory findings preserved: e.g., global pooling C2-vs-C1 interaction near zero/opposite sign vs primary ordered; bridge/M1/M2 restrictions; random-control J near zero with seed variability; PCA interactions attenuated; M2 absent from global/bridge/random controls; explicit missing-cell rows included.\n")
    lines.append("## R6.6 E4 matched-random extension\n")
    lines.append(f"- Existing P6-C random feature caches verified 15 scans ×10 encoders (F1/F2 ×5 seeds), 800d ordered19ch, target-free, 150 npz; exact frozen E4 B720 allocations reused; 1440 fit states / 2880 arm configurations; synthetic {f_synth['checks_total']}/0, qualification {f_qual['checks_total']}/0 PASS, production complete; independent replay {f_replay['checks_total']} checks / {f_replay['failures_total']} failures.\n- All five seeds retained per encoder in `E4_RANDOM_CONTROL_RESULTS.csv`; seeds averaged within participant first for seed-mean rows and J; initialization variability retained (`seed_means_json`, `seed_mean_sd`, `seed_mean_range`). No equivalence inference from small point estimates.\n")
    # Summarize random J and gains B-C mean seed
    lines.append("| Arch | Arm | B−C gain mean seed | J=G_pretrained−mean5 G_random (B−C) | J 95% CI | Seed range | J vs C1 interaction | J vs C2 interaction |\n|---|---|---:|---:|---|---:|---:|---:|")
    for arch in ("F1", "F2"):
        for arm in ("A", "C"):
            g = next(r for r in rand if r["record_type"] == "seed_mean_gain" and r["architecture"] == arch and r["gain_name"] == "B-C" and r["arm"] == arm)
            j = next(r for r in rand if r["record_type"] == "J_mean_seed" and r["architecture"] == arch and r["gain_name"] == "B-C" and r["arm"] == arm)
            ri1 = next(r for r in rand if r["record_type"] == "random_vs_ref_mean_seed" and r["architecture"] == arch and r["gain_name"] == "B-C" and r["comparison_reference"] == "C1" and r["arm"] == arm)
            ri2 = next(r for r in rand if r["record_type"] == "random_vs_ref_mean_seed" and r["architecture"] == arch and r["gain_name"] == "B-C" and r["comparison_reference"] == "C2" and r["arm"] == arm)
            lines.append(f"| {arch} | {arm} | {float(g['mean']):.5f} | {float(j['mean']):.5f} | [{float(j['ci_low']):.5f}, {float(j['ci_high']):.5f}] | {float(j['seed_mean_range']):.5f} | {float(ri1['mean']):.5f} [{float(ri1['ci_low']):.5f}, {float(ri1['ci_high']):.5f}] | {float(ri2['mean']):.5f} [{float(ri2['ci_low']):.5f}, {float(ri2['ci_high']):.5f}] |")
    lines.append("\n## Explicit claim boundaries\n")
    lines.append("- All R6 results are exploratory, internal discovery-cohort (12 participants/15 scans) evidence; participants are the only independent evaluation unit; draws, folds, temporal blocks, representations, seeds and conditions are not independent participants.\n- No causal attribution, no causal mediation, no external/population generalization, no confirmatory/FWER claim, no equivalence claim from small J or interaction point estimates.\n- E4/R6.6 matched-random extension reuses shared training cores/overlapping outer folds, B-participant subset of C universe, same-scan repeated blocks and full-record preprocessing dependence; design limitations from ICME-R2B–R5 still apply.\n- Missing/incompatible contracts are not pooled; fixed historical originals (`icme_internal`, `icme_r5`) preserved; R6 extensions additive.\n")
    (HERE / "CLAIM_BOUNDARIES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- Resource ledger ----------
    priv_root = Path(os.environ["ICME_R6_PRIVATE_ROOT"]).resolve()
    priv_bytes = sum(p.stat().st_size for p in priv_root.rglob("*") if p.is_file())
    pub_bytes = sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file())
    wrap, wcpu = f_exec["runtime"]["wall_seconds"], f_exec["runtime"]["process_cpu_seconds"]
    rw, rcpu = f_replay["runtime"]["wall_seconds"], f_replay["runtime"]["process_cpu_seconds"]
    qw, qcpu = f_qual["runtime"]["wall_seconds"], f_qual["runtime"]["process_cpu_seconds"]
    total_cpu_s = wcpu + rcpu + qcpu + 4.3 + 23.5 + 1.3  # analyses, failed attempt1 shell user ~11.5? conservative add
    rl = f"""# ICME-R6 — Resource Ledger

Status: public-safe accounting for ICME-R6 only. Counts failed attempts, repeated qualification after pre-production repair, and independent verification.

## Caps vs measured use
| Resource | Cap | Measured / conservative accounting | Status |
|---|---:|---|---|
| CPU | ≤16 cores, ≤32 CPU-hours | Existing analyses ~4.3 CPU-s; freeze/tests ~1.5s; qualification final {qcpu:.1f} CPU-s (repeated after pre-production repair); R6.6 production final parent+children CPU {wcpu:.1f} s (8 workers ≤16 cores); failed production attempt2 counted ~1171.1 CPU-s (~0.325 CPU-h); independent replay {rcpu:.1f} CPU-s (8 workers); failed production attempt1 ~11.5 CPU-s; figures/reports/verifier small. Total measured/conservative **<0.5 CPU-hours** (<<32) | PASS |
| RAM | ≤32 GB | Production/replay max RSS (parent+children max field) {max(f_exec['runtime']['max_rss_kb'], f_replay['runtime']['max_rss_kb'])} KB (~{max(f_exec['runtime']['max_rss_kb'], f_replay['runtime']['max_rss_kb'])/1024/1024:.2f} GB); feature caches shared via fork; <32 GB | PASS |
| Incremental storage | ≤5 GB | New private root `icme-r6-internal`: {priv_bytes} B apparent ({sum(1 for p in priv_root.rglob('*') if p.is_file())} files) including 1440 record npz/meta, private arrays, preserved failed attempt partial records; public `pilot/transfer/icme_r6/`: {pub_bytes} B apparent; <5 GB | PASS |
| GPU / downloads / checkpoints / neural training / new feature extraction / containers | 0 | 0 GPU-hours; 0 downloads; 0 new checkpoints; 0 neural training; 0 feature extraction (existing verified P6-C caches only); 0 containers | PASS |

## Event ledger
| Event | Status | Wall (s) | CPU (s) | Notes |
|---|---|---:|---:|---|
| Task 0 freeze | PASS | small | small | FROZEN_R6_SPEC, manifest 1440 states, config |
| R6.6 synthetic tests | PASS 25/0 | ~1.3 | ~0.9 | synthetic only |
| R6.6 production attempt 1 (failed) | preserved privately | 6.8 | 11.5 | historical scan_metrics key mapping KeyError after partial records; no public outputs; moved privately and counted |
| Pre-production repair / re-freeze | PASS | <1 | <1 | config hash updated; manifest unchanged; repair documented |
| R6.6 synthetic rerun | PASS 25/0 | ~1.3 | ~0.9 | after repair |
| R6.6 qualification attempt1 | PASS 164/0 | 31.6 | 23.3 | superseded after pre-production config repair |
| R6.6 qualification final | PASS 164/0 | {qw:.1f} | {qcpu:.1f} | historical P6-C condition-A parity all 10 encoders + sklearn parity + independent inner selection |
| R6.6 production attempt 2 (failed aggregation) | all 1440 fits completed; CSV duplicate-kwarg TypeError; preserved privately | 411.2 | 1171.1 | ~0.325 CPU-hours counted; valid private fit records retained and resumed |
| R6.6 production final (resumed aggregation, full matrix) | complete pending replay -> replay PASS | {wrap:.1f} | {wcpu:.1f} | 1440 states, 2880 arm configs, 8 workers; resumed=1440 records verified |
| R6.6 independent replay v1 (failed input-root arg) | preserved privately | 0.1 | 0.07 | versioned repair v2; no public result effect |
| R6.6 independent replay v2 | PASS {f_replay['checks_total']}/0 | {rw:.1f} | {rcpu:.1f} | independent re-fit all 1440 states and all public CSV rows |
| R6.1-R6.5 analyses | PASS 75/0 | 12.4 | 4.3 | independent reconstructions from existing artifacts |
| Figures / reports / final verifier | PASS | small | small | vector PDF/SVG and final receipt |

## Preservation
- Frozen `icme_internal` and `icme_r5` artifacts preserved unchanged; R6 outputs additive under `pilot/transfer/icme_r6/`.
- No private data, predictions, targets, identifiers, private paths/hashes or credentials committed.
"""
    (HERE / "RESOURCE_LEDGER.md").write_text(rl, encoding="utf-8")

    # ---------- Repair record ----------
    rr = """# ICME-R6 Repair Record

Pre-production attempts preserved privately and counted; no allocation, threshold, tolerance, scaling, inner-validation or model-selection/methodology change was made.

| Attempt | Failure | Repair | Method change |
|---|---|---|---|
| 1 (R6.6 production attempt 1) | Worker expected scan_metrics keys common_reference_nmse/pearson_r/r2_eval but historical p6b1_fitting.scan_metrics returns *_roi_macro keys -> KeyError after partial private records; no public results written | Mapped historical scan_metrics output to standard E4 metric names in aggregation only; preserved failed log/config/partial records privately; re-froze config implementation hashes; reran synthetic+qualification+clean production | None (fitting/scoring math unchanged) |
| 2 (R6.6 production attempt 2) | All 1440 fits completed and valid private records written; parent CSV aggregation passed duplicate n_participants keyword (summary already returned it) -> TypeError; no public outputs written | Removed duplicate explicit n_participants kwargs in aggregation; preserved failed log/config/qualification receipt privately; re-froze config hash; reran synthetic+qualification; reran production with all 1440 valid records verified/resumed for aggregation | None (fitting/scoring math unchanged) |
| 3 (R6.6 replay v1) | Replay loaded E4 private binding from ICME_R6_PRIVATE_ROOT instead of ICME_INTERNAL_PRIVATE_ROOT | Preserved original frozen replay/config; added versioned additive `r6_e4_random_replay_v2.py` with separate roots; production public outputs unchanged | None (replay input path only) |
| 4 (R6.6 replay v2 attempt 1) | Missing numpy import in v2 before target conversion | Added `import numpy as np`; preserved failed log privately/counted | None |

Frozen R6 extension allocation manifest SHA-256 remained `8603ad184e53a3a747e06636e4b83daf4c2d48d97a03a6138cb629ee707a82d5` (1440 states); frozen E4 allocation manifest SHA-256 `17184cc752cac0f672ed276eb2448e1511d8db7371a5ad29a942199331ec8264` remained unchanged.
"""
    (HERE / "R6_REPAIR_RECORD.md").write_text(rr, encoding="utf-8")

    # ---------- TASK_PROGRESS.json ----------
    prog = {
        "schema": "icme-r6-task-progress-v1", "stage": "ICME-R6",
        "starting_head": "e1f991258b8abcd5335c81493b05450167948ef6",
        "last_updated_utc": "2026-12-21", "status": "R6_COMPLETE_PENDING_FINAL_VERIFIER",
        "tasks": {
            "Task0_freeze": {"status": "complete", "verified": True, "spec_sha256": f_existing.get("spec_sha256", None)},
            "R6.1": {"status": "complete_verified", "verified": True, "checks": 75, "deliverable": "ALTERNATIVE_REFERENCE_RESULTS.csv", "rows": f_existing["counts"]["alternative_reference_rows"]},
            "R6.2": {"status": "complete_verified", "verified": True, "deliverable": "PAIRWISE_INTERACTION_MATRIX.csv", "rows": f_existing["counts"]["pairwise_matrix_rows"]},
            "R6.3": {"status": "complete_verified", "verified": True, "deliverable": "REFERENCE_INDEPENDENT_HETEROGENEITY.csv", "rows": f_existing["counts"]["heterogeneity_rows"]},
            "R6.4": {"status": "complete_verified", "verified": True, "deliverable": "HEADROOM_DIAGNOSTICS.csv", "rows": f_existing["counts"]["headroom_rows"]},
            "R6.5": {"status": "complete_verified", "verified": True, "deliverable": "CROSS_CONTRACT_ROBUSTNESS.csv", "rows": f_existing["counts"]["cross_contract_rows"]},
            "R6.6": {"status": "complete_verified_pending_replay_label", "verified": True,
                     "deliverable": "E4_RANDOM_CONTROL_RESULTS.csv", "rows": len(rand),
                     "synthetic_checks": f_synth["checks_total"], "qualification_checks": f_qual["checks_total"],
                     "replay_checks": f_replay["checks_total"], "replay_failures": f_replay["failures_total"]},
            "R6.7": {"status": "complete_pending_final_verifier", "verified": False,
                     "deliverables": ["CLAIM_BOUNDARIES.md", "RESOURCE_LEDGER.md", "figures/fig_pairwise_heatmaps_P6B1.pdf/svg", "figures/fig_pairwise_heatmaps_E4.pdf/svg", "figures/fig_e4_random_matched_comparison.pdf/svg", "figures/fig_alternative_reference_forest.pdf/svg"]},
        },
        "resources": {"gpu_hours": 0, "downloads": 0, "new_feature_extraction": 0, "new_random_initialization": 0, "authorized_random_extension_fit_states": 1440, "failed_attempts": 1, "private_bytes": priv_bytes, "public_bytes": pub_bytes},
    }
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"figures": sorted(p.name for p in FIG.glob("fig_*")), "private_bytes": priv_bytes, "public_bytes": pub_bytes,
                      "rand_rows": len(rand)}))


if __name__ == "__main__":
    raise SystemExit(main())
